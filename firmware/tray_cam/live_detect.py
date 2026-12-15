"""Xem live camera khay ngăn 1 kèm nhận diện YOLO, để thử model bằng mắt.

Khác record_dataset.py (dùng để QUAY dataset, lưu manifest theo phiên): script này
không ghi manifest, chỉ chạy model lên từng khung live và vẽ khung + số đếm.

Chạy TRÊN PI, mở trình duyệt trên laptop:

    cd ~/Smart_Locker_AI && source venv/bin/activate
    python firmware/tray_cam/live_detect.py
    # mở http://<IP Tailscale của Pi>:8766

- Model: app/static/models/tray_obb.onnx (đúng model app đang dùng), đổi bằng --model.
- Live: luồng 800x600 của camera, model chạy liên tục lên khung mới nhất (trên Pi 5
  khoảng 2 khung/giây vì mỗi lần suy luận mất ~0,45 s). Hình có khung luôn trễ hơn hình
  thật một chút.
- "Chụp như app": dừng luồng, chụp CAP 1600x1200, thu về 800x600 rồi nhận diện, đúng
  đường đi của app sau khi đóng cửa ngăn 1. Kết quả đứng yên tới khi bấm "Quay lại live".
- "Lưu ảnh": lưu ảnh gốc (chưa vẽ, dùng được để gán nhãn) và ảnh đã vẽ vào
  training/objects/runs/live_detect/<ngày>/.

Giống record_dataset.py: script tạm dừng smart-locker.service bằng SIGSTOP để giữ đèn
và mở khoá được, Ctrl+C hoặc mất SSH thì cho service chạy lại. Bị kill -9 thì chạy
    kill -CONT $(systemctl show -p MainPID --value smart-locker.service)
Đóng cửa ngăn 1 trước khi thoát.
"""
import argparse
import atexit
import json
import os
import signal
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import serial

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from record_dataset import (CLASS_VN, CLASSES, REPO, TARGET_SIZE, CamError,  # noqa: E402
                            DevKit, ServicePause, TrayCam)

sys.path.insert(0, str(REPO / "training" / "objects"))
from onnx_obb import ObbDetector  # noqa: E402

FLOOR_CONF = 0.15          # model trả mọi khung từ mức này, ngưỡng thật chỉnh trên trang
COLORS = {"but_bi": (255, 160, 40), "so_tay": (40, 140, 255), "bang_keo": (60, 220, 60),
          "kep_giay": (230, 80, 230), "hop_ghim": (40, 220, 230)}   # BGR


def to_target(img):
    h, w = img.shape[:2]
    if (w, h) == TARGET_SIZE:
        return img
    scale = min(TARGET_SIZE[0] / w, TARGET_SIZE[1] / h)
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


class Live:
    def __init__(self, args, devkit):
        self.args = args
        self.devkit = devkit
        self.detector = ObbDetector(args.model, conf=FLOOR_CONF)
        self.conf = args.conf
        self.show_low = False
        self.cond = threading.Condition()
        self.stop_event = threading.Event()
        # khung thô từ camera
        self.raw = None
        self.raw_seq = 0
        self.raw_times = deque(maxlen=20)
        # kết quả nhận diện
        self.result = None          # dict: jpeg, raw, counts, dets, ms, seq, source, at
        self.result_seq = 0
        self.infer_ms = deque(maxlen=10)
        self.frozen = False         # đang giữ kết quả "Chụp như app"
        self.cap_req = threading.Event()
        self.cap_done = threading.Event()
        self.cap_error = ""
        self.error = ""
        self.ready = False
        self.cam = None
        self.save_dir = REPO / "training" / "objects" / "runs" / "live_detect" / datetime.now().strftime("%Y%m%d")
        self.cam_thread = threading.Thread(target=self._cam_loop, name="Camera", daemon=True)
        self.det_thread = threading.Thread(target=self._det_loop, name="YOLO", daemon=True)

    # ------------------------------------------------------------ camera
    def _cam_loop(self):
        while not self.stop_event.is_set():
            try:
                self.cam = TrayCam(self.args.cam_port)
                self.cam.open()
                print("Camera:", self.cam.info())
                self.cam.start_stream()
                while not self.stop_event.is_set():
                    if self.cap_req.is_set():
                        self._do_cap()
                        continue
                    jpeg = self.cam.read_frame()
                    with self.cond:
                        self.raw = jpeg
                        self.raw_seq += 1
                        self.raw_times.append(time.monotonic())
                        self.ready, self.error = True, ""
                        self.cond.notify_all()
            except (CamError, serial.SerialException, OSError) as exc:
                with self.cond:
                    self.error, self.ready = str(exc), False
                    self.cond.notify_all()
            finally:
                if self.cam:
                    self.cam.close()
                    self.cam = None
            self.stop_event.wait(2)

    def _do_cap(self):
        self.cap_error = ""
        try:
            self.cam.stop_stream()
            if self.devkit and self.devkit.online() and not self.devkit.light_on:
                self.devkit.light(True)
                time.sleep(0.8)          # giống LIGHT_SETTLE của app: chờ camera chỉnh sáng
            jpeg = self.cam.capture()
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise CamError("Không giải mã được ảnh CAP")
            self._publish(to_target(img), source="cap")
            self.frozen = True
        except (CamError, serial.SerialException, OSError) as exc:
            self.cap_error = str(exc)
        finally:
            self.cap_req.clear()
            self.cap_done.set()
            if self.cam:
                try:
                    self.cam.start_stream()
                except (CamError, serial.SerialException, OSError):
                    pass

    # ------------------------------------------------------------ YOLO
    def _det_loop(self):
        done_seq = 0
        while not self.stop_event.is_set():
            with self.cond:
                self.cond.wait_for(lambda: self.raw_seq > done_seq or self.stop_event.is_set(), 1)
                seq, jpeg = self.raw_seq, self.raw
            if self.stop_event.is_set():
                break
            if jpeg is None or seq == done_seq or self.frozen or self.cap_req.is_set():
                time.sleep(0.05)
                continue
            done_seq = seq
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self._publish(to_target(img), source="live")

    def _publish(self, img, source):
        t0 = time.perf_counter()
        dets = self.detector.detect(img, conf=FLOOR_CONF)
        ms = (time.perf_counter() - t0) * 1000
        self.infer_ms.append(ms)
        res = {"img": img, "dets": dets, "ms": ms, "source": source, "at": time.time()}
        res["jpeg"], res["counts"] = self._render(res)
        with self.cond:
            self.result = res
            self.result_seq += 1
            self.cond.notify_all()

    def _render(self, res):
        """Vẽ khung theo ngưỡng hiện tại. Gọi lại khi đổi ngưỡng để hình khớp số đếm."""
        conf = self.conf
        img = res["img"].copy()
        counts = Counter()
        for d in sorted(res["dets"], key=lambda d: d["conf"]):
            keep = d["conf"] >= conf
            if keep:
                counts[d["name"]] += 1
            elif not self.show_low:
                continue
            col = COLORS.get(d["name"], (0, 200, 255)) if keep else (150, 150, 150)
            poly = d["poly"].astype(np.int32)
            cv2.polylines(img, [poly], True, col, 3 if keep else 1)
            x, y = int(d["poly"][:, 0].min()), int(d["poly"][:, 1].min())
            text = f"{d['name']} {d['conf']:.2f}"     # cv2 không vẽ được dấu tiếng Việt
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y = max(y, th + 6)
            cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), col, -1)
            cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return (buf.tobytes() if ok else None), {c: counts.get(c, 0) for c in CLASSES}

    def set_view(self, conf=None, show_low=None):
        if conf is not None:
            self.conf = min(0.95, max(FLOOR_CONF, float(conf)))
        if show_low is not None:
            self.show_low = bool(show_low)
        with self.cond:
            res = self.result
        if res:
            res["jpeg"], res["counts"] = self._render(res)
            with self.cond:
                self.result_seq += 1
                self.cond.notify_all()

    # ------------------------------------------------------------ hành động
    def capture_like_app(self):
        if not self.ready:
            raise ValueError("Camera chưa sẵn sàng.")
        self.cap_done.clear()
        self.cap_req.set()
        if not self.cap_done.wait(20):
            raise ValueError("Chụp quá 20 giây chưa xong.")
        if self.cap_error:
            raise ValueError(f"Chụp lỗi: {self.cap_error}")
        return {"message": "Đã chụp CAP 1600×1200 như app và nhận diện. Bấm “Quay lại live” để xem tiếp."}

    def resume_live(self):
        self.frozen = False
        return {"message": "Đã quay lại live."}

    def save(self):
        with self.cond:
            res = self.result
        if not res:
            raise ValueError("Chưa có kết quả nào để lưu.")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%H%M%S_%f")[:-3] + ("_cap" if res["source"] == "cap" else "")
        cv2.imwrite(str(self.save_dir / f"{name}.jpg"), res["img"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (self.save_dir / f"{name}_ve.jpg").write_bytes(res["jpeg"])
        (self.save_dir / f"{name}.json").write_text(json.dumps({
            "conf": self.conf, "source": res["source"], "counts": res["counts"],
            "detections": [{"name": d["name"], "conf": round(d["conf"], 3),
                            "poly": d["poly"].round(1).tolist()} for d in res["dets"]],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        rel = self.save_dir.relative_to(REPO)
        return {"message": f"Đã lưu {name}.jpg (ảnh gốc) và {name}_ve.jpg vào {rel}/"}

    def wait_result(self, after, timeout=2):
        with self.cond:
            self.cond.wait_for(lambda: self.result_seq > after or self.stop_event.is_set(), timeout)
            res = self.result
            return self.result_seq, (res["jpeg"] if res else None)

    def state(self):
        with self.cond:
            res = self.result
            times = list(self.raw_times)
        cam_fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0
        ms = sorted(self.infer_ms)
        dk = self.devkit
        return {
            "ready": self.ready, "error": self.error, "cam_fps": round(cam_fps, 1),
            "infer_ms": round(ms[len(ms) // 2]) if ms else None,
            "conf": self.conf, "show_low": self.show_low, "frozen": self.frozen,
            "busy": self.cap_req.is_set(), "model": Path(self.args.model).name,
            "counts": res["counts"] if res else None,
            "total": sum(res["counts"].values()) if res else None,
            "source": res["source"] if res else None,
            "age": round(time.time() - res["at"], 1) if res else None,
            "dets": [] if not res else [
                {"name": d["name"], "conf": round(d["conf"], 2), "kept": d["conf"] >= self.conf}
                for d in sorted(res["dets"], key=lambda d: -d["conf"])],
            "esp32": None if dk is None else {
                "online": dk.online(), "door1_open": dk.door1_open,
                "light": dk.light_on, "msg": dk.last_msg},
        }


PAGE = r"""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Nhận diện live ngăn 1</title>
<style>
:root{--bg:#0f1720;--card:#17222d;--line:#2a3a48;--fg:#e8eef3;--mut:#9fb2c0;--ok:#22a06b;--acc:#3b82f6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif}
main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(300px,1fr);gap:16px;padding:16px;max-width:1500px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
img{width:100%;border-radius:8px;background:#000;display:block;aspect-ratio:4/3}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:12px}
h1{font-size:18px;margin:0 0 8px}h2{font-size:15px;margin:0 0 8px;color:var(--mut)}
button{font:inherit;font-weight:600;color:var(--fg);background:#0c131a;border:1px solid var(--line);border-radius:7px;padding:8px 12px;cursor:pointer}
button:disabled{opacity:.45;cursor:default}.acc{background:var(--acc);border-color:var(--acc)}.go{background:var(--ok);border-color:var(--ok)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.pill{display:inline-block;padding:2px 8px;border-radius:99px;background:#24313d;font-size:13px;margin:2px}
table{width:100%;border-collapse:collapse}td{padding:6px 4px;border-bottom:1px solid var(--line)}td.n{text-align:right;font-size:22px;font-weight:700}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
#msg{min-height:1.4em;margin-top:8px}.mut{color:var(--mut);font-size:13px}input[type=range]{flex:1}
#dets{font-size:13px;max-height:220px;overflow:auto}#dets div{padding:2px 0}.low{color:#7d8b96}
</style>
<main><section>
<div class="card"><h1>Nhận diện live ngăn 1 <span id="frz" class="pill" style="display:none;background:#7a5a10">ẢNH CHỤP NHƯ APP</span></h1>
<img id="cam" alt="Hình camera khay kèm khung nhận diện">
<div class="row" style="margin-top:8px"><span id="st" class="pill">Đang kết nối…</span><span id="esp" class="pill"></span></div></div>
</section><section>
<div class="card"><h2>Model đếm được <span id="tot"></span></h2><table id="cnt"></table>
<div class="mut" style="margin-top:6px">Số đếm chỉ tính khung có độ tin cậy từ ngưỡng trở lên.</div></div>
<div class="card"><h2>Ngưỡng tin cậy</h2>
<div class="row"><input type="range" id="conf" min="0.15" max="0.9" step="0.05"><b id="confv"></b></div>
<label class="mut"><input type="checkbox" id="low"> Hiện cả khung dưới ngưỡng (màu xám)</label>
<div class="mut">App đang dùng 0,5.</div></div>
<div class="card"><h2>Thao tác</h2>
<div class="row"><button class="acc" id="cap">Chụp như app (CAP)</button><button class="go" id="live">Quay lại live</button><button id="save">Lưu ảnh</button></div>
<div class="row" style="margin-top:8px" id="espbtn"><button id="unlock">Mở khoá ngăn 1</button><button id="lon">Bật đèn</button><button id="loff">Tắt đèn</button></div>
<div id="msg"></div></div>
<div class="card"><h2>Các khung model thấy</h2><div id="dets"></div></div>
</section></main>
<script>
const C=%CLASSES%,VN=%CLASSVN%,COL=%COLORS%;const $=id=>document.getElementById(id);
$('cnt').innerHTML=C.map(c=>`<tr><td><span class="sw" style="background:${COL[c]}"></span>${VN[c]}</td><td class="n" id="c_${c}">–</td></tr>`).join('');
async function api(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
 const d=await r.json();$('msg').textContent=d.message||d.error||'';$('msg').style.color=r.ok?'':'#ff8a8a';refresh();return r.ok}
let confSet=false;
$('conf').oninput=()=>{$('confv').textContent=(+$('conf').value).toFixed(2).replace('.',',')};
$('conf').onchange=()=>api('/api/view',{conf:+$('conf').value});
$('low').onchange=()=>api('/api/view',{show_low:$('low').checked});
$('cap').onclick=async()=>{$('cap').disabled=true;$('msg').textContent='Đang chụp CAP…';await api('/api/capture');$('cap').disabled=false};
$('live').onclick=()=>api('/api/live');$('save').onclick=()=>api('/api/save');
$('unlock').onclick=()=>{if(confirm('Nhả khoá ngăn 1 trong 5 giây?'))api('/api/unlock')};
$('lon').onclick=()=>api('/api/light',{on:true});$('loff').onclick=()=>api('/api/light',{on:false});
async function refresh(){try{const s=await(await fetch('/api/state',{cache:'no-store'})).json();
 if(!confSet){$('conf').value=s.conf;$('conf').oninput();$('low').checked=s.show_low;confSet=true}
 $('st').textContent=s.ready?`Camera ${s.cam_fps} FPS · YOLO ${s.infer_ms??'–'} ms/khung · ${s.model}`:`Camera: ${s.error||'đang kết nối'}`;
 $('st').style.background=s.ready?'#1c4a35':'#5a4a1a';
 $('frz').style.display=s.frozen?'inline-block':'none';$('live').disabled=!s.frozen;$('cap').disabled=!s.ready||s.busy;
 if(s.counts)C.forEach(c=>$('c_'+c).textContent=s.counts[c]);$('tot').textContent=s.total==null?'':`· tổng ${s.total} món`;
 $('dets').innerHTML=s.dets.length?s.dets.map(d=>`<div class="${d.kept?'':'low'}">${VN[d.name]||d.name} ${d.conf.toFixed(2).replace('.',',')}${d.kept?'':' (dưới ngưỡng)'}</div>`).join(''):'<span class="mut">Không thấy món nào.</span>';
 const e=s.esp32;$('espbtn').style.display=e?'flex':'none';
 $('esp').textContent=!e?'Không điều khiển đèn/khoá':(e.online?`Cửa 1: ${e.door1_open?'MỞ':'đóng'} · Đèn: ${e.light?'sáng':'tắt'}`:'ESP32 DevKit offline')+(e&&e.msg?' · '+e.msg:'');
}catch(err){$('st').textContent='Mất kết nối với Pi'}}
setInterval(refresh,700);refresh();
let seq=-1,url=null;const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function loop(){for(;;){try{const r=await fetch('/api/live.jpg?after='+seq,{cache:'no-store'});if(!r.ok)throw 0;
 const sq=+(r.headers.get('X-Seq')||-1);const u=URL.createObjectURL(await r.blob());const im=new Image();im.src=u;await im.decode();
 $('cam').src=u;if(url)URL.revokeObjectURL(url);url=u;if(sq<=seq)await sleep(150);seq=sq}catch(e){await sleep(500)}}}
loop();
</script>"""


def make_handler(live, devkit):
    colors = {c: "#%02x%02x%02x" % (b[2], b[1], b[0]) for c, b in COLORS.items()}
    page = (PAGE.replace("%CLASSES%", json.dumps(CLASSES))
                .replace("%CLASSVN%", json.dumps(CLASS_VN, ensure_ascii=False))
                .replace("%COLORS%", json.dumps(colors))).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8", headers=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif u.path == "/api/state":
                self._send(200, live.state())
            elif u.path == "/api/live.jpg":
                after = parse_qs(u.query).get("after", ["-1"])[0]
                after = int(after) if after.lstrip("-").isdigit() else -1
                seq, jpeg = live.wait_result(after)
                if jpeg:
                    self._send(200, jpeg, "image/jpeg", {"X-Seq": str(seq)})
                else:
                    self._send(503, {"error": "Chưa có hình."})
            else:
                self._send(404, {"error": "Không có đường dẫn này."})

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(n) or b"{}")
                if p == "/api/view":
                    live.set_view(data.get("conf"), data.get("show_low"))
                    self._send(200, {"message": f"Ngưỡng {live.conf:.2f}".replace(".", ",")})
                elif p == "/api/capture":
                    self._send(200, live.capture_like_app())
                elif p == "/api/live":
                    self._send(200, live.resume_live())
                elif p == "/api/save":
                    self._send(200, live.save())
                elif p in ("/api/unlock", "/api/light"):
                    if not devkit or not devkit.online():
                        raise ValueError("Không điều khiển được ESP32 DevKit.")
                    if p == "/api/unlock":
                        devkit.unlock(1)
                        self._send(200, {"message": "Đã gửi lệnh nhả khoá ngăn 1 (5 giây)."})
                    else:
                        devkit.light(bool(data.get("on")))
                        self._send(200, {"message": "Đã gửi lệnh đèn."})
                else:
                    self._send(404, {"error": "Không có đường dẫn này."})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

    return H



def tailscale_ip():
    """IP Tailscale (IPv4) của máy này, None nếu không có Tailscale."""
    import subprocess
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=3).stdout
        return out.split()[0] if out.split() else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Xem live camera khay ngăn 1 kèm nhận diện YOLO.")
    ap.add_argument("--model", default=str(REPO / "app" / "static" / "models" / "tray_obb.onnx"))
    ap.add_argument("--conf", type=float, default=0.5, help="ngưỡng ban đầu (chỉnh được trên trang)")
    ap.add_argument("--host", default=os.environ.get("TRAY_UI_HOST") or tailscale_ip() or "127.0.0.1",
                    help="IP để mở giao diện (mặc định IP Tailscale của máy, không có thì 127.0.0.1)")
    ap.add_argument("--http-port", type=int, default=8766)
    ap.add_argument("--cam-port", default=None, help="cổng camera, mặc định tự dò 303a:1001")
    ap.add_argument("--esp32-port", default=None)
    ap.add_argument("--no-light", action="store_true", help="không tự bật đèn lúc bắt đầu")
    ap.add_argument("--no-pause", action="store_true",
                    help="không tạm dừng service (khi đó không bật đèn/mở khoá được)")
    args = ap.parse_args()

    pauser = ServicePause()
    devkit = None
    if not args.no_pause:
        pauser.pause()
        atexit.register(pauser.resume)
        devkit = DevKit(args.esp32_port)
        try:
            if devkit.start():
                print(f"ESP32 DevKit: {devkit.port}")
                if not args.no_light:
                    devkit.light(True)       # lúc chạy thật app luôn chụp khi đèn sáng
            else:
                print("Không thấy ESP32 DevKit, chạy không có đèn.")
                devkit = None
        except (serial.SerialException, OSError) as exc:
            print(f"Không mở được ESP32 DevKit ({exc}), chạy không có đèn.")
            devkit = None

    def bye(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, bye)
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, bye)

    live = Live(args, devkit)
    live.cam_thread.start()
    live.det_thread.start()
    try:
        server = ThreadingHTTPServer((args.host, args.http_port), make_handler(live, devkit))
    except OSError:
        print(f"Không nghe được {args.host}, chuyển sang 127.0.0.1")
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(live, devkit))
    server.daemon_threads = True
    print(f"Model: {args.model}")
    print(f"Giao diện: http://{server.server_address[0]}:{args.http_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        live.stop_event.set()
        server.server_close()
        if devkit:
            devkit.close()
        pauser.resume()
        print("Đã thoát.")


if __name__ == "__main__":
    main()

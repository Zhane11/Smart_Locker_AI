"""Điều khiển record_dataset.py đang chạy từ dòng lệnh (dành cho Claude Code trên Pi).

    python firmware/tray_cam/khay.py state                 # camera, cửa, đèn, tiến độ từng tình huống
    python firmware/tray_cam/khay.py scenarios             # danh sách tình huống của tập đang quay
    python firmware/tray_cam/khay.py frame /tmp/khay.jpg   # lưu khung hiện tại để nhìn
    python firmware/tray_cam/khay.py check /tmp/khay_yolo.jpg   # gợi ý của YOLO + ảnh vẽ hộp
    python firmware/tray_cam/khay.py photo C04 --counts but_bi=1,hop_ghim=1 --tags "che=1/3;huong=cheo;vitri=giua" --note "bút đè ngang hộp ghim"
    python firmware/tray_cam/khay.py video-start N03 --counts but_bi=1 --tags "sat=co;vatla=but_khac"
    python firmware/tray_cam/khay.py video-stop
    python firmware/tray_cam/khay.py discard S04_00012.jpg # xoá ảnh chụp hỏng khỏi thư mục + manifest
    python firmware/tray_cam/khay.py light on|off
    python firmware/tray_cam/khay.py unlock                # nhả khoá ngăn 1 trong 5 giây

Địa chỉ mặc định http://<IP Tailscale của máy>:8765 (đổi bằng --url hoặc biến KHAY_URL).
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

CLASSES = ["but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim"]


def call(base, path, body=None, raw=False, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            sys.exit("LỖI: " + json.loads(payload).get("error", payload.decode(errors="replace")))
        except json.JSONDecodeError:
            sys.exit(f"LỖI HTTP {e.code}")
    except urllib.error.URLError as e:
        sys.exit(f"Không gọi được {base}: {e.reason}. record_dataset.py đã chạy chưa?")
    return payload if raw else json.loads(payload)


def parse_counts(text):
    counts = {c: 0 for c in CLASSES}
    for part in filter(None, (text or "").split(",")):
        k, _, v = part.partition("=")
        k = k.strip()
        if k not in counts:
            sys.exit(f"Lớp không hợp lệ: {k}. Dùng: {', '.join(CLASSES)}")
        counts[k] = int(v)
    return counts



def tailscale_ip():
    """IP Tailscale (IPv4) của máy này, None nếu không có Tailscale."""
    import subprocess
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=3).stdout
        return out.split()[0] if out.split() else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("KHAY_URL") or f"http://{tailscale_ip() or '127.0.0.1'}:8765")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("state")
    sub.add_parser("scenarios")
    p = sub.add_parser("frame"); p.add_argument("out", nargs="?", default="/tmp/khay.jpg")
    p = sub.add_parser("check"); p.add_argument("out", nargs="?", default="/tmp/khay_yolo.jpg")
    for name in ("photo", "video-start"):
        p = sub.add_parser(name)
        p.add_argument("scenario")
        p.add_argument("--counts", default="", help="vd: but_bi=1,so_tay=1 (lớp không ghi = 0)")
        p.add_argument("--tags", default="", help="vd: huong=cheo;che=1/3;vitri=goc;sat=co;vatla=hop_trang")
        p.add_argument("--note", default="")
        if name == "photo":
            p.add_argument("--burst", type=int, default=1, help="1 cho val/test; E01 dùng 5")
            p.add_argument("--no-light", action="store_true")
    sub.add_parser("video-stop")
    p = sub.add_parser("discard"); p.add_argument("images", nargs="+", help="tên ảnh, vd S04_00012.jpg")
    p = sub.add_parser("light"); p.add_argument("onoff", choices=["on", "off"])
    sub.add_parser("unlock")
    a = ap.parse_args()
    base = a.url.rstrip("/")

    if a.cmd in ("state", "scenarios"):
        print(json.dumps(call(base, "/api/" + a.cmd), ensure_ascii=False, indent=1))
    elif a.cmd == "frame":
        open(a.out, "wb").write(call(base, "/api/frame.jpg", raw=True))
        print(a.out)
    elif a.cmd == "check":
        res = call(base, "/api/check")
        open(a.out, "wb").write(call(base, "/api/check.jpg", raw=True))
        res["image"] = a.out
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif a.cmd in ("photo", "video-start"):
        body = {"scenario": a.scenario, "counts": parse_counts(a.counts), "tags": a.tags, "note": a.note}
        if a.cmd == "photo":
            body.update(burst=a.burst, light=not a.no_light)
        print(call(base, "/api/photo" if a.cmd == "photo" else "/api/start", body)["message"])
    elif a.cmd == "video-stop":
        print(call(base, "/api/stop", {})["message"])
    elif a.cmd == "discard":
        print(call(base, "/api/discard", {"images": a.images})["message"])
    elif a.cmd == "light":
        print(call(base, "/api/light", {"on": a.onoff == "on"})["message"])
    elif a.cmd == "unlock":
        print(call(base, "/api/unlock", {})["message"])


if __name__ == "__main__":
    main()

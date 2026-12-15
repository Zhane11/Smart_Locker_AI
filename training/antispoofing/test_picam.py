"""
Test anti-spoofing truc tiep qua Pi Camera v3.

Dung thang AIService.detect_faces + AIService.check_liveness, tuc DUNG code ma
app se chay. Nhin thay gi tren man hinh la app quyet dinh nhu vay.

HAI DIEU DA SUA (22/9/2026), doc truoc khi sua tiep:

1. `detect_faces()` tra bbox theo thu tu **(top, right, bottom, left)**, KHONG
   phai (x1, y1, x2, y2). Ve khung hay cat anh ma giai nen nham thi toa do
   ngang va doc bi hoan doi. Ban dau file nay ve nham nen khung khong trung mat.

2. Suy luan chay o **thread rieng**. Tren Pi, RetinaFace mat ~56ms va MiniFASNet
   ~44ms, cong lai ~100ms moi khung. Neu lam tuan tu trong vong hien thi thi
   toi da 10 FPS va cam giac giat. Tach ra thi vong hien thi chay het toc do
   camera, chi ve lai ket qua moi nhat, muot han.

Hien thi:
  - Khung mat, nhan LIVE / SPOOF / MO QUA
  - P(live) tuc thoi va trung vi N khung gan nhat
  - Do net (Laplacian), tuong phan, do sang cua dung crop model nhin thay
  - Do tre cua ket qua dang ve (ms)

Mau khung:
  XANH = live     DO = spoof     VANG = anh qua mo, khong ket luan

Chay tren Pi (can man hinh hoac VNC):
    cd ~/Smart_Locker_AI
    source venv/bin/activate
    python training/antispoofing/test_picam.py

Khong co man hinh thi dung che do web, mo tu may khac:
    python training/antispoofing/test_picam.py --web
    -> http://<Pi_IP>:8080

Phim tat (che do cua so):
    q       thoat
    + / -   tang / giam nguong P(live)
    ] / [   tang / giam nguong do net
    s       luu crop hien tai ra picam_captures/
    r       xoa lich su
"""

import argparse
import os
import statistics
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "picam_captures")

DEFAULT_MIN_SHARPNESS = 400.0
WINDOW = 5


def parse_args():
    p = argparse.ArgumentParser(
        description="Test anti-spoofing qua Pi Camera, dung code cua app")
    p.add_argument("--threshold", type=float, default=None,
                   help="Nguong P(live). Mac dinh lay AIService.SPOOF_THRESHOLD.")
    p.add_argument("--min-sharpness", type=float,
                   default=DEFAULT_MIN_SHARPNESS,
                   help=f"Nguong Laplacian, duoi muc nay bao MO QUA va khong "
                        f"ket luan (mac dinh {DEFAULT_MIN_SHARPNESS:.0f}); "
                        f"dat 0 de tat")
    p.add_argument("--web", action="store_true",
                   help="Phat MJPEG tai http://<Pi_IP>:8080 thay vi mo cua so")
    p.add_argument("--port", type=int, default=8080)
    return p.parse_args()


def area_of(bbox):
    """bbox = (top, right, bottom, left)."""
    top, right, bottom, left = bbox
    return (right - left) * (bottom - top)


class Worker(threading.Thread):
    """Chay detect + liveness lien tuc tren khung moi nhat, o thread rieng.

    Vong hien thi khong cho ket qua. No ve ket qua moi nhat co san, nen van
    chay het toc do camera. Ket qua tre khoang 100ms, chap nhan duoc.
    """

    def __init__(self, cam, ai, state):
        super().__init__(daemon=True)
        self.cam = cam
        self.ai = ai
        self.state = state
        self.running = True
        self.infer_ms = 0.0

    def run(self):
        while self.running:
            rgb = self.cam.get_frame()
            if rgb is None:
                time.sleep(0.02)
                continue

            t0 = time.perf_counter()
            dets = self.ai.detect_faces(rgb)
            if not dets:
                self.state.set_noface()
                self.infer_ms = (time.perf_counter() - t0) * 1000
                continue

            bbox = max(dets, key=lambda d: area_of(d["bbox"]))["bbox"]
            crop = self.ai._crop_for_antispoof(rgb, bbox)
            if crop is None:
                self.state.set_noface()
                continue

            img = (crop[0].transpose(1, 2, 0) * 255).astype(np.uint8)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F).var()

            _, live_prob = self.ai.check_liveness(rgb, bbox)
            self.infer_ms = (time.perf_counter() - t0) * 1000

            self.state.set_result(bbox, live_prob, img, lap,
                                  float(gray.std()), float(gray.mean()))

    def stop(self):
        self.running = False


class State:
    """Ket qua moi nhat cua worker, doc ghi co khoa."""

    def __init__(self, threshold, min_sharp):
        self.lock = threading.Lock()
        self.threshold = threshold
        self.min_sharp = min_sharp
        self.bbox = None
        self.smooth_box = None
        self.prob = 0.0
        self.crop = None
        self.lap = self.contrast = self.bright = 0.0
        self.stamp = 0.0
        self.history = deque(maxlen=WINDOW)
        self.counts = {"live": 0, "spoof": 0, "blur": 0, "noface": 0}

    def set_noface(self):
        with self.lock:
            self.bbox = None
            self.smooth_box = None
            self.history.clear()
            self.counts["noface"] += 1
            self.stamp = time.time()

    def set_result(self, bbox, prob, crop, lap, contrast, bright):
        with self.lock:
            raw = np.array(bbox, dtype=np.float32)
            # Lam muot khung de bot rung giua cac lan detect
            self.smooth_box = (raw if self.smooth_box is None
                               else 0.5 * raw + 0.5 * self.smooth_box)
            self.bbox = bbox
            self.prob = prob
            self.crop = crop
            self.lap, self.contrast, self.bright = lap, contrast, bright
            self.stamp = time.time()

            if self.min_sharp > 0 and lap < self.min_sharp:
                self.counts["blur"] += 1
            else:
                self.history.append(prob)
                key = "live" if prob >= self.threshold else "spoof"
                self.counts[key] += 1

    def snapshot(self):
        with self.lock:
            return (self.smooth_box.copy() if self.smooth_box is not None
                    else None,
                    self.prob, self.lap, self.contrast, self.bright,
                    list(self.history), dict(self.counts),
                    self.threshold, self.min_sharp, self.stamp)


def draw(frame, st, infer_ms):
    box, prob, lap, ct, br, hist, counts, thr, minsharp, stamp = st.snapshot()
    h = frame.shape[0]

    if box is not None:
        top, right, bottom, left = [int(v) for v in box]
        too_blur = minsharp > 0 and lap < minsharp
        if too_blur:
            color, label = (0, 200, 255), "MO QUA"
        elif prob >= thr:
            color, label = (0, 200, 0), "LIVE"
        else:
            color, label = (0, 0, 255), "SPOOF"

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        med = statistics.median(hist) if hist else 0.0
        lines = [f"{label}  P(live)={prob:.3f}",
                 f"trung vi {len(hist)} khung = {med:.3f}",
                 f"net {lap:.0f}  t.phan {ct:.0f}  sang {br:.0f}"]
        y = max(20, top - 10 - 20 * (len(lines) - 1))
        for ln in lines:
            cv2.putText(frame, ln, (left, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 2)
            y += 20
    else:
        cv2.putText(frame, "Khong thay mat", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    delay = (time.time() - stamp) * 1000 if stamp else 0
    cv2.putText(frame,
                f"nguong P(live) {thr:.3f}   nguong net {minsharp:.0f}   "
                f"suy luan {infer_ms:.0f}ms   tre {delay:.0f}ms",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    total = counts["live"] + counts["spoof"] + counts["blur"]
    tally = (f"live {counts['live']}  spoof {counts['spoof']}  "
             f"mo {counts['blur']}  khong mat {counts['noface']}")
    if total:
        tally += f"   (mo chiem {counts['blur'] / total * 100:.0f}%)"
    cv2.putText(frame, tally, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 0), 2)
    return frame


def save_crop(st):
    with st.lock:
        crop, p, lap, ct, br = st.crop, st.prob, st.lap, st.contrast, st.bright
    if crop is None:
        print("[!] Chua co crop nao.")
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(
        SAVE_DIR, f"crop_{time.strftime('%H%M%S')}_live{p:.3f}_lap{lap:.0f}.png")
    cv2.imwrite(path, crop)
    print(f"[+] {path}   (P(live) {p:.3f}, net {lap:.0f}, t.phan {ct:.0f}, "
          f"sang {br:.0f})")


def run_window(cam, st, worker):
    print("\n[*] q thoat | +/- nguong P(live) | ]/[ nguong do net | "
          "s luu anh | r xoa lich su\n")
    while True:
        rgb = cam.get_frame()
        if rgb is None:
            time.sleep(0.02)
            continue
        frame = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), st, worker.infer_ms)
        cv2.imshow("Pi Camera - Anti-Spoofing", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        with st.lock:
            if k in (ord("+"), ord("=")):
                st.threshold = min(0.999, st.threshold + 0.01)
            elif k in (ord("-"), ord("_")):
                st.threshold = max(0.001, st.threshold - 0.01)
            elif k == ord("]"):
                st.min_sharp += 50
            elif k == ord("["):
                st.min_sharp = max(0.0, st.min_sharp - 50)
            elif k == ord("r"):
                st.history.clear()
                for key in st.counts:
                    st.counts[key] = 0
        if k == ord("s"):
            save_crop(st)
    cv2.destroyAllWindows()


def run_web(cam, st, worker, port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    rgb = cam.get_frame()
                    if rgb is None:
                        time.sleep(0.02)
                        continue
                    frame = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                 st, worker.infer_ms)
                    ok, jpg = cv2.imencode(".jpg", frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ok:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpg.tobytes())
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"\n[*] Mo trinh duyet: http://<Pi_IP>:{port}   (Ctrl+C de dung)\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()


def summary(st):
    _, _, _, _, _, _, counts, thr, minsharp, _ = st.snapshot()
    total = counts["live"] + counts["spoof"] + counts["blur"]
    print("\n" + "=" * 60)
    print(f"  Nguong P(live) {thr:.3f}, nguong net {minsharp:.0f}")
    print(f"  live {counts['live']}   spoof {counts['spoof']}   "
          f"mo {counts['blur']}   khong thay mat {counts['noface']}")
    if total:
        print(f"  Ty le khung bi loai vi mo: "
              f"{counts['blur'] / total * 100:.1f}%")
    print("=" * 60)


def main():
    args = parse_args()

    from app.services.camera_service import CameraService
    from app.services.ai_service import AIService

    cam = CameraService()
    cam.start()
    print("[*] Cho camera on dinh 2 giay...")
    time.sleep(2)

    AIService._get_detector()
    AIService._get_antispoof()

    thr = (args.threshold if args.threshold is not None
           else AIService.SPOOF_THRESHOLD)
    st = State(thr, args.min_sharpness)
    print(f"[*] Nguong P(live) = {thr:.3f}, "
          f"nguong do net = {args.min_sharpness:.0f}")

    worker = Worker(cam, AIService, st)
    worker.start()

    try:
        if args.web:
            run_web(cam, st, worker, args.port)
        else:
            try:
                run_window(cam, st, worker)
            except cv2.error as e:
                print(f"\n[!] Khong mo duoc cua so: {e}")
                print("    Chay lai voi --web roi mo trinh duyet tu may khac.")
    finally:
        worker.stop()
        cam.stop()
        summary(st)


if __name__ == "__main__":
    main()

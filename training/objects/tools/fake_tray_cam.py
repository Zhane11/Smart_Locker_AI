"""Giả lập camera ngăn 1 qua TCP để thử code khi chưa có phần cứng.

Nói đúng giao thức của firmware tray_cam (PING / INFO / CAP). Ảnh trả về lấy
lần lượt từ một thư mục, hoặc tự vẽ ảnh nếu không đưa thư mục.

Chỉ dùng để thử giao thức chụp tĩnh; không dùng để thu dataset video.

--corrupt-every 3 : cứ 3 ảnh làm hỏng 1 byte, để thử client tự chụp lại.
"""
import argparse
import itertools
import socket
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np


def synthetic_jpeg(i):
    img = np.full((1200, 1600, 3), 170, np.uint8)
    cv2.putText(img, f"FAKE {i}", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 4, (40, 40, 40), 8)
    rect = ((800, 650), (500, 60), (i * 17) % 180)
    cv2.drawContours(img, [cv2.boxPoints(rect).astype(np.int32)], 0, (200, 60, 30), -1)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def image_source(folder):
    if folder:
        files = sorted(p for p in Path(folder).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg"))
        if not files:
            raise SystemExit(f"Không có ảnh .jpg trong {folder}")
        for p in itertools.cycle(files):
            yield p.read_bytes()
    else:
        for i in itertools.count():
            yield synthetic_jpeg(i)


def serve(conn, images, corrupt_every):
    n = 0
    buf = b""
    while True:
        data = conn.recv(1024)
        if not data:
            return
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            cmd = line.strip().decode(errors="replace").upper()
            if cmd == "PING":
                conn.sendall(b"PONG\n")
            elif cmd == "INFO":
                conn.sendall(b"INFO sensor=FAKE framesize=UXGA quality=12\n")
            elif cmd == "CAP":
                n += 1
                jpg = next(images)
                crc = zlib.crc32(jpg) & 0xFFFFFFFF
                payload = bytearray(jpg)
                if corrupt_every and n % corrupt_every == 0:
                    payload[len(payload) // 2] ^= 0xFF
                conn.sendall(b"boot log rac truoc anh\n")   # thử client bỏ qua chữ thừa
                conn.sendall(b"IMG0" + struct.pack("<I", len(payload)) + bytes(payload)
                             + struct.pack("<I", crc))
            elif cmd:
                conn.sendall(f"ERR unknown command {cmd}\n".encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="thư mục ảnh .jpg (bỏ trống: tự vẽ ảnh)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--corrupt-every", type=int, default=0)
    args = ap.parse_args()
    images = image_source(args.images)
    with socket.create_server(("127.0.0.1", args.port)) as srv:
        print(f"Camera giả đang nghe ở socket://localhost:{args.port}")
        while True:
            conn, _ = srv.accept()
            with conn:
                serve(conn, images, args.corrupt_every)


if __name__ == "__main__":
    main()

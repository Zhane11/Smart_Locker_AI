<h1 align="center">Smart Locker AI</h1>

<p align="center">
  <b>Tủ khoá AIoT xác thực đa phương thức cho môi trường văn phòng</b><br>
  Khoá luận tốt nghiệp ngành IoT &amp; Applied AI, Trường Đại học Công nghiệp TP.HCM (IUH), 2026
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Raspberry%20Pi%205-C51A4A?logo=raspberrypi&logoColor=white" alt="Raspberry Pi 5">
  <img src="https://img.shields.io/badge/ESP32-E7352C?logo=espressif&logoColor=white" alt="ESP32">
  <img src="https://img.shields.io/badge/Python%203.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask%203.1-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/YOLO26--OBB-111F68" alt="YOLO26-OBB">
  <img src="https://img.shields.io/badge/MariaDB-003545?logo=mariadb&logoColor=white" alt="MariaDB">
</p>

<p align="center">
  <img src="docs/images/locker.jpg" height="420" alt="Tủ khoá thật">
  &nbsp;
  <img src="docs/images/system_bay.jpg" height="420" alt="Khoang hệ thống">
  <br><sub>Trái: tủ khoá hoàn chỉnh. Phải: khoang hệ thống phía sau màn hình (Raspberry Pi 5, mạch điều khiển, nguồn 12V).</sub>
</p>

Tủ có ba ngăn: ngăn 1 dùng chung cho cả văn phòng, ngăn 2 và 3 là ngăn cá nhân. Người dùng đứng trước
màn hình 7 inch để mở tủ bằng khuôn mặt, hoặc nhập mã người dùng và mã PIN khi không dùng được khuôn mặt.
Mọi phần AI chạy ngay trên Raspberry Pi 5, không cần máy chủ hay Internet. Ngăn chung có camera nhìn
xuống khay: mỗi lần đóng cửa, hệ thống chụp ảnh, đếm 5 món văn phòng phẩm và báo khi có vật lạ.

## Tính năng chính

| Nhóm | Chức năng |
|---|---|
| Xác thực | Nhận diện khuôn mặt (RetinaFace + MobileFaceNet), chống giả mạo bằng ảnh và màn hình (MiniFASNet), mã người dùng + PIN, khoá tài khoản sau 3 lần sai |
| Mở tủ | Ngăn cá nhân mở song song, ngăn chung mở lần lượt từng người; ESP32 nhả khoá 5 giây, công tắc từ theo dõi cửa |
| Ngăn chung | Camera ESP32-S3 chụp khay khi cửa đóng, YOLO26n-OBB đếm 5 món, so với ảnh khay trống để tìm vật lạ, người dùng khai báo lấy/bỏ đồ trên kiosk |
| Mở rộng | Đăng ký vật mới từ web (DINOv3 + XFeat nhận tạm, laptop tự train lại YOLO); lớp xác minh loại bỏ món cùng loại khác hãng |
| Giám sát | Nhật ký mở tủ và nhận diện có ảnh chụp, cảnh báo quên đóng cửa, cửa mở trái phép, mất kết nối bộ điều khiển; web quản trị tự cập nhật |
| An toàn | Watchdog trên ESP32 tự nhả relay khi mất liên lạc với Pi, chống CSRF, mật khẩu bcrypt, sao lưu dữ liệu sang laptop mỗi 15 phút |

## Kiến trúc

<p align="center"><img src="docs/images/architecture.png" width="820" alt="Sơ đồ khối hệ thống"></p>

Raspberry Pi 5 chạy một tiến trình Flask gồm giao diện kiosk, web quản trị và các luồng nền: luồng nhận
diện khuôn mặt từ Pi Camera, luồng giao tiếp USB serial với ESP32 (khung `[0xAA][cmd][slot][len][payload][crc8]`,
nhịp tim 1 Hz) và luồng chụp khay ngăn chung. ESP32 DevKit trên mạch in tự thiết kế lo phần thời gian thực:
relay khoá, đèn khay, công tắc từ và watchdog. Mã nguồn đi theo bốn lớp Model → Repository → Service → Route.

<p align="center">
  <img src="docs/images/control_board.jpg" width="620" alt="Mạch điều khiển: ESP32, mạch hạ áp, relay 4 kênh">
  <br><sub>Mạch điều khiển: ESP32 DevKit, mạch hạ áp 12V → 5V, module relay 4 kênh</sub>
</p>

## Giao diện kiosk

<p align="center">
  <img src="docs/images/kiosk_pin.png" width="200" alt="Nhập mã PIN">
  <img src="docs/images/kiosk_mo.png" width="200" alt="Khoá đã mở">
  <img src="docs/images/kiosk_khai.png" width="200" alt="Khai báo đồ ngăn chung">
  <img src="docs/images/kiosk_xong.png" width="200" alt="Hoàn tất">
</p>

## Model AI và kết quả

Cả bốn model đều do nhóm tự huấn luyện, xuất sang ONNX và chạy bằng ONNX Runtime trên CPU của Pi 5.

| Model | Nhiệm vụ | Dữ liệu | Kết quả |
|---|---|---|---|
| RetinaFace-MobileNet0.25 | Phát hiện mặt + 5 điểm mốc | WIDER FACE | AP 0,4708 |
| MobileFaceNet + ArcFace | Vector đặc trưng khuôn mặt | CASIA-WebFace | LFW 98,52% ± 0,50%; TAR 93,63% @ FAR 0,1% |
| MiniFASNet v3 | Chống giả mạo khuôn mặt | CelebA-Spoof | ACER 7,02% trên 66.990 ảnh test (APCER 8,88%, BPCER 5,16%) |
| YOLO26n-OBB | Nhận diện và đếm đồ ngăn chung | 632 ảnh khay tự chụp, gán nhãn tay + 400 ảnh ghép | Tập test S05: mAP50 0,949; đếm đúng hết 147/179 ảnh (82,1%) |

Trên Pi 5, ba model khuôn mặt mất tổng cộng khoảng 141 ms mỗi khung hình; YOLO đếm một ảnh khay
khoảng 0,44 giây.

<p align="center">
  <img src="docs/images/yolo_tray.jpg" width="420" alt="YOLO đếm 5 món trong khay">
  <img src="docs/images/foreign_object.jpg" width="420" alt="Phát hiện vật lạ">
  <br><sub>Trái: YOLO26n-OBB nhận đủ 5 món (tai nghe không thuộc danh mục). Phải: vùng vật lạ tìm được khi so với ảnh khay trống.</sub>
</p>

Hạn chế còn lại: chống giả mạo vẫn lọt 38% ảnh phát lại trên màn hình máy tính của CelebA-Spoof; YOLO dễ
bỏ sót món bị che quá nửa và bút nằm sát mép khay.

## Phần cứng

| Thiết bị | Vai trò |
|---|---|
| Raspberry Pi 5 8GB | Xử lý trung tâm: Flask, AI, MariaDB, kiosk Chromium |
| Pi Camera Module 3 (IMX708) | Nhận diện khuôn mặt |
| Waveshare 7" HDMI LCD (H) | Màn hình cảm ứng, xoay dọc 600×1024 |
| ESP32 DevKit V1 (CP2102) | Điều khiển relay, đọc công tắc từ, watchdog |
| ESP32-S3 N16R8 + OV3660 | Camera khay ngăn chung, gửi ảnh JPEG qua USB |
| Relay 4 kênh, 3 khoá điện G51 12V, 3 công tắc từ MC-38 | Đóng mở và theo dõi cửa |
| Nguồn 12V, mạch hạ áp LM2596, cầu chì 5A, LED dây 12V | Cấp nguồn và chiếu sáng khay |

Tổng chi phí linh kiện khoảng 12 triệu đồng.

## Cấu trúc thư mục

```
├── app/                  Ứng dụng Flask: models, repositories, services, routes, templates, static
│   └── static/models/    Các model ONNX dùng khi chạy
├── migrations/           Alembic (MariaDB / MySQL)
├── seeds/                Dữ liệu khởi tạo: vai trò, admin, tủ, danh mục 5 món
├── tests/                Pytest, có ESP32 và camera khay giả lập
├── firmware/             Arduino: locker_controller (ESP32), tray_cam (ESP32-S3), relay_test; công cụ quay dataset
├── deploy/               systemd service, script chạy kiosk trên Pi
├── scripts/              Sao lưu Pi → laptop, kiểm tra phần cứng
├── training/             Huấn luyện và đánh giá: detection, recognition, antispoofing, objects, registration
│   └── objects/dataset/  yolo_B (train/val/test) và yolo_S05 (tập test độc lập)
├── docs/images/          Hình minh hoạ cho README
├── run.py                Chạy bản dev trên PC
└── serve.py              Chạy bản thật trên Pi
```

## Cài đặt

Cần Python 3.12 và MariaDB hoặc MySQL. Tạo file `.env` ở gốc repo với `SECRET_KEY`, `DB_HOST`, `DB_PORT`,
`DB_NAME`, `DB_USER`, `DB_PASSWORD`. Lệnh seed tạo tài khoản `admin` với mật khẩu lấy từ biến
`SEED_ADMIN_PASSWORD`; không đặt thì mật khẩu tạm được in ra màn hình.

```bash
python -m venv venv
venv\Scripts\activate                   # Linux / Pi: source venv/bin/activate
pip install -r requirements-dev.txt

flask --app run.py db upgrade
python -m seeds.seed
python run.py                           # http://localhost:5000
python -m pytest tests -q
```

Trên PC không cắm ESP32 thì trang trạng thái báo bộ điều khiển offline; luồng mở tủ đầy đủ được kiểm bằng
pytest với ESP32 giả lập.

**Trên Raspberry Pi 5** (Raspberry Pi OS 64-bit): tạo venv bằng `python3 -m venv --system-site-packages venv`
để dùng được `picamera2`, cài `requirements.txt`, chạy migration rồi bật dịch vụ và kiosk:

```bash
bash deploy/setup_kiosk.sh        # cài smart-locker.service, tự mở Chromium toàn màn hình khi khởi động
bash deploy/setup_kiosk.sh off    # về desktop để bảo trì
```

Firmware nạp bằng Arduino IDE (core esp32 3.x). ESP32-S3 phải bật USB CDC On Boot và OPI PSRAM.

**Huấn luyện:** dùng venv riêng, cài PyTorch theo bản CUDA rồi `pip install -r requirements-train.txt`.
Ví dụ train lại YOLO trên bộ dữ liệu kèm theo:

```bash
cd training/objects
python train.py --data dataset/yolo_B/data.yaml --imgsz 800
```

## Nhóm thực hiện

Nguyễn Đoàn Hoàng Duy và Đỗ Việt Cường, dưới sự hướng dẫn của PGS.TS Lê Ngọc Bích, Khoa Công nghệ Điện tử,
Trường Đại học Công nghiệp TP.HCM.

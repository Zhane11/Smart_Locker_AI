// Firmware camera ngăn 1: ESP32-S3 WROOM N16R8 CAM + camera OV3660.
//
// Việc duy nhất: nhận lệnh qua USB serial từ Pi, chụp ảnh JPEG, gửi trả.
// Không bật Wi-Fi, không điều khiển relay (relay và đèn do ESP32 DevKit lo).
//
// Giao thức (dòng lệnh kết thúc bằng '\n'):
//   PING         -> "PONG\n"
//   INFO         -> "INFO sensor=0x3660 framesize=13 quality=12 psram=8388608\n"
//   CAP          -> "IMG0" + độ dài (uint32 little-endian) + JPEG + CRC32 (uint32 LE)
//   STREAM       -> "STREAMING\n", sau đó liên tục "VID0" + độ dài + JPEG
//   STOP         -> dừng sau khung hiện tại, khôi phục ảnh tĩnh UXGA
//   QUALITY <n>  -> "OK\n"   (n = 4..63, càng nhỏ ảnh càng nét và càng nặng)
//   RESET        -> "OK\n" sau khi khởi tạo lại camera, hoặc "ERR camera init failed\n"
//                   (camera cũng tự khởi tạo lại sau 3 lần lấy khung hỏng liên tiếp)
//   lỗi          -> "ERR <lý do>\n"
// CRC32 chuẩn (giống zlib.crc32 bên Python). Client: app/services/tray_cam_client.py
//
// Cấu hình Arduino IDE (Tools):
//   Board: ESP32S3 Dev Module
//   USB CDC On Boot: Enabled
//   USB Mode: Hardware CDC and JTAG
//   Flash Size: 16MB (128Mb), Flash Mode: QIO 80MHz
//   PSRAM: OPI PSRAM                 <- sai mục này thì camera không chạy
//   Partition Scheme: 16M Flash (3MB APP/9.9MB FATFS)
//   Core Debug Level: None           <- để log không chen vào luồng ảnh
// Cắm cổng USB-C ghi "USB" (nối thẳng chip), không phải cổng "COM".
// Nạp không vào: giữ BOOT, nhấn rồi thả RST, thả BOOT, nạp lại.

#include "esp_camera.h"
#include "esp_log.h"

// Chặn nạp nhầm cài đặt (30/11/2026: bản đang chạy được biên dịch với CDCOnBoot=default, tức
// Disabled; Serial ra chân UART0, Pi ghi vào cổng USB bị treo "Write timeout").
#if !defined(ARDUINO_USB_CDC_ON_BOOT) || !ARDUINO_USB_CDC_ON_BOOT
#error "Tools > USB CDC On Boot phai la Enabled (Serial phai di qua cong USB)"
#endif
#if !defined(ARDUINO_USB_MODE) || ARDUINO_USB_MODE != 1
#error "Tools > USB Mode phai la Hardware CDC and JTAG"
#endif
#if !defined(BOARD_HAS_PSRAM)
#error "Tools > PSRAM phai la OPI PSRAM"
#endif

// Chân camera: giống CAMERA_MODEL_ESP32S3_EYE trong ví dụ CameraWebServer
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM   4
#define SIOC_GPIO_NUM   5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM     8
#define Y3_GPIO_NUM     9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM  6
#define HREF_GPIO_NUM   7
#define PCLK_GPIO_NUM  13

static const framesize_t PHOTO_FRAME_SIZE = FRAMESIZE_UXGA; // ảnh dataset chất lượng cao: 1600x1200
static const int PHOTO_JPEG_QUALITY = 12;
static const framesize_t STREAM_FRAME_SIZE = FRAMESIZE_SVGA; // live preview: 800x600
static const int STREAM_JPEG_QUALITY = 20; // JPEG nhẹ hơn để truyền liên tục qua USB
static framesize_t currentFrameSize = PHOTO_FRAME_SIZE;
static int jpegQuality = PHOTO_JPEG_QUALITY;
static const int DISCARD_FRAMES = 2;   // bỏ khung cũ còn trong bộ đệm, lấy khung mới

static bool cameraOk = false;
static bool streaming = false;
// Camera hay đứng hình sau nhiều giờ chạy hoặc khi nguồn USB sụt áp. Đếm lỗi
// liên tiếp để tự khởi tạo lại driver thay vì chờ người rút cắm cáp.
static const int FAIL_LIMIT_BEFORE_REINIT = 3;
static int failStreak = 0;
static uint32_t totalFails = 0;
static uint32_t reinitCount = 0;
static uint32_t crcTable[256];
static char lineBuf[64];
static size_t lineLen = 0;

static void buildCrcTable() {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t c = i;
    for (int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    crcTable[i] = c;
  }
}

static uint32_t crc32(const uint8_t *data, size_t len) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) c = crcTable[(c ^ data[i]) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// Ghi hết dữ liệu ra USB. Serial.write có thể ghi thiếu khi bộ đệm đầy.
static bool writeAll(const uint8_t *data, size_t len) {
  size_t sent = 0;
  uint32_t lastProgress = millis();
  while (sent < len) {
    size_t chunk = min((size_t)4096, len - sent);
    size_t n = Serial.write(data + sent, chunk);
    if (n > 0) {
      sent += n;
      lastProgress = millis();
    } else if (millis() - lastProgress > 2000) {
      return false;   // Pi không đọc nữa (rút cáp, treo)
    } else {
      delay(1);
    }
  }
  return true;
}

static void writeU32(uint32_t v) {
  uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
  writeAll(b, 4);
}

static bool initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;
  c.pin_d1 = Y3_GPIO_NUM;
  c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;
  c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM;
  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM;
  c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM;
  c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM;
  c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = currentFrameSize;
  c.jpeg_quality = jpegQuality;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;

  if (!psramFound()) return false;   // không có PSRAM thì không chứa nổi ảnh UXGA
  if (esp_camera_init(&c) != ESP_OK) return false;

  // Chụp bỏ vài khung để cân bằng sáng, cân bằng trắng tự chỉnh xong
  for (int i = 0; i < 5; i++) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
  }
  return true;
}

// Giải phóng và khởi tạo lại driver camera với kích thước/chất lượng hiện hành.
static bool reinitCamera() {
  if (cameraOk) esp_camera_deinit();
  cameraOk = false;
  delay(100);
  cameraOk = initCamera();
  failStreak = 0;
  reinitCount++;
  return cameraOk;
}

// Ghi nhận một lần lấy khung thất bại; đủ ngưỡng thì khởi tạo lại camera.
static void noteFrameFailure() {
  totalFails++;
  if (++failStreak >= FAIL_LIMIT_BEFORE_REINIT) reinitCamera();
}

static void handleCapture() {
  if (!cameraOk) {
    Serial.print("ERR camera not ready\n");
    return;
  }
  for (int i = 0; i < DISCARD_FRAMES; i++) {
    camera_fb_t *old = esp_camera_fb_get();
    if (old) esp_camera_fb_return(old);
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    noteFrameFailure();
    Serial.print("ERR capture failed\n");
    return;
  }
  failStreak = 0;
  if (fb->format != PIXFORMAT_JPEG) {
    esp_camera_fb_return(fb);
    Serial.print("ERR not jpeg\n");
    return;
  }
  uint32_t crc = crc32(fb->buf, fb->len);
  writeAll((const uint8_t *)"IMG0", 4);
  writeU32((uint32_t)fb->len);
  writeAll(fb->buf, fb->len);
  writeU32(crc);
  Serial.flush();
  esp_camera_fb_return(fb);
}

// Stream dùng một lệnh khởi động, sau đó đẩy khung liên tục. Bỏ CRC trong
// chế độ này để giảm công việc CPU; USB CDC đã truyền theo khung có độ dài.
static void handleStreamFrame() {
  if (!cameraOk) {
    streaming = false;
    return;
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    noteFrameFailure();
    if (!cameraOk) streaming = false;   // khởi tạo lại không được: dừng stream
    return;
  }
  failStreak = 0;
  if (fb->format != PIXFORMAT_JPEG) {
    esp_camera_fb_return(fb);
    streaming = false;
    return;
  }
  bool ok = writeAll((const uint8_t *)"VID0", 4);
  uint8_t lengthBytes[4] = {
    (uint8_t)fb->len, (uint8_t)(fb->len >> 8),
    (uint8_t)(fb->len >> 16), (uint8_t)(fb->len >> 24)
  };
  if (ok) ok = writeAll(lengthBytes, sizeof(lengthBytes));
  if (ok) ok = writeAll(fb->buf, fb->len);
  esp_camera_fb_return(fb);
  if (!ok) streaming = false;
}

static bool setCameraMode(bool liveMode) {
  sensor_t *s = cameraOk ? esp_camera_sensor_get() : nullptr;
  if (!s) return false;
  framesize_t requestedSize = liveMode ? STREAM_FRAME_SIZE : PHOTO_FRAME_SIZE;
  int requestedQuality = liveMode ? STREAM_JPEG_QUALITY : PHOTO_JPEG_QUALITY;
  s->set_framesize(s, requestedSize);
  s->set_quality(s, requestedQuality);
  currentFrameSize = requestedSize;
  jpegQuality = requestedQuality;
  return true;
}

static void handleLine(char *line) {
  // bỏ khoảng trắng cuối, đổi sang chữ hoa
  size_t n = strlen(line);
  while (n && (line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = 0;
  for (size_t i = 0; i < n; i++) line[i] = toupper((unsigned char)line[i]);
  if (n == 0) return;

  if (strcmp(line, "PING") == 0) {
    Serial.print("PONG\n");
  } else if (strcmp(line, "CAP") == 0) {
    handleCapture();
  } else if (strcmp(line, "STREAM") == 0) {
    if (!setCameraMode(true)) {
      Serial.print("ERR camera not ready\n");
    } else {
      streaming = true;
      Serial.print("STREAMING\n");
    }
  } else if (strcmp(line, "STOP") == 0) {
    streaming = false;
    setCameraMode(false);
    Serial.print("STOPPED\n");
  } else if (strcmp(line, "INFO") == 0) {
    uint16_t pid = 0;
    sensor_t *s = cameraOk ? esp_camera_sensor_get() : nullptr;
    if (s) pid = s->id.PID;
    Serial.printf("INFO sensor=0x%04X framesize=%d quality=%d psram=%u camera=%s stream=%s "
                  "fails=%u reinit=%u uptime_s=%u\n",
                  pid, (int)currentFrameSize, jpegQuality, (unsigned)ESP.getPsramSize(),
                  cameraOk ? "ok" : "fail", streaming ? "on" : "off",
                  (unsigned)totalFails, (unsigned)reinitCount,
                  (unsigned)(millis() / 1000));
  } else if (strcmp(line, "RESET") == 0) {
    // Pi gọi khi chụp lỗi liên tiếp: khởi tạo lại camera mà không cần rút cáp.
    streaming = false;
    if (reinitCamera()) Serial.print("OK\n");
    else Serial.print("ERR camera init failed\n");
  } else if (strncmp(line, "QUALITY ", 8) == 0) {
    int q = atoi(line + 8);
    sensor_t *s = cameraOk ? esp_camera_sensor_get() : nullptr;
    if (q < 4 || q > 63 || !s) {
      Serial.print("ERR quality 4..63\n");
    } else {
      jpegQuality = q;
      s->set_quality(s, q);
      Serial.print("OK\n");
    }
  } else {
    Serial.print("ERR unknown command\n");
  }
}

void setup() {
  Serial.setTxBufferSize(16384);
  Serial.begin(115200);       // USB CDC: tốc độ baud không có tác dụng
  // Camera driver (cam_hal) có thể ghi log vào USB CDC giữa các khung VID0,
  // làm Pi mất đồng bộ với luồng JPEG. Tắt log ESP-IDF trước khi init camera.
  esp_log_level_set("*", ESP_LOG_NONE);
  esp_log_level_set("cam_hal", ESP_LOG_NONE);
  buildCrcTable();
  cameraOk = initCamera();
  // Không in gì lúc khởi động để Pi không nhận chữ thừa. Pi hỏi INFO để biết
  // camera có chạy không (camera=fail nghĩa là init lỗi: kiểm tra cáp, PSRAM).
}

void loop() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      lineBuf[lineLen] = 0;
      handleLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = ch;
    } else {
      lineLen = 0;   // dòng quá dài, bỏ
    }
  }
  if (streaming) {
    handleStreamFrame();
  } else {
    delay(1);
  }
}

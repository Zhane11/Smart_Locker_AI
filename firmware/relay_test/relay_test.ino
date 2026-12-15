// Thử module relay độc lập, không cần Pi (27/11/2026).
//
// Mục đích: biết module relay kích ở mức THẤP (0 V) hay mức CAO (3,3 V), và
// từng kênh có ăn không. Mở Serial Monitor 115200 để xem đang thử chân nào.
//
// Mỗi kênh (IN1..IN4 = GPIO 25, 26, 27, 14) được thử lần lượt:
//   1 giây ở 0 V   -> nếu relay tạch / đèn kênh sáng lúc này: module kích mức THẤP
//   1 giây ở 3,3 V -> nếu relay tạch / đèn kênh sáng lúc này: module kích mức CAO
//   rồi thả nổi chân 2 giây.
// Chạy 2 vòng rồi dừng (thả nổi hết chân). Nhấn nút EN/RST để chạy lại.
// Mỗi lần kích chỉ 1 giây nên khoá 12 V không bị nóng.
//
// Sau khi thử: nạp lại firmware/locker_controller/locker_controller.ino với
//   RELAY_ACTIVE_LOW = true  nếu relay tạch ở 0 V,
//   RELAY_ACTIVE_LOW = false nếu relay tạch ở 3,3 V.
// Cài đặt Arduino IDE giống locker_controller: ESP32 Dev Module, Flash 4MB,
// PSRAM Disabled.
#include <Arduino.h>

static const uint8_t PINS[] = {25, 26, 27, 14};
static const char *NAMES[] = {"IN1 (khoa 1)", "IN2 (khoa 2)", "IN3 (khoa 3)", "IN4 (den khay)"};
static const uint8_t REED_PINS[] = {18, 32, 33};

static void floatAll() {
  for (uint8_t pin : PINS) pinMode(pin, INPUT);   // không pull: thả nổi
}

static void printReeds() {
  Serial.print("  Reed cua 1/2/3: ");
  for (uint8_t i = 0; i < 3; ++i) {
    Serial.print(digitalRead(REED_PINS[i]) == LOW ? "MO " : "DONG ");
  }
  Serial.println("(MO = nam cham xa reed = chan o muc LOW)");
}

void setup() {
  Serial.begin(115200);
  floatAll();
  for (uint8_t pin : REED_PINS) pinMode(pin, INPUT_PULLUP);
  delay(1500);
  Serial.println();
  Serial.println("=== THU RELAY: nhin den tung kenh tren module relay ===");
  Serial.println("Tat ca chan dang tha noi 3 giay. Kenh nao dang sang luc nay la bi giu sai.");
  printReeds();
  delay(3000);

  for (int round = 1; round <= 2; ++round) {
    Serial.printf("--- Vong %d/2 ---\n", round);
    for (uint8_t i = 0; i < 4; ++i) {
      pinMode(PINS[i], OUTPUT);
      digitalWrite(PINS[i], LOW);
      Serial.printf("%s = 0 V (LOW)    <- tach luc nay: kich muc THAP\n", NAMES[i]);
      delay(1000);
      digitalWrite(PINS[i], HIGH);
      Serial.printf("%s = 3,3 V (HIGH) <- tach luc nay: kich muc CAO\n", NAMES[i]);
      delay(1000);
      pinMode(PINS[i], INPUT);
      Serial.printf("%s = tha noi\n", NAMES[i]);
      delay(2000);
    }
    printReeds();
  }
  floatAll();
  Serial.println("=== XONG. Tat ca chan tha noi. Nhan EN/RST de thu lai. ===");
}

void loop() {
  delay(1000);
}

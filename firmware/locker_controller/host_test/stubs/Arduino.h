// Host stubs: just enough of Arduino/ESP-IDF to run locker_controller.ino on a PC.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <deque>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define SERIAL_8N1 0
extern uint32_t g_now_ms;
extern int g_pin_level[64];
extern int g_pin_mode[64];
inline uint32_t millis() { return g_now_ms; }
inline void delay(uint32_t) {}
inline void pinMode(uint8_t pin, uint8_t mode) { g_pin_mode[pin] = mode; }
inline int digitalRead(uint8_t pin) { return g_pin_level[pin]; }
struct HostSerial {
  std::deque<uint8_t> rx; std::vector<uint8_t> tx;
  void begin(unsigned long, int = 0) {}
  int available() { return (int)rx.size(); }
  int read() { if (rx.empty()) return -1; uint8_t b = rx.front(); rx.pop_front(); return b; }
  size_t write(const uint8_t *data, size_t n) { tx.insert(tx.end(), data, data + n); return n; }
};
extern HostSerial Serial;
typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(m) ((void)(m))
#define portEXIT_CRITICAL(m) ((void)(m))

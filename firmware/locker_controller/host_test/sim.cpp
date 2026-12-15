// Drives the real firmware source from stdin commands, prints what it does.
//   rx <hex>      bytes arriving from the Pi
//   t <ms>        advance time, running loop() every 1 ms
//   pin <n> <0|1> set an input pin (reed)
//   stall <ms>    advance time WITHOUT running loop() (main loop hang)
#include "Arduino.h"
#include "driver/gpio.h"
#include "esp_timer.h"
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
uint32_t g_now_ms = 1000; int g_pin_level[64]; int g_pin_mode[64]; int g_pin_pull[64]; HostSerial Serial; HostTimer g_timer;
#include "locker_controller.ino"
static void flush() {
  if (!Serial.tx.empty()) { printf("TX"); for (uint8_t b : Serial.tx) printf(" %02x", b); printf("\n"); Serial.tx.clear(); }
}
// Printed as logical state, whatever RELAY_ACTIVE_LOW is: 0 = energized, 1 = off.
static int st(int p) { return g_pin_level[p] == (int)OUT_ON ? 0 : 1; }
static void pins() { printf("PINS t=%u r25=%d r26=%d r27=%d light=%d\n", g_now_ms, st(25), st(26), st(27), st(LIGHT_PIN)); }
// Output mode matches the trigger level (open-drain if active-low, push-pull if
// active-high), no pull resistors (1 = yes)
static void modes() {
  const int want = RELAY_ACTIVE_LOW ? GPIO_MODE_OUTPUT_OD : GPIO_MODE_OUTPUT;
  bool ok = true; for (int p : {25, 26, 27, (int)LIGHT_PIN}) ok = ok && g_pin_mode[p] == want && !g_pin_pull[p];
  printf("MODES ok=%d\n", ok ? 1 : 0);
}
static void step() {
  if (g_timer.armed && (int32_t)(g_now_ms - g_timer.fire_at) >= 0) { g_timer.armed = false; g_timer.cb(nullptr); }
}
int main() {
  for (int p : {18, 32, 33}) g_pin_level[p] = !REED_OPEN_LEVEL;  // doors closed
  setup(); pins();
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line); std::string cmd; in >> cmd;
    if (cmd == "rx") { std::string hex; in >> hex; for (size_t i = 0; i + 1 < hex.size(); i += 2) Serial.rx.push_back((uint8_t)std::stoi(hex.substr(i, 2), nullptr, 16)); loop(); flush(); }
    else if (cmd == "t") { int ms; in >> ms; for (int i = 0; i < ms; ++i) { ++g_now_ms; step(); loop(); flush(); } }
    else if (cmd == "stall") { int ms; in >> ms; for (int i = 0; i < ms; ++i) { ++g_now_ms; step(); } }
    else if (cmd == "pin") { int n, v; in >> n >> v; g_pin_level[n] = v; }
    else if (cmd == "pins") pins();
    else if (cmd == "modes") modes();
    else if (cmd == "#") printf("%s\n", line.c_str());
  }
  return 0;
}

// ESP32 DevKit V1 / ESP-WROOM-32 + CP2102. USB UART0, 115200 8N1.
// Protocol: app/services/esp32_protocol.py. No text logging on this UART.
// Firmware v2 (11/2026): SET_LIGHT for the slot 1 tray light, LIGHT_STATE
// events, command echo in ACK/NAK, light flag in PONG/STATUS.
// v2.5 (28/11/2026): reeds of doors 2 and 3 swapped (REED_PINS {18, 33, 32}),
// lock pulse 5 s (was 1 s), thermal guard 4 pulses per 60 s.
// v2.4 (27/11/2026): reed polarity fixed (REED_OPEN_LEVEL = LOW): the doors were
// reported inverted (open = closed). Everything else as v2.3.
// v2.3 (27/11/2026): RELAY_ACTIVE_LOW = false (module triggers on HIGH, push-pull,
// off = 0 V), confirmed with relay_test.ino.
// v2.2 (27/11/2026): relay trigger level selectable (RELAY_ACTIVE_LOW), light on GPIO 14.
// v2.1 (27/11/2026): relay/light outputs are OPEN-DRAIN. The relay module is a
// 5 V active-low opto board; driving IN to 3.3 V (push-pull HIGH) still leaks
// current through the opto LED, so some channels stayed energized and the
// 12 V locks overheated. Open-drain "off" leaves IN floating: no current, relay
// off. Also a thermal guard per lock: >= SLOT_COOLDOWN_MS rest between pulses
// and at most MAX_PULSES_PER_WINDOW pulses per WINDOW_MS (NAK THERMAL_LIMIT).
#include <Arduino.h>
#include <driver/gpio.h>
#include <esp_timer.h>
#include <string.h>

static constexpr uint8_t START = 0xAA;
static constexpr uint8_t OPEN_SLOT = 0x10, CLOSE_SLOT = 0x11, SET_LIGHT = 0x12;
static constexpr uint8_t PING = 0x20, PONG = 0x21;
static constexpr uint8_t GET_STATUS = 0x30, STATUS_REPLY = 0x31;
static constexpr uint8_t ACK = 0x40, NAK = 0x41;
static constexpr uint8_t DOOR_EVENT = 0x50, WATCHDOG_TRIP = 0x51;
static constexpr uint8_t LIGHT_STATE = 0x52;
static constexpr uint8_t UNKNOWN_CMD = 1, INVALID_SLOT = 2, CRC_MISMATCH = 3;
static constexpr uint8_t WATCHDOG_TRIPPED = 4, HARDWARE_ERROR = 5, BAD_PAYLOAD = 6;
static constexpr uint8_t THERMAL_LIMIT = 7;  // lock pulsed too often, let it cool
static constexpr uint8_t RELAY_PINS[] = {25, 26, 27};
// Reed cửa 1/2/3. Test thật 28/11/2026: đóng cửa 3 thì báo cửa 2 và ngược lại,
// nên reed cửa 2 nằm ở GPIO 33, cửa 3 ở GPIO 32 (khoá vẫn đúng 25/26/27).
static constexpr uint8_t REED_PINS[] = {18, 33, 32};
// Reed polarity, measured 27/11/2026 on the real MC-38s: magnet near (door CLOSED)
// reads HIGH, magnet away (door OPEN) reads LOW (the contact opens when the magnet
// is close). So the door is open when the pin is LOW. Flip to HIGH for the other type.
static constexpr int REED_OPEN_LEVEL = LOW;
static constexpr uint8_t LIGHT_PIN = 14;  // Relay IN4: slot 1 tray light (user 27/11: GPIO 14).

// ---- Relay trigger level (v2.2). CHECK the H/L jumper on the relay module.
// true  = module triggers on LOW (jumper L). Outputs are open-drain: off = pin
//         floating (no current through the 5 V opto), on = pulled to GND.
// false = module triggers on HIGH (jumper H). Outputs are push-pull: off = 0 V,
//         on = 3.3 V. Some 5 V boards need more than 3.3 V on IN: if one channel
//         never clicks in this mode, use jumper L and set this back to true.
// Evidence 27/11: v2 (push-pull, idle 3.3 V) held relays 1 and 3 ON; v2.1
// (open-drain, LOW to trigger) clicked nothing although every OPEN was ACKed;
// relay_test.ino then drove all 4 channels (LOW 1 s, HIGH 1 s, float). That is
// a module set to HIGH trigger, so v2.3 uses false.
static constexpr bool RELAY_ACTIVE_LOW = false;
static constexpr uint32_t OUT_ON = RELAY_ACTIVE_LOW ? 0 : 1;
static constexpr uint32_t OUT_OFF = RELAY_ACTIVE_LOW ? 1 : 0;
// User 28/11: hold the bolt retracted 5 s so there is time to pull the door.
static constexpr uint32_t PULSE_MS = 5000, GAP_MS = 200;
// Backup cutoff (ESP timer) fires a little after a normal pulse would have ended.
static constexpr uint64_t CUTOFF_US = uint64_t(PULSE_MS + 500) * 1000ULL;
static constexpr uint32_t WATCHDOG_MS = 5000, DEBOUNCE_MS = 20;
static constexpr uint32_t RX_TIMEOUT_MS = 250;
// The light is only needed for a tray photo; never leave it on for long.
static constexpr uint32_t LIGHT_MAX_MS = 60000;
// Thermal guard for the 12 V solenoids (not rated for continuous duty).
// A queued open waits for the running 5 s pulse + gap + cooldown; the Pi waits
// up to 12 s for the ACK (DoorMonitorService.ACK_TIMEOUT).
static constexpr uint32_t SLOT_COOLDOWN_MS = 2000;
static constexpr uint32_t WINDOW_MS = 60000;
// 4 pulses x 5 s = at most 20 s energized per lock per minute. Enough for one
// open plus the kiosk's 3 "Mở khoá lại".
static constexpr uint8_t MAX_PULSES_PER_WINDOW = 4;

static uint8_t rx[260];
static size_t rxSize = 0;
static uint32_t lastRxAt = 0;
static bool doorOpen[3], rawDoorOpen[3];
static uint32_t doorChangedAt[3];
static uint8_t queueSlots[3], queueSize = 0, activeSlot = 0;
static uint32_t pulseStartedAt = 0, lastStoppedAt = 0, lastPingAt = 0;
static bool haveHeartbeat = false, gapRequired = false;
static bool watchdogTripped = false;
static bool lightOn = false;
static uint32_t lightOnAt = 0;
static esp_timer_handle_t cutoffTimer = nullptr;
static portMUX_TYPE outputMux = portMUX_INITIALIZER_UNLOCKED;
static volatile bool cutoffFired = false;
static bool slotEverPulsed[3];
static uint32_t slotStoppedAt[3];
static uint32_t pulseStarts[3][MAX_PULSES_PER_WINDOW];  // ring of recent pulse starts
static uint8_t pulseCount[3], pulseHead[3];

static uint8_t crc8(const uint8_t *data, size_t length) {
  uint8_t crc = 0;
  for (size_t i = 0; i < length; ++i) {
    crc ^= data[i];
    for (uint8_t bit = 0; bit < 8; ++bit)
      crc = (crc & 0x80) ? uint8_t((crc << 1) ^ 0x07) : uint8_t(crc << 1);
  }
  return crc;
}

static void sendFrame(uint8_t cmd, uint8_t slot, const uint8_t *payload = nullptr,
                      uint8_t length = 0) {
  uint8_t frame[260] = {START, cmd, slot, length};
  if (length) memcpy(frame + 4, payload, length);
  frame[4 + length] = crc8(frame + 1, 3 + length);
  Serial.write(frame, 5 + length);
}

// NAK payload = [error, command]. Older Pi code reads only the first byte.
static void reject(uint8_t slot, uint8_t error, uint8_t cmd = OPEN_SLOT) {
  const uint8_t payload[2] = {error, cmd};
  sendFrame(NAK, slot, payload, 2);
}

// ACK payload = [command], so the Pi can tell an open ACK from a light ACK.
static void acknowledge(uint8_t slot, uint8_t cmd) {
  sendFrame(ACK, slot, &cmd, 1);
}

static uint8_t reedBits() {
  uint8_t bits = 0;
  for (uint8_t i = 0; i < 3; ++i)
    if (doorOpen[i]) bits |= uint8_t(1U << i);
  return bits;
}

// Status payload = [reed bits, flags]; flags bit0 = tray light on.
static void sendStatus(uint8_t cmd) {
  const uint8_t payload[2] = {reedBits(), uint8_t(lightOn ? 1 : 0)};
  sendFrame(cmd, 0, payload, 2);
}

// Returns false if the emergency cutoff is pending and the light must stay off.
static bool setLight(bool on) {
  bool applied = true;
  portENTER_CRITICAL(&outputMux);
  if (on && cutoffFired) applied = false;
  else gpio_set_level(gpio_num_t(LIGHT_PIN), on ? OUT_ON : OUT_OFF);
  portEXIT_CRITICAL(&outputMux);
  if (!applied) return false;
  const bool changed = lightOn != on;
  lightOn = on;
  if (on) lightOnAt = millis();
  if (changed) {
    const uint8_t value = on ? 1 : 0;
    sendFrame(LIGHT_STATE, 1, &value, 1);
  }
  return true;
}

// Separate ESP timer task: also releases outputs if the main loop stalls.
// This is a software backup cutoff (PULSE_MS + 0.5 s), not a hardware timing guarantee.
static void emergencyCutoff(void *) {
  portENTER_CRITICAL(&outputMux);
  for (uint8_t pin : RELAY_PINS) gpio_set_level(gpio_num_t(pin), OUT_OFF);
  gpio_set_level(gpio_num_t(LIGHT_PIN), OUT_OFF);
  cutoffFired = true;
  portEXIT_CRITICAL(&outputMux);
}

static void stopActive() {
  portENTER_CRITICAL(&outputMux);
  for (uint8_t pin : RELAY_PINS) gpio_set_level(gpio_num_t(pin), OUT_OFF);
  portEXIT_CRITICAL(&outputMux);
  if (cutoffTimer) esp_timer_stop(cutoffTimer);
  if (activeSlot) {
    slotStoppedAt[activeSlot - 1] = millis();
    slotEverPulsed[activeSlot - 1] = true;
    activeSlot = 0;
    lastStoppedAt = millis();
    gapRequired = true;
  }
}

// ---- Thermal guard: a 12 V solenoid must not be pulsed back-to-back forever.
static uint8_t recentPulses(uint8_t i) {
  uint8_t n = 0;
  const uint32_t now = millis();
  for (uint8_t k = 0; k < pulseCount[i]; ++k)
    if (uint32_t(now - pulseStarts[i][k]) < WINDOW_MS) ++n;
  return n;
}

static void notePulse(uint8_t i) {
  pulseStarts[i][pulseHead[i]] = millis();
  pulseHead[i] = uint8_t((pulseHead[i] + 1) % MAX_PULSES_PER_WINDOW);
  if (pulseCount[i] < MAX_PULSES_PER_WINDOW) ++pulseCount[i];
}

static bool cooledDown(uint8_t i) {
  return !slotEverPulsed[i] || uint32_t(millis() - slotStoppedAt[i]) >= SLOT_COOLDOWN_MS;
}

static void cancelQueue(uint8_t error) {
  // Clear before sending so a serial failure cannot leave pending opens.
  uint8_t canceled[3];
  const uint8_t count = queueSize;
  memcpy(canceled, queueSlots, count);
  queueSize = 0;
  for (uint8_t i = 0; i < count; ++i) reject(canceled[i], error);
}

static bool heartbeatFresh() {
  return haveHeartbeat && !watchdogTripped &&
         uint32_t(millis() - lastPingAt) < WATCHDOG_MS;
}

static void serviceSafety() {
  bool cutoff;
  portENTER_CRITICAL(&outputMux);
  cutoff = cutoffFired;
  cutoffFired = false;
  portEXIT_CRITICAL(&outputMux);
  if (cutoff) {
    const uint8_t failedSlot = activeSlot;
    stopActive();
    setLight(false);  // The cutoff already released the pin; sync and report.
    haveHeartbeat = false;  // Require a new PING before another open.
    cancelQueue(HARDWARE_ERROR);
    reject(failedSlot, HARDWARE_ERROR);
  }
  if (haveHeartbeat && !watchdogTripped &&
      uint32_t(millis() - lastPingAt) >= WATCHDOG_MS) {
    watchdogTripped = true;
    stopActive();
    setLight(false);
    cancelQueue(WATCHDOG_TRIPPED);
    sendFrame(WATCHDOG_TRIP, 0);
  }
  if (lightOn && uint32_t(millis() - lightOnAt) >= LIGHT_MAX_MS) setLight(false);
  if (activeSlot && uint32_t(millis() - pulseStartedAt) >= PULSE_MS)
    stopActive();
}

static void startNext() {
  if (activeSlot || !queueSize || !heartbeatFresh()) return;
  if (gapRequired && uint32_t(millis() - lastStoppedAt) < GAP_MS) return;

  // First queued lock that has rested at least SLOT_COOLDOWN_MS (thermal guard).
  uint8_t pick = queueSize;
  for (uint8_t i = 0; i < queueSize; ++i)
    if (cooledDown(queueSlots[i] - 1)) { pick = i; break; }
  if (pick == queueSize) return;

  const uint8_t slot = queueSlots[pick];
  memmove(queueSlots + pick, queueSlots + pick + 1, queueSize - pick - 1);
  --queueSize;
  if (!cutoffTimer || esp_timer_start_once(cutoffTimer, CUTOFF_US) != ESP_OK) {
    reject(slot, HARDWARE_ERROR);
    return;
  }
  portENTER_CRITICAL(&outputMux);
  // A late callback must never be overridden by re-energizing an output.
  const bool safe = !cutoffFired;
  if (safe) gpio_set_level(gpio_num_t(RELAY_PINS[slot - 1]), OUT_ON);
  portEXIT_CRITICAL(&outputMux);
  if (!safe) {
    esp_timer_stop(cutoffTimer);
    reject(slot, HARDWARE_ERROR);
    return;
  }
  activeSlot = slot;
  pulseStartedAt = millis();
  notePulse(slot - 1);
  acknowledge(slot, OPEN_SLOT);  // Execution started; never ACK just for queueing.
}

static void handleFrame(uint8_t cmd, uint8_t slot, const uint8_t *payload,
                        uint8_t length) {
  serviceSafety();
  if (cmd == SET_LIGHT) {
    // Slot 1 only (the shared tray). Payload: 1 = on, 0 = off.
    if (slot != 1) { reject(slot, INVALID_SLOT, cmd); return; }
    if (length != 1 || payload[0] > 1) { reject(slot, BAD_PAYLOAD, cmd); return; }
    const bool on = payload[0] == 1;
    if (on && !heartbeatFresh()) { reject(slot, WATCHDOG_TRIPPED, cmd); return; }
    if (!setLight(on)) { reject(slot, HARDWARE_ERROR, cmd); return; }
    acknowledge(slot, cmd);
    return;
  }
  // Every other Pi -> controller command has no payload.
  if (length) { reject(slot, BAD_PAYLOAD, cmd); return; }
  if (cmd == PING || cmd == GET_STATUS) {
    if (slot != 0) { reject(slot, INVALID_SLOT, cmd); return; }
    if (cmd == PING) {
      haveHeartbeat = true;
      watchdogTripped = false;
      lastPingAt = millis();
    }
    sendStatus(cmd == PING ? PONG : STATUS_REPLY);
    return;
  }
  if (cmd != OPEN_SLOT && cmd != CLOSE_SLOT) {
    reject(slot, UNKNOWN_CMD, cmd);
    return;
  }
  if (slot < 1 || slot > 3) { reject(slot, INVALID_SLOT, cmd); return; }
  if (cmd == CLOSE_SLOT) {
    // Cancel any pending open of this slot, and release it if active.
    for (uint8_t i = 0; i < queueSize;) {
      if (queueSlots[i] == slot) {
        memmove(queueSlots + i, queueSlots + i + 1, queueSize - i - 1);
        --queueSize;
      } else ++i;
    }
    if (activeSlot == slot) stopActive();
    acknowledge(slot, cmd);
    return;
  }
  if (!heartbeatFresh()) { reject(slot, WATCHDOG_TRIPPED); return; }
  // No duplicate pulses or extending a currently energized solenoid.
  if (activeSlot == slot || queueSize == sizeof(queueSlots)) {
    reject(slot, HARDWARE_ERROR);
    return;
  }
  for (uint8_t i = 0; i < queueSize; ++i)
    if (queueSlots[i] == slot) { reject(slot, HARDWARE_ERROR); return; }
  // Too many pulses on this lock in the last minute: refuse, let it cool down.
  if (recentPulses(slot - 1) >= MAX_PULSES_PER_WINDOW) {
    reject(slot, THERMAL_LIMIT);
    return;
  }
  queueSlots[queueSize++] = slot;
}

static void discardRx(size_t count) {
  memmove(rx, rx + count, rxSize - count);
  rxSize -= count;
}

static void parseRx() {
  while (rxSize) {
    if (rx[0] != START) { discardRx(1); continue; }
    if (rxSize < 4) return;
    const size_t total = size_t(rx[3]) + 5;
    if (rxSize < total) return;
    if (crc8(rx + 1, total - 2) != rx[total - 1]) {
      reject(rx[2], CRC_MISMATCH, 0);
      discardRx(1);  // Resync without discarding a valid following frame.
      continue;
    }
    handleFrame(rx[1], rx[2], rx + 4, rx[3]);
    discardRx(total);
  }
}

static void readSerial() {
  if (rxSize && uint32_t(millis() - lastRxAt) >= RX_TIMEOUT_MS) rxSize = 0;
  // Bound work per loop so continuous serial noise cannot starve timers/reeds.
  for (unsigned budget = 0; budget < 128 && Serial.available(); ++budget) {
    if (rxSize == sizeof(rx)) discardRx(1);
    rx[rxSize++] = uint8_t(Serial.read());
    lastRxAt = millis();
    parseRx();
  }
}

static void readDoors() {
  const uint32_t now = millis();
  for (uint8_t i = 0; i < 3; ++i) {
    const bool opened = digitalRead(REED_PINS[i]) == REED_OPEN_LEVEL;
    if (opened != rawDoorOpen[i]) {
      rawDoorOpen[i] = opened;
      doorChangedAt[i] = now;
    }
    if (opened != doorOpen[i] && uint32_t(now - doorChangedAt[i]) >= DEBOUNCE_MS) {
      doorOpen[i] = opened;
      const uint8_t value = opened ? 1 : 0;
      sendFrame(DOOR_EVENT, i + 1, &value, 1);
    }
  }
}

// Output latch set to "off" BEFORE the driver is enabled, so the relay never sees
// an "on" glitch here. Active-low: open-drain, no pull (a pull-up to 3.3 V would
// leak through the 5 V opto LED). Active-high: push-pull, no pull.
static void configureOutput(uint8_t pin) {
  gpio_set_level(gpio_num_t(pin), OUT_OFF);
  gpio_config_t cfg = {};
  cfg.pin_bit_mask = 1ULL << pin;
  cfg.mode = RELAY_ACTIVE_LOW ? GPIO_MODE_OUTPUT_OD : GPIO_MODE_OUTPUT;
  cfg.pull_up_en = GPIO_PULLUP_DISABLE;
  cfg.pull_down_en = GPIO_PULLDOWN_DISABLE;
  cfg.intr_type = GPIO_INTR_DISABLE;
  gpio_config(&cfg);
  gpio_set_level(gpio_num_t(pin), OUT_OFF);
}

void setup() {
  for (uint8_t pin : RELAY_PINS) configureOutput(pin);
  configureOutput(LIGHT_PIN);
  for (uint8_t i = 0; i < 3; ++i) {
    pinMode(REED_PINS[i], INPUT_PULLUP);
    doorOpen[i] = rawDoorOpen[i] = digitalRead(REED_PINS[i]) == REED_OPEN_LEVEL;
    doorChangedAt[i] = millis();
  }
  esp_timer_create_args_t timerArgs = {};
  timerArgs.callback = emergencyCutoff;
  timerArgs.name = "locker-cutoff";
  if (esp_timer_create(&timerArgs, &cutoffTimer) != ESP_OK) cutoffTimer = nullptr;
  Serial.begin(115200, SERIAL_8N1);
}

void loop() {
  serviceSafety();
  readDoors();
  readSerial();
  serviceSafety();
  startNext();
  delay(1);
}

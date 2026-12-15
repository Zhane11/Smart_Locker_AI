#pragma once
#include "Arduino.h"
typedef int gpio_num_t;
inline int gpio_set_level(gpio_num_t pin, uint32_t level) { g_pin_level[pin] = (int)level; return 0; }

// Just enough of gpio_config() to check the firmware asks for open-drain outputs.
typedef enum { GPIO_MODE_INPUT = 1, GPIO_MODE_OUTPUT = 2, GPIO_MODE_OUTPUT_OD = 6 } gpio_mode_t;
typedef enum { GPIO_PULLUP_DISABLE = 0, GPIO_PULLUP_ENABLE = 1 } gpio_pullup_t;
typedef enum { GPIO_PULLDOWN_DISABLE = 0, GPIO_PULLDOWN_ENABLE = 1 } gpio_pulldown_t;
typedef enum { GPIO_INTR_DISABLE = 0 } gpio_int_type_t;
typedef struct {
  uint64_t pin_bit_mask;
  gpio_mode_t mode;
  gpio_pullup_t pull_up_en;
  gpio_pulldown_t pull_down_en;
  gpio_int_type_t intr_type;
} gpio_config_t;
extern int g_pin_pull[64];
inline int gpio_config(const gpio_config_t *cfg) {
  for (int p = 0; p < 64; ++p)
    if (cfg->pin_bit_mask & (1ULL << p)) {
      g_pin_mode[p] = cfg->mode;
      g_pin_pull[p] = cfg->pull_up_en || cfg->pull_down_en;
    }
  return 0;
}

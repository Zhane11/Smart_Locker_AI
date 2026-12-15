#pragma once
#include "Arduino.h"
#define ESP_OK 0
typedef struct { void (*callback)(void *); const char *name; } esp_timer_create_args_t;
struct HostTimer { void (*cb)(void *); bool armed; uint32_t fire_at; };
typedef HostTimer *esp_timer_handle_t;
extern HostTimer g_timer;
inline int esp_timer_create(const esp_timer_create_args_t *a, esp_timer_handle_t *out) { g_timer.cb = a->callback; g_timer.armed = false; *out = &g_timer; return ESP_OK; }
inline int esp_timer_start_once(esp_timer_handle_t t, uint64_t us) { t->armed = true; t->fire_at = g_now_ms + (uint32_t)(us / 1000); return ESP_OK; }
inline int esp_timer_stop(esp_timer_handle_t t) { t->armed = false; return ESP_OK; }

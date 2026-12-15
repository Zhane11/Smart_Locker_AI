#!/bin/bash
# Chẩn đoán màn hình + kiosk trên Pi. CHỈ ĐỌC, không sửa gì.
# Chạy:  bash deploy/diagnose_display.sh | tee ~/diag.txt
# Gửi lại toàn bộ nội dung ~/diag.txt khi cần hỏi lỗi.

REPO="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== OS ==="
grep PRETTY /etc/os-release; uname -m; tr -d '\0' </proc/device-tree/model; echo

echo "=== Compositor / trình duyệt đang chạy ==="
ps -eo comm | grep -E '^(labwc|wayfire|Xorg|Xwayland|chromium|lightdm|wf-panel-pi)' | sort -u

echo "=== Cổng HDMI (mong đợi: connected, có 1024x600) ==="
for c in /sys/class/drm/card*-HDMI-A-*; do
    [ -e "$c" ] || continue
    printf '%s: %s | modes: %s\n' "$(basename "$c")" "$(cat "$c/status")" \
        "$(head -5 "$c/modes" 2>/dev/null | tr '\n' ' ')"
    [ -s "$c/edid" ] && echo "   EDID: $(stat -c%s "$c/edid") byte"
done
command -v wlr-randr >/dev/null && WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}" \
    XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" wlr-randr 2>/dev/null | head -20

echo "=== Thiết bị nhập (tìm dòng có Touch / WaveShare) ==="
grep -E '^N: Name' /proc/bus/input/devices

echo "=== USB ==="
lsusb 2>/dev/null

echo "=== Nguồn (throttled=0x0 là tốt) ==="
vcgencmd get_throttled
vcgencmd get_config usb_max_current_enable
vcgencmd pmic_read_adc EXT5V_V 2>/dev/null

echo "=== cmdline.txt ==="
cat /boot/firmware/cmdline.txt

echo "=== config.txt (bỏ comment) ==="
grep -vE '^\s*#|^\s*$' /boot/firmware/config.txt

echo "=== Flask / script camera đang chạy ==="
pgrep -af 'serve.py|run.py|flask|test_picam|check_camera' || echo "(không chạy)"

echo "=== Service ==="
systemctl is-enabled smart-locker 2>/dev/null || echo "smart-locker: chưa cài"
systemctl is-active smart-locker 2>/dev/null
journalctl -u smart-locker -n 15 --no-pager 2>/dev/null

echo "=== labwc autostart ==="
ls -la ~/.config/labwc 2>/dev/null || echo "(chưa có ~/.config/labwc)"
cat ~/.config/labwc/autostart 2>/dev/null
[ -f ~/.kiosk_stop ] && echo "CÓ ~/.kiosk_stop: kiosk đang bị tắt thủ công"
tail -8 ~/.kiosk.log 2>/dev/null

echo "=== Công cụ ==="
for t in chromium chromium-browser wlr-randr raspi-config; do
    printf '%s: ' "$t"; command -v "$t" || echo "-"
done

echo "=== Tự đăng nhập desktop ==="
grep -E '^(autologin-user|user-session|autologin-session)' /etc/lightdm/lightdm.conf 2>/dev/null

echo "=== Repo ==="
cd "$REPO" && git log --oneline -1

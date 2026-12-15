#!/bin/bash
# Cài Smart Locker AI chạy kiosk trên màn Waveshare 7" HDMI LCD (H), 1024x600.
#
# Chạy bằng user thường (pi), KHÔNG dùng sudo trước lệnh. Script tự gọi sudo
# cho các bước cần quyền root (sẽ hỏi mật khẩu của Pi nếu cần).
#
#   bash deploy/setup_kiosk.sh              cài đặt (chạy lại nhiều lần vẫn an toàn)
#   bash deploy/setup_kiosk.sh --force-1024x600
#                                           như trên, và ép độ phân giải nếu EDID
#                                           không báo 1024x600
#   bash deploy/setup_kiosk.sh off          tắt kiosk, trả lại desktop bình thường
#   bash deploy/setup_kiosk.sh on           bật lại kiosk
#   bash deploy/setup_kiosk.sh status       xem nhanh trạng thái
#   bash deploy/setup_kiosk.sh rotate 270   hướng xoay KHI CHẠY KIOSK (0, 90, 180,
#                                           270; mặc định 270). Giao diện kiosk là
#                                           màn DỌC 600x1024. Desktop thường (kiosk
#                                           off) luôn để ngang. Ngược đầu thì dùng 90.
#                                           Không cần sudo, chạy được qua SSH, lưu
#                                           ở ~/.config/smart-locker/kiosk.conf.
#   Màn hình chờ hiện sau 60 giây không ai chạm (trang web tự lo).
#
# Mọi file hệ thống bị sửa đều được sao lưu thành <tên>.bak.<thời gian>.

set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ME="$(id -un)"
TS="$(date +%Y%m%d-%H%M%S)"
AUTOSTART="$HOME/.config/labwc/autostart"
MARKER="# smart-locker-kiosk"
CMDLINE=/boot/firmware/cmdline.txt
CONFIG=/boot/firmware/config.txt
KANSHI="$HOME/.config/kanshi/config"
LABWC_RC="$HOME/.config/labwc/rc.xml"
KCONF="$HOME/.config/smart-locker/kiosk.conf"

ok()   { printf '  \e[32m[OK]\e[0m %s\n' "$*"; }
warn() { printf '  \e[33m[CHÚ Ý]\e[0m %s\n' "$*"; }
err()  { printf '  \e[31m[LỖI]\e[0m %s\n' "$*"; }
step() { printf '\n\e[1m== %s\e[0m\n' "$*"; }

if [ "$EUID" -eq 0 ]; then
    err "Đừng chạy bằng sudo. Chạy: bash deploy/setup_kiosk.sh"
    exit 1
fi

ACTION="install"
FORCE_RES=0
NUM=""
for a in "$@"; do
    case "$a" in
        install|on|off|status|rotate) ACTION="$a" ;;
        [0-9]*) NUM="$a" ;;
        --force-1024x600) FORCE_RES=1 ;;
        *) err "Không hiểu tham số: $a"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------- màn hình
connected_hdmi() {
    # In ra tên connector đang cắm màn, ví dụ HDMI-A-1
    for c in /sys/class/drm/card*-HDMI-A-*; do
        [ -e "$c" ] || continue
        if [ "$(cat "$c/status")" = "connected" ]; then
            basename "$c" | sed 's/^card[0-9]*-//'
            return
        fi
    done
}

check_display() {
    step "Màn hình"
    local name
    name="$(connected_hdmi)"
    if [ -z "$name" ]; then
        err "Không thấy màn nào cắm vào HDMI."
        echo "     Cắm cáp vào cổng micro-HDMI SÁT cổng nguồn USB-C (HDMI0), dùng"
        echo "     đầu chuyển kèm theo màn. Cắm cả cáp micro-USB của màn vào cổng USB"
        echo "     của Pi (cáp này vừa cấp nguồn vừa truyền cảm ứng). Rồi reboot."
        return
    fi
    local modes
    modes="$(cat /sys/class/drm/card*-"$name"/modes 2>/dev/null | head -5 | tr '\n' ' ')"
    ok "$name đang cắm, chế độ: $modes"

    if grep -q '^1024x600' /sys/class/drm/card*-"$name"/modes 2>/dev/null; then
        ok "EDID có 1024x600, không cần ép độ phân giải"
    elif [ "$FORCE_RES" -eq 1 ]; then
        if grep -q "video=$name:" "$CMDLINE"; then
            ok "cmdline.txt đã có video=$name, giữ nguyên"
        else
            sudo cp "$CMDLINE" "$CMDLINE.bak.$TS"
            # cmdline.txt phải nằm trên ĐÚNG MỘT dòng, nên nối vào cuối dòng 1.
            sudo sed -i "1 s/\$/ video=$name:1024x600M@60D/" "$CMDLINE"
            ok "Đã thêm video=$name:1024x600M@60D vào cmdline.txt (sao lưu $CMDLINE.bak.$TS)"
        fi
    else
        warn "EDID không báo 1024x600. Chạy lại với --force-1024x600 để ép."
    fi

    # Hướng dẫn của hshop/Waveshare là cho Pi 4 đời cũ. Trên Pi 5 (chỉ có KMS)
    # các dòng này bị bỏ qua, còn fkms thì làm hỏng luôn Pi Camera.
    if grep -qE '^\s*dtoverlay=vc4-fkms-v3d' "$CONFIG"; then
        err "config.txt có dtoverlay=vc4-fkms-v3d. Pi 5 không dùng được, sẽ mất Pi Camera."
        echo "     Sửa thành dtoverlay=vc4-kms-v3d rồi reboot."
    fi
    if grep -qE '^\s*(hdmi_group|hdmi_mode|hdmi_cvt|hdmi_drive|config_hdmi_boost|hdmi_force_hotplug)' "$CONFIG"; then
        warn "config.txt có các dòng hdmi_* theo hướng dẫn cũ. Pi 5 bỏ qua chúng, để hay xoá đều được."
    fi
}

check_power() {
    step "Nguồn"
    local t
    t="$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)"
    if [ "$t" = "0x0" ]; then
        ok "get_throttled=0x0, chưa từng thiếu điện"
    else
        warn "get_throttled=$t. Có lúc thiếu điện. Màn này ăn khoảng 0,8A từ cổng USB của Pi."
        echo "     Dùng đúng nguồn 27W chính hãng. Nguồn khác thì Pi 5 chỉ cho USB 0,6A tổng."
    fi
    local u
    u="$(vcgencmd get_config usb_max_current_enable 2>/dev/null | cut -d= -f2)"
    if [ "$u" = "1" ]; then
        ok "usb_max_current_enable=1, USB được 1,6A"
    else
        warn "usb_max_current_enable=$u. Pi chưa nhận ra nguồn 5A, cổng USB bị giới hạn 0,6A."
        echo "     Màn + ESP32 + relay cần khoảng 1,2A. Kiểm tra lại cục nguồn trước khi cắm đủ."
    fi
}

# ---------------------------------------------------------------- xoay màn
# Chỉ xoay DỌC khi kiosk chạy. kiosk.sh đọc ~/.config/smart-locker/kiosk.conf,
# xoay màn trước khi mở Chromium, cứ 2 giây kiểm lại (màn có thể bị trả về
# ngang khi HDMI cắm lại lúc khởi động) và trả về ngang khi thoát. Cấu hình
# kanshi (~/.config/kanshi/config) đi theo: kiosk bật thì mang hướng dọc,
# kiosk tắt thì "normal" cho desktop.

conf_get() {  # conf_get KEY MẶC_ĐỊNH
    local v
    v="$(grep -E "^$1=" "$KCONF" 2>/dev/null | tail -1 | cut -d= -f2)"
    echo "${v:-$2}"
}

conf_set() {  # conf_set KEY GIÁ_TRỊ
    mkdir -p "$(dirname "$KCONF")"
    touch "$KCONF"
    if grep -qE "^$1=" "$KCONF"; then
        sed -i "s/^$1=.*/$1=$2/" "$KCONF"
    else
        echo "$1=$2" >>"$KCONF"
    fi
}

wl_env() {
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"
}

kiosk_running() { pgrep -f "deploy/kiosk.sh" >/dev/null; }

output_name() {
    local n
    n="$(connected_hdmi)"
    echo "${n:-HDMI-A-1}"
}

# kanshi là trình quản lý màn của Raspberry Pi OS: nó áp lại hướng trong
# ~/.config/kanshi/config mỗi khi màn cắm/rút HDMI (kể cả lúc Pi mới bật).
# Vì vậy khi kiosk BẬT, cấu hình kanshi phải mang hướng dọc của kiosk; nếu để
# "normal" thì sau khi khởi động lại, kanshi kéo màn về ngang. Khi kiosk TẮT
# thì trả về "normal" cho desktop.
kanshi_transform() {  # kanshi_transform normal|90|180|270
    local t="$1"
    [ -f "$KANSHI" ] || return 0
    if grep -qE 'transform +[a-z0-9-]+' "$KANSHI"        && ! grep -qE "transform +$t( |;|\$)" "$KANSHI"; then
        cp "$KANSHI" "$KANSHI.bak.$TS"
        sed -i -E "s/transform +[a-z0-9-]+/transform $t/" "$KANSHI"
        ok "kanshi: transform $t ($KANSHI)"
    fi
}

kiosk_enabled() { [ -f "$AUTOSTART" ] && grep -q "$MARKER" "$AUTOSTART"; }

kiosk_t() {  # hướng dạng kanshi/wlr-randr của ROTATE
    local d
    d="$(conf_get ROTATE 270)"
    [ "$d" = "0" ] && d="normal"
    echo "$d"
}

desktop_landscape() { kanshi_transform normal; }

ensure_touch_mapping() {
    # Raspberry Pi wlroots rotates touch automatically for a mapped output.
    wl_env
    python3 "$REPO/deploy/kiosk_touch.py" "${1:-normal}" "$(output_name)"
}

set_rotation() {
    local deg="$1" t
    case "$deg" in 0|90|180|270) ;; *) err "Góc xoay phải là 0, 90, 180 hoặc 270"; exit 1 ;; esac
    step "Hướng màn khi chạy kiosk: $deg"
    conf_set ROTATE "$deg"
    ok "Đã lưu ROTATE=$deg vào $KCONF"
    if kiosk_enabled; then kanshi_transform "$(kiosk_t)"; else desktop_landscape; fi
    if kiosk_running; then
        wl_env
        t="$deg"; [ "$deg" = "0" ] && t="normal"
        if wlr-randr --output "$(output_name)" --transform "$t" 2>/dev/null; then
            ensure_touch_mapping "$t"
            ok "Kiosk đang chạy, đã xoay ngay"
        fi
    else
        wl_env
        wlr-randr --output "$(output_name)" --transform normal 2>/dev/null
        ensure_touch_mapping normal
        ok "Kiosk đang tắt: màn để ngang, sẽ xoay khi bật kiosk"
    fi
    case "$deg" in
        90)  echo "  Nếu hình bị ngược đầu: bash deploy/setup_kiosk.sh rotate 270" ;;
        270) echo "  Nếu hình bị ngược đầu: bash deploy/setup_kiosk.sh rotate 90" ;;
    esac
}

# ---------------------------------------------------------------- service
install_service() {
    step "Service Flask (smart-locker)"
    if [ ! -x "$REPO/venv/bin/python" ]; then
        err "Không thấy $REPO/venv. Tạo venv trước (xem CLAUDE.md, mục Deployment)."
        exit 1
    fi

    # Camera chỉ mở được bởi 1 process. Dừng các bản chạy tay còn sót.
    if pgrep -f "python.*(run\.py|test_picam\.py|check_camera\.py)" >/dev/null; then
        warn "Đang có run.py / test_picam.py / check_camera.py chạy tay, dừng chúng để nhả camera"
        pkill -INT -f "python.*(run\.py|test_picam\.py|check_camera\.py)"
        sleep 3
    fi

    local tmp
    tmp="$(mktemp)"
    sed -e "s#__USER__#$ME#g" -e "s#__DIR__#$REPO#g" \
        "$REPO/deploy/smart-locker.service" >"$tmp"
    sudo install -m 644 "$tmp" /etc/systemd/system/smart-locker.service
    rm -f "$tmp"
    sudo systemctl daemon-reload
    sudo systemctl enable smart-locker >/dev/null 2>&1
    sudo systemctl restart smart-locker
    sleep 4
    if systemctl is-active --quiet smart-locker; then
        ok "smart-locker đang chạy, tự bật khi khởi động"
    else
        err "smart-locker không chạy được. Xem log: journalctl -u smart-locker -n 50"
    fi
}

# ---------------------------------------------------------------- kiosk
write_autostart() {
    mkdir -p "$(dirname "$AUTOSTART")"
    if [ -f "$AUTOSTART" ] && ! grep -q "$MARKER" "$AUTOSTART"; then
        cp "$AUTOSTART" "$AUTOSTART.bak.$TS"
        ok "Sao lưu autostart cũ: $AUTOSTART.bak.$TS"
    fi
    # File autostart của user THAY THẾ file hệ thống, nên taskbar và desktop
    # không chạy nữa. Đó là điều mong muốn cho kiosk. Xoay màn và tắt màn khi
    # không ai dùng do kiosk.sh lo.
    cat >"$AUTOSTART" <<EOF
$MARKER (sinh bởi deploy/setup_kiosk.sh, tắt bằng: bash deploy/setup_kiosk.sh off)
bash $REPO/deploy/kiosk.sh &
EOF
    rm -f "$HOME/.kiosk_stop"
    ok "Đã ghi $AUTOSTART"
}

install_kiosk() {
    step "Chromium kiosk"
    if ! command -v chromium >/dev/null && ! command -v chromium-browser >/dev/null; then
        warn "Chưa có Chromium, đang cài"
        sudo apt-get install -y chromium
    fi
    ok "Chromium: $(command -v chromium || command -v chromium-browser)"
    command -v wlr-randr >/dev/null || sudo apt-get install -y wlr-randr
    write_autostart

    if command -v raspi-config >/dev/null; then
        sudo raspi-config nonint do_boot_behaviour B4 && ok "Tự đăng nhập vào desktop"
        sudo raspi-config nonint do_blanking 1 && ok "Tắt tự tắt màn hình"
    else
        warn "Không có raspi-config, tự bật autologin và tắt blanking bằng tay"
    fi
}

kiosk_off() {
    step "Tắt kiosk"
    touch "$HOME/.kiosk_stop"
    pkill -f "deploy/kiosk.sh"
    pkill -x chromium && ok "Đã đóng Chromium"
    # kiosk.sh thường tự dọn khi thoát; làm lại ở đây cho chắc.
    wl_env
    wlr-randr --output "$(output_name)" --transform normal 2>/dev/null \
        && ok "Màn trở lại ngang"
    ensure_touch_mapping normal
    desktop_landscape
    if [ -f "$AUTOSTART" ] && grep -q "$MARKER" "$AUTOSTART"; then
        mv "$AUTOSTART" "$AUTOSTART.kiosk"
        local last
        last="$(ls -t "$AUTOSTART".bak.* 2>/dev/null | head -1)"
        [ -n "$last" ] && cp "$last" "$AUTOSTART" && ok "Khôi phục autostart cũ: $last"
    fi
    ok "Lần khởi động sau sẽ vào desktop thường. Flask vẫn chạy (web admin vẫn vào được)."
}

kiosk_on() {
    step "Bật kiosk"
    write_autostart
    kanshi_transform "$(kiosk_t)"
    pkill -f "deploy/kiosk.sh"
    pkill -x chromium
    sleep 1
    wl_env
    # Mở kiosk.sh bằng systemd của user: nó không còn là con của tiến trình gọi
    # lệnh này (vd. web admin chạy trong smart-locker.service), nên khởi động
    # lại service không đóng luôn kiosk. Không có systemd-run thì như cũ.
    export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
    if ! systemd-run --user --quiet --collect --unit="smart-locker-kiosk-$TS" \
            --setenv=WAYLAND_DISPLAY="$WAYLAND_DISPLAY" \
            bash "$REPO/deploy/kiosk.sh" 2>/dev/null; then
        nohup bash "$REPO/deploy/kiosk.sh" >/dev/null 2>&1 &
    fi
    ok "Đã mở lại Chromium kiosk (màn xoay theo ROTATE=$(conf_get ROTATE 270))"
}

status() {
    step "Trạng thái"
    printf '  service smart-locker: %s / %s\n' \
        "$(systemctl is-enabled smart-locker 2>/dev/null || echo chưa-cài)" \
        "$(systemctl is-active smart-locker 2>/dev/null)"
    if [ -f "$AUTOSTART" ] && grep -q "$MARKER" "$AUTOSTART"; then
        echo "  kiosk: BẬT (autostart có kiosk.sh)"
    else
        echo "  kiosk: TẮT"
    fi
    [ -f "$HOME/.kiosk_stop" ] && echo "  có ~/.kiosk_stop (kiosk tạm dừng)"
    echo "  hướng màn khi kiosk: ROTATE=$(conf_get ROTATE 270)"
    grep -E 'transform' "$KANSHI" 2>/dev/null | sed 's/^/  kanshi: /'
    wl_env
    wlr-randr 2>/dev/null | grep -E '^[A-Za-z]|Transform' | sed 's/^/  wlr-randr: /'
    pgrep -a chromium | head -1 | cut -c1-100
    check_display
    check_power
}

case "$ACTION" in
    install)
        check_display
        check_power
        install_service
        install_kiosk
        set_rotation "${NUM:-$(conf_get ROTATE 270)}"
        step "Xong"
        echo "  Khởi động lại để vào kiosk:  sudo reboot"
        echo "  Thoát kiosk để bảo trì:      bash deploy/setup_kiosk.sh off"
        ;;
    off) kiosk_off ;;
    on) kiosk_on ;;
    status) status ;;
    rotate)
        if [ -z "$NUM" ]; then
            err "Thiếu góc xoay. Ví dụ: bash deploy/setup_kiosk.sh rotate 270"
            exit 1
        fi
        set_rotation "$NUM"
        ;;
esac

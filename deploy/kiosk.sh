#!/bin/bash
# Mở Chromium toàn màn hình vào trang kiosk. labwc gọi file này lúc đăng nhập
# (qua ~/.config/labwc/autostart do setup_kiosk.sh tạo).
#
# - Đợi Flask lên (tối đa 120 giây) rồi mới mở trình duyệt.
# - Chromium thoát hay crash thì tự mở lại sau 3 giây.
# - Muốn thoát hẳn để bảo trì:  touch ~/.kiosk_stop && pkill -f chromium
#   Bật lại:                    bash deploy/setup_kiosk.sh on

URL="${KIOSK_URL:-http://localhost:5000/kiosk/}"
PORT="${KIOSK_PORT:-5000}"
STOP_FLAG="$HOME/.kiosk_stop"
LOG="$HOME/.kiosk.log"
TOUCH_HELPER="$(cd "$(dirname "$0")" && pwd)/kiosk_touch.py"

exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') kiosk.sh bắt đầu, URL=$URL"

BROWSER="$(command -v chromium || command -v chromium-browser)"
if [ -z "$BROWSER" ]; then
    echo "Không tìm thấy chromium. Cài: sudo apt install -y chromium"
    exit 1
fi

# Đợi Flask mở cổng. Dùng /dev/tcp của bash để khỏi phụ thuộc curl.
for i in $(seq 1 120); do
    if (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then
        echo "Flask đã sẵn sàng sau ${i}s"
        break
    fi
    sleep 1
done

# ---- Xoay dọc (chỉ trong lúc chạy kiosk) ----
# Hướng lưu ở ~/.config/smart-locker/kiosk.conf, đổi bằng
#   bash deploy/setup_kiosk.sh rotate 270     (mặc định 270)
# Màn hình chờ sau 60 giây không chạm do trang web tự lo (kiosk_base.html).
KCONF="$HOME/.config/smart-locker/kiosk.conf"
ROTATE="$(grep -E '^ROTATE=' "$KCONF" 2>/dev/null | tail -1 | cut -d= -f2)"
ROTATE="${ROTATE:-270}"
[ "$ROTATE" = "0" ] && ROTATE="normal"

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"
OUTPUT="$(wlr-randr 2>/dev/null | awk '/^[A-Za-z]/{print $1; exit}')"
OUTPUT="${OUTPUT:-HDMI-A-1}"

# Bản trước có tắt đèn màn bằng swayidle; dọn nếu còn sót.
pkill -x swayidle 2>/dev/null
wlopm --on '*' 2>/dev/null

if wlr-randr --output "$OUTPUT" --transform "$ROTATE"; then
    python3 "$TOUCH_HELPER" "$ROTATE" "$OUTPUT"
    echo "Xoay $OUTPUT: $ROTATE"
else
    echo "Chưa xoay được $OUTPUT lúc khởi động, vòng giữ hướng sẽ thử lại"
fi

# Hướng xoay của wlr-randr chỉ sống trong phiên Wayland hiện tại. Lúc Pi mới
# bật, màn Waveshare (cấp nguồn từ cổng USB của Pi) có thể cắm/rút HDMI lại vài
# lần; mỗi lần như vậy labwc tạo output mới với hướng mặc định (ngang), và
# kanshi (nếu phiên có chạy) cũng áp lại cấu hình của nó. Vì vậy cứ 2 giây
# kiểm một lần, lệch thì xoay lại. wlr-randr chỉ đọc trạng thái, rất nhẹ.
current_transform() {  # in ra Transform hiện tại của output $1
    wlr-randr 2>/dev/null | awk -v o="$1" '
        /^[^ \t]/ { f = ($1 == o) ; next }
        f && $1 == "Transform:" { print $2; exit }'
}

keep_rotation() {
    local out cur
    while true; do
        sleep 2
        out="$(wlr-randr 2>/dev/null | awk '/^[A-Za-z]/{print $1; exit}')"
        [ -n "$out" ] || continue
        cur="$(current_transform "$out")"
        if [ -n "$cur" ] && [ "$cur" != "$ROTATE" ]; then
            if wlr-randr --output "$out" --transform "$ROTATE" 2>/dev/null; then
                python3 "$TOUCH_HELPER" "$ROTATE" "$out" >/dev/null 2>&1
                echo "$(date '+%F %T') $out bị về '$cur', đã xoay lại $ROTATE"
            fi
        fi
    done
}
keep_rotation &
KEEP_PID=$!

cleanup() {
    kill "$KEEP_PID" 2>/dev/null
    wlr-randr --output "$OUTPUT" --transform normal 2>/dev/null
    python3 "$TOUCH_HELPER" normal "$OUTPUT"
    echo "$(date '+%F %T') Dọn dẹp: màn trở về ngang"
}
trap cleanup EXIT
trap 'exit 0' INT TERM

while [ ! -f "$STOP_FLAG" ]; do
    # Chromium bị tắt ngang (mất điện, pkill) thì lần sau hiện bong bóng
    # "Khôi phục trang?". Sửa cờ trong Preferences để nó không hiện.
    PREF="$HOME/.config/chromium/Default/Preferences"
    if [ -f "$PREF" ]; then
        sed -i 's/"exited_cleanly":false/"exited_cleanly":true/; s/"exit_type":"[^"]*"/"exit_type":"Normal"/' "$PREF"
    fi

    "$BROWSER" \
        --kiosk "$URL" \
        --ozone-platform=wayland \
        --noerrdialogs \
        --disable-infobars \
        --no-first-run \
        --disable-session-crashed-bubble \
        --disable-features=Translate,TranslateUI \
        --lang=vi \
        --disable-pinch \
        --overscroll-history-navigation=0 \
        --password-store=basic \
        --check-for-update-interval=31536000

    echo "$(date '+%F %T') Chromium thoát (mã $?)"
    sleep 3
done

echo "Có $STOP_FLAG, dừng kiosk."

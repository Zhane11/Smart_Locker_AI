#!/usr/bin/env bash
# Kiem thu khoa, reed va den bang ESP32 DevKit that. Chay tren Pi, tung buoc co hoi xac nhan.
#
#   cd ~/Smart_Locker_AI && bash scripts/hardware/test_locks.sh            # day du
#   bash scripts/hardware/test_locks.sh 2                                  # chi ngan 2
#   bash scripts/hardware/test_locks.sh light                              # chi den
#
# Script dung smart-locker.service de giai phong cong serial (can sudo) va
# tu bat lai khi ket thuc, ke ca khi bam Ctrl+C. Moi xung chi 1 giay,
# giua hai xung nghi 4 giay de khoa khong nong.

set -u
cd "$(dirname "$0")/../.." || exit 1

PY="venv/bin/python"
CHECK="scripts/hardware/check_esp32.py"
SERVICE="smart-locker.service"
WAS_ACTIVE=0
declare -a RESULTS=()

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { RESULTS+=("PASS  $*"); printf '\033[32mPASS\033[0m %s\n' "$*"; }
bad()  { RESULTS+=("FAIL  $*"); printf '\033[31mFAIL\033[0m %s\n' "$*"; }
ask()  { local a; read -r -p "$1 [y/n] " a; [[ "$a" == [yY]* ]]; }
wait_enter() { read -r -p "$1 (Enter de tiep tuc) " _; }

cleanup() {
  echo
  if [[ "$WAS_ACTIVE" == "1" ]]; then
    echo "Bat lai $SERVICE ..."
    sudo systemctl start "$SERVICE"
  fi
  say "KET QUA"
  printf '%s\n' "${RESULTS[@]:-(chua co ket qua)}"
}
trap cleanup EXIT

[[ -x "$PY" ]] || { echo "Khong thay $PY. Chay trong thu muc Smart_Locker_AI."; exit 1; }

# ---------------------------------------------------------------- B0: USB
say "B0. Pi co thay ESP32 khong"
if lsusb | grep -qi "10c4:ea60" && ls /dev/ttyUSB* >/dev/null 2>&1; then
  ok "Pi thay CP2102 ($(ls /dev/ttyUSB* | head -1))"
else
  bad "Khong thay CP2102 / ttyUSB. Kiem tra cap USB, cong USB, nguon. Dung o day."
  exit 1
fi

# ------------------------------------------------- B1: giai phong cong serial
say "B1. Dung $SERVICE de lay cong serial"
if systemctl is-active --quiet "$SERVICE"; then
  WAS_ACTIVE=1
  sudo systemctl stop "$SERVICE" || { bad "Khong dung duoc service"; exit 1; }
fi
echo "Service da dung (se tu bat lai khi xong)."

# ----------------------------------------------------- B2: nhip tim + trang thai
say "B2. Heartbeat va trang thai (khong gui lenh relay)"
if "$PY" "$CHECK" --seconds 6 | tail -4; then
  ok "Firmware tra PONG/STATUS dung CRC"
else
  bad "Firmware khong tra loi. Nap lai firmware (ESP32 Dev Module, Flash 4MB, PSRAM Disabled)."
  exit 1
fi
if ask "Luc nay CA 3 KHOA dang o trang thai binh thuong (luoi tho ra, KHONG nong, relay KHONG keu)?"; then
  ok "Khong co relay bi giu khi nghi"
else
  bad "Relay/khoa bi giu khi nghi. Rut USB ESP32, dung thu tiep. Xem muc 'Neu khoa nong' o cuoi file."
  exit 1
fi

# ------------------------------------------------------- B3: xung tung ngan
test_slot() {
  local n="$1"
  say "B3.$n Ngan $n: relay + khoa + reed"
  wait_enter "Dung truoc tu, cua ngan $n DONG. San sang xung 1 giay"
  if "$PY" "$CHECK" --open-slot "$n" --seconds 8 | tail -6; then
    ok "Ngan $n: lenh mo duoc ACK"
  else
    bad "Ngan $n: khong co ACK"
    return
  fi
  ask "Ngan $n: nghe tieng 'cạch' va luoi khoa thut vao roi tu thò ra lai sau khoang 1 giay?" \
    && ok "Ngan $n: khoa nha dung, tu nha ra sau xung" \
    || bad "Ngan $n: khoa khong nha / khong tu tha. Kiem tra day relay NO$n, nguon 12V, cau chi."
  ask "Ngan $n: khoa co NONG bat thuong sau xung?" \
    && bad "Ngan $n: khoa nong sau xung" \
    || ok "Ngan $n: khoa khong nong"

  echo
  echo "Reed ngan $n: sau khi bam Enter, MO cua roi DONG lai trong 20 giay."
  wait_enter "San sang"
  local out
  out="$("$PY" "$CHECK" --seconds 20 | grep -E 'DOOR_EVENT|FAIL')"
  echo "$out"
  if grep -q "DOOR_EVENT slot $n: OPEN" <<<"$out" && grep -q "DOOR_EVENT slot $n: CLOSED" <<<"$out"; then
    ok "Ngan $n: reed bao du OPEN va CLOSED"
  else
    bad "Ngan $n: reed thieu su kien. Kiem tra reed MC-38 ngan $n, nam cham, day GPIO."
  fi
  sleep 4   # khoang nghi giua hai xung
}

# ------------------------------------------------------------------- B4: den
test_light() {
  say "B4. Den khay ngan 1 (GPIO 16 -> IN4)"
  wait_enter "San sang bat den 3 giay"
  if "$PY" "$CHECK" --light 3 --seconds 10 | tail -6; then
    ok "Den: LIGHT_STATE ON roi OFF dung"
  else
    bad "Den: khong dung LIGHT_STATE. Firmware co the la v1 (khong co SET_LIGHT)."
    return
  fi
  ask "Den LED that su sang trong khoang 3 giay roi tat?" \
    && ok "Den LED sang/tat dung" \
    || bad "Den khong sang. Kiem tra LED+ 12V, LED- NO4, COM4 GND, day GPIO16 -> IN4."
}

# --------------------------------------------------------------------- chay
case "${1:-all}" in
  1|2|3) test_slot "$1" ;;
  light) test_light ;;
  all)   test_slot 1; test_slot 2; test_slot 3; test_light ;;
  *)     echo "Dung: $0 [1|2|3|light]"; exit 2 ;;
esac

cat <<'EOF'

----------------------------------------------------------------
Neu khoa nong:
  - Rut USB ESP32 thi khoa nguoi lai ngay? Neu khong, loi o relay/day, khong phai firmware.
  - Neu relay keu 'tách' lien tuc hoac keu mai khi cam USB: nap firmware v2.1 (open-drain,
    gioi han nhiet) roi thu lai. Co the them jumper High/Low hoac JD-VCC cua module relay.
  - Khoa G51 12V chi duoc cap dien ngat quang (1 giay). Khong tu cap 12V truc tiep de thu.
----------------------------------------------------------------
EOF

#!/usr/bin/env bash
# Cách C (Android 12+ -> Linux USB Virtual Webcam qua scrcpy + v4l2loopback)
# Cách dùng:
#   ./scripts/android_usb_cam.sh              # Mặc định camera trước, 1280x720, /dev/video10
#   ./scripts/android_usb_cam.sh back 1920x1080 10
set -euo pipefail

FACING="${1:-front}"
SIZE="${2:-1280x720}"
VIDEO_NR="${3:-10}"
SINK="/dev/video${VIDEO_NR}"

echo "=== Meme Booth — Android USB Virtual Camera (Linux) ==="

if ! command -v adb >/dev/null 2>&1 || ! command -v scrcpy >/dev/null 2>&1; then
    echo "[!] Thiếu adb hoặc scrcpy. Cài đặt nhanh:"
    echo "    Arch Linux:    sudo pacman -S scrcpy android-tools v4l2loopback-dkms"
    echo "    Ubuntu/Debian: sudo apt install scrcpy adb v4l2loopback-dkms"
    echo "    Fedora:        sudo dnf install scrcpy android-tools v4l2loopback"
    exit 1
fi

if [ ! -e "$SINK" ]; then
    echo "[*] Đang nạp module kernel v4l2loopback tại $SINK (có thể cần mật khẩu sudo)..."
    sudo modprobe v4l2loopback devices=1 video_nr="$VIDEO_NR" card_label="Android USB Cam" exclusive_caps=1
fi

if ! adb devices | grep -qE $'\tdevice$'; then
    echo "[!] Chưa thấy điện thoại Android kết nối qua USB Debugging."
    echo "    1. Bật 'Gỡ lỗi USB' (USB Debugging) trên điện thoại Android 12+"
    echo "    2. Cắm cáp USB và bấm 'Cho phép' trên màn hình điện thoại"
    exit 1
fi

echo "[ok] Đang truyền camera Android ($FACING, $SIZE) -> $SINK ..."
echo "     Mở Meme Booth và chọn 'Android USB Cam ($SINK)' trong menu Camera!"
exec scrcpy \
    --video-source=camera \
    --camera-facing="$FACING" \
    --camera-size="$SIZE" \
    --no-audio \
    --no-playback \
    --v4l2-sink="$SINK"

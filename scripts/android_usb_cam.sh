#!/usr/bin/env bash
# Cách C (Android 12+ -> Linux USB Virtual Webcam qua scrcpy + v4l2loopback)
# Tự nhận diện Linux distro (Arch/CachyOS, Ubuntu/Debian, Fedora, openSUSE, Void, Alpine)
# và tự cài gói cần thiết nếu thiếu!
#
# Cách dùng:
#   ./scripts/android_usb_cam.sh              # Mặc định: cài nếu thiếu, cam trước 1280x720 -> /dev/video10
#   ./scripts/android_usb_cam.sh --install    # Chỉ cài thư viện & nạp v4l2loopback
#   ./scripts/android_usb_cam.sh back 1920x1080 10
set -euo pipefail

INSTALL_ONLY=0
if [ "${1:-}" = "--install" ]; then
    INSTALL_ONLY=1
    shift
fi

FACING="${1:-front}"
SIZE="${2:-1280x720}"
VIDEO_NR="${3:-10}"
SINK="/dev/video${VIDEO_NR}"

echo "=== Meme Booth — Android USB Virtual Camera (Linux) ==="

install_missing_packages() {
    local kver
    kver="$(uname -r)"
    local need_headers=0
    [ ! -d "/lib/modules/${kver}/build" ] && need_headers=1

    local distro_id=""
    local id_like=""
    local pretty="Linux"
    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        source /etc/os-release
        distro_id="${ID:-}"
        id_like="${ID_LIKE:-}"
        pretty="${PRETTY_NAME:-Linux}"
    fi
    local tokens=" ${distro_id,,} ${id_like,,} "

    echo "[*] Phát hiện hệ điều hành: ${pretty} (kernel ${kver})"

    if [[ "$tokens" == *" arch "* || "$tokens" == *" cachyos "* || "$tokens" == *" manjaro "* || "$tokens" == *" endeavouros "* ]] || command -v pacman >/dev/null 2>&1; then
        local pkgs=(scrcpy android-tools v4l2loopback-dkms)
        if [ "$need_headers" -eq 1 ]; then
            case "${kver,,}" in
                *cachyos*) pkgs+=(linux-cachyos-headers) ;;
                *zen*) pkgs+=(linux-zen-headers) ;;
                *lts*) pkgs+=(linux-lts-headers) ;;
                *hardened*) pkgs+=(linux-hardened-headers) ;;
                *) pkgs+=(linux-headers) ;;
            esac
        fi
        echo "[*] Cài bằng pacman: ${pkgs[*]}"
        sudo pacman -S --needed --noconfirm "${pkgs[@]}"
    elif [[ "$tokens" == *" ubuntu "* || "$tokens" == *" debian "* || "$tokens" == *" linuxmint "* || "$tokens" == *" pop "* ]] || command -v apt-get >/dev/null 2>&1; then
        local pkgs=(scrcpy adb v4l2loopback-dkms v4l2loopback-utils)
        [ "$need_headers" -eq 1 ] && pkgs+=("linux-headers-${kver}")
        echo "[*] Cài bằng apt-get: ${pkgs[*]}"
        sudo apt-get update
        sudo apt-get install -y "${pkgs[@]}"
    elif [[ "$tokens" == *" fedora "* || "$tokens" == *" nobara "* || "$tokens" == *" rhel "* ]] || command -v dnf >/dev/null 2>&1; then
        local pkgs=(android-tools scrcpy v4l2loopback)
        [ "$need_headers" -eq 1 ] && pkgs+=(kernel-devel)
        echo "[*] Cài bằng dnf: ${pkgs[*]}"
        sudo dnf install -y "${pkgs[@]}"
    elif [[ "$tokens" == *" suse "* || "$tokens" == *" opensuse"* ]] || command -v zypper >/dev/null 2>&1; then
        echo "[*] Cài bằng zypper: scrcpy android-tools v4l2loopback-kmp-default"
        sudo zypper --non-interactive install scrcpy android-tools v4l2loopback-kmp-default
    elif command -v xbps-install >/dev/null 2>&1; then
        echo "[*] Cài bằng xbps-install: scrcpy android-tools v4l2loopback"
        sudo xbps-install -Sy scrcpy android-tools v4l2loopback
    elif command -v apk >/dev/null 2>&1; then
        echo "[*] Cài bằng apk: scrcpy android-tools v4l2loopback"
        sudo apk add scrcpy android-tools v4l2loopback
    else
        echo "[!] Không nhận diện được trình quản lý gói cho ${pretty}."
        echo "    Hãy cài thủ công: scrcpy, android-tools (hoặc adb), v4l2loopback-dkms"
        exit 1
    fi
}

NEED_PKG=0
if ! command -v adb >/dev/null 2>&1 || ! command -v scrcpy >/dev/null 2>&1; then
    NEED_PKG=1
elif ! modinfo v4l2loopback >/dev/null 2>&1; then
    NEED_PKG=1
fi

if [ "$NEED_PKG" -eq 1 ]; then
    install_missing_packages
fi

if [ ! -e "$SINK" ]; then
    echo "[*] Đang nạp module kernel v4l2loopback tại $SINK..."
    sudo modprobe v4l2loopback devices=1 video_nr="$VIDEO_NR" card_label="Android USB Cam" exclusive_caps=1
fi

if [ "$INSTALL_ONLY" -eq 1 ]; then
    echo "[OK] Đã cài đặt xong scrcpy, adb và nạp cam ảo tại $SINK!"
    exit 0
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

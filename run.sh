#!/usr/bin/env bash
# Launcher 1-click cho Linux & macOS — ưu tiên mở Meme Booth Web trên trình duyệt
# Tùy chọn thêm:
#   ./run.sh              -> Mở giao diện Web trên trình duyệt (mặc định)
#   ./run.sh --app        -> Mở cửa sổ App riêng không viền (Chrome/Edge)
#   ./run.sh --desktop    -> Mở cửa sổ Desktop OpenCV
#   ./run.sh --setup-only -> Chỉ cài dependencies + model + ảnh meme
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Tự ưu tiên --web nếu không truyền chế độ hiển thị khác (tương thích cả Bash 3.2 trên macOS)
HAS_UI_FLAG=0
for arg in "$@"; do
    case "$arg" in
        --web|--app|--desktop|--setup-only)
            HAS_UI_FLAG=1
            ;;
    esac
done
if [ "$HAS_UI_FLAG" -eq 0 ]; then
    set -- --web "$@"
fi

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/run.py" "$@"
elif command -v python3 >/dev/null 2>&1; then
    exec python3 "$SCRIPT_DIR/run.py" "$@"
elif command -v python >/dev/null 2>&1; then
    exec python "$SCRIPT_DIR/run.py" "$@"
elif command -v uv >/dev/null 2>&1; then
    uv sync --python 3.12
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/run.py" "$@"
else
    echo "[setup] Chưa thấy Python hoặc uv trên máy — đang tự cài uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync --python 3.12
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/run.py" "$@"
fi

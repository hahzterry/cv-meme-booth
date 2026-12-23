#!/usr/bin/env bash
# Launcher 1-click cho macOS Finder (double-click de tu cai dat & mo Meme Booth Web)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run.sh" "$@"

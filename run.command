#!/usr/bin/env bash
# One-click macOS Finder launcher (double-click to install and open the web studio)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run.sh" "$@"

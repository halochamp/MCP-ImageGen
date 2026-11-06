#!/bin/bash
# Double-click launcher — MCP-imageGen Web UI Studio
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT=7860
URL="http://127.0.0.1:$PORT"

if [ ! -d "$APP_DIR" ]; then
    echo "Error: $APP_DIR does not exist."
    exit 1
fi

cd "$APP_DIR"

# 1. If server is already running on port 7860, open browser immediately
if curl --silent --fail --max-time 1 "$URL/api/status" >/dev/null 2>&1; then
    echo "========================================================"
    echo "  🎨 MCP-imageGen Studio is already running!"
    echo "  🌐 Opening browser: $URL"
    echo "========================================================"
    open "$URL"
    sleep 1
    exit 0
fi

# 2. Start browser opener watcher in background while server boots
(
    for _ in {1..40}; do
        if curl --silent --fail --max-time 1 "$URL/api/status" >/dev/null 2>&1; then
            open "$URL"
            break
        fi
        sleep 0.25
    done
) &

# 3. Launch server
exec "$APP_DIR/run_ui.sh" "$PORT"

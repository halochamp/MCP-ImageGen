#!/usr/bin/env bash
# Launch script for MCP-imageGen Web UI Studio
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f ".venv/bin/python" ]; then
    echo "Error: .venv/bin/python not found in $SCRIPT_DIR"
    exit 1
fi

PORT="${1:-7860}"
echo "Starting MCP-imageGen Studio on port $PORT..."
exec .venv/bin/python ui_server.py --port "$PORT" --open-browser

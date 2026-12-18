#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/_run_demo.sh" ".venv" "requirements.txt" "04_openai_agents_as_tool.py" "$@"

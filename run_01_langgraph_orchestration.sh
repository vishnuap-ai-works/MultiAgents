#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/_run_demo.sh" ".venv" "requirements.txt" "01_langgraph_orchestration_langchain_agents.py" "$@"

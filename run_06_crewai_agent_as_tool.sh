#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/_run_demo.sh" ".venv-crewai" "requirements-crewai.txt" "06_crewai_agent_as_tool.py" "$@"

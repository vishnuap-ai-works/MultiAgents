#!/usr/bin/env bash
set -euo pipefail

# Shared helper that creates the target venv and installs packages from its
# requirements file if the venv does not exist yet, then executes the Python demo.
#
# Usage:
#   ./_run_demo.sh <venv_dir> <requirements_file> <python_script> [script_args...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_NAME="$1"
REQ_NAME="$2"
PY_SCRIPT="$3"
shift 3

VENV_DIR="$SCRIPT_DIR/$VENV_NAME"
REQ_FILE="$SCRIPT_DIR/$REQ_NAME"
PY_PATH="$SCRIPT_DIR/$PY_SCRIPT"

find_compatible_python() {
  local candidates=(
    "python3.13"
    "python3.12"
    "python3.11"
    "/opt/homebrew/bin/python3.13"
    "/opt/homebrew/bin/python3.12"
    "/opt/homebrew/bin/python3.11"
    "python3"
  )
  for bin in "${candidates[@]}"; do
    if command -v "$bin" >/dev/null 2>&1; then
      if "$bin" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)' 2>/dev/null; then
        command -v "$bin"
        return 0
      fi
    fi
  done
  if command -v uv >/dev/null 2>&1; then
    local uv_py
    uv_py="$(uv python find '>=3.11,<3.14' 2>/dev/null || true)"
    if [ -n "$uv_py" ] && [ -x "$uv_py" ]; then
      echo "$uv_py"
      return 0
    fi
  fi
  return 1
}

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[Setup] Virtual environment '$VENV_NAME' not found. Creating..."
  PYTHON_BIN="$(find_compatible_python || true)"
  if [ -z "$PYTHON_BIN" ]; then
    echo "[ERROR] Could not find a Python interpreter with version >=3.11 and <3.14." >&2
    echo "        (CrewAI 1.15.53 requires Python <3.14; LangChain/LangGraph require >=3.11.)" >&2
    exit 1
  fi
  echo "[Setup] Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  echo "[Setup] Installing pinned dependencies from $REQ_NAME..."
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -r "$REQ_FILE"
  echo "[Setup] Environment '$VENV_NAME' ready."
fi

exec "$VENV_DIR/bin/python" "$PY_PATH" "$@"

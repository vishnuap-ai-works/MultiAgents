#!/usr/bin/env bash
set -euo pipefail

# Runs all 8 multi-agent showcase scripts sequentially, creating .venv and .venv-crewai
# from requirements.txt / requirements-crewai.txt automatically if missing.
# Controlled via .env (LLM_PROVIDER=openai or ollama), or pass --mock to run offline.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUNNERS=(
  "run_01_langgraph_orchestration.sh"
  "run_02_langchain_agent_as_tool.sh"
  "run_03_openai_agents_handoffs.sh"
  "run_04_openai_agents_as_tool.sh"
  "run_05_crewai_multiagent.sh"
  "run_06_crewai_agent_as_tool.sh"
  "run_07_autogen_multiagent.sh"
  "run_08_autogen_agent_as_tool.sh"
)

for runner in "${RUNNERS[@]}"; do
  echo ""
  echo "======================================================================"
  echo "Executing $runner $*"
  echo "======================================================================"
  "$SCRIPT_DIR/$runner" "$@"
done

echo ""
echo "All 8 multi-agent demonstrations completed successfully!"

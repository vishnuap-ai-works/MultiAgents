# Multi-Agent Framework Showcase (3 Agents + Tools Across 8 Patterns)

This workspace demonstrates **8 multi-agent architectures** across LangGraph, LangChain, OpenAI Agents SDK, CrewAI, and AutoGen using the latest pinned library releases. Every scenario uses **3 distinct agents** where **all 3 agents invoke tools** on a shared **Corporate Travel & Budget Concierge** domain.

For detailed diagrams, agent definitions, and tool mappings for all 8 implementations, see [README_ARCHITECTURES.md](README_ARCHITECTURES.md).

For detailed diagrams, agent definitions, and tool mappings for all 8 implementations, see [README_ARCHITECTURES.md](file:///Users/anya/Documents/OktaSkill/AIRAG/MultiAgents/README_ARCHITECTURES.md).

## Showcase Scripts

| # | Script | Framework & Pattern | Runner |
|---|---|---|---|
| 1 | `01_langgraph_orchestration_langchain_agents.py` | LangGraph `StateGraph` supervisor orchestrating 3 LangChain `create_agent` agents | `./run_01_langgraph_orchestration.sh` |
| 2 | `02_langchain_agent_as_tool.py` | LangChain master `create_agent` invoking 2 specialist LangChain agents as `@tool`s | `./run_02_langchain_agent_as_tool.sh` |
| 3 | `03_openai_agents_handoffs.py` | OpenAI Agents SDK 3-agent `handoff(...)` chain | `./run_03_openai_agents_handoffs.sh` |
| 4 | `04_openai_agents_as_tool.py` | OpenAI Agents SDK master agent using 2 specialist `agent.as_tool(...)` tools | `./run_04_openai_agents_as_tool.sh` |
| 5 | `05_crewai_multiagent.py` | CrewAI 3-agent sequential `Crew` with `context=[...]` sharing | `./run_05_crewai_multiagent.sh` |
| 6 | `06_crewai_agent_as_tool.py` | CrewAI master agent invoking 2 specialist agents (`Agent.kickoff`) as `@tool`s | `./run_06_crewai_agent_as_tool.sh` |
| 7 | `07_autogen_multiagent.py` | AutoGen (`autogen-agentchat`) 3-agent `SelectorGroupChat` | `./run_07_autogen_multiagent.sh` |
| 8 | `08_autogen_agent_as_tool.py` | AutoGen master `AssistantAgent` calling 2 `AgentTool` specialist agents | `./run_08_autogen_agent_as_tool.sh` |

## Dependencies & Dual-Venv Layout

All dependencies are pinned with `==` to their latest releases:
- `requirements.txt` (`.venv`): `langgraph==1.3.5`, `langchain==1.7.0`, `langchain-openai==1.8.11`, `openai-agents==0.28.0`, `autogen-agentchat==0.7.5`, `autogen-ext[openai]==0.7.5`, `openai==3.74.0`, `python-dotenv==1.2.4`
- `requirements-crewai.txt` (`.venv-crewai`): `crewai==1.15.53`, `crewai-tools==1.15.53`, `jinja2==3.1.6`, `openai==2.54.0`, `python-dotenv==1.2.4`

Two venvs are used so both `openai-agents==0.28.0` (`openai>=3.48.0`) and `crewai==1.15.53` (`openai<3`, Python `<3.14`) run on their exact latest releases.

## Configuration (`.env`)

Edit `.env` (see `.env.example`) to switch between **OpenAI** and **Ollama** across all 8 Python demos:

- `LLM_PROVIDER`: Active provider (`openai` or `ollama`, defaults to `openai`).
- **OpenAI settings** (used when `LLM_PROVIDER=openai`):
  - `OPENAI_API_KEY`: Your OpenAI (or compatible provider) API key.
  - `OPENAI_BASE_URL`: Optional custom OpenAI-compatible base URL (for LiteLLM, Azure, OpenRouter, vLLM, etc.).
  - `OPENAI_MODEL`: Model name (defaults to `gpt-4o-mini`).
- **Ollama settings** (used when `LLM_PROVIDER=ollama`):
  - `OLLAMA_BASE_URL`: Local or remote Ollama URL with or without `/v1` (defaults to `http://localhost:11434`, `OLLAMA_HOST` is also honored).
  - `OLLAMA_MODEL`: Any locally pulled Ollama model supporting tool calling (defaults to `qwen2.5:7b`; e.g., `qwen2.5:7b`, `llama3.2`).
  - `OLLAMA_API_KEY`: Optional API key for authenticated Ollama endpoints (local Ollama defaults to `ollama`).

## Running via `.sh` Scripts

Each `.sh` script automatically detects Python `>=3.11,<3.14`, creates its `.venv` or `.venv-crewai` if missing, installs the pinned packages, and runs the Python script:

```bash
# Run offline through the real framework runtimes (no live LLM needed):
./run_all.sh --mock

# Or run a single demo live using LLM_PROVIDER from .env:
./run_01_langgraph_orchestration.sh

# Or override the .env provider/model from the CLI:
./run_01_langgraph_orchestration.sh --provider ollama --model qwen2.5:7b
./run_01_langgraph_orchestration.sh --provider openai --model gpt-4o-mini

# Or pass a custom prompt:
./run_04_openai_agents_as_tool.sh --mock --prompt "Plan a 3-day business trip to London"
```

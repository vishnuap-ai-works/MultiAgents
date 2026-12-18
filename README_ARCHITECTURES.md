# Agent Architectures & Tools Across All 8 Framework Implementations

This companion README documents the multi-agent architectures, control flow, agent definitions, LLM provider wiring (OpenAI & Ollama), and tool bindings across all 8 showcase scripts in this workspace.

For setup, `.env` configuration, and runner usage, see [README.md](README.md).

---

## 1. Shared Foundation Across All Demos

| Component | File | Purpose |
|---|---|---|
| Provider & CLI config | [`env_config.py`](env_config.py) | Loads `.env` and CLI flags (`--mock`, `--provider`, `--model`, `--prompt`) into `DemoConfig`; supports `openai` and `ollama` (`client_kwargs()`, `chat_kwargs()`). |
| Domain tool backends | [`shared_tools.py`](shared_tools.py) | Deterministic pure-Python travel, weather, hotel, activity, budget, policy, and profile implementations with `[TOOL CALL \| ...]` trace logging. |
| Offline mocks (`.venv`) | [`mock_models.py`](mock_models.py) | `MockLangChainChatModel`, `MockOpenAIAgentsModel`, and `MockAutoGenModelClient` for deterministic `--mock` runs through real framework runtimes. |
| Offline mock (`.venv-crewai`) | [`mock_crewai_llm.py`](mock_crewai_llm.py) | `MockCrewLLM` (`crewai.BaseLLM`) for deterministic `--mock` execution of CrewAI `Crew.kickoff()` and `Agent.kickoff()`. |

---

## 2. Shared Domain Tools Catalog

All 8 implementations share the same underlying domain functions from [`shared_tools.py`](shared_tools.py), wrapped using each framework's native tool mechanism:

| Tool Name | Underlying Function | Signature & Defaults | Output / Behavior | Used By |
|---|---|---|---|---|
| `search_flights` | [`search_flights_impl`](shared_tools.py#L160-L182) | `(destination: str, departure_date: str = "2026-06-15") -> str` | JSON list of round-trip flight options (`ANA`, `JAL`, etc.) with `round_trip_usd`. | Flight & Weather agent in `01`–`08` |
| `get_weather_forecast` | [`get_weather_forecast_impl`](shared_tools.py#L185-L203) | `(city: str, travel_date: str = "2026-06-15") -> str` | JSON weather condition, `high_c`, `low_c`, and `packing_tip`. | Flight & Weather agent in `01`–`08` |
| `search_hotels` | [`search_hotels_impl`](shared_tools.py#L206-L233) | `(city: str, max_nightly_rate: float = 220.0) -> str` | JSON list of hotels filtered to `nightly_usd <= max_nightly_rate`. | Hotel & Activity agent (`01`, `02`, `04`–`08`) / Hotel & Budget agent (`03`) |
| `get_local_activities` | [`get_local_activities_impl`](shared_tools.py#L236-L256) | `(city: str, interest: str = "culture") -> str` | JSON list of curated activities with duration and `cost_usd`. | Hotel & Activity agent (`01`, `02`, `04`–`08`) / Hotel & Budget agent (`03`) |
| `calculate_trip_budget` | [`calculate_trip_budget_impl`](shared_tools.py#L259-L291) | `(flight_cost: float, hotel_nightly_rate: float, nights: int = 3, activities_cost: float = 35.0) -> str` | JSON itemized `lodging_usd`, `subtotal_usd`, 12% `taxes_and_fees_usd`, and `grand_total_usd`. | Budget/Coordinator agent in `01`–`08` |
| `check_travel_policy` | [`check_travel_policy_impl`](shared_tools.py#L294-L326) | `(total_cost: float, destination: str = "Tokyo", trip_days: int = 3) -> str` | JSON compliance status (`APPROVED` <= $2,500, `REQUIRES_MANAGER_APPROVAL` <= $3,200, else `REJECTED_OVER_CAP`). | Budget/Coordinator agent in `01`–`08` |
| `lookup_traveler_profile` | [`lookup_traveler_profile_impl`](shared_tools.py#L339-L360) | `(traveler_id: str = "EMP-1042") -> str` | JSON traveler profile (`home_airport: "SFO"`, `preferred_cabin: "Economy"`, `budget_cap_usd: 2500.0`). | Triage Coordinator agent in `03` only |

### Framework Tool Wrapping Styles

| Scripts | Framework | Tool Wrapper Mechanism |
|---|---|---|
| `01`, `02` | LangChain / LangGraph | `@tool` decorator from `langchain_core.tools` |
| `03`, `04` | OpenAI Agents SDK | `@function_tool` decorator from `agents` |
| `05`, `06` | CrewAI | `@tool("<name>")` decorator from `crewai.tools` |
| `07`, `08` | AutoGen (`autogen-agentchat`) | Plain typed Python functions with docstrings passed to `AssistantAgent(..., tools=[...])` |

---

## 3. Architecture Comparison Matrix

| # | Script | Framework (Pinned) | Pattern | Coordination Mechanism | Agent-to-Agent Wrappers | OpenAI & Ollama Client |
|---|---|---|---|---|---|---|
| 1 | [`01_langgraph_orchestration_langchain_agents.py`](01_langgraph_orchestration_langchain_agents.py) | `langgraph==1.3.5` + `langchain==1.7.0` | Supervisor Graph | `StateGraph(TripGraphState)` + `add_conditional_edges` + `RouteDecision` structured output | None (state fields shared across nodes) | `ChatOpenAI(**config.chat_kwargs())` |
| 2 | [`02_langchain_agent_as_tool.py`](02_langchain_agent_as_tool.py) | `langchain==1.7.0` | Hierarchical Agents-as-Tools | Master `create_agent` calls specialist agents wrapped as `@tool`s | `consult_flight_weather_agent`, `consult_hotel_activity_agent` | `ChatOpenAI(**config.chat_kwargs())` |
| 3 | [`03_openai_agents_handoffs.py`](03_openai_agents_handoffs.py) | `openai-agents==0.28.0` | Sequential Handoff Chain | `Runner.run` transfers conversation ownership via `handoff(...)` | `handoff(flight_weather_agent)`, `handoff(hotel_budget_agent)` | `AsyncOpenAI(**config.client_kwargs())` (`chat_completions` for Ollama/custom URL; `responses` for default OpenAI) |
| 4 | [`04_openai_agents_as_tool.py`](04_openai_agents_as_tool.py) | `openai-agents==0.28.0` | Hierarchical Agents-as-Tools | Orchestrator retains control and invokes `agent.as_tool(...)` | `consult_flight_weather_agent`, `consult_hotel_activity_agent` | `AsyncOpenAI(**config.client_kwargs())` (`chat_completions` for Ollama/custom URL; `responses` for default OpenAI) |
| 5 | [`05_crewai_multiagent.py`](05_crewai_multiagent.py) | `crewai==1.15.53` | Sequential Crew Pipeline | `Crew(..., process=Process.sequential)` passes outputs via `Task(..., context=[...])` | None (`context=[flight_task, hotel_task]`) | `LLM(..., provider="ollama")` / `custom_openai=True` / `provider="openai"` |
| 6 | [`06_crewai_agent_as_tool.py`](06_crewai_agent_as_tool.py) | `crewai==1.15.53` | Hierarchical Agents-as-Tools | Single-task Coordinator invokes standalone specialists via `Agent.kickoff()` inside `@tool`s | `consult_flight_weather_specialist`, `consult_hotel_activity_specialist` | `LLM(..., provider="ollama")` / `custom_openai=True` / `provider="openai"` |
| 7 | [`07_autogen_multiagent.py`](07_autogen_multiagent.py) | `autogen-agentchat==0.7.5` | Group Chat Team | `SelectorGroupChat` uses a selector LLM to choose the next speaker until `TERMINATE` | None (shared group chat transcript) | `OpenAIChatCompletionClient(**config.chat_kwargs())` (+ `_NON_OPENAI_MODEL_INFO` for Ollama/custom models) |
| 8 | [`08_autogen_agent_as_tool.py`](08_autogen_agent_as_tool.py) | `autogen-agentchat==0.7.5` | Hierarchical `AgentTool` | Orchestrator (`parallel_tool_calls=False`) invokes sub-agents wrapped in `AgentTool` | `AgentTool(flight_weather_agent)`, `AgentTool(hotel_activity_agent)` | `OpenAIChatCompletionClient(**config.chat_kwargs())` (+ `_NON_OPENAI_MODEL_INFO` for Ollama/custom models) |

---

## 4. Detailed Framework & Pattern Breakdown

### 01 — LangGraph `StateGraph` Orchestrating 3 LangChain Agents
- **File:** [`01_langgraph_orchestration_langchain_agents.py`](01_langgraph_orchestration_langchain_agents.py)
- **Architecture:**
  - A LangGraph `StateGraph(TripGraphState)` coordinates three LangChain `create_agent(...)` agents wrapped as graph nodes (`flight_weather_node`, `hotel_activity_node`, `budget_compliance_node`).
  - `supervisor_node` tracks `completed_agents` (accumulated via `Annotated[list[str], operator.add]`) and uses `supervisor_llm.with_structured_output(RouteDecision)` (or deterministic `remaining[0]` in `--mock` mode) to write `state["next_agent"]`.
  - `add_conditional_edges("supervisor", lambda state: state["next_agent"], ...)` dispatches to the chosen specialist node or `END` (`"FINISH"`), and fixed edges return every specialist back to `"supervisor"`.

```mermaid
flowchart TD
    START((START)) --> SUP["supervisor_node (RouteDecision)"]
    SUP -- "flight_weather" --> FW["flight_weather_node -> flight_weather_agent"]
    SUP -- "hotel_activity" --> HA["hotel_activity_node -> hotel_activity_agent"]
    SUP -- "budget_compliance" --> BC["budget_compliance_node -> budget_compliance_agent"]
    SUP -- "FINISH" --> END((END))
    FW --> SUP
    HA --> SUP
    BC --> SUP
```

- **Agents & Tools:**
  1. **`flight_weather_agent`** (`create_agent`) — `search_flights`, `get_weather_forecast`
  2. **`hotel_activity_agent`** (`create_agent`) — `search_hotels`, `get_local_activities`
  3. **`budget_compliance_agent`** (`create_agent`) — `calculate_trip_budget`, `check_travel_policy`
  4. **Supervisor (`supervisor_node`)** — routes using `RouteDecision` (`next_agent`, `rationale`) and passes `flight_weather_summary` + `hotel_activity_summary` into `budget_compliance_node`.

---

### 02 — LangChain Master Agent with 2 Specialist Agents as `@tool`s
- **File:** [`02_langchain_agent_as_tool.py`](02_langchain_agent_as_tool.py)
- **Architecture:**
  - Pure LangChain `create_agent` hierarchy without an outer LangGraph supervisor.
  - Two specialist LangChain agents are wrapped inside `@tool` functions (`consult_flight_weather_agent`, `consult_hotel_activity_agent`) that call `agent.invoke({"messages": [HumanMessage(content=query)]})` and return the final message content.
  - `trip_coordinator_agent` retains full control, calling both specialist tools and then running its own budget and policy tools.

```mermaid
flowchart LR
    TC["trip_coordinator_agent (Master)"]
    TC -- "@tool consult_flight_weather_agent" --> FW["flight_weather_agent"]
    TC -- "@tool consult_hotel_activity_agent" --> HA["hotel_activity_agent"]
    FW --> T1["search_flights, get_weather_forecast"]
    HA --> T2["search_hotels, get_local_activities"]
    TC --> T3["calculate_trip_budget, check_travel_policy"]
```

- **Agents & Tools:**
  1. **`flight_weather_agent`** — `search_flights`, `get_weather_forecast`
  2. **`hotel_activity_agent`** — `search_hotels`, `get_local_activities`
  3. **`trip_coordinator_agent`** — `consult_flight_weather_agent`, `consult_hotel_activity_agent`, `calculate_trip_budget`, `check_travel_policy`

---

### 03 — OpenAI Agents SDK 3-Agent `handoff(...)` Chain
- **File:** [`03_openai_agents_handoffs.py`](03_openai_agents_handoffs.py)
- **Architecture:**
  - Uses `agents.Agent`, `Runner.run`, `handoff`, and `@function_tool`.
  - Control transfers between agents rather than returning to a central orchestrator: `Triage Coordinator Agent` runs `lookup_traveler_profile`, hands off to `Flight Weather Agent` (with a fallback handoff edge to `Hotel Budget Agent`), which runs flight/weather tools and hands off to `Hotel Budget Agent` to finish lodging, activities, budget, and policy.
  - `_log_handoff` hooks `on_handoff` to print transitions.

```mermaid
flowchart LR
    U((User Prompt)) --> TC["Triage Coordinator Agent"]
    TC --> T1["lookup_traveler_profile"]
    TC -- "handoff" --> FW["Flight Weather Agent"]
    TC -. "handoff (fallback)" .-> HB["Hotel Budget Agent"]
    FW --> T2["search_flights, get_weather_forecast"]
    FW -- "handoff" --> HB
    HB --> T3["search_hotels, get_local_activities, calculate_trip_budget, check_travel_policy"]
    HB --> OUT((Final Output))
```

- **Agents & Tools:**
  1. **`Triage Coordinator Agent`** — `lookup_traveler_profile`; handoffs: `Flight Weather Agent`, `Hotel Budget Agent`
  2. **`Flight Weather Agent`** — `search_flights`, `get_weather_forecast`; handoffs: `Hotel Budget Agent`
  3. **`Hotel Budget Agent`** — `search_hotels`, `get_local_activities`, `calculate_trip_budget`, `check_travel_policy`

---

### 04 — OpenAI Agents SDK Master Agent with `agent.as_tool(...)`
- **File:** [`04_openai_agents_as_tool.py`](04_openai_agents_as_tool.py)
- **Architecture:**
  - Uses the SDK's native `agent.as_tool(tool_name=..., tool_description=...)` so `Trip Orchestrator Agent` keeps ownership of the session (`result.last_agent.name` remains `Trip Orchestrator Agent`).
  - Specialist agents execute their own `@function_tool`s and return text results back to the orchestrator.

```mermaid
flowchart LR
    ORCH["Trip Orchestrator Agent"]
    ORCH -- "as_tool: consult_flight_weather_agent" --> FW["Flight Weather Agent"]
    ORCH -- "as_tool: consult_hotel_activity_agent" --> HA["Hotel Activity Agent"]
    FW --> T1["search_flights, get_weather_forecast"]
    HA --> T2["search_hotels, get_local_activities"]
    ORCH --> T3["calculate_trip_budget, check_travel_policy"]
```

- **Agents & Tools:**
  1. **`Flight Weather Agent`** — `search_flights`, `get_weather_forecast`
  2. **`Hotel Activity Agent`** — `search_hotels`, `get_local_activities`
  3. **`Trip Orchestrator Agent`** — `consult_flight_weather_agent` (`flight_weather_agent.as_tool`), `consult_hotel_activity_agent` (`hotel_activity_agent.as_tool`), `calculate_trip_budget`, `check_travel_policy`

---

### 05 — CrewAI 3-Agent Sequential `Crew` with `context=[...]`
- **File:** [`05_crewai_multiagent.py`](05_crewai_multiagent.py)
- **Architecture:**
  - Runs in `.venv-crewai` (`crewai==1.15.53`) with telemetry/tracing disabled (`CREWAI_DISABLE_TELEMETRY`, `CREWAI_TRACING_ENABLED`, `OTEL_SDK_DISABLED`, `tracing=False`).
  - `Crew(..., process=Process.sequential)` executes 3 `Task` objects in sequence, with `budget_task` consuming prior task outputs via `context=[flight_task, hotel_task]`.
  - All agents set `allow_delegation=False`.

```mermaid
flowchart LR
    T1["flight_task (Flight and Weather Specialist)"] --> T3["budget_task (Budget and Travel Policy Manager)"]
    T2["hotel_task (Hotel and Activity Specialist)"] --> T3
    T1 -. "tools" .-> F1["search_flights, get_weather_forecast"]
    T2 -. "tools" .-> F2["search_hotels, get_local_activities"]
    T3 -. "tools" .-> F3["calculate_trip_budget, check_travel_policy"]
```

- **Agents & Tools:**
  1. **`Flight and Weather Specialist`** (`flight_task`) — `search_flights`, `get_weather_forecast`
  2. **`Hotel and Activity Specialist`** (`hotel_task`) — `search_hotels`, `get_local_activities`
  3. **`Budget and Travel Policy Manager`** (`budget_task`, `context=[flight_task, hotel_task]`) — `calculate_trip_budget`, `check_travel_policy`

---

### 06 — CrewAI Master Coordinator Invoking Specialist Agents via `Agent.kickoff()`
- **File:** [`06_crewai_agent_as_tool.py`](06_crewai_agent_as_tool.py)
- **Architecture:**
  - Only `coordinator_agent` (and its `coordination_task`) is placed in the `Crew`.
  - Two standalone CrewAI `Agent` instances are wrapped inside `@tool` functions (`consult_flight_weather_specialist`, `consult_hotel_activity_specialist`) that invoke `agent.kickoff(query)` and return `str(output.raw)`.

```mermaid
flowchart LR
    COORD["Lead Trip Coordinator (Crew Task)"]
    COORD -- "@tool: Agent.kickoff" --> FW["Flight and Weather Specialist"]
    COORD -- "@tool: Agent.kickoff" --> HA["Hotel and Activity Specialist"]
    FW --> T1["search_flights, get_weather_forecast"]
    HA --> T2["search_hotels, get_local_activities"]
    COORD --> T3["calculate_trip_budget, check_travel_policy"]
```

- **Agents & Tools:**
  1. **`Flight and Weather Specialist`** — `search_flights`, `get_weather_forecast`
  2. **`Hotel and Activity Specialist`** — `search_hotels`, `get_local_activities`
  3. **`Lead Trip Coordinator`** — `consult_flight_weather_specialist`, `consult_hotel_activity_specialist`, `calculate_trip_budget`, `check_travel_policy`

---

### 07 — AutoGen 3-Agent `SelectorGroupChat`
- **File:** [`07_autogen_multiagent.py`](07_autogen_multiagent.py)
- **Architecture:**
  - Uses `autogen-agentchat==0.7.5` `SelectorGroupChat` with 3 `AssistantAgent` participants (`reflect_on_tool_use=True`, `max_tool_iterations=5`) and a dedicated `selector_client`.
  - The selector model chooses the next speaker from agent descriptions and conversation history until `budget_coordinator_agent` emits `"TERMINATE"` or `MaxMessageTermination(15)` triggers.
  - All 4 `OpenAIChatCompletionClient` instances (`selector_client` + 3 agent clients) are closed in `finally` when not in `--mock` mode.

```mermaid
flowchart TD
    SEL["SelectorGroupChat (selector_client)"]
    SEL --> FW["flight_weather_agent"]
    SEL --> HA["hotel_activity_agent"]
    SEL --> BC["budget_coordinator_agent"]
    FW --> T1["search_flights, get_weather_forecast"]
    HA --> T2["search_hotels, get_local_activities"]
    BC --> T3["calculate_trip_budget, check_travel_policy"]
    BC -- "TextMentionTermination('TERMINATE') | MaxMessageTermination(15)" --> END((Stop))
```

- **Agents & Tools:**
  1. **`flight_weather_agent`** — `search_flights`, `get_weather_forecast`
  2. **`hotel_activity_agent`** — `search_hotels`, `get_local_activities`
  3. **`budget_coordinator_agent`** — `calculate_trip_budget`, `check_travel_policy`

---

### 08 — AutoGen Master `AssistantAgent` with `AgentTool`
- **File:** [`08_autogen_agent_as_tool.py`](08_autogen_agent_as_tool.py)
- **Architecture:**
  - Wraps two `AssistantAgent` specialists with `AgentTool(agent=..., return_value_as_last_message=True)`.
  - Per AutoGen's `AgentTool` requirement, the orchestrator's `OpenAIChatCompletionClient` sets `parallel_tool_calls=False` (`max_tool_iterations=10`) so stateful sub-agents are called sequentially.
  - All 3 `OpenAIChatCompletionClient` instances are closed in `finally` when not in `--mock` mode.

```mermaid
flowchart LR
    ORCH["trip_orchestrator_agent (parallel_tool_calls=False)"]
    ORCH -- "AgentTool" --> FW["flight_weather_agent"]
    ORCH -- "AgentTool" --> HA["hotel_activity_agent"]
    FW --> T1["search_flights, get_weather_forecast"]
    HA --> T2["search_hotels, get_local_activities"]
    ORCH --> T3["calculate_trip_budget, check_travel_policy"]
```

- **Agents & Tools:**
  1. **`flight_weather_agent`** — `search_flights`, `get_weather_forecast`
  2. **`hotel_activity_agent`** — `search_hotels`, `get_local_activities`
  3. **`trip_orchestrator_agent`** — `AgentTool(flight_weather_agent)`, `AgentTool(hotel_activity_agent)`, `calculate_trip_budget`, `check_travel_policy`

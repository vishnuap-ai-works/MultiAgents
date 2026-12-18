"""01 - Multi-Agent System with LangGraph Orchestration & LangChain Agents.

Architecture:
- LangGraph `StateGraph` orchestrates 3 LangChain agents created with
  `langchain.agents.create_agent` (LangChain 1.7+ / LangGraph 1.3+ standard).
- A LangGraph supervisor node routes dynamically between the 3 specialist
  LangChain agents via conditional edges until all domains are complete:
    1. Flight & Weather Specialist (tools: search_flights, get_weather_forecast)
    2. Hotel & Activity Specialist (tools: search_hotels, get_local_activities)
    3. Budget & Policy Specialist  (tools: calculate_trip_budget, check_travel_policy)
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from env_config import DemoConfig, load_demo_config
from mock_models import MockLangChainChatModel
from shared_tools import (
    DEFAULT_USER_PROMPT,
    calculate_trip_budget_impl,
    check_travel_policy_impl,
    get_local_activities_impl,
    get_weather_forecast_impl,
    search_flights_impl,
    search_hotels_impl,
)


# --- LangChain @tool definitions (2 tools per agent = 6 tools across 3 agents) ---
@tool
def search_flights(destination: str, departure_date: str = "2026-06-15") -> str:
    """Search round-trip flight options to a destination city on a departure date."""
    return search_flights_impl(destination, departure_date)


@tool
def get_weather_forecast(city: str, travel_date: str = "2026-06-15") -> str:
    """Get weather forecast and packing guidance for a city and travel date."""
    return get_weather_forecast_impl(city, travel_date)


@tool
def search_hotels(city: str, max_nightly_rate: float = 220.0) -> str:
    """Find hotels in a city within a maximum nightly USD rate."""
    return search_hotels_impl(city, max_nightly_rate)


@tool
def get_local_activities(city: str, interest: str = "culture") -> str:
    """Fetch curated local activities matching a traveler interest."""
    return get_local_activities_impl(city, interest)


@tool
def calculate_trip_budget(
    flight_cost: float,
    hotel_nightly_rate: float,
    nights: int = 3,
    activities_cost: float = 35.0,
) -> str:
    """Calculate itemized trip subtotal, 12% taxes/fees, and grand total in USD."""
    return calculate_trip_budget_impl(flight_cost, hotel_nightly_rate, nights, activities_cost)


@tool
def check_travel_policy(
    total_cost: float,
    destination: str = "Tokyo",
    trip_days: int = 3,
) -> str:
    """Validate whether total trip cost complies with corporate travel policy."""
    return check_travel_policy_impl(total_cost, destination, trip_days)


class RouteDecision(BaseModel):
    """Structured routing output produced by the LangGraph supervisor."""

    next_agent: Literal[
        "flight_weather", "hotel_activity", "budget_compliance", "FINISH"
    ] = Field(description="Next specialist agent to invoke, or FINISH when all 3 have completed.")
    rationale: str = Field(description="Brief reason for choosing this next node.")


class TripGraphState(TypedDict):
    """Shared state passed across LangGraph orchestration nodes."""

    user_request: str
    completed_agents: Annotated[list[str], operator.add]
    flight_weather_summary: str
    hotel_activity_summary: str
    budget_summary: str
    next_agent: str
    final_itinerary: str


def _make_llm(config: DemoConfig, agent_name: str) -> BaseChatModel:
    if config.mock_mode:
        return MockLangChainChatModel(agent_name=agent_name)
    return ChatOpenAI(**config.chat_kwargs(), temperature=0)


def build_orchestration_graph(config: DemoConfig):
    """Construct and compile the LangGraph StateGraph orchestrating 3 LangChain agents."""
    # 3 LangChain specialist agents via modern langchain.agents.create_agent
    flight_weather_agent = create_agent(
        model=_make_llm(config, "FlightWeatherAgent"),
        tools=[search_flights, get_weather_forecast],
        system_prompt=(
            "You are the Flight & Weather Specialist. Always call both search_flights "
            "and get_weather_forecast, then summarize best flight price and packing advice."
        ),
        name="flight_weather_agent",
    )
    hotel_activity_agent = create_agent(
        model=_make_llm(config, "HotelActivityAgent"),
        tools=[search_hotels, get_local_activities],
        system_prompt=(
            "You are the Hotel & Activity Specialist. Always call both search_hotels "
            "and get_local_activities, then recommend one hotel and one activity with costs."
        ),
        name="hotel_activity_agent",
    )
    budget_compliance_agent = create_agent(
        model=_make_llm(config, "BudgetComplianceAgent"),
        tools=[calculate_trip_budget, check_travel_policy],
        system_prompt=(
            "You are the Budget & Compliance Specialist. Use the flight, hotel, and "
            "activity prices from prior specialists to call calculate_trip_budget and "
            "check_travel_policy, then output a complete approved itinerary."
        ),
        name="budget_compliance_agent",
    )

    supervisor_llm = None if config.mock_mode else _make_llm(config, "Supervisor")

    def supervisor_node(state: TripGraphState) -> dict[str, object]:
        completed = set(state.get("completed_agents", []))
        ordered_agents = ["flight_weather", "hotel_activity", "budget_compliance"]
        remaining = [a for a in ordered_agents if a not in completed]

        if not remaining:
            print("[LangGraph Supervisor] All 3 agents finished -> FINISH")
            return {"next_agent": "FINISH"}

        if supervisor_llm is not None:
            router = supervisor_llm.with_structured_output(RouteDecision)
            decision = router.invoke(
                [
                    SystemMessage(
                        content=(
                            "You orchestrate 3 travel specialists: flight_weather, "
                            "hotel_activity, and budget_compliance. Pick the next unvisited "
                            "agent (budget_compliance must run last after flight_weather and "
                            "hotel_activity), or FINISH if all three are in completed."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"User request: {state['user_request']}\n"
                            f"Completed agents: {sorted(completed)}\n"
                            f"Remaining agents: {remaining}"
                        )
                    ),
                ]
            )
            chosen = decision.next_agent if decision is not None else remaining[0]
            rationale = decision.rationale if decision is not None else "fallback to next unvisited agent"
            if chosen == "FINISH" or chosen in completed:
                chosen = remaining[0]
            print(f"[LangGraph Supervisor] -> {chosen} ({rationale})")
            return {"next_agent": chosen}

        chosen = remaining[0]
        print(f"[LangGraph Supervisor] -> {chosen}")
        return {"next_agent": chosen}

    def flight_weather_node(state: TripGraphState) -> dict[str, object]:
        print("\n[Node 1: flight_weather] Running LangChain flight_weather_agent...")
        result = flight_weather_agent.invoke(
            {"messages": [HumanMessage(content=state["user_request"])]}
        )
        summary = str(result["messages"][-1].content)
        return {
            "flight_weather_summary": summary,
            "completed_agents": ["flight_weather"],
        }

    def hotel_activity_node(state: TripGraphState) -> dict[str, object]:
        print("\n[Node 2: hotel_activity] Running LangChain hotel_activity_agent...")
        result = hotel_activity_agent.invoke(
            {"messages": [HumanMessage(content=state["user_request"])]}
        )
        summary = str(result["messages"][-1].content)
        return {
            "hotel_activity_summary": summary,
            "completed_agents": ["hotel_activity"],
        }

    def budget_compliance_node(state: TripGraphState) -> dict[str, object]:
        print("\n[Node 3: budget_compliance] Running LangChain budget_compliance_agent...")
        context_prompt = (
            f"Original Request: {state['user_request']}\n\n"
            f"Flight & Weather Findings:\n{state.get('flight_weather_summary', '')}\n\n"
            f"Hotel & Activity Findings:\n{state.get('hotel_activity_summary', '')}\n\n"
            "Compute the exact 3-night budget and verify corporate travel policy."
        )
        result = budget_compliance_agent.invoke(
            {"messages": [HumanMessage(content=context_prompt)]}
        )
        summary = str(result["messages"][-1].content)
        return {
            "budget_summary": summary,
            "final_itinerary": summary,
            "completed_agents": ["budget_compliance"],
        }

    graph = StateGraph(TripGraphState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("flight_weather", flight_weather_node)
    graph.add_node("hotel_activity", hotel_activity_node)
    graph.add_node("budget_compliance", budget_compliance_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next_agent"],
        {
            "flight_weather": "flight_weather",
            "hotel_activity": "hotel_activity",
            "budget_compliance": "budget_compliance",
            "FINISH": END,
        },
    )
    graph.add_edge("flight_weather", "supervisor")
    graph.add_edge("hotel_activity", "supervisor")
    graph.add_edge("budget_compliance", "supervisor")

    return graph.compile()


def main() -> None:
    config = load_demo_config(
        "01 - LangGraph Orchestration + 3 LangChain Agents",
        DEFAULT_USER_PROMPT,
    )
    app = build_orchestration_graph(config)
    final_state = app.invoke(
        {
            "user_request": config.prompt,
            "completed_agents": [],
            "flight_weather_summary": "",
            "hotel_activity_summary": "",
            "budget_summary": "",
            "next_agent": "",
            "final_itinerary": "",
        }
    )
    print("\n=== Final Orchestrated Output ===")
    print(final_state["final_itinerary"])


if __name__ == "__main__":
    main()

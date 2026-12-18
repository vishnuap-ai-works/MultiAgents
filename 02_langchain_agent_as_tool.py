"""02 - Multi-Agent System with LangChain Agent & Other Agents as Tools.

Architecture:
- Uses `langchain.agents.create_agent` (LangChain 1.7+).
- All 3 agents are real LangChain agents equipped with tools:
    1. Flight & Weather Agent (tools: search_flights, get_weather_forecast)
       -> wrapped as `@tool consult_flight_weather_agent`
    2. Hotel & Activity Agent (tools: search_hotels, get_local_activities)
       -> wrapped as `@tool consult_hotel_activity_agent`
    3. Trip Coordinator Agent (master LangChain agent)
       -> tools: [consult_flight_weather_agent, consult_hotel_activity_agent,
                  calculate_trip_budget, check_travel_policy]
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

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


def _make_llm(config: DemoConfig, agent_name: str) -> BaseChatModel:
    if config.mock_mode:
        return MockLangChainChatModel(agent_name=agent_name)
    return ChatOpenAI(**config.chat_kwargs(), temperature=0)


def build_coordinator_with_agent_tools(config: DemoConfig):
    """Create 2 specialist LangChain agents, expose them as tools, and bind to Agent 3."""
    flight_weather_agent = create_agent(
        model=_make_llm(config, "FlightWeatherAgent"),
        tools=[search_flights, get_weather_forecast],
        system_prompt=(
            "You are the Flight & Weather Specialist. Call search_flights and "
            "get_weather_forecast and return exact round-trip prices and weather advice."
        ),
        name="flight_weather_agent",
    )

    hotel_activity_agent = create_agent(
        model=_make_llm(config, "HotelActivityAgent"),
        tools=[search_hotels, get_local_activities],
        system_prompt=(
            "You are the Hotel & Activity Specialist. Call search_hotels and "
            "get_local_activities and return exact hotel nightly rate and activity cost."
        ),
        name="hotel_activity_agent",
    )

    @tool
    def consult_flight_weather_agent(query: str) -> str:
        """Delegate flight search and weather forecasting to the Flight & Weather Agent."""
        print("\n[Agent-as-Tool] TripCoordinator -> invoking FlightWeatherAgent...")
        result = flight_weather_agent.invoke({"messages": [HumanMessage(content=query)]})
        return str(result["messages"][-1].content)

    @tool
    def consult_hotel_activity_agent(query: str) -> str:
        """Delegate hotel lookup and local activity recommendations to the Hotel & Activity Agent."""
        print("\n[Agent-as-Tool] TripCoordinator -> invoking HotelActivityAgent...")
        result = hotel_activity_agent.invoke({"messages": [HumanMessage(content=query)]})
        return str(result["messages"][-1].content)

    trip_coordinator_agent = create_agent(
        model=_make_llm(config, "TripCoordinatorAgent"),
        tools=[
            consult_flight_weather_agent,
            consult_hotel_activity_agent,
            calculate_trip_budget,
            check_travel_policy,
        ],
        system_prompt=(
            "You are the Lead Trip Coordinator Agent. Follow these steps:\n"
            "1. Call consult_flight_weather_agent to get flights and weather.\n"
            "2. Call consult_hotel_activity_agent to get hotels and activities.\n"
            "3. Use your own calculate_trip_budget and check_travel_policy tools.\n"
            "4. Present the complete approved itinerary."
        ),
        name="trip_coordinator_agent",
    )
    return trip_coordinator_agent


def main() -> None:
    config = load_demo_config(
        "02 - LangChain Master Agent with 2 Specialist Agents as Tools",
        DEFAULT_USER_PROMPT,
    )
    coordinator = build_coordinator_with_agent_tools(config)
    print("[TripCoordinatorAgent] Starting execution...")
    result = coordinator.invoke({"messages": [HumanMessage(content=config.prompt)]})
    print("\n=== Final Coordinator Output ===")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()

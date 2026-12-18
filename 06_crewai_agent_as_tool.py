"""06 - Multi-Agent System with CrewAI Agents as Tools.

Architecture:
- Uses `crewai==1.15.53` where 2 specialist CrewAI `Agent` instances are wrapped as
  `@tool` callables (invoked via `Agent.kickoff(...)`) and attached to a master
  CrewAI Coordinator Agent:
    1. Flight & Weather Specialist Agent (tools: search_flights, get_weather_forecast)
       -> wrapped as `@tool consult_flight_weather_specialist`
    2. Hotel & Activity Specialist Agent (tools: search_hotels, get_local_activities)
       -> wrapped as `@tool consult_hotel_activity_specialist`
    3. Trip Coordinator Agent (master CrewAI agent)
       -> tools: [consult_flight_weather_specialist, consult_hotel_activity_specialist,
                  calculate_trip_budget, check_travel_policy]
"""

from __future__ import annotations

import os

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM, Agent, BaseLLM, Crew, Process, Task
from crewai.tools import tool

from env_config import DemoConfig, load_demo_config
from mock_crewai_llm import MockCrewLLM
from shared_tools import (
    DEFAULT_USER_PROMPT,
    calculate_trip_budget_impl,
    check_travel_policy_impl,
    get_local_activities_impl,
    get_weather_forecast_impl,
    search_flights_impl,
    search_hotels_impl,
)


@tool("search_flights")
def search_flights(destination: str, departure_date: str = "2026-06-15") -> str:
    """Search round-trip flight options to a destination city on a departure date."""
    return search_flights_impl(destination, departure_date)


@tool("get_weather_forecast")
def get_weather_forecast(city: str, travel_date: str = "2026-06-15") -> str:
    """Get weather forecast and packing guidance for a city and travel date."""
    return get_weather_forecast_impl(city, travel_date)


@tool("search_hotels")
def search_hotels(city: str, max_nightly_rate: float = 220.0) -> str:
    """Find hotels in a city within a maximum nightly USD rate."""
    return search_hotels_impl(city, max_nightly_rate)


@tool("get_local_activities")
def get_local_activities(city: str, interest: str = "culture") -> str:
    """Fetch curated local activities matching a traveler interest."""
    return get_local_activities_impl(city, interest)


@tool("calculate_trip_budget")
def calculate_trip_budget(
    flight_cost: float,
    hotel_nightly_rate: float,
    nights: int = 3,
    activities_cost: float = 35.0,
) -> str:
    """Calculate itemized trip subtotal, 12% taxes/fees, and grand total in USD."""
    return calculate_trip_budget_impl(flight_cost, hotel_nightly_rate, nights, activities_cost)


@tool("check_travel_policy")
def check_travel_policy(
    total_cost: float,
    destination: str = "Tokyo",
    trip_days: int = 3,
) -> str:
    """Validate whether total trip cost complies with corporate travel policy."""
    return check_travel_policy_impl(total_cost, destination, trip_days)


def _make_crewai_llm(config: DemoConfig, role_hint: str) -> BaseLLM:
    if config.mock_mode:
        return MockCrewLLM(role_hint=role_hint)
    if config.provider == "ollama":
        return LLM(
            model=config.model,
            provider="ollama",
            base_url=config.base_url,
            api_key=config.api_key,
            temperature=0,
        )
    if config.base_url:
        return LLM(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            custom_openai=True,
            temperature=0,
        )
    return LLM(
        model=config.model,
        api_key=config.api_key,
        provider="openai",
        temperature=0,
    )


def build_and_run_agent_as_tool_crew(config: DemoConfig):
    # Agent 1: Specialist Agent invoked standalone via Agent.kickoff() inside a @tool
    flight_weather_agent = Agent(
        role="Flight and Weather Specialist",
        goal="Fetch flights and destination weather using search_flights and get_weather_forecast.",
        backstory="Air travel and weather research specialist.",
        tools=[search_flights, get_weather_forecast],
        llm=_make_crewai_llm(config, "Flight and Weather Specialist"),
        allow_delegation=False,
        verbose=False,
    )

    # Agent 2: Specialist Agent invoked standalone via Agent.kickoff() inside a @tool
    hotel_activity_agent = Agent(
        role="Hotel and Activity Specialist",
        goal="Find eligible hotels and cultural activities using search_hotels and get_local_activities.",
        backstory="Hospitality and local activities specialist.",
        tools=[search_hotels, get_local_activities],
        llm=_make_crewai_llm(config, "Hotel and Activity Specialist"),
        allow_delegation=False,
        verbose=False,
    )

    @tool("consult_flight_weather_specialist")
    def consult_flight_weather_specialist(query: str) -> str:
        """Consult the Flight & Weather Specialist Agent as a tool for flights and forecast."""
        print("\n[CrewAI Agent-as-Tool] Coordinator -> calling Flight & Weather Specialist...")
        output = flight_weather_agent.kickoff(query)
        return str(output.raw)

    @tool("consult_hotel_activity_specialist")
    def consult_hotel_activity_specialist(query: str) -> str:
        """Consult the Hotel & Activity Specialist Agent as a tool for hotels and activities."""
        print("\n[CrewAI Agent-as-Tool] Coordinator -> calling Hotel & Activity Specialist...")
        output = hotel_activity_agent.kickoff(query)
        return str(output.raw)

    # Agent 3: Master CrewAI Coordinator equipped with specialist-agent tools + budget/policy tools
    coordinator_agent = Agent(
        role="Lead Trip Coordinator",
        goal=(
            "Orchestrate specialist agent tools, compute exact trip budget, and certify "
            "corporate travel policy compliance."
        ),
        backstory="Senior executive trip coordinator retaining full control of the itinerary.",
        tools=[
            consult_flight_weather_specialist,
            consult_hotel_activity_specialist,
            calculate_trip_budget,
            check_travel_policy,
        ],
        llm=_make_crewai_llm(config, "Lead Trip Coordinator"),
        allow_delegation=False,
        verbose=False,
    )

    coordination_task = Task(
        description=(
            f"Handle this request:\n{config.prompt}\n\n"
            "1. Call consult_flight_weather_specialist for flights and weather.\n"
            "2. Call consult_hotel_activity_specialist for hotels and activities.\n"
            "3. Call calculate_trip_budget and check_travel_policy using the returned prices.\n"
            "4. Deliver the finalized approved itinerary."
        ),
        expected_output="Complete approved itinerary with itemized flight, hotel, activity, and policy status.",
        agent=coordinator_agent,
    )

    crew = Crew(
        agents=[coordinator_agent],
        tasks=[coordination_task],
        process=Process.sequential,
        tracing=False,
        verbose=False,
    )
    print("[CrewAI] Kicking off Coordinator Agent with 2 Specialist Agents as Tools...")
    return crew.kickoff()


def main() -> None:
    config = load_demo_config(
        "06 - CrewAI Master Agent with 2 Specialist Agents as Tools",
        DEFAULT_USER_PROMPT,
    )
    result = build_and_run_agent_as_tool_crew(config)
    print("\n=== Final CrewAI Agent-as-Tool Output ===")
    print(result.raw)


if __name__ == "__main__":
    main()

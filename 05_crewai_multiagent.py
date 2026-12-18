"""05 - Multi-Agent System with CrewAI (3-Agent Crew Collaboration).

Architecture:
- Uses `crewai==1.15.53` (`Agent`, `Task`, `Crew`, `Process`, `LLM`, `crewai.tools.tool`).
- All 3 CrewAI agents use `@tool` tools in a sequential collaborative Crew where
  later tasks consume outputs from earlier tasks via `context=[...]`:
    1. Flight & Weather Specialist (tools: search_flights, get_weather_forecast)
    2. Hotel & Activity Specialist (tools: search_hotels, get_local_activities)
    3. Budget & Policy Manager     (tools: calculate_trip_budget, check_travel_policy)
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


def build_and_run_crew(config: DemoConfig):
    flight_weather_agent = Agent(
        role="Flight and Weather Specialist",
        goal="Find the best-value round-trip flight and weather packing advice.",
        backstory="Corporate air travel analyst focused on fares and destination forecasts.",
        tools=[search_flights, get_weather_forecast],
        llm=_make_crewai_llm(config, "Flight and Weather Specialist"),
        allow_delegation=False,
        verbose=False,
    )

    hotel_activity_agent = Agent(
        role="Hotel and Activity Specialist",
        goal="Select a vetted business hotel under budget and one cultural activity.",
        backstory="Hospitality and local concierge specialist for executive travel.",
        tools=[search_hotels, get_local_activities],
        llm=_make_crewai_llm(config, "Hotel and Activity Specialist"),
        allow_delegation=False,
        verbose=False,
    )

    budget_manager_agent = Agent(
        role="Budget and Travel Policy Manager",
        goal="Calculate total trip cost and certify compliance with travel policy.",
        backstory="Finance controller ensuring every itinerary is itemized and policy-compliant.",
        tools=[calculate_trip_budget, check_travel_policy],
        llm=_make_crewai_llm(config, "Budget and Travel Policy Manager"),
        allow_delegation=False,
        verbose=False,
    )

    flight_task = Task(
        description=(
            f"Analyze this travel request and gather flight options and weather forecast:\n{config.prompt}"
        ),
        expected_output="Recommended round-trip flight with exact USD price and weather summary.",
        agent=flight_weather_agent,
    )

    hotel_task = Task(
        description=(
            f"Find an eligible hotel under $220/night and one cultural activity for:\n{config.prompt}"
        ),
        expected_output="Recommended hotel with nightly USD rate and one activity with ticket cost.",
        agent=hotel_activity_agent,
    )

    budget_task = Task(
        description=(
            "Using the flight, hotel, and activity prices from the previous tasks, "
            "run calculate_trip_budget for 3 nights and verify compliance with check_travel_policy."
        ),
        expected_output="Complete itemized 3-day business trip itinerary with policy approval status.",
        agent=budget_manager_agent,
        context=[flight_task, hotel_task],
    )

    crew = Crew(
        agents=[flight_weather_agent, hotel_activity_agent, budget_manager_agent],
        tasks=[flight_task, hotel_task, budget_task],
        process=Process.sequential,
        tracing=False,
        verbose=False,
    )
    print("[CrewAI] Kicking off 3-agent sequential crew...")
    return crew.kickoff()


def main() -> None:
    config = load_demo_config(
        "05 - CrewAI Multi-Agent System (3 Agents)",
        DEFAULT_USER_PROMPT,
    )
    result = build_and_run_crew(config)
    print("\n=== Final CrewAI Output ===")
    print(result.raw)


if __name__ == "__main__":
    main()

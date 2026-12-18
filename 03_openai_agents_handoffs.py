"""03 - Multi-Agent System with OpenAI Agents SDK & Handoffs.

Architecture:
- Uses `openai-agents` SDK (`Agent`, `Runner`, `handoff`, `function_tool`).
- All 3 agents use `@function_tool` tools and transfer control via `handoffs`:
    1. Triage Coordinator Agent (tool: lookup_traveler_profile)
       -> hands off to Flight & Weather Agent
    2. Flight & Weather Agent (tools: search_flights, get_weather_forecast)
       -> hands off to Hotel & Budget Agent
    3. Hotel & Budget Agent (tools: search_hotels, get_local_activities,
                               calculate_trip_budget, check_travel_policy)
       -> produces final approved itinerary
"""

from __future__ import annotations

import asyncio

from agents import (
    Agent,
    RunConfig,
    RunContextWrapper,
    Runner,
    function_tool,
    handoff,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

from env_config import DemoConfig, load_demo_config
from mock_models import MockOpenAIAgentsModel
from shared_tools import (
    DEFAULT_USER_PROMPT,
    calculate_trip_budget_impl,
    check_travel_policy_impl,
    get_local_activities_impl,
    get_weather_forecast_impl,
    lookup_traveler_profile_impl,
    search_flights_impl,
    search_hotels_impl,
)


@function_tool
def lookup_traveler_profile(traveler_id: str = "EMP-1042") -> str:
    """Look up traveler profile, home airport, and corporate budget cap."""
    return lookup_traveler_profile_impl(traveler_id)


@function_tool
def search_flights(destination: str, departure_date: str = "2026-06-15") -> str:
    """Search round-trip flight options to a destination city on a departure date."""
    return search_flights_impl(destination, departure_date)


@function_tool
def get_weather_forecast(city: str, travel_date: str = "2026-06-15") -> str:
    """Get weather forecast and packing guidance for a city and travel date."""
    return get_weather_forecast_impl(city, travel_date)


@function_tool
def search_hotels(city: str, max_nightly_rate: float = 220.0) -> str:
    """Find hotels in a city within a maximum nightly USD rate."""
    return search_hotels_impl(city, max_nightly_rate)


@function_tool
def get_local_activities(city: str, interest: str = "culture") -> str:
    """Fetch curated local activities matching a traveler interest."""
    return get_local_activities_impl(city, interest)


@function_tool
def calculate_trip_budget(
    flight_cost: float,
    hotel_nightly_rate: float,
    nights: int = 3,
    activities_cost: float = 35.0,
) -> str:
    """Calculate itemized trip subtotal, 12% taxes/fees, and grand total in USD."""
    return calculate_trip_budget_impl(flight_cost, hotel_nightly_rate, nights, activities_cost)


@function_tool
def check_travel_policy(
    total_cost: float,
    destination: str = "Tokyo",
    trip_days: int = 3,
) -> str:
    """Validate whether total trip cost complies with corporate travel policy."""
    return check_travel_policy_impl(total_cost, destination, trip_days)


def _configure_openai_sdk(config: DemoConfig) -> None:
    set_tracing_disabled(True)
    if config.mock_mode:
        return
    if config.provider == "ollama" or config.base_url:
        # Chat Completions ensures compatibility across Ollama and custom OpenAI-compatible gateways.
        set_default_openai_api("chat_completions")
    else:
        set_default_openai_api("responses")
    set_default_openai_client(AsyncOpenAI(**config.client_kwargs()))


def _model_for(config: DemoConfig, name: str):
    return MockOpenAIAgentsModel(name) if config.mock_mode else config.model


def _log_handoff(source_name: str, target_name: str):
    def _callback(ctx: RunContextWrapper[None]) -> None:
        print(f"\n[Handoff] {source_name} ===> {target_name}")

    return _callback


async def run_handoff_workflow(config: DemoConfig) -> None:
    _configure_openai_sdk(config)

    hotel_budget_agent = Agent(
        name="Hotel Budget Agent",
        model=_model_for(config, "HotelBudgetAgent"),
        instructions=(
            "You are the Hotel & Budget Specialist. Using the flight findings already in "
            "the conversation, call search_hotels, get_local_activities, calculate_trip_budget, "
            "and check_travel_policy, then present the final approved itinerary."
        ),
        tools=[search_hotels, get_local_activities, calculate_trip_budget, check_travel_policy],
    )

    flight_weather_agent = Agent(
        name="Flight Weather Agent",
        model=_model_for(config, "FlightWeatherAgent"),
        instructions=(
            "You are the Flight & Weather Specialist. Call search_flights and "
            "get_weather_forecast first, then immediately hand off to Hotel Budget Agent "
            "to handle lodging, activities, and final budget compliance."
        ),
        tools=[search_flights, get_weather_forecast],
        handoffs=[
            handoff(
                hotel_budget_agent,
                on_handoff=_log_handoff("Flight Weather Agent", "Hotel Budget Agent"),
            )
        ],
    )

    triage_agent = Agent(
        name="Triage Coordinator Agent",
        model=_model_for(config, "TriageCoordinatorAgent"),
        instructions=(
            "You are the Triage Coordinator. Always call lookup_traveler_profile first to "
            "confirm traveler EMP-1042's home airport and cap, then hand off to Flight Weather Agent."
        ),
        tools=[lookup_traveler_profile],
        handoffs=[
            handoff(
                flight_weather_agent,
                on_handoff=_log_handoff("Triage Coordinator Agent", "Flight Weather Agent"),
            ),
            handoff(
                hotel_budget_agent,
                on_handoff=_log_handoff("Triage Coordinator Agent", "Hotel Budget Agent"),
            ),
        ],
    )

    print("[Triage Coordinator Agent] Starting handoff workflow...")
    result = await Runner.run(
        triage_agent,
        input=config.prompt,
        run_config=RunConfig(tracing_disabled=True),
    )
    print(f"\n=== Final Handoff Output (completed by: {result.last_agent.name}) ===")
    print(result.final_output)


def main() -> None:
    config = load_demo_config(
        "03 - OpenAI Agents SDK with Handoffs (3 Agents)",
        DEFAULT_USER_PROMPT,
    )
    asyncio.run(run_handoff_workflow(config))


if __name__ == "__main__":
    main()

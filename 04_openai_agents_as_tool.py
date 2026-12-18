"""04 - Multi-Agent System with OpenAI Agents SDK & Agents as Tools.

Architecture:
- Uses `openai-agents` SDK's native `agent.as_tool(...)` pattern.
- All 3 agents use `@function_tool` tools while the Orchestrator retains control:
    1. Flight & Weather Agent (tools: search_flights, get_weather_forecast)
       -> exposed via `flight_weather_agent.as_tool(...)`
    2. Hotel & Activity Agent (tools: search_hotels, get_local_activities)
       -> exposed via `hotel_activity_agent.as_tool(...)`
    3. Trip Orchestrator Agent (tools: both `.as_tool(...)` specialists +
                                       calculate_trip_budget + check_travel_policy)
"""

from __future__ import annotations

import asyncio

from agents import (
    Agent,
    RunConfig,
    Runner,
    function_tool,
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
    search_flights_impl,
    search_hotels_impl,
)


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


async def run_agents_as_tools(config: DemoConfig) -> None:
    _configure_openai_sdk(config)

    flight_weather_agent = Agent(
        name="Flight Weather Agent",
        model=_model_for(config, "FlightWeatherAgent"),
        instructions=(
            "You are the Flight & Weather Specialist. Call search_flights and "
            "get_weather_forecast and return exact flight prices and weather guidance."
        ),
        tools=[search_flights, get_weather_forecast],
    )

    hotel_activity_agent = Agent(
        name="Hotel Activity Agent",
        model=_model_for(config, "HotelActivityAgent"),
        instructions=(
            "You are the Hotel & Activity Specialist. Call search_hotels and "
            "get_local_activities and return exact nightly hotel rates and activity cost."
        ),
        tools=[search_hotels, get_local_activities],
    )

    orchestrator_agent = Agent(
        name="Trip Orchestrator Agent",
        model=_model_for(config, "TripOrchestratorAgent"),
        instructions=(
            "You are the Master Trip Orchestrator. Stay in control of the workflow:\n"
            "1. Call consult_flight_weather_agent to obtain flight and weather details.\n"
            "2. Call consult_hotel_activity_agent to obtain hotel and activity details.\n"
            "3. Call calculate_trip_budget and check_travel_policy with the returned prices.\n"
            "4. Produce the final approved business trip itinerary."
        ),
        tools=[
            flight_weather_agent.as_tool(
                tool_name="consult_flight_weather_agent",
                tool_description="Query the Flight & Weather Agent for flights and forecast.",
            ),
            hotel_activity_agent.as_tool(
                tool_name="consult_hotel_activity_agent",
                tool_description="Query the Hotel & Activity Agent for hotels and activities.",
            ),
            calculate_trip_budget,
            check_travel_policy,
        ],
    )

    print("[Trip Orchestrator Agent] Running agents-as-tools workflow...")
    result = await Runner.run(
        orchestrator_agent,
        input=config.prompt,
        run_config=RunConfig(tracing_disabled=True),
    )
    print(f"\n=== Final Orchestrator Output (retained by: {result.last_agent.name}) ===")
    print(result.final_output)


def main() -> None:
    config = load_demo_config(
        "04 - OpenAI Agents SDK with Agent.as_tool() (3 Agents)",
        DEFAULT_USER_PROMPT,
    )
    asyncio.run(run_agents_as_tools(config))


if __name__ == "__main__":
    main()

"""07 - Multi-Agent System with AutoGen (`autogen-agentchat`).

Architecture:
- Uses `autogen-agentchat==0.7.5` (`AssistantAgent`, `SelectorGroupChat`,
  `TextMentionTermination`, `MaxMessageTermination`, `Console`) and
  `autogen-ext[openai]==0.7.5` (`OpenAIChatCompletionClient`).
- 3 collaborative `AssistantAgent`s, all using tools inside a `SelectorGroupChat`:
    1. flight_weather_agent     (tools: search_flights, get_weather_forecast)
    2. hotel_activity_agent     (tools: search_hotels, get_local_activities)
    3. budget_coordinator_agent (tools: calculate_trip_budget, check_travel_policy)
"""

from __future__ import annotations

import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_core.models import ChatCompletionClient, ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient

from env_config import DemoConfig, load_demo_config
from mock_models import MockAutoGenModelClient
from shared_tools import (
    DEFAULT_USER_PROMPT,
    calculate_trip_budget_impl,
    check_travel_policy_impl,
    get_local_activities_impl,
    get_weather_forecast_impl,
    search_flights_impl,
    search_hotels_impl,
)


def search_flights(destination: str, departure_date: str = "2026-06-15") -> str:
    """Search round-trip flight options to a destination city on a departure date."""
    return search_flights_impl(destination, departure_date)


def get_weather_forecast(city: str, travel_date: str = "2026-06-15") -> str:
    """Get weather forecast and packing guidance for a city and travel date."""
    return get_weather_forecast_impl(city, travel_date)


def search_hotels(city: str, max_nightly_rate: float = 220.0) -> str:
    """Find hotels in a city within a maximum nightly USD rate."""
    return search_hotels_impl(city, max_nightly_rate)


def get_local_activities(city: str, interest: str = "culture") -> str:
    """Fetch curated local activities matching a traveler interest."""
    return get_local_activities_impl(city, interest)


def calculate_trip_budget(
    flight_cost: float,
    hotel_nightly_rate: float,
    nights: int = 3,
    activities_cost: float = 35.0,
) -> str:
    """Calculate itemized trip subtotal, 12% taxes/fees, and grand total in USD."""
    return calculate_trip_budget_impl(flight_cost, hotel_nightly_rate, nights, activities_cost)


def check_travel_policy(
    total_cost: float,
    destination: str = "Tokyo",
    trip_days: int = 3,
) -> str:
    """Validate whether total trip cost complies with corporate travel policy."""
    return check_travel_policy_impl(total_cost, destination, trip_days)


_NON_OPENAI_MODEL_INFO = ModelInfo(
    vision=False,
    function_calling=True,
    json_output=True,
    family="unknown",
    structured_output=True,
    multiple_system_messages=True,
)


def _make_model_client(config: DemoConfig, hint: str) -> ChatCompletionClient:
    if config.mock_mode:
        return MockAutoGenModelClient(agent_hint=hint)
    kwargs: dict[str, object] = dict(config.chat_kwargs())
    if config.provider == "ollama":
        kwargs["model_info"] = _NON_OPENAI_MODEL_INFO
        return OpenAIChatCompletionClient(**kwargs)
    try:
        return OpenAIChatCompletionClient(**kwargs)
    except ValueError:
        # Custom non-OpenAI model names behind OPENAI_BASE_URL require explicit ModelInfo.
        kwargs["model_info"] = _NON_OPENAI_MODEL_INFO
        return OpenAIChatCompletionClient(**kwargs)


async def run_autogen_team(config: DemoConfig) -> None:
    selector_client = _make_model_client(config, "Selector")
    flight_client = _make_model_client(config, "FlightWeatherAgent")
    hotel_client = _make_model_client(config, "HotelActivityAgent")
    budget_client = _make_model_client(config, "BudgetCoordinatorAgent")

    flight_weather_agent = AssistantAgent(
        name="flight_weather_agent",
        description="FlightWeatherAgent: Finds round-trip flights and destination weather forecasts.",
        model_client=flight_client,
        tools=[search_flights, get_weather_forecast],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are FlightWeatherAgent. Use search_flights and get_weather_forecast, "
            "report the exact flight price and packing tips, and hand the floor back."
        ),
    )

    hotel_activity_agent = AssistantAgent(
        name="hotel_activity_agent",
        description="HotelActivityAgent: Finds hotels within budget and local cultural activities.",
        model_client=hotel_client,
        tools=[search_hotels, get_local_activities],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are HotelActivityAgent. Use search_hotels and get_local_activities, "
            "report the recommended hotel rate and activity cost, and hand the floor back."
        ),
    )

    budget_coordinator_agent = AssistantAgent(
        name="budget_coordinator_agent",
        description="BudgetCoordinatorAgent: Computes final budget, validates corporate policy, and ends the session.",
        model_client=budget_client,
        tools=[calculate_trip_budget, check_travel_policy],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are BudgetCoordinatorAgent. Wait until flight, hotel, and activity costs are "
            "available, then call calculate_trip_budget and check_travel_policy. Summarize the "
            "complete approved itinerary and end your final message with TERMINATE."
        ),
    )

    termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(15)
    team = SelectorGroupChat(
        participants=[flight_weather_agent, hotel_activity_agent, budget_coordinator_agent],
        model_client=selector_client,
        termination_condition=termination,
    )

    print("[AutoGen SelectorGroupChat] Starting 3-agent team...")
    try:
        await Console(team.run_stream(task=config.prompt))
    finally:
        if not config.mock_mode:
            for client in (selector_client, flight_client, hotel_client, budget_client):
                await client.close()


def main() -> None:
    config = load_demo_config(
        "07 - AutoGen Multi-Agent SelectorGroupChat (3 Agents)",
        DEFAULT_USER_PROMPT,
    )
    asyncio.run(run_autogen_team(config))


if __name__ == "__main__":
    main()

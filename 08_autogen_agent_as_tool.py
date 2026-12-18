"""08 - Multi-Agent System with AutoGen Agents as Tools (`AgentTool`).

Architecture:
- Uses `autogen-agentchat==0.7.5`'s native `AgentTool`.
- Per AutoGen's AgentTool specification, the orchestrator's `OpenAIChatCompletionClient`
  sets `parallel_tool_calls=False` so stateful sub-agents are invoked sequentially.
- All 3 `AssistantAgent`s use tools:
    1. flight_weather_agent     (tools: search_flights, get_weather_forecast)
       -> wrapped via `AgentTool(agent=flight_weather_agent, return_value_as_last_message=True)`
    2. hotel_activity_agent     (tools: search_hotels, get_local_activities)
       -> wrapped via `AgentTool(agent=hotel_activity_agent, return_value_as_last_message=True)`
    3. trip_orchestrator_agent  (tools: both AgentTools + calculate_trip_budget + check_travel_policy)
"""

from __future__ import annotations

import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.tools import AgentTool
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


def _make_model_client(
    config: DemoConfig,
    hint: str,
    *,
    parallel_tool_calls: bool = True,
) -> ChatCompletionClient:
    if config.mock_mode:
        return MockAutoGenModelClient(agent_hint=hint)
    kwargs: dict[str, object] = dict(config.chat_kwargs())
    if not parallel_tool_calls:
        kwargs["parallel_tool_calls"] = False
    if config.provider == "ollama":
        kwargs["model_info"] = _NON_OPENAI_MODEL_INFO
        return OpenAIChatCompletionClient(**kwargs)
    try:
        return OpenAIChatCompletionClient(**kwargs)
    except ValueError:
        kwargs["model_info"] = _NON_OPENAI_MODEL_INFO
        return OpenAIChatCompletionClient(**kwargs)


async def run_autogen_agent_tools(config: DemoConfig) -> None:
    flight_client = _make_model_client(config, "FlightWeatherAgent")
    hotel_client = _make_model_client(config, "HotelActivityAgent")
    orchestrator_client = _make_model_client(
        config, "TripOrchestratorAgent", parallel_tool_calls=False
    )

    flight_weather_agent = AssistantAgent(
        name="flight_weather_agent",
        description="Specialist agent for round-trip flight search and weather forecasts.",
        model_client=flight_client,
        tools=[search_flights, get_weather_forecast],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are FlightWeatherAgent. Always call search_flights and get_weather_forecast "
            "and return exact flight USD cost and weather tips."
        ),
    )

    hotel_activity_agent = AssistantAgent(
        name="hotel_activity_agent",
        description="Specialist agent for hotels within budget and local cultural activities.",
        model_client=hotel_client,
        tools=[search_hotels, get_local_activities],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are HotelActivityAgent. Always call search_hotels and get_local_activities "
            "and return exact nightly USD rate and activity cost."
        ),
    )

    # Wrap specialist agents as AutoGen AgentTools
    flight_weather_tool = AgentTool(
        agent=flight_weather_agent,
        return_value_as_last_message=True,
    )
    hotel_activity_tool = AgentTool(
        agent=hotel_activity_agent,
        return_value_as_last_message=True,
    )

    # Orchestrator MUST disable parallel_tool_calls when using AgentTool
    trip_orchestrator_agent = AssistantAgent(
        name="trip_orchestrator_agent",
        description="Master trip orchestrator coordinating specialist AgentTools and budget tools.",
        model_client=orchestrator_client,
        tools=[
            flight_weather_tool,
            hotel_activity_tool,
            calculate_trip_budget,
            check_travel_policy,
        ],
        reflect_on_tool_use=True,
        max_tool_iterations=10,
        system_message=(
            "You are TripOrchestratorAgent. Follow these steps sequentially:\n"
            "1. Call flight_weather_agent tool for flights and weather.\n"
            "2. Call hotel_activity_agent tool for hotels and activities.\n"
            "3. Call calculate_trip_budget and check_travel_policy with the retrieved prices.\n"
            "4. Present the final approved itinerary."
        ),
    )

    print("[AutoGen AgentTool] Running orchestrator with 2 AgentTools + budget/policy tools...")
    try:
        await Console(trip_orchestrator_agent.run_stream(task=config.prompt))
    finally:
        if not config.mock_mode:
            for client in (flight_client, hotel_client, orchestrator_client):
                await client.close()


def main() -> None:
    config = load_demo_config(
        "08 - AutoGen Master Agent with 2 AgentTools (3 Agents)",
        DEFAULT_USER_PROMPT,
    )
    asyncio.run(run_autogen_agent_tools(config))


if __name__ == "__main__":
    main()

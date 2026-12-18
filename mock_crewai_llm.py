"""Deterministic mock CrewAI BaseLLM for running CrewAI demos offline (--mock)."""

from __future__ import annotations

import json
import uuid
from typing import Any

from crewai import BaseLLM
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from pydantic import Field

from shared_tools import extract_budget_numbers, extract_city


class MockCrewLLM(BaseLLM):
    """CrewAI BaseLLM supporting native function calling for offline Crew.kickoff / Agent.kickoff."""

    model: str = Field(default="mock-crewai-gpt-4o-mini")
    role_hint: str = Field(default="Agent")

    def __init__(self, role_hint: str = "Agent", **kwargs: Any) -> None:
        kwargs.setdefault("model", "mock-crewai-gpt-4o-mini")
        super().__init__(role_hint=role_hint, **kwargs)

    def supports_function_calling(self) -> bool:
        return True

    def get_input_tokens_count(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[Any] | None = None,
    ) -> int:
        text = messages if isinstance(messages, str) else json.dumps(messages, default=str)
        return (len(text) + 3) // 4

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[Any] | None = None,
    ) -> str | Any:
        msg_list = [{"role": "user", "content": messages}] if isinstance(messages, str) else list(messages)

        called: set[str] = set()
        history_parts: list[str] = []
        for m in msg_list:
            if isinstance(m, dict):
                if m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            called.add(str(fn["name"]))
                if m.get("name"):
                    called.add(str(m["name"]))
                history_parts.append(str(m.get("content", "")))
            else:
                history_parts.append(str(m))

        history_text = "\n".join(history_parts)
        city = extract_city(history_text)
        nums = extract_budget_numbers(history_text)

        tool_names: list[str] = []
        for t in tools or []:
            if isinstance(t, dict) and "function" in t:
                tool_names.append(str(t["function"].get("name", "")))
            elif isinstance(t, dict) and "name" in t:
                tool_names.append(str(t["name"]))

        plan: list[tuple[str, dict[str, Any]]] = [
            (
                "consult_flight_weather_specialist",
                {"query": f"Find flights and weather forecast for {city} on 2026-06-15."},
            ),
            (
                "consult_hotel_activity_specialist",
                {"query": f"Find a hotel under $220/night and one cultural activity in {city}."},
            ),
            ("search_flights", {"destination": city, "departure_date": "2026-06-15"}),
            ("get_weather_forecast", {"city": city, "travel_date": "2026-06-15"}),
            ("search_hotels", {"city": city, "max_nightly_rate": 220.0}),
            ("get_local_activities", {"city": city, "interest": "culture"}),
            (
                "calculate_trip_budget",
                {
                    "flight_cost": nums["flight_cost"],
                    "hotel_nightly_rate": nums["hotel_rate"],
                    "nights": 3,
                    "activities_cost": nums["activity_cost"],
                },
            ),
            (
                "check_travel_policy",
                {"total_cost": nums["grand_total"], "destination": city, "trip_days": 3},
            ),
        ]

        for tool_name, args in plan:
            if tool_name in tool_names and tool_name not in called:
                return [
                    ChatCompletionMessageFunctionToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        type="function",
                        function=Function(name=tool_name, arguments=json.dumps(args)),
                    )
                ]

        role_name = getattr(from_agent, "role", self.role_hint).lower()
        if "flight" in role_name and "budget" not in role_name and "coordinator" not in role_name:
            return (
                f"Flight & Weather Report ({city}): Best option is ${nums['flight_cost']:.2f} round-trip; "
                "mild weather—bring a compact umbrella and breathable blazer."
            )
        if "hotel" in role_name and "budget" not in role_name and "coordinator" not in role_name:
            return (
                f"Hotel & Activity Report ({city}): Booked hotel at ${nums['hotel_rate']:.2f}/night "
                f"plus cultural activity (${nums['activity_cost']:.2f})."
            )
        return (
            f"Approved {city} Business Trip Plan:\n"
            f"- Flight: ${nums['flight_cost']:.2f} round-trip\n"
            f"- Hotel (3 nights): ${nums['hotel_rate']:.2f}/night (${nums['hotel_rate'] * 3:.2f})\n"
            f"- Activity: ${nums['activity_cost']:.2f}\n"
            f"- Grand Total (with 12% taxes/fees): ${nums['grand_total']:.2f}\n"
            f"- Travel Policy Status: APPROVED"
        )

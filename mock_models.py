"""Deterministic mock LLM adapters for running demos offline (--mock) through real frameworks.

These adapters plug directly into the real framework runtimes (LangChain/LangGraph,
OpenAI Agents SDK, and AutoGen) so tool schemas, tool execution, handoffs, AgentTool,
SelectorGroupChat, and StateGraph routing all execute end-to-end without an API key.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncGenerator, Callable, Mapping, Sequence

from agents.items import ModelResponse
from agents.models.interface import Model, ModelTracing
from agents.usage import Usage
from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    CreateResult,
    FunctionExecutionResultMessage,
    LLMMessage,
    ModelCapabilities,
    ModelInfo,
    RequestUsage,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from pydantic import Field

from shared_tools import extract_budget_numbers, extract_city


def _next_planned_tool_call(
    available_tool_names: list[str],
    already_called: set[str],
    history_text: str,
) -> tuple[str, dict[str, Any]] | None:
    """Return the next tool call (name, args) for any of the 3 showcase agents."""
    city = extract_city(history_text)
    nums = extract_budget_numbers(history_text)

    plan: list[tuple[str, dict[str, Any]]] = [
        ("lookup_traveler_profile", {"traveler_id": "EMP-1042"}),
        (
            "consult_flight_weather_agent",
            {"query": f"Find flight options and weather forecast for {city} on 2026-06-15."},
        ),
        (
            "flight_weather_agent",
            {"task": f"Find flight options and weather forecast for {city} on 2026-06-15."},
        ),
        (
            "consult_hotel_activity_agent",
            {"query": f"Find a hotel under $220/night and one cultural activity in {city}."},
        ),
        (
            "hotel_activity_agent",
            {"task": f"Find a hotel under $220/night and one cultural activity in {city}."},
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
        if tool_name in available_tool_names and tool_name not in already_called:
            return tool_name, args
    return None


def _build_summary_text(agent_hint: str, history_text: str) -> str:
    city = extract_city(history_text)
    nums = extract_budget_numbers(history_text)
    hint = agent_hint.lower()
    if "flight" in hint and "budget" not in hint and "orchestrat" not in hint and "coordinator" not in hint:
        return (
            f"Flight & Weather Summary for {city}: Best option is ${nums['flight_cost']:.2f} round-trip; "
            "mild weather expected—pack a light blazer and compact umbrella."
        )
    if "hotel" in hint and "budget" not in hint and "orchestrat" not in hint and "coordinator" not in hint:
        return (
            f"Hotel & Activity Summary for {city}: Recommended hotel at ${nums['hotel_rate']:.2f}/night "
            f"(under $220/night) plus a cultural activity (${nums['activity_cost']:.2f})."
        )
    return (
        f"Final {city} Business Trip Itinerary:\n"
        f"- Flight: Round-trip selected at ${nums['flight_cost']:.2f}\n"
        f"- Lodging (3 nights): ${nums['hotel_rate']:.2f}/night (${nums['hotel_rate'] * 3:.2f})\n"
        f"- Activity: Cultural excursion (${nums['activity_cost']:.2f})\n"
        f"- Grand Total (incl. 12% taxes/fees): ${nums['grand_total']:.2f}\n"
        f"- Corporate Policy Status: Verified via check_travel_policy."
    )


# ---------------------------------------------------------------------------
# 1. LangChain / LangGraph Mock ChatModel
# ---------------------------------------------------------------------------


class MockLangChainChatModel(BaseChatModel):
    """LangChain BaseChatModel emitting real AIMessage tool_calls for offline testing."""

    agent_name: str = Field(default="Agent")
    bound_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "mock-langchain-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> "MockLangChainChatModel":
        names: list[str] = []
        for t in tools:
            if hasattr(t, "name"):
                names.append(str(t.name))
            elif isinstance(t, dict) and "function" in t:
                names.append(str(t["function"].get("name", "")))
            elif callable(t):
                names.append(t.__name__)
        return MockLangChainChatModel(agent_name=self.agent_name, bound_tool_names=names)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        called: set[str] = set()
        history_parts: list[str] = []
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    called.add(str(tc.get("name", "")))
            if isinstance(msg, ToolMessage):
                history_parts.append(str(msg.content))
            else:
                history_parts.append(str(msg.content))
        history_text = "\n".join(history_parts)

        next_call = _next_planned_tool_call(self.bound_tool_names, called, history_text)
        if next_call is not None:
            tool_name, args = next_call
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": args,
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        text = _build_summary_text(self.agent_name, history_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# ---------------------------------------------------------------------------
# 2. OpenAI Agents SDK Mock Model
# ---------------------------------------------------------------------------


class MockOpenAIAgentsModel(Model):
    """OpenAI Agents SDK Model driving real Runner.run, handoffs, and .as_tool() offline."""

    def __init__(self, agent_name: str = "Agent") -> None:
        self.agent_name = agent_name

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[Any],
        model_settings: Any,
        tools: list[Any],
        output_schema: Any,
        handoffs: list[Any],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: Any,
    ) -> ModelResponse:
        items = input if isinstance(input, list) else [{"role": "user", "content": str(input)}]
        called: set[str] = set()
        history_parts: list[str] = []

        for item in items:
            if isinstance(item, dict):
                if item.get("type") == "function_call":
                    called.add(str(item.get("name", "")))
                if "output" in item:
                    history_parts.append(str(item["output"]))
                elif "content" in item:
                    history_parts.append(str(item["content"]))
            else:
                item_type = getattr(item, "type", "")
                if item_type == "function_call":
                    called.add(str(getattr(item, "name", "")))
                history_parts.append(str(item))

        history_text = "\n".join(history_parts)
        tool_names = [getattr(t, "name", "") for t in tools if getattr(t, "name", "")]

        next_call = _next_planned_tool_call(tool_names, called, history_text)
        if next_call is not None:
            tool_name, args = next_call
            if tool_name in {"consult_flight_weather_agent", "consult_hotel_activity_agent"}:
                args = {"input": args.get("query", history_text)}
            call_item = ResponseFunctionToolCall(
                id=f"fc_{uuid.uuid4().hex[:10]}",
                call_id=f"call_{uuid.uuid4().hex[:10]}",
                name=tool_name,
                arguments=json.dumps(args),
                type="function_call",
                status="completed",
            )
            return ModelResponse(
                output=[call_item],
                usage=Usage(requests=1, input_tokens=10, output_tokens=10, total_tokens=20),
                response_id=f"resp_{uuid.uuid4().hex[:10]}",
            )

        for h in handoffs:
            h_name = getattr(h, "tool_name", "")
            target_agent = getattr(h, "agent_name", "")
            if h_name and h_name not in called:
                if "flight" in target_agent.lower() and "search_flights" in called:
                    continue
                call_item = ResponseFunctionToolCall(
                    id=f"fc_{uuid.uuid4().hex[:10]}",
                    call_id=f"call_{uuid.uuid4().hex[:10]}",
                    name=h_name,
                    arguments="{}",
                    type="function_call",
                    status="completed",
                )
                return ModelResponse(
                    output=[call_item],
                    usage=Usage(requests=1, input_tokens=10, output_tokens=10, total_tokens=20),
                    response_id=f"resp_{uuid.uuid4().hex[:10]}",
                )

        summary = _build_summary_text(system_instructions or self.agent_name, history_text)
        msg = ResponseOutputMessage(
            id=f"msg_{uuid.uuid4().hex[:10]}",
            role="assistant",
            type="message",
            status="completed",
            content=[ResponseOutputText(type="output_text", text=summary, annotations=[])],
        )
        return ModelResponse(
            output=[msg],
            usage=Usage(requests=1, input_tokens=10, output_tokens=20, total_tokens=30),
            response_id=f"resp_{uuid.uuid4().hex[:10]}",
        )

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        raise NotImplementedError("Streaming is not required for these demos.")
        yield  # pragma: no cover


# ---------------------------------------------------------------------------
# 3. AutoGen ChatCompletionClient Mock
# ---------------------------------------------------------------------------


class MockAutoGenModelClient(ChatCompletionClient):
    """AutoGen ChatCompletionClient supporting tools, AgentTool, and SelectorGroupChat."""

    def __init__(self, agent_hint: str = "Agent") -> None:
        self._agent_hint = agent_hint
        self._usage = RequestUsage(prompt_tokens=0, completion_tokens=0)

    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(
            vision=False,
            function_calling=True,
            json_output=True,
            family="gpt-4o",
            structured_output=True,
            multiple_system_messages=True,
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(vision=False, function_calling=True, json_output=True)

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Any] = (),
        tool_choice: Any = "auto",
        json_output: Any = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: CancellationToken | None = None,
    ) -> CreateResult:
        history_parts: list[str] = []
        called: set[str] = set()
        system_text = ""

        for m in messages:
            content = getattr(m, "content", "")
            if m.__class__.__name__ == "SystemMessage":
                system_text += str(content) + "\n"
            elif isinstance(m, AssistantMessage) and isinstance(content, list):
                for fc in content:
                    if hasattr(fc, "name"):
                        called.add(str(fc.name))
            elif isinstance(m, FunctionExecutionResultMessage):
                for res in content:
                    history_parts.append(str(getattr(res, "content", res)))
                    if hasattr(res, "name") and res.name:
                        called.add(str(res.name))
            else:
                history_parts.append(str(content))

        history_text = "\n".join(history_parts)

        # Handle SelectorGroupChat speaker selection prompt (delivered in SystemMessage)
        if "You are in a role play game. The following roles are available:" in system_text:
            combined = system_text + "\n" + history_text
            if "Flight & Weather Summary" not in combined:
                next_speaker = "flight_weather_agent"
            elif "Hotel & Activity Summary" not in combined:
                next_speaker = "hotel_activity_agent"
            else:
                next_speaker = "budget_coordinator_agent"
            return CreateResult(
                finish_reason="stop",
                content=next_speaker,
                usage=RequestUsage(prompt_tokens=5, completion_tokens=2),
                cached=False,
            )

        tool_names: list[str] = []
        for t in tools:
            if isinstance(t, dict) and t.get("name"):
                tool_names.append(str(t["name"]))
            elif hasattr(t, "schema") and isinstance(t.schema, dict) and t.schema.get("name"):
                tool_names.append(str(t.schema["name"]))
            elif hasattr(t, "name"):
                tool_names.append(str(t.name))

        next_call = _next_planned_tool_call(tool_names, called, history_text)
        if next_call is not None:
            tool_name, args = next_call
            fc = FunctionCall(
                id=f"call_{uuid.uuid4().hex[:10]}",
                name=tool_name,
                arguments=json.dumps(args),
            )
            return CreateResult(
                finish_reason="function_calls",
                content=[fc],
                usage=RequestUsage(prompt_tokens=10, completion_tokens=10),
                cached=False,
            )

        summary = _build_summary_text(system_text or self._agent_hint, history_text)
        if "TERMINATE" in system_text:
            summary += "\n\nTERMINATE"

        return CreateResult(
            finish_reason="stop",
            content=summary,
            usage=RequestUsage(prompt_tokens=10, completion_tokens=20),
            cached=False,
        )

    async def create_stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        raise NotImplementedError
        yield  # pragma: no cover

    async def close(self) -> None:
        return None

    def actual_usage(self) -> RequestUsage:
        return self._usage

    def total_usage(self) -> RequestUsage:
        return self._usage

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = ()) -> int:
        return 100

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = ()) -> int:
        return 8000

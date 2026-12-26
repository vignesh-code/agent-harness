"""The vocabulary of the harness. Given: you do not need to change this file for lesson 1.

An Event is something that happened. An Action is something the harness should do next.
Neither one does any work: they are plain data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class InvalidTransitionError(Exception):
    """This event cannot happen in this state."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


# --- Events: facts about the outside world, passed to `apply` ---


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """The model answered. No tool calls means that `text` is its final answer."""

    text: str
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolCallOutput:
    """One tool call finished. One event per call, not one per batch."""

    call_id: str
    output: str


Event = ModelResponse | ToolCallOutput


# --- Actions: what `next_action` tells the runner to do ---


@dataclass(frozen=True, slots=True)
class ModelRequestAction:
    """Send these messages to the model. Each one has one of these shapes:

    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}, ...]}
    {"role": "tool", "call_id": str, "content": str}
    """

    messages: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ToolExecutionAction:
    """Run these calls. Only calls that have no result yet, in the order the model made them."""

    calls: tuple[ToolCall, ...]


@dataclass(frozen=True, slots=True)
class EndRunAction:
    """The run is over. `reason` is "completed" or "turn_limit"; `answer` is None for a turn limit."""

    reason: str
    answer: str | None


Action = ModelRequestAction | ToolExecutionAction | EndRunAction

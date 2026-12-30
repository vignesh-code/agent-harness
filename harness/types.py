"""The vocabulary of the harness. Given: you do not need to change this file for lesson 1.

An Event is something that happened. An Action is something the harness should do next.
Neither one does any work: they are plain data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class InvalidTransitionError(Exception):
    """This event cannot happen in this state."""


class OnUnknown(Enum):
    """What to do with a call that started but has no output. The tool's author chooses.

    REPEAT promises that running the same call twice has the same effect as running it once.
    """

    REPEAT = "REPEAT"
    NEVER_REPEAT = "NEVER_REPEAT"


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool the model asked for. Make one with `ToolCall.create`.

    The arguments are kept as JSON text because `frozen` does not protect the inside of a
    dict. Text cannot be edited, and it can always be saved.
    """

    id: str
    name: str
    arguments_json: str

    @classmethod
    def create(cls, id: str, name: str, arguments: dict[str, Any]) -> ToolCall:
        """Raises ValueError or TypeError if the arguments cannot be written as JSON."""
        return cls(id, name, json.dumps(arguments, allow_nan=False, ensure_ascii=False))

    def parse_arguments(self) -> dict[str, Any]:
        """A new dict on every call. Editing it changes only your copy, never the saved run.

        A method and not a property: `call.arguments["x"] = 1` would look like it edits the
        call, but the edit would be lost without an error.
        """
        arguments: dict[str, Any] = json.loads(self.arguments_json)
        return arguments


# --- Events: facts about the outside world, passed to `apply` ---


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """The model answered. No tool calls means that `text` is its final answer."""

    text: str
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    """One tool call started."""

    call_id: str


@dataclass(frozen=True, slots=True)
class ToolCallOutput:
    """One tool call finished. One event per call, not one per batch."""

    call_id: str
    output: str


Event = ModelResponse | ToolCallOutput | ToolCallStarted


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
"""Lesson 1: a run is data, and the agent loop is a function over that data.

You implement everything here. The tests use only the functions below, so the fields of
`RunState` are your design decision, and I will ask you to defend them.

Two rules for the whole file:

    1. No I/O, no clock, no randomness. Same input, same output.
    2. `apply` never changes the state it is given. It returns a new one.
"""

from __future__ import annotations

import json
import dataclasses
from dataclasses import dataclass
from typing import Any, assert_never

from .types import (
    Action,
    EndRunAction,
    Event,
    InvalidTransitionError,
    ModelRequestAction,
    ModelResponse,
    ToolCall,
    ToolCallOutput,
    ToolCallStarted,
    ToolExecutionAction,
)

# Change this when the saved format changes, so that old saves are recognized, not misread.
#
# 2: added "tool_call_started". In version 1, a call with no output may already have run. In
#    version 2, a call with no start event has certainly not run. Version 1 saves are refused,
#    because resuming one under the new meaning could repeat a side effect.
# 3: added "run_id", which idempotency keys are made from. It must stay the same after a restart,
#    so it is saved. Version 2 saves have no run id and are refused: inventing one on each load
#    would change the key, and a payment could be made twice.
FORMAT_VERSION = 3


@dataclass(frozen=True, slots=True)
class RunState:
    """Everything needed to continue this run in another process, and nothing else.

    `events` is the only record of what happened. Open tool calls, turns used and the
    message history are worked out from it, so a saved state cannot contradict itself.
    """

    run_id: str
    user_message: str
    max_turns: int
    events: tuple[Event, ...] = ()  # oldest first; `apply` adds to it, nothing is ever removed

    def __post_init__(self) -> None:
        # Here and not in `new_run`, so that a state loaded from disk is checked too.

        # Keys are made from it, so two runs without an id would share keys.
        if self.run_id is None or not self.run_id.strip():
            raise ValueError("run_id should not be empty")

        if self.max_turns < 1:
            raise ValueError(f"max_turns must be at least 1, not {self.max_turns}")


def new_run(user_message: str, *, run_id: str, max_turns: int = 10) -> RunState:
    """The state of a run that has not called the model yet. One turn is one model reply."""
    return RunState(user_message=user_message, run_id=run_id, max_turns=max_turns)


def next_action(state: RunState) -> Action:
    """Decide what to do next, from the state alone.

    The first line that applies wins:

    1. Some requested tool calls have no output yet: ToolExecutionAction, with only those calls.
    2. The model gave its final answer: EndRunAction("completed", answer).
    3. `max_turns` replies were used: EndRunAction("turn_limit", None).
    4. Otherwise: ModelRequestAction, with the whole history.

    The limit comes third because it only stops the next model call. Tools that were already
    requested still run, and an answer that arrived on the last turn still counts.
    """
    open_calls = _open_calls(state)
    if open_calls:
        return ToolExecutionAction(open_calls)

    last_response = _last_response(state)
    if last_response is not None and not last_response.tool_calls:
        return EndRunAction("completed", last_response.text)

    if _turns_used(state) >= state.max_turns:
        return EndRunAction("turn_limit", None)

    return ModelRequestAction(_build_messages(state))


def started_already(state: RunState, call: ToolCall) -> bool:
    """Whether an earlier attempt started this call. `call` must have no output yet.

    Only events after the last model response count: a provider may use the same call id again
    in a later turn, and an old start must not make a new call look interrupted.
    """
    for event in reversed(state.events):
        if isinstance(event, ModelResponse):
            return False
        if isinstance(event, ToolCallStarted) and event.call_id == call.id:
            return True
    return False


def idempotency_key(state: RunState, call: ToolCall) -> str:
    """A text that names this call, so that a service can recognize a repeat of it.

    The same call always gets the same key, even after a restart. Different calls get different
    keys. `call` must be from the last model response, because the turn is counted from `state`.
    """
    # JSON, because ids joined with a plain separator can be confused if they contain it.
    # Do not change this format while runs are paused: a repeated payment would get a new key.
    return json.dumps([state.run_id, _turns_used(state), call.id])


def _last_response(state: RunState) -> ModelResponse | None:
    return next((event for event in reversed(state.events) if isinstance(event, ModelResponse)), None)


def _turns_used(state: RunState) -> int:
    return sum(isinstance(event, ModelResponse) for event in state.events)


def _open_calls(state: RunState) -> tuple[ToolCall, ...]:
    """The last response's tool calls that have no output yet, in the order the model made them.

    Only outputs after that response count: a provider may use the same call id again in a
    later turn, and an old output must not hide a new call. A call that started but has no
    output is still open.
    """
    finished: set[str] = set()
    for event in reversed(state.events):
        match event:
            case ModelResponse(tool_calls=tool_calls):
                return tuple(call for call in tool_calls if call.id not in finished)
            case ToolCallOutput(call_id=call_id):
                finished.add(call_id)
            case ToolCallStarted():
                pass
            case _:
                assert_never(event)
    return ()


def _build_messages(state: RunState) -> list[dict[str, Any]]:
    """The history to send to the model. Every tool call in `state` must have its output.

    Outputs are sorted into call order. They finish in any order, and a history that changes
    between two identical runs is harder to test and to cache.
    """
    messages: list[dict[str, Any]] = [{"role": "user", "content": state.user_message}]
    for index, event in enumerate(state.events):
        if isinstance(event, ModelResponse):
            outputs = _outputs_of_turn(state.events, index)
            messages.append(
                {
                    "role": "assistant",
                    "content": event.text,
                    "tool_calls": [
                        {"id": call.id, "name": call.name, "arguments": call.parse_arguments()}
                        for call in event.tool_calls
                    ],
                }
            )
            messages.extend(
                {"role": "tool", "call_id": call.id, "content": outputs[call.id]} for call in event.tool_calls
                )
    return messages


def _outputs_of_turn(events: tuple[Event, ...], response_index: int) -> dict[str, str]:
    """Tool outputs by call id, from the response at `response_index` up to the next response."""
    outputs: dict[str, str] = {}
    for event in events[response_index + 1 :]:
        match event:
            case ModelResponse():
                break
            case ToolCallOutput(call_id=call_id, output=output):
                outputs[call_id] = output
            case ToolCallStarted():
                pass
            case _:
                assert_never(event)
    return outputs


def apply(state: RunState, event: Event) -> RunState:
    """Return the state after `event`. The given state is not changed.

    Raises InvalidTransitionError if the event cannot happen in this state:

    - any event, once the run is over
    - a tool start or output for a call that is not open: never requested, or already answered
    - a model response while tool calls are open, or one that uses a call id twice

    A call may start more than once: a resumed run may repeat a call whose output was lost.

    A rejected event means a bug in the runner or bad provider data. It is never recorded,
    because a wrong history would be saved, reloaded and sent to the model from then on.
    """
    _check_possible(state, event)
    return dataclasses.replace(state, events=(*state.events, event))


def _check_possible(state: RunState, event: Event) -> None:
    action = next_action(state)
    if isinstance(action, EndRunAction):
        raise InvalidTransitionError(f"{type(event).__name__} after the run ended ({action.reason})")

    open_ids = [call.id for call in _open_calls(state)]
    match event:
        case ToolCallOutput(call_id=call_id) | ToolCallStarted(call_id=call_id):
            if call_id not in open_ids:
                raise InvalidTransitionError(
                    f"{type(event).__name__} for call {call_id!r}, which is not open; open calls: {open_ids}"
                )
        case ModelResponse(tool_calls=tool_calls):
            if open_ids:
                raise InvalidTransitionError(f"model response while tool calls are open: {open_ids}")
            ids = [call.id for call in tool_calls]
            if len(set(ids)) < len(ids):
                raise InvalidTransitionError(f"model response uses a call id more than once: {ids}")
        case _:
            assert_never(event)


def to_json(state: RunState) -> str:
    """The state as JSON. Each event carries a "type", because JSON does not keep Python classes."""
    return json.dumps(
        {
            "version": FORMAT_VERSION,
            "user_message": state.user_message,
            "run_id": state.run_id,
            "max_turns": state.max_turns,
            "events": [_event_to_dict(event) for event in state.events],
        },
        allow_nan=False,  # NaN and Infinity are not valid JSON, though Python writes them by default
    )


def from_json(text: str) -> RunState:
    """The inverse of `to_json`: from_json(to_json(s)) behaves exactly like s.

    The events are replayed through `apply`, so a history that could not have happened is
    rejected with InvalidTransitionError instead of being resumed.
    """
    data = json.loads(text)
    if data["version"] != FORMAT_VERSION:
        raise ValueError(f"cannot read state format version {data['version']!r}, only {FORMAT_VERSION}")

    state = new_run(data["user_message"], run_id=data["run_id"], max_turns=data["max_turns"])
    for event in data["events"]:
        state = apply(state, _event_from_dict(event))
    return state


def _event_to_dict(event: Event) -> dict[str, Any]:
    match event:
        case ModelResponse():
            calls = [
                {"id": call.id, "name": call.name, "arguments": call.parse_arguments()} for call in event.tool_calls
            ]
            return {"type": "model_response", "text": event.text, "tool_calls": calls}
        case ToolCallOutput():
            return {"type": "tool_call_output", **dataclasses.asdict(event)}
        case ToolCallStarted():
            return {"type": "tool_call_started", **dataclasses.asdict(event)}
        case _:
            assert_never(event)


def _event_from_dict(data: dict[str, Any]) -> Event:
    match data["type"]:
        case "model_response":
            calls = tuple(
                ToolCall.create(id=call["id"], name=call["name"], arguments=call["arguments"])
                for call in data["tool_calls"]
            )
            return ModelResponse(text=data["text"], tool_calls=calls)
        case "tool_call_output":
            return ToolCallOutput(call_id=data["call_id"], output=data["output"])
        case "tool_call_started":
            return ToolCallStarted(call_id=data["call_id"])
        case unknown:
            raise ValueError(f"unknown event type {unknown!r}")

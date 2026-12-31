"""Lesson 1. Run with: uv run pytest -x"""

from __future__ import annotations

import asyncio
import json

import pytest

from harness.runner import run
from harness.state import apply, from_json, new_run, next_action, to_json
from harness.types import (
    EndRunAction,
    InvalidTransitionError,
    ModelRequestAction,
    ModelResponse,
    OnUnknown,
    ToolCall,
    ToolCallOutput,
    ToolCallStarted,
    ToolExecutionAction,
)

A = ToolCall.create("a", "search", {"q": "カメラ"})
B = ToolCall.create("b", "search", {"q": "レンズ"})


# --- Decisions ---


def test_a_new_run_calls_the_model():
    assert next_action(new_run("hi", run_id="run-1")) == ModelRequestAction([{"role": "user", "content": "hi"}])


def test_a_reply_without_tool_calls_finishes_the_run():
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("hello"))
    assert next_action(state) == EndRunAction("completed", "hello")


def test_only_calls_without_a_result_are_run():
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (A, B)))
    assert next_action(state) == ToolExecutionAction((A, B))
    state = apply(state, ToolCallOutput("a", "1"))
    assert next_action(state) == ToolExecutionAction((B,))


def test_results_go_to_the_model_in_call_order_not_in_finishing_order():
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("looking", (A, B)))
    state = apply(state, ToolCallOutput("b", "2"))
    state = apply(state, ToolCallOutput("a", "1"))
    assert next_action(state) == ModelRequestAction(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "looking",
                "tool_calls": [
                    {"id": "a", "name": "search", "arguments": {"q": "カメラ"}},
                    {"id": "b", "name": "search", "arguments": {"q": "レンズ"}},
                ],
            },
            {"role": "tool", "call_id": "a", "content": "1"},
            {"role": "tool", "call_id": "b", "content": "2"},
        ]
    )


def test_the_turn_limit_stops_the_next_model_call():
    state = apply(new_run("hi", run_id="run-1", max_turns=1), ModelResponse("", (A,)))
    assert next_action(state) == ToolExecutionAction((A,))
    assert next_action(apply(state, ToolCallOutput("a", "1"))) == EndRunAction("turn_limit", None)


def test_an_answer_on_the_last_turn_counts():
    state = apply(new_run("hi", run_id="run-1", max_turns=1), ModelResponse("hello"))
    assert next_action(state) == EndRunAction("completed", "hello")


# --- Tool starts ---


def test_a_started_call_stays_open_until_it_has_an_output():
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (A, B)))
    state = apply(state, ToolCallStarted("a"))
    assert next_action(state) == ToolExecutionAction((A, B))
    state = apply(state, ToolCallStarted("a"))  # repeated after a restart
    state = apply(state, ToolCallOutput("a", "1"))
    assert next_action(state) == ToolExecutionAction((B,))


def test_a_reused_call_id_keeps_the_output_of_its_own_turn():
    state = new_run("hi", run_id="run-1")
    for output in ["first", "second"]:
        for event in [ModelResponse("", (A,)), ToolCallStarted("a"), ToolCallOutput("a", output)]:
            state = apply(state, event)
    messages = next_action(state).messages
    assert [m["content"] for m in messages if m["role"] == "tool"] == ["first", "second"]


# --- Impossible events ---


@pytest.mark.parametrize(
    ("before", "event"),
    [
        ([], ToolCallOutput("a", "1")),
        ([ModelResponse("", (A,))], ToolCallOutput("nope", "1")),
        ([ModelResponse("", (A, B)), ToolCallOutput("a", "1")], ToolCallOutput("a", "again")),
        ([ModelResponse("", (A,))], ModelResponse("too early")),
        ([ModelResponse("done")], ModelResponse("done again")),
        ([ModelResponse("done")], ToolCallOutput("a", "late")),
        ([], ModelResponse("", (A, A))),
        ([], ToolCallStarted("a")),
        ([ModelResponse("", (A, B)), ToolCallOutput("a", "1")], ToolCallStarted("a")),
        ([ModelResponse("", (A,)), ToolCallStarted("a")], ModelResponse("too early")),
    ],
    ids=["tool_never_asked", "unknown_id", "duplicate", "model_while_tools_open", "after_end", "tool_after_end", "same_id_twice", "start_never_asked", "start_after_output", "model_while_tool_started"],
)
def test_impossible_events_are_rejected(before, event):
    state = new_run("hi", run_id="run-1")
    for earlier in before:
        state = apply(state, earlier)
    with pytest.raises(InvalidTransitionError):
        apply(state, event)


# --- State is a value ---


def test_apply_does_not_change_the_old_state():
    old = apply(new_run("hi", run_id="run-1"), ModelResponse("", (A, B)))
    saved = to_json(old)
    apply(old, ToolCallOutput("a", "1"))
    assert to_json(old) == saved
    assert next_action(old) == ToolExecutionAction((A, B))


def test_every_state_survives_json():
    state = new_run("hi", run_id="run-1", max_turns=3)
    events = [
        ModelResponse("", (A, B)),
        ToolCallStarted("b"),
        ToolCallOutput("b", "2"),
        ToolCallStarted("a"),
        ToolCallOutput("a", "1"),
        ModelResponse("done"),
    ]
    for event in [None, *events]:
        if event is not None:
            state = apply(state, event)
        json.loads(to_json(state))  # real JSON, not a pickle or a repr
        assert from_json(to_json(state)) == state
        assert next_action(from_json(to_json(state))) == next_action(state)


def test_a_save_from_before_tool_starts_were_recorded_is_refused():
    old = json.loads(to_json(new_run("hi", run_id="run-1"))) | {"version": 1}
    with pytest.raises(ValueError, match="version 1"):
        from_json(json.dumps(old))


def test_an_empty_run_id_is_refused():
    with pytest.raises(ValueError, match="run_id"):
        new_run("hi", run_id="")


# --- Crash and resume ---


class Crash(BaseException):
    """The process died. Not an Exception, so `except Exception` cannot hide it."""


class World:
    """A model, a tool and a disk. `crash_at` kills the process right after that save."""

    def __init__(self, crash_at: int | None = None) -> None:
        self.disk: str | None = None
        self.saves = 0
        self.crash_at = crash_at
        self.model_calls = 0
        self.tool_runs: list[str] = []

    async def call_model(self, messages):
        self.model_calls += 1
        # Like a real model: stateless. It knows only what it is sent.
        results = [m["content"] for m in messages if m["role"] == "tool"]
        if len(results) == 0:
            return ModelResponse("", (A, B))
        if len(results) == 2:
            return ModelResponse("", (ToolCall.create("c", "search", {"q": "three"}),))
        return ModelResponse(" ".join(results))

    async def run_tool(self, call, key):
        self.tool_runs.append(call.id)
        return f"result-{call.id}"

    def save(self, state):
        self.disk = to_json(state)
        self.saves += 1
        if self.saves == self.crash_at:
            raise Crash

    def go(self, state):
        process = run(
            state,
            call_model=self.call_model,
            run_tool=self.run_tool,
            save=self.save,
            policy_of=lambda tool_name: OnUnknown.REPEAT,
        )
        return asyncio.run(process)


EXPECTED = EndRunAction("completed", "result-a result-b result-c")


def test_an_uninterrupted_run():
    world = World()
    assert world.go(new_run("hi", run_id="run-1")) == EXPECTED
    assert world.saves == 9  # 3 model replies + 3 tool starts + 3 tool outputs


@pytest.mark.parametrize("crash_at", range(1, 10))
def test_a_crash_after_any_save_loses_and_repeats_nothing(crash_at):
    world = World(crash_at)
    with pytest.raises(Crash):
        world.go(new_run("hi", run_id="run-1"))
    # A new process: all it has is what was on the disk.
    assert world.go(from_json(world.disk)) == EXPECTED
    assert world.model_calls == 3
    assert sorted(world.tool_runs) == ["a", "b", "c"]  # in any order, because tools run at the same time


def test_a_restart_does_not_reset_the_turn_limit():
    world = World(crash_at=1)
    with pytest.raises(Crash):
        world.go(new_run("hi", run_id="run-1", max_turns=2))
    assert world.go(from_json(world.disk)) == EndRunAction("turn_limit", None)
    assert world.model_calls == 2

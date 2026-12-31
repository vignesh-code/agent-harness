"""Nothing outside the state can change the tool arguments stored in it."""

from __future__ import annotations

import asyncio
import json
from datetime import date

import pytest

from harness.runner import run
from harness.state import apply, from_json, new_run, next_action, to_json
from harness.types import EndRunAction, ModelResponse, ToolCall, OnUnknown


def saved_arguments(text):
    return json.loads(text)["events"][0]["tool_calls"][0]["arguments"]


def test_a_tool_that_edits_its_arguments_does_not_change_the_saved_run():
    replies = iter([ModelResponse("", (ToolCall.create("a", "pay", {"invoice": {"when": "2026-12-28"}}),)), ModelResponse("done")])
    disk = []

    async def call_model(messages):
        return next(replies)

    async def pay(call, key):
        invoice = call.parse_arguments()["invoice"]  # nested, so that a shallow copy is not enough
        invoice["when"] = date.fromisoformat(invoice["when"])
        return "paid"

    process = run(
        new_run("hi", run_id="run-1"),
        call_model=call_model,
        run_tool=pay,
        save=lambda state: disk.append(to_json(state)),
        policy_of=lambda tool_name: OnUnknown.NEVER_REPEAT,
    )
    assert asyncio.run(process) == EndRunAction("completed", "done")
    assert saved_arguments(disk[-1]) == {"invoice": {"when": "2026-12-28"}}
    assert json.loads(disk[-1])["events"][2]["output"] == "paid"  # `run` hides a crash in the tool


def test_editing_the_original_dict_later_does_not_change_the_state():
    arguments = {"amount": 100}
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (ToolCall.create("a", "pay", arguments),)))
    arguments["amount"] = 0
    assert next_action(state).calls[0].parse_arguments() == {"amount": 100}


def test_editing_the_arguments_in_place_is_an_error():
    call = ToolCall.create("a", "pay", {"amount": 5000})
    with pytest.raises((TypeError, AttributeError)):
        call.arguments["amount"] = 100


@pytest.mark.parametrize("value", [float("nan"), float("inf"), date(2026, 12, 28)], ids=["nan", "infinity", "date"])
def test_arguments_that_cannot_be_saved_are_rejected_at_creation(value):
    with pytest.raises((TypeError, ValueError)):
        ToolCall.create("a", "pay", {"x": value})


def test_a_loaded_state_equals_the_saved_one():
    call = ToolCall.create("a", "search", {"q": "カメラ", "range": (1, 2), 3: "int key"})
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (call,)))
    assert from_json(to_json(state)) == state

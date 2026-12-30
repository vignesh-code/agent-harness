"""What `run` does when something around it fails."""

from __future__ import annotations

import pytest

from harness.runner import run
from harness.state import new_run, next_action
from harness.types import EndRunAction, ModelResponse, ToolCall, ToolExecutionAction, OnUnknown

A = ToolCall.create("a", "search", {})
B = ToolCall.create("b", "search", {})


def scripted(*responses):
    """A model that gives these responses in order and records what it was sent."""
    replies = iter(responses)
    sent = []

    def call_model(messages):
        sent.append(messages)
        return next(replies)

    return call_model, sent


def broken(call, key):
    raise RuntimeError("password=hunter2")


@pytest.mark.parametrize("bad_tool", [broken, lambda call, key: None], ids=["raises", "returns_none"])
def test_a_failing_tool_is_reported_to_the_model_and_the_next_one_still_runs(bad_tool):
    call_model, sent = scripted(ModelResponse("", (A, B)), ModelResponse("done"))
    result = run(
        new_run("hi", run_id="run-1"),
        call_model=call_model,
        run_tool=lambda call, key: bad_tool(call, key) if call.id == "a" else "ok",
        save=lambda state: None,
        policy_of=lambda tool_name: OnUnknown.REPEAT,
    )
    assert result == EndRunAction("completed", "done")
    outputs = [message["content"] for message in sent[1] if message["role"] == "tool"]
    assert outputs == ["ERROR: search failed because of an internal error", "ok"]


def test_a_model_failure_reaches_the_caller_and_the_saved_state_can_resume():
    call_model, _ = scripted(ModelResponse("", (A,)))
    saved = []

    def fails_the_second_time(messages):
        if saved:
            raise ConnectionError("provider down")
        return call_model(messages)

    with pytest.raises(ConnectionError):
        run(
            new_run("hi", run_id="run-1"),
            call_model=fails_the_second_time,
            run_tool=lambda call, key: "ok",
            save=saved.append,
            policy_of=lambda tool_name: OnUnknown.REPEAT,
        )
    resumed, _ = scripted(ModelResponse("done"))
    result = run(
        saved[-1],
        call_model=resumed,
        run_tool=broken,
        save=saved.append,
        policy_of=lambda tool_name: OnUnknown.REPEAT
    )
    assert result == EndRunAction("completed", "done")


def test_ctrl_c_in_a_tool_stops_the_run_and_records_no_output():
    call_model, _ = scripted(ModelResponse("", (A,)))
    saved = []

    def interrupted(call, key):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(
            new_run("hi", run_id="run-1"),
            call_model=call_model,
            run_tool=interrupted,
            save=saved.append,
            policy_of=lambda tool_name: OnUnknown.REPEAT
        )
    assert next_action(saved[-1]) == ToolExecutionAction((A,))

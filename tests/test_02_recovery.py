"""What happens to a tool call that started but has no output, because the process died."""

from __future__ import annotations

from enum import Enum, auto

import pytest

from harness.recovery import recover
from harness.runner import run
from harness.state import apply, from_json, new_run, started_already, to_json
from harness.types import ModelResponse, OnUnknown, ToolCall, ToolCallOutput, ToolCallStarted

CALL = ToolCall.create("a", "send_email", {"to": "x"})

TOOL_OUTPUT = "ok"
RESULT_UNKNOWN = "may or may not"  # the part of the message that the model must not miss


# --- The decision: `recover` ---


def test_repeat_runs_the_same_call_again():
    assert recover(OnUnknown.REPEAT, CALL) == CALL


def test_never_repeat_records_an_output_instead():
    result = recover(OnUnknown.NEVER_REPEAT, CALL)
    assert isinstance(result, ToolCallOutput)
    assert result.call_id == CALL.id
    assert CALL.name in result.output
    assert RESULT_UNKNOWN in result.output
    assert "failed" not in result.output  # we do not know that it did


# --- The question before it: `started_already` ---


def test_a_start_in_an_earlier_turn_does_not_count():
    # A provider may use the same call id again in a later turn.
    state = new_run("hi", run_id="run-1")
    for event in (
        ModelResponse("", (CALL,)),
        ToolCallStarted(CALL.id),
        ToolCallOutput(CALL.id, TOOL_OUTPUT),
        ModelResponse("", (CALL,)),
    ):
        state = apply(state, event)

    assert not started_already(state, CALL)
    assert started_already(apply(state, ToolCallStarted(CALL.id)), CALL)


# --- Both together: crash and restart ---


class Crash(BaseException):
    """The process died. Not an Exception, so `except Exception` cannot hide it."""


class CrashPoint(Enum):
    """Where the first process dies, in the order that `run` reaches these points."""

    BEFORE_START_IS_SAVED = auto()  # the disk has the request only
    AFTER_START_IS_SAVED = auto()  # the disk has "started", the tool has not run
    WHILE_RUNNING = auto()  # the disk has "started", the tool took effect, its output is lost


class World:
    """A model that asks for one tool call, the tool, and a disk that survives a crash.

    tool_runs    how many times the tool took effect, over all processes
    told         the tool output that the model received, or None
    """

    def __init__(self, tool, policy, *, crash_at=None):
        self.tool_runs = 0
        self.told = None
        self._tool = tool
        self._policy = policy
        self._crash_at = crash_at
        self._disk = to_json(new_run("hi", run_id="run-1"))

    def start_process(self):
        """Load the disk and run until the end, or until the crash."""
        run(
            from_json(self._disk),
            call_model=self._call_model,
            run_tool=self._run_tool,
            save=self._save,
            policy_of=lambda tool_name: self._policy,
        )

    def start_process_and_crash(self):
        with pytest.raises(Crash):
            self.start_process()

    def _call_model(self, messages):
        outputs = [message["content"] for message in messages if message["role"] == "tool"]
        if not outputs:
            return ModelResponse("", (ToolCall.create("a", self._tool, {}),))
        self.told = outputs[0]
        return ModelResponse("done")

    def _run_tool(self, call):
        self.tool_runs += 1
        self._crash_if_at(CrashPoint.WHILE_RUNNING)
        return TOOL_OUTPUT

    def _save(self, state):
        self._disk = to_json(state)
        match state.events[-1]:
            case ModelResponse():
                self._crash_if_at(CrashPoint.BEFORE_START_IS_SAVED)
            case ToolCallStarted():
                self._crash_if_at(CrashPoint.AFTER_START_IS_SAVED)

    def _crash_if_at(self, point):
        if self._crash_at is point:
            self._crash_at = None  # only once, so that the restarted process is healthy
            raise Crash


def test_an_email_is_sent_normally_when_nothing_crashes():
    # Fails if `run` saves "started" before it checks for it: every new email would then look
    # like an interrupted one, and would never be sent. REPEAT would hide that mistake.
    world = World("send_email", OnUnknown.NEVER_REPEAT)

    world.start_process()

    assert world.tool_runs == 1
    assert world.told == TOOL_OUTPUT


def test_two_emails_in_one_reply_are_both_sent():
    # Email "a" has started. That must not make email "b" look started too.
    sent = []

    def call_model(messages):
        outputs = [message["content"] for message in messages if message["role"] == "tool"]
        if not outputs:
            return ModelResponse(
                "",
                (
                    ToolCall.create("a", "send_email", {}),
                    ToolCall.create("b", "send_email", {}),
                ),
            )
        return ModelResponse("done")

    def run_tool(call: ToolCall):
        sent.append(call.id)
        return TOOL_OUTPUT

    run(
        new_run("hi", run_id="run-1"),
        call_model=call_model,
        run_tool=run_tool,
        save=lambda state: None,  # nothing crashes, so nobody reads the disk
        policy_of=lambda tool_name: OnUnknown.NEVER_REPEAT,
    )

    assert sorted(sent) == ["a", "b"]


def test_an_email_whose_start_was_not_saved_is_sent():
    world = World("send_email", OnUnknown.NEVER_REPEAT, crash_at=CrashPoint.BEFORE_START_IS_SAVED)

    world.start_process_and_crash()
    assert world.tool_runs == 0

    # No "started" on the disk proves that the email was not sent, so sending it is safe.
    world.start_process()
    assert world.tool_runs == 1
    assert world.told == TOOL_OUTPUT


def test_an_email_that_started_but_was_not_sent_is_reported_as_unknown():
    world = World("send_email", OnUnknown.NEVER_REPEAT, crash_at=CrashPoint.AFTER_START_IS_SAVED)

    world.start_process_and_crash()
    assert world.tool_runs == 0

    # We know that the email was not sent, but the new process cannot. It finds "started" with no
    # output, exactly as after a crash while sending, so "unknown" is the only honest answer.
    world.start_process()
    assert world.tool_runs == 0
    assert RESULT_UNKNOWN in world.told


def test_an_email_that_crashed_while_sending_is_not_sent_again():
    world = World("send_email", OnUnknown.NEVER_REPEAT, crash_at=CrashPoint.WHILE_RUNNING)

    world.start_process_and_crash()
    assert world.tool_runs == 1

    world.start_process()
    assert world.tool_runs == 1
    assert RESULT_UNKNOWN in world.told


def test_a_search_that_crashed_is_run_again():
    world = World("search", OnUnknown.REPEAT, crash_at=CrashPoint.WHILE_RUNNING)

    world.start_process_and_crash()
    assert world.tool_runs == 1

    world.start_process()
    assert world.tool_runs == 2
    assert world.told == TOOL_OUTPUT

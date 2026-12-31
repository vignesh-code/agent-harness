"""What happens to a tool call that started but has no output, because the process died."""

from __future__ import annotations

import asyncio
from enum import Enum, auto

import pytest

from harness.recovery import recover
from harness.runner import run
from harness.state import apply, from_json, idempotency_key, new_run, started_already, to_json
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
    keys         the key that the tool got each time it ran, oldest first
    told         the tool output that the model received, or None
    """

    def __init__(self, tool, policy, *, crash_at=None):
        self.tool_runs = 0
        self.keys = []
        self.told = None
        self._tool = tool
        self._policy = policy
        self._crash_at = crash_at
        self._disk = to_json(new_run("hi", run_id="run-1"))

    def start_process(self):
        """Load the disk and run until the end, or until the crash."""
        process = run(
            from_json(self._disk),
            call_model=self._call_model,
            run_tool=self._run_tool,
            save=self._save,
            policy_of=lambda tool_name: self._policy,
        )
        asyncio.run(process)

    def start_process_and_crash(self):
        with pytest.raises(Crash):
            self.start_process()

    async def _call_model(self, messages):
        outputs = [message["content"] for message in messages if message["role"] == "tool"]
        if not outputs:
            return ModelResponse("", (ToolCall.create("a", self._tool, {}),))
        self.told = outputs[0]
        return ModelResponse("done")

    async def _run_tool(self, call, key):
        self.tool_runs += 1
        self.keys.append(key)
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

    async def call_model(messages):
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

    async def run_tool(call, key):
        sent.append(call.id)
        return TOOL_OUTPUT

    process = run(
        new_run("hi", run_id="run-1"),
        call_model=call_model,
        run_tool=run_tool,
        save=lambda state: None,  # nothing crashes, so nobody reads the disk
        policy_of=lambda tool_name: OnUnknown.NEVER_REPEAT,
    )
    asyncio.run(process)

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


def test_a_payment_that_crashed_is_repeated_with_the_same_key():
    world = World("pay", OnUnknown.REPEAT, crash_at=CrashPoint.WHILE_RUNNING)

    world.start_process_and_crash()
    world.start_process()

    first, second = world.keys  # fails unless the tool ran exactly twice
    assert first == second == '["run-1", 1, "a"]'


# --- The key: `idempotency_key` ---


def test_the_key_is_the_same_after_a_restart():
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (CALL,)))

    loaded = from_json(to_json(state))

    assert idempotency_key(loaded, CALL) == idempotency_key(state, CALL)


def test_the_key_is_the_same_after_the_tool_started():
    requested = apply(new_run("hi", run_id="run-1"), ModelResponse("", (CALL,)))

    started = apply(requested, ToolCallStarted(CALL.id))

    assert idempotency_key(started, CALL) == idempotency_key(requested, CALL)


def test_the_key_is_different_for_two_calls_in_one_reply():
    # Only the ids differ, so only the id can make the keys different.
    first = ToolCall.create("a", "roll_dice", {})
    second = ToolCall.create("b", "roll_dice", {})

    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (first, second)))

    assert idempotency_key(state, first) != idempotency_key(state, second)


def test_the_key_is_different_for_the_same_call_id_in_a_later_turn():
    first_turn = apply(new_run("hi", run_id="run-1"), ModelResponse("", (CALL,)))

    answered = apply(first_turn, ToolCallOutput(CALL.id, TOOL_OUTPUT))
    second_turn = apply(answered, ModelResponse("", (CALL,)))

    assert idempotency_key(second_turn, CALL) != idempotency_key(first_turn, CALL)


def test_the_key_is_different_for_the_same_call_id_in_another_run():
    first_run = apply(new_run("hi", run_id="run-1"), ModelResponse("", (CALL,)))
    second_run = apply(new_run("hi", run_id="run-2"), ModelResponse("", (CALL,)))

    assert idempotency_key(second_run, CALL) != idempotency_key(first_run, CALL)


@pytest.mark.parametrize(
    ("run_id", "call_id", "other_run_id", "other_call_id"),
    [
        ("r1", "a", "r", "1a"),  # both "r11a" with nothing between the parts
        ("r:1", "a", "r", "1:a"),  # both "r:1:1:a" with ":" between the parts
    ],
)
def test_ids_that_look_alike_when_joined_get_different_keys(run_id, call_id, other_run_id, other_call_id):

    def key_for(run_id, call_id):
        call = ToolCall.create(call_id, "send_email", {})
        state = apply(new_run("hi", run_id=run_id), ModelResponse("", (call,)))
        return idempotency_key(state, call)

    assert key_for(run_id, call_id) != key_for(other_run_id, other_call_id)


def test_the_key_format_does_not_change():
    # A paused run must get the same key after an update of our code, or it could pay twice.
    state = apply(new_run("hi", run_id="run-1"), ModelResponse("", (CALL,)))

    assert idempotency_key(state, CALL) == '["run-1", 1, "a"]'

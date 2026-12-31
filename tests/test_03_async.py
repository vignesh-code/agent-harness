"""Tools from one reply run at the same time, and no output is lost."""

from __future__ import annotations

import asyncio
import time

import pytest

from harness.runner import run
from harness.state import from_json, new_run, to_json
from harness.types import ModelResponse, OnUnknown, ToolCall, ToolCallOutput

CALLS = tuple(ToolCall.create(id, "search", {}) for id in ("a", "b", "c"))


class Crash(BaseException):
    """The process died. Not an Exception, so `except Exception` cannot hide it."""


class World:
    """A model that asks for searches "a", "b" and "c" in one reply, and a disk.

    Each test gives its own tool: an async function that gets the call id.
    `options` go to `run`. If the tool raises Crash, the process can do nothing more.

    ran     the call ids, in the order that they started, over all processes
    told    the outputs that the model received
    """

    def __init__(self, tool, policy=OnUnknown.REPEAT, **options):
        self.ran = []
        self.told = None
        self._tool = tool
        self._policy = policy
        self._options = options
        self._dead = False
        self._disk = to_json(new_run("hi", run_id="run-1"))

    def saved_outputs(self):
        """The call ids that have an output on the disk."""
        return {event.call_id for event in from_json(self._disk).events if isinstance(event, ToolCallOutput)}

    def start_process(self):
        self._dead = False
        process = run(
            from_json(self._disk),
            call_model=self._call_model,
            run_tool=self._run_tool,
            save=self._save,
            policy_of=lambda tool_name: self._policy,
            **self._options,
        )
        # A tool that waits for something that never happens fails the test instead of hanging.
        asyncio.run(asyncio.wait_for(process, timeout=1))

    async def _call_model(self, messages):
        outputs = [message["content"] for message in messages if message["role"] == "tool"]
        if not outputs:
            return ModelResponse("", CALLS)
        self.told = outputs
        return ModelResponse("done")

    async def _run_tool(self, call, key):
        self._stop_if_dead()
        self.ran.append(call.id)
        try:
            await self._tool(call.id)
        except Crash:
            self._dead = True
            raise
        return f"result-{call.id}"

    def _save(self, state):
        self._stop_if_dead()
        self._disk = to_json(state)

    def _stop_if_dead(self):
        if self._dead:
            raise Crash


async def until(condition):
    while not condition():
        await asyncio.sleep(0.001)


def test_tools_in_one_reply_run_at_the_same_time():
    async def wait_for_all_three(call_id):
        await until(lambda: len(world.ran) == 3)

    world = World(wait_for_all_three)
    world.start_process()

    assert world.told == ["result-a", "result-b", "result-c"]


def test_an_output_is_saved_as_soon_as_its_tool_finishes():
    async def a_waits_for_c(call_id):
        if call_id == "a":
            await until(lambda: "c" in world.saved_outputs())

    world = World(a_waits_for_c)
    world.start_process()

    assert world.told == ["result-a", "result-b", "result-c"]


def test_no_output_is_lost_when_tools_finish_in_another_order():
    seconds = {"a": 0.03, "b": 0.02, "c": 0.01}

    async def last_one_is_fastest(call_id):
        await asyncio.sleep(seconds[call_id])

    world = World(last_one_is_fastest)
    world.start_process()

    assert sorted(world.ran) == ["a", "b", "c"]  # each one ran once
    assert world.told == ["result-a", "result-b", "result-c"]  # in the order of the calls


def test_only_the_unfinished_tool_runs_again_after_a_crash():
    crashed = False

    async def b_crashes_last(call_id):
        nonlocal crashed
        if call_id == "b" and not crashed:
            await until(lambda: world.saved_outputs() == {"a", "c"})
            crashed = True
            raise Crash

    world = World(b_crashes_last)
    with pytest.raises(Crash):
        world.start_process()
    world.ran.clear()

    world.start_process()

    assert world.ran == ["b"]
    assert world.told == ["result-a", "result-b", "result-c"]


# --- The limit: `max_parallel_tools` ---


def test_no_more_tools_run_together_than_the_limit():
    running = most = 0

    async def count(call_id):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1

    world = World(count, max_parallel_tools=2)
    world.start_process()

    assert most == 2  # not 3, and not 1 either
    assert world.told == ["result-a", "result-b", "result-c"]


def test_a_tool_that_was_still_waiting_for_its_turn_is_not_unknown_after_a_crash():
    async def a_crashes(call_id):
        if call_id == "a":
            await asyncio.sleep(0.01)  # time for "b" and "c" to start waiting
            raise Crash

    # Only "a" gets a turn. "b" and "c" wait, so nothing was sent for them.
    world = World(a_crashes, policy=OnUnknown.NEVER_REPEAT, max_parallel_tools=1)
    with pytest.raises(Crash):
        world.start_process()
    assert world.ran == ["a"]

    world.start_process()

    assert world.ran == ["a", "b", "c"]
    assert "may or may not" in world.told[0]
    assert world.told[1:] == ["result-b", "result-c"]


def test_a_limit_below_one_is_refused():
    # With a limit of 0 no tool could ever start, and the run would wait forever.
    world = World(None, max_parallel_tools=0)
    with pytest.raises(ValueError, match="max_parallel_tools"):
        world.start_process()


# --- The time limit for the whole run: `max_seconds` ---


def test_a_slow_tool_cannot_run_longer_than_the_run_may():
    async def b_is_slow(call_id):
        if call_id == "b":
            await asyncio.sleep(0.5)

    world = World(b_is_slow, max_seconds=0.05)
    started_at = time.monotonic()
    with pytest.raises(TimeoutError):
        world.start_process()

    assert time.monotonic() - started_at < 0.3  # it did not wait for "b"
    assert world.saved_outputs() == {"a", "c"}  # finished work is kept, and "b" has no output


def test_the_time_limit_counts_all_steps_together():
    # Each tool is fast enough alone. One after another, they need 0.09 seconds.
    async def slow(call_id):
        await asyncio.sleep(0.03)

    world = World(slow, max_parallel_tools=1, max_seconds=0.05)
    with pytest.raises(TimeoutError):
        world.start_process()

    assert world.saved_outputs() == {"a"}


@pytest.mark.parametrize("max_seconds", [0, -1])
def test_a_time_limit_of_zero_or_less_is_refused(max_seconds):
    world = World(None, max_seconds=max_seconds)
    with pytest.raises(ValueError, match="max_seconds"):
        world.start_process()


# --- When the run ends with an error ---


def test_no_tool_keeps_working_after_the_run_ended_with_an_error():
    finished = []

    async def call_model(messages):
        return ModelResponse("", (ToolCall.create("a", "send_email", {}), ToolCall.create("b", "send_email", {})))

    async def b_is_slower(call, key):
        await asyncio.sleep(0.01 if call.id == "a" else 0.05)
        finished.append(call.id)
        return "sent"

    def disk_is_full(state):
        if isinstance(state.events[-1], ToolCallOutput):
            raise OSError("disk full")

    async def process():
        with pytest.raises(OSError, match="disk full"):
            await run(
                new_run("hi", run_id="run-1"),
                call_model=call_model,
                run_tool=b_is_slower,
                save=disk_is_full,
                policy_of=lambda tool_name: OnUnknown.REPEAT,
            )
        await asyncio.sleep(0.1)  # time for "b" to finish, if nobody stopped it

    asyncio.run(process())

    assert finished == ["a"]

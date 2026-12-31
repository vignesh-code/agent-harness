"""The only part of the harness that touches the outside world.

`next_action` decides, `apply` records, and `run` does the work in between.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Awaitable
from typing import Any, assert_never

from .recovery import recover
from .state import RunState, apply, next_action, started_already, idempotency_key
from .types import (
    EndRunAction,
    ModelRequestAction,
    ModelResponse,
    OnUnknown,
    ToolCall,
    ToolCallOutput,
    ToolCallStarted,
    ToolExecutionAction,
)

logger = logging.getLogger(__name__)


async def run(
    state: RunState,
    *,
    call_model: Callable[[list[dict[str, Any]]], Awaitable[ModelResponse]],
    run_tool: Callable[[ToolCall, str], Awaitable[str]],
    save: Callable[[RunState], None],
    policy_of: Callable[[str], OnUnknown],
    max_parallel_tools: int = 5,
    max_seconds: float = 180
) -> EndRunAction:
    """Drive `state` until the run finishes, saving once after every event.

    `state` can be a new run or one loaded after a crash: there is no difference here.
    `policy_of` takes a tool name and says what to do if that tool may already have run.

    Tools from one reply run at the same time, but never more than `max_parallel_tools` of them.
    The limit is for this run only. Each output is saved as soon as its tool finishes.

    What goes wrong               What happens
    ----------------------------  -----------------------------------------------------
    a tool raises an Exception    recorded as an error output, so the model can react
    any other callback raises     passed to the caller; resume from the last saved state
    the process dies              the same: resume from the last saved state
    `max_seconds` is over         `TimeoutError`; finished work is saved, resume later

    "started" is saved before each tool runs. A resumed run that finds "started" but no output
    cannot know whether the tool took effect, so the tool's policy decides:

    REPEAT         run it again: it runs at least once
    NEVER_REPEAT   do not run it, and tell the model that the result is unknown: it runs at
                   most once, and perhaps not at all

    Each tool also gets an idempotency key, which stays the same after a restart. A tool that
    sends it to a service that remembers keys can safely choose REPEAT.

    Only one process may drive a run at a time. Two would both run its tools.
    """

    if max_parallel_tools < 1:
        raise ValueError(f"max_parallel_tools {max_parallel_tools} must be a positive integer")

    if max_seconds <= 0:
        raise ValueError(f"max_seconds must be more than 0, not {max_seconds}")

    async with asyncio.timeout(max_seconds):
        while True:
            action = next_action(state)
            match action:
                case EndRunAction():
                    logger.info("run ended: %s", action.reason)
                    return action
                case ModelRequestAction():
                    # One line is safe here: no tools run while the model answers, so `state` cannot change.
                    state = apply(state, await call_model(action.messages))
                    save(state)
                case ToolExecutionAction():
                    free_slots = asyncio.Semaphore(max_parallel_tools)

                    async def run_one(call: ToolCall) -> None:
                        nonlocal state
                        async with free_slots:
                            # Check before saving "started" below, or every call would look interrupted.
                            if started_already(state, call):
                                policy = policy_of(call.name)
                                logger.warning("tool %s was interrupted (call %s): %s", call.name, call.id, policy.name)
                                decision = recover(policy, call)
                                if isinstance(decision, ToolCallOutput):
                                    state = apply(state, decision)
                                    save(state)
                                    return

                            state = apply(state, ToolCallStarted(call_id=call.id))
                            save(state)

                            key = idempotency_key(state, call)

                            # Keep these as two lines. In one line, Python reads `state` before the wait,
                            # so outputs that other tools save during the wait would be lost.
                            output = await _execute(run_tool, call, key)
                            state = apply(state, output)

                            save(state)

                    tasks = [asyncio.create_task(run_one(call)) for call in action.calls]
                    try:
                        await asyncio.gather(*tasks)
                    finally:
                        for task in tasks:
                            task.cancel()

                        # `cancel` only asks. Wait until every tool has really stopped.
                        await asyncio.gather(*tasks, return_exceptions=True)

                case _:
                    assert_never(action)


async def _execute(run_tool: Callable[[ToolCall, str], Awaitable[str]], call: ToolCall, key: str) -> ToolCallOutput:
    """Run one call. A failing tool gives an error output, because it must not end the run."""
    try:
        output = await run_tool(call, key)
        if not isinstance(output, str):
            raise TypeError(f"a tool must return str, not {type(output).__name__}")
    except Exception:  # not BaseException: Ctrl-C must still stop the program
        # The details may hold secrets, so they go to the log and not to the model.
        logger.exception("tool %s failed (call %s)", call.name, call.id)
        output = f"ERROR: {call.name} failed because of an internal error"
    return ToolCallOutput(call_id=call.id, output=output)

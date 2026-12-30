"""The only part of the harness that touches the outside world.

`next_action` decides, `apply` records, and `run` does the work in between.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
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


def run(
    state: RunState,
    *,
    call_model: Callable[[list[dict[str, Any]]], ModelResponse],
    run_tool: Callable[[ToolCall, str], str],
    save: Callable[[RunState], None],
    policy_of: Callable[[str], OnUnknown],
) -> EndRunAction:
    """Drive `state` until the run finishes, saving once after every event.

    `state` can be a new run or one loaded after a crash: there is no difference here.
    `policy_of` takes a tool name and says what to do if that tool may already have run.

    What goes wrong               What happens
    ----------------------------  -----------------------------------------------------
    a tool raises an Exception    recorded as an error output, so the model can react
    any other callback raises     passed to the caller; resume from the last saved state
    the process dies              the same: resume from the last saved state

    "started" is saved before each tool runs. A resumed run that finds "started" but no output
    cannot know whether the tool took effect, so the tool's policy decides:

    REPEAT         run it again: it runs at least once
    NEVER_REPEAT   do not run it, and tell the model that the result is unknown: it runs at
                   most once, and perhaps not at all

    Each tool also gets an idempotency key, which stays the same after a restart. A tool that
    sends it to a service that remembers keys can safely choose REPEAT.

    Only one process may drive a run at a time. Two would both run its tools.
    """
    while True:
        action = next_action(state)
        match action:
            case EndRunAction():
                logger.info("run ended: %s", action.reason)
                return action
            case ModelRequestAction():
                state = apply(state, call_model(action.messages))
                save(state)
            case ToolExecutionAction():
                for call in action.calls:
                    # Check before saving "started" below, or every call would look interrupted.
                    if started_already(state, call):
                        policy = policy_of(call.name)
                        logger.warning("tool %s was interrupted (call %s): %s", call.name, call.id, policy.name)
                        decision = recover(policy, call)
                        if isinstance(decision, ToolCallOutput):
                            state = apply(state, decision)
                            save(state)
                            continue

                    state = apply(state, ToolCallStarted(call_id=call.id))
                    save(state)

                    key = idempotency_key(state, call)

                    state = apply(state, _execute(run_tool, call, key))
                    save(state)
            case _:
                assert_never(action)


def _execute(run_tool: Callable[[ToolCall, str], str], call: ToolCall, key: str) -> ToolCallOutput:
    """Run one call. A failing tool gives an error output, because it must not end the run."""
    try:
        output = run_tool(call, key)
        if not isinstance(output, str):
            raise TypeError(f"a tool must return str, not {type(output).__name__}")
    except Exception:  # not BaseException: Ctrl-C must still stop the program
        # The details may hold secrets, so they go to the log and not to the model.
        logger.exception("tool %s failed (call %s)", call.name, call.id)
        output = f"ERROR: {call.name} failed because of an internal error"
    return ToolCallOutput(call_id=call.id, output=output)

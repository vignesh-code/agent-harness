"""The only part of the harness that touches the outside world.

`next_action` decides, `apply` records, and `run` does the work in between.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, assert_never

from .state import RunState, apply, next_action
from .types import EndRunAction, ModelRequestAction, ModelResponse, ToolCall, ToolCallOutput, ToolExecutionAction

logger = logging.getLogger(__name__)


def run(
    state: RunState,
    *,
    call_model: Callable[[list[dict[str, Any]]], ModelResponse],
    run_tool: Callable[[ToolCall], str],
    save: Callable[[RunState], None],
) -> EndRunAction:
    """Drive `state` until the run finishes, saving once after every event.

    `state` can be a new run or one loaded after a crash: there is no difference here.

    What goes wrong               What happens
    ----------------------------  -----------------------------------------------------
    a tool raises an Exception    recorded as an error output, so the model can react
    `call_model` or `save` raises passed to the caller; resume from the last saved state
    the process dies              the same: resume from the last saved state

    A tool can run twice: if the process dies, or `save` fails, after the tool ran but before
    its output is saved, a resumed run calls it again.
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
                    state = apply(state, _execute(run_tool, call))
                    save(state)
            case _:
                assert_never(action)


def _execute(run_tool: Callable[[ToolCall], str], call: ToolCall) -> ToolCallOutput:
    """Run one call. A failing tool gives an error output, because it must not end the run."""
    try:
        output = run_tool(call)
        if not isinstance(output, str):
            raise TypeError(f"a tool must return str, not {type(output).__name__}")
    except Exception:  # not BaseException: Ctrl-C must still stop the program
        # The details may hold secrets, so they go to the log and not to the model.
        logger.exception("tool %s failed (call %s)", call.name, call.id)
        output = f"ERROR: {call.name} failed because of an internal error"
    return ToolCallOutput(call_id=call.id, output=output)

"""What to do with a tool call that started but has no output, because the process died."""

from __future__ import annotations

from typing import assert_never

from .types import OnUnknown, ToolCall, ToolCallOutput


def recover(policy: OnUnknown, call: ToolCall) -> ToolCall | ToolCallOutput:
    """Decide only; `run` acts on the answer.

    ToolCall: run it again. ToolCallOutput: do not run it, record this instead.
    """
    match policy:
        case OnUnknown.REPEAT:
            return call
        case OnUnknown.NEVER_REPEAT:
            return ToolCallOutput(
                call_id=call.id,
                output=(
                    f"UNKNOWN: {call.name} was started, but its result was lost. "
                    "It may or may not have taken effect. "
                    "Do not call it again until you have checked whether it did. "
                    "If you cannot check, ask the user."
                ),
            )
        case _:
            assert_never(policy)

# Agent Harness: roadmap and scorecard

Written 2026-12-23. Assumes an interview around Monday 2026-12-28. Hiring process per the posting: coding assessment (done), then 4 to 5 interview rounds, a reference check before the last one, then an offer.

## What the job is

The posting defines the harness as "the control layer that wraps the model and manages session state, checkpoints, guardrails, context injection, and tool execution". It is a runtime and platform job: the users are about 120 in-house engineers, and the products serve about 200 companies.

The team is measured on checkpoint recovery success rate, harness-attributed failure rate, harness overhead at P95/P99, inference cost through routing, and SDK adoption. Good interview answers connect a design to one of these.

## What the assignment tested, and what yours shows

| Skill tested | Evidence in your submission | Level shown |
|---|---|---|
| Agent loop without a framework | `agent/loop.py`: explicit stop reasons, append-only history, reserved closing turns | Strong |
| Tool design and validation | One Pydantic model gives both schema and validation; errors written for the model | Strong |
| Not trusting model output | Picks are ids checked against real results; facts come from code | Strong |
| Failure classification | Error types by caller action; backoff with full jitter; `Retry-After` | Strong |
| Evaluation | 10 cases, injection tests with a control, honest sample-size limits | Strong |
| Observability | JSONL trace through wrappers, loop unaware of it | Good, single process only |

## Job requirements against evidence

"Not shown" means the submission does not show it. It does not mean you don't know it. Correct this table.

| Requirement | Evidence | Gap | Priority |
|---|---|---|---|
| Execution engine (graph runtime / state machine) | A `for` loop with state in local variables | State is not data, so it cannot be saved, inspected or moved | 1 |
| Checkpoint and recovery | None: a crash loses the run | Not shown | 1 |
| Timeouts, cancellation, parallel tools | Sequential, blocking; limit checked between model calls | Not shown | 1 |
| Guardrail / policy engine | Checks written inside individual tools | No separate policy layer, no approvals | 2 |
| Model routing | `ModelClient` protocol, one provider | No second provider, fallback or routing | 2 |
| Context and memory | Append-only history, 20 listings per search | No compaction, no long-term memory | 2 |
| Agent SDK for 120 engineers | `Tool` and `ToolRegistry` | No versioning, no extension points | 2 |
| Distributed systems, queues | None | Not shown; a stated requirement of the job | 2 |
| Tracing at scale, P95/P99, 99.9% uptime | Local JSONL | No OpenTelemetry, no metrics | 3 |
| Go, Kubernetes, Kafka | None | Be able to discuss; do not build | 3 |

## Probes run on the submission

All 345 offline tests pass. These are behaviours the tests do not cover.

| Probe | Result | Concept behind it |
|---|---|---|
| 30 searches in one response, each getting two 429s with `Retry-After: 30` before succeeding (simulated clock) | Run took 1,800 s with `max_seconds=180` | Deadline propagation |
| Three 0.5 s tool calls in one response | 1.52 s | Parallel execution |
| 0.5 s tool with `max_seconds=0.2` | Stopped only after the tool returned, at 0.51 s | Cancellation |
| Provider error on the third model call | Caller gets the exception; messages and tool results are lost | Durable state |
| Same tool call repeated every turn | Executed 10 times, until the turn limit | Progress detection |
| Trace file contents | `provider_output` is not recorded, so a trace cannot rebuild a run | A log for reading versus a log for recovery |

The first one contradicts the README, which says a hanging call can add "up to about three minutes". That covers a model call but not a batch of tool calls.

## Build order

One project, `harness/`, grows through every step.

| # | Build | Must be able to explain | When |
|---|---|---|---|
| 1 | Run state as data; pure transitions; resume from JSON | Why a loop is a state machine; what belongs in state | Wed 23 |
| 2 | SQLite checkpoints; crash between effect and save; idempotency keys | Why exactly-once execution is not available; what you do instead | Thu 24 |
| 3 | AsyncIO tools; deadlines; cancellation; bounded parallelism | What `cancel()` really does; why threads cannot be killed | Thu 24 to Fri 25 |
| 4 | Two providers, streaming, fallback, routing | What cannot move between providers mid-run | Fri 25 |
| 5 | Policy engine and human approval | Why approval is a saved state, not a blocked thread | Sat 26 |
| 6 | Context budget, compaction, memory; prompt cache | Why append-only history is cheap; what compaction breaks | Sat 26 |
| 7 | Workers, queue, leases, fencing (design, small build) | Two workers holding one run | Sun 27 |
| 8 | Tracing, trajectory evals, replay tests | Telling a harness failure from a model failure | Sun 27 |

Mock interviews: Fri evening (your submission), Sat evening (runtime design), Sun evening (full loop).

After the interview: graph runtime and SDK design in depth, MCP client, sandboxing, long-term memory with retrieval, a Go port of the worker.

Left out for now: transformer mathematics beyond what explains tokens, prompt caching, sampling and constrained decoding; Kubernetes and Kafka internals.

If time runs out, 1 to 3 come first. The others build on them.

## Explain and implement with confidence

1. Turn an agent loop into a state machine and resume it after a crash at any point.
2. Make a tool with side effects safe to retry, and say when that is impossible.
3. Pass one deadline through model call, tool and HTTP retry.
4. Run tools in parallel, with a limit, and with results in a stable order.
5. Put a policy decision between "the model asked" and "the tool ran".
6. Move a run from one worker to another without running it twice.

## Scorecard

Scale: 0 not assessed, 1 can define, 2 can use, 3 can build, 4 can debug and defend trade-offs.

| Concept | Score | Evidence, and what to revisit |
|---|---|---|
| 1. State machine | 3, provisional | 12-26: event log with everything else derived; versioned format; load replays through `apply`; `run` saves after every event and resumes correctly; own tests for failing tools, provider errors and Ctrl-C; names the at-least-once window in the docstring. Open: tool arguments are shared and unchecked (a tool that puts a date in them ran 5 times in 5 restarts), every tool failure reads the same to the model (a timeout looks like "nothing happened"), no single error for a damaged save, design questions not answered aloud yet |
| 2. Durability | 0 | |
| 3. Async and cancellation | 0 | |
| 4. Model layer | 0 | |
| 5. Policy and approval | 0 | |
| 6. Context and memory | 0 | |
| 7. Distribution | 0 | |
| 8. Evaluation and tracing | 0 | |

# agent-os

Agents as processes: a small, deterministic, **model-free kernel** for composable LLM systems.

Design doc: [Agents as Processes: An OS Design for Composable LLM Systems](https://claude.ai/artifact/EuH8NtpQszqBLcGhiKbWvq)

## The idea

An agent harness reduces to five kernel primitives. Everything else (memory, planning,
multi-agent, guardrails, human approval) is a userland process built from them.

| Primitive  | What it is |
|------------|-----------|
| Process    | A running loop with a model, a context and a capability set |
| Object     | An addressable, typed, content-hashed, versioned blob |
| Capability | An unforgeable, attenuable token naming what a process may read, write, call or spend |
| Channel    | A typed, bounded message stream between processes (the pipe) |
| Syscall    | The only way a process touches the world; checked, metered and logged by the kernel |

**The model never enforces anything.** It only proposes tool calls; the kernel validates,
checks, executes and logs them.

## Status

| Phase | Scope | State |
|-------|-------|-------|
| 1 | Kernel skeleton: object store + event log on SQLite, spawn / wait / exit, process loop, replay | done |
| 2 | Syscall boundary and capabilities, tool drivers (Python functions, MCP servers) under `/tools` | done |
| 3 | Typed channels and the pipe DSL (`each`, `filter`, `tee`) | done |
| 4 | Budgets, signals, supervisors | done |
| 5 | Taint tracking and escalation | done |
| 6 | Pager | next |
| 7 | Planner-as-shell | planned |
| 8 | Distribution (A2A, signed capabilities) | planned |

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python examples/hello.py            # scripted model, no network
python examples/support_inbox.py    # the design doc's pipeline, mocked mail
python examples/approval_cli.py     # approve or deny sends from a tainted agent
pip install -e ".[anthropic]"
python examples/hello.py --claude   # real Claude: run `ant auth login` or set ANTHROPIC_API_KEY first
```

```python
from agentos import Kernel, Spec, Store, AnthropicModel

kernel = Kernel(Store("agentos.db"), {"default": AnthropicModel()})
spec = Spec("summarizer", "Summarize the input in one sentence.",
            output_schema={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]})
pid = kernel.spawn(spec, "…long text…")
result = kernel.wait(pid)      # Result(status=ok, value={...}, obj=<content hash>)
kernel.replay(pid)             # re-runs from the log with recorded model replies
```

## Capabilities and drivers

```python
from agentos import FunctionDriver, MCPDriver

jira = FunctionDriver()

@jira.tool
def create(project: str, title: str) -> dict:
    """Create a ticket."""
    ...

kernel.mount("/tools/jira", jira)
kernel.mount("/tools/gh", MCPDriver("npx", ["-y", "some-github-mcp-server"]))

# Only project SUP, at most 20 tickets, nothing else.
cap = kernel.mint({"call"}, "/tools/jira/create", max_calls=20,
                  args_schema={"properties": {"project": {"const": "SUP"}}})
kernel.spawn(spec, input, caps=[cap])
```

- A process sees, as tools, only the mounted tools it holds a `call` capability for
  (`/tools/jira/create` appears as `tools__jira__create`). Everything else does not exist for it.
- Every effect goes through a syscall (`read`, `write`, `list`, `call`, `spawn`, `wait`, `caps`, `exit`),
  which is schema-validated, capability-checked, metered and logged.
- Capabilities are random-token ids held by the kernel. `spawn` can pass a narrowed copy
  (fewer rights, a sub-pattern, a smaller quota, extra argument caveats), never a wider one.
  Quotas are shared with ancestors, revocation cascades to descendants, and a process's
  capabilities are revoked when it exits (so a child's authority never outlives its parent's).
- Patterns: `*` matches one path segment, a trailing `**` matches any remainder.
- Replay substitutes recorded tool results, so replaying a run never re-invokes a driver.

## Pipelines

```python
from agentos.pipe import call, call_source, each, filter, tee

inbox = (
    call_source("/tools/mail/fetch", {}, caps=[mail_fetch])
    | each(extract)                                  # Email -> BugReport | null, holds no caps
    | filter(".is_bug")
    | each(dedupe, caps=[read_ticket_index])
    | filter(".is_bug")
    | tee(each(draft_reply, caps=[write_drafts]))    # drafts only, never send
    | call("/tools/jira/create", lambda r: {"project": "SUP", "title": r["title"]}, caps=[jira_sup_20])
)
result = inbox.run(kernel)   # result.outputs, result.branches, result.errors
```

- Stages run concurrently, joined by kernel channels (`/chan/...`) that are typed with the
  upstream stage's output schema and bounded for backpressure.
- `each` spawns one process per item; `call` invokes a tool through the same capability check
  with no model; `map`/`filter` are deterministic. A bad item is reported in `result.errors`
  and never stops the stream.
- Processes can also talk over channels directly with the `send` / `recv` syscalls, which need
  `write` / `read` capabilities on the channel path.
- Full runnable version of the design doc's example, including a prompt-injection email:
  `python examples/support_inbox.py`.

## Budgets, signals, supervisors

```python
from agentos import Budget, Child, Supervisor

pid = kernel.spawn(spec, input, caps=[cap], budget=Budget(tokens=50_000, tool_calls=40, wall_seconds=120, max_depth=2))
kernel.signal(pid, "STEER", "Focus on the login bug first.")   # also TERM, STOP, CONT

report = Supervisor(
    kernel,
    [Child("watcher", watcher_spec, caps=[cap], budget=Budget(tokens=20_000))],
    strategy="one_for_one", max_restarts=3, window=60, backoff=1.0,
    on_give_up=page_a_human,
).run()
report.status      # "ok", or "needs_human" after too many restarts
report.escalation  # why it gave up and the last failure
```

- Budgets meter tokens (from model usage), tool calls, spawns, wall time and spawn depth.
  A child's budget is carved out of what its parent has left, and every unit a child spends
  is charged to all its ancestors, so a fork bomb or a runaway loop exhausts the subtree.
  Exceeding any limit ends the process with status `budget_exceeded`.
- Signals are delivered between turns, never mid-call: `TERM` (status `killed`; blocked
  `wait`/`recv` calls are interruptible), `STOP`/`CONT`, `STEER(msg)`. Processes can signal
  their own children with the `signal` syscall and inspect their allowance with `budget`.
- When a process exits, its still-running children are terminated.
- `Supervisor` is userland: OTP-style `permanent`/`transient`/`temporary` children,
  `one_for_one`/`one_for_all`, restart intensity limits, exponential backoff, escalation.

## Taint and escalation

```python
from agentos import QueueApprover

# What fetch returns is untrusted; send is high-impact.
kernel.mount("/tools/mail", mail, taint={"fetch": ["email"]}, high_impact=["send"])
kernel.approver = approver = QueueApprover(timeout=300)   # your review UI calls approve()/deny()
```

- Labels flow forward: a process that reads tainted data (a tool result, an object, a channel
  message, a child's result) becomes tainted; what it writes, sends, spawns and returns
  carries the labels. Pipelines carry taint per item (`result.taints`).
- A tainted process calling a high-impact tool is escalated to the approver and blocks until
  it decides. The default approver denies. A capability minted with `allow_tainted=True`
  (ideally with an argument caveat, e.g. only `@acme.test` recipients) is pre-approved.
- The `escalate` syscall lets a process ask for a capability it lacks; an approval mints a
  narrow one (one use by default).
- Approvers: `DenyAll` (default), `PolicyApprover(fn)`, `QueueApprover` (for humans).
  Try `python examples/approval_cli.py`.
- Replay reuses recorded decisions, so it never asks a human twice.

## Evals and other model providers

`OpenAIModel` talks to any OpenAI-compatible endpoint (vLLM, Ollama, LiteLLM, hosted proxies), configured
from `LLM_MODEL`, `OPENAI_BASE_URL`, `OPENAI_KEY` (see `.env.example`; `.env` is git-ignored).

`evals/` runs the same tasks as one monolithic agent and as agent-os pipelines of small agents, several
times each, and reports pass rates with 95% intervals, prompt-injection success, tokens, model calls and
latency:

```bash
python -m evals.run --model mock --runs 1   # offline smoke test
python -m evals.run --runs 5 --embeddings   # real model from env vars
```

First results on gemma4: [evals/RESULTS.md](evals/RESULTS.md).

## Layout

```
src/agentos/
  types.py    Result, Status, ToolCall, ModelReply, Message
  store.py    content-addressed objects, versioned namespace, append-only event log (SQLite)
  spec.py     Spec: the executable format (system prompt, model, output schema, tools)
  models.py   Model protocol; ScriptedModel, ReplayModel, AnthropicModel
  caps.py     capability table: mint, attenuate, authorize, revoke; path patterns
  drivers.py  Driver protocol; FunctionDriver, MCPDriver (stdio)
  kernel.py   process table, process loop, syscalls, capability checks, replay
  channels.py typed, bounded channels
  pipe.py     pipeline DSL: source, call_source, each, map, filter, call, tee
  budget.py   inherited budget accounts (tokens, tool calls, spawns, wall time, depth)
  supervisor.py  OTP-style supervisors
  approval.py approval requests, decisions, approvers
```

## Invariants (enforced as phases land)

- No ambient authority: a process touches only what its capabilities name.
- Attenuation only: children get a subset of the parent's capabilities and budget.
- Every effect is a syscall, and every syscall is logged.
- Taint flows forward: untrusted input can't drive high-impact syscalls without approval.

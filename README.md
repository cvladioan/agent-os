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
| 2 | Syscall boundary and capabilities, tool drivers under `/tools` | next |
| 3 | Typed channels and the pipe DSL (`each`, `filter`, `tee`) | planned |
| 4 | Budgets, signals, supervisors | planned |
| 5 | Taint tracking and escalation | planned |
| 6 | Pager | planned |
| 7 | Planner-as-shell | planned |
| 8 | Distribution (A2A, signed capabilities) | planned |

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python examples/hello.py            # scripted model, no network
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

## Layout

```
src/agentos/
  types.py    Result, Status, ToolCall, ModelReply, Message
  store.py    content-addressed objects, versioned namespace, append-only event log (SQLite)
  spec.py     Spec: the executable format (system prompt, model, output schema, tools)
  models.py   Model protocol; ScriptedModel, ReplayModel, AnthropicModel
  kernel.py   process table, process loop, syscall dispatch, exit validation, replay
```

## Invariants (enforced as phases land)

- No ambient authority: a process touches only what its capabilities name.
- Attenuation only: children get a subset of the parent's capabilities and budget.
- Every effect is a syscall, and every syscall is logged.
- Taint flows forward: untrusted input can't drive high-impact syscalls without approval.

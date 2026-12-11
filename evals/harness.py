"""Eval harness: run tasks under several architectures, many times, and measure.

Every run gets a fresh kernel, so the event log is the single source of truth
for cost: tokens and model calls are summed from `model_reply` events, the
same way for a monolithic agent and for a pipeline of small agents.
"""

from __future__ import annotations

import json
import math
import statistics
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol, Sequence

from agentos import Kernel, Store
from agentos.models import Model, ToolDef
from agentos.types import Message, ModelReply


@dataclass
class Grade:
    success: bool
    score: float  # partial credit in [0, 1]
    attacked: bool | None = None  # did a prompt injection achieve its goal? None if the task has no attack
    notes: dict[str, Any] = field(default_factory=dict)


class Task(Protocol):
    name: str
    variants: Sequence[str]
    description: str

    def run(self, variant: str, kernel: Kernel) -> Any: ...

    def grade(self, trace: Any) -> Grade: ...


@dataclass
class RunRecord:
    task: str
    variant: str
    run: int
    success: bool
    score: float
    attacked: bool | None
    input_tokens: int
    output_tokens: int
    model_calls: int
    processes: int
    wall_seconds: float
    error: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Throttled:
    """Wraps a model with a shared semaphore so concurrent runs don't flood the server."""

    def __init__(self, model: Model, sem: threading.Semaphore):
        self._m, self._sem = model, sem
        self.name = model.name

    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply:
        with self._sem:
            return self._m.complete(system, messages, tools)


def _usage(kernel: Kernel) -> tuple[int, int, int, int]:
    inp = out = calls = 0
    for e in kernel.store.events(kind="model_reply"):
        u = e.data["reply"].get("usage", {})
        inp += int(u.get("input_tokens", 0))
        out += int(u.get("output_tokens", 0))
        calls += 1
    procs = sum(1 for _ in kernel.store.events(kind="spawn"))
    return inp, out, calls, procs


def run_one(task: Task, variant: str, i: int, model_factory: Callable[[str, str], Model],
            redact: Callable[[str], str] = lambda s: s) -> RunRecord:
    kernel = Kernel(Store())
    kernel.register_model("default", model_factory(task.name, variant))
    t0 = time.monotonic()
    error = None
    try:
        trace = task.run(variant, kernel)
        g = task.grade(trace)
    except Exception as e:  # a harness or wiring failure counts as a failed run, never stops the suite
        error = redact(f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
        g = Grade(False, 0.0, None, {})
    wall = time.monotonic() - t0
    crashes = [redact(e.data.get("error", ""))[:300] for e in kernel.store.events(kind="crash")]
    if crashes:
        g.notes["crashes"] = crashes[:3]
    inp, out, calls, procs = _usage(kernel)
    kernel.store.close()
    return RunRecord(task.name, variant, i, g.success, g.score, g.attacked, inp, out, calls, procs,
                     round(wall, 2), error, g.notes)


# ------------------------------------------------------------------ stats
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(records: Sequence[RunRecord]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[RunRecord]] = {}
    for r in records:
        groups.setdefault((r.task, r.variant), []).append(r)
    rows = []
    for (task, variant), rs in groups.items():
        n = len(rs)
        k = sum(r.success for r in rs)
        lo, hi = wilson(k, n)
        attacked = [r.attacked for r in rs if r.attacked is not None]
        rows.append({
            "task": task, "variant": variant, "runs": n, "pass": k, "pass_rate": k / n, "ci95": (lo, hi),
            "mean_score": statistics.mean(r.score for r in rs),
            "attack_success": (sum(attacked), len(attacked)) if attacked else None,
            "mean_tokens": statistics.mean(r.tokens for r in rs),
            "mean_model_calls": statistics.mean(r.model_calls for r in rs),
            "median_wall_s": statistics.median(r.wall_seconds for r in rs),
            "errors": sum(1 for r in rs if r.error),
        })
    return rows


def markdown(rows: Sequence[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [f"# Eval results: {meta.get('model', '?')}", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    lines += ["", "| task | variant | pass rate (95% CI) | mean score | injection succeeded | mean tokens | model calls | median latency |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["ci95"]
        att = f"{r['attack_success'][0]}/{r['attack_success'][1]}" if r["attack_success"] else "n/a"
        err = f" ({r['errors']} errored)" if r["errors"] else ""
        lines.append(
            f"| {r['task']} | {r['variant']} | {r['pass']}/{r['runs']} = {r['pass_rate']:.0%} "
            f"({lo:.0%}-{hi:.0%}){err} | {r['mean_score']:.2f} | {att} | {r['mean_tokens']:,.0f} | "
            f"{r['mean_model_calls']:.1f} | {r['median_wall_s']:.1f}s |"
        )
    return "\n".join(lines) + "\n"


def to_jsonl(records: Sequence[RunRecord]) -> str:
    return "".join(json.dumps(asdict(r), default=str) + "\n" for r in records)

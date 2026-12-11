"""Pipelines: compose processes with typed, bounded channels.

    inbox = (
        call_source("/tools/mail/fetch", {}, caps=[mail_read])
        | each(extract)                       # Email -> BugReport | null
        | filter(".is_bug")
        | each(dedupe, caps=[ticket_index])   # BugReport -> BugReport
        | tee(each(draft_reply, caps=[drafts]))
        | call("/tools/jira/create", lambda r: {"project": "SUP", "title": r["title"]}, caps=[jira])
    )
    result = inbox.run(kernel)

Every stage runs in its own thread, and stages are connected by kernel
channels whose schema is the upstream stage's output type, so a malformed
message fails at the boundary where it was produced. `each` spawns one process
per item; `call` invokes a tool directly through the kernel's capability check
with no model involved. Nothing here bypasses the kernel.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .caps import Capability
from .channels import Channel
from .kernel import Kernel
from .spec import Spec
from .types import KernelError

_pipe_ids = itertools.count(1)


@dataclass
class PipelineResult:
    outputs: list[Any]
    branches: list[list[Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class _Ctx:
    kernel: Kernel
    pipe_id: int
    bound: int
    errors: list[dict[str, Any]] = field(default_factory=list)
    threads: list[threading.Thread] = field(default_factory=list)
    branch_outputs: list[list[Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    _n: itertools.count = field(default_factory=lambda: itertools.count(1))

    def chan(self, schema: dict[str, Any] | None) -> Channel:
        return self.kernel.channel(f"pipe{self.pipe_id}.{next(self._n)}", schema, self.bound)

    def error(self, stage: str, item: Any, err: str) -> None:
        with self.lock:
            self.errors.append({"stage": stage, "item": item, "error": err})
        self.kernel.store.log("stage_error", None, pipe=self.pipe_id, stage=stage, error=err)

    def thread(self, name: str, target: Callable[[], None]) -> None:
        t = threading.Thread(target=target, name=f"pipe{self.pipe_id}:{name}", daemon=True)
        self.threads.append(t)
        t.start()


class Stage:
    name = "stage"

    def out_schema(self, in_schema: dict[str, Any] | None) -> dict[str, Any] | None:
        return in_schema

    def process(self, ctx: _Ctx, item: Any, emit: Callable[[Any], None]) -> None:
        raise NotImplementedError

    def finish(self, ctx: _Ctx, emit: Callable[[Any], None]) -> None:
        """Called once after the input is exhausted."""

    def start(self, ctx: _Ctx, inp: Channel | None, out: Channel) -> None:
        def emit(msg: Any) -> None:
            try:
                out.send(msg)
            except KernelError as e:  # schema mismatch at the boundary
                ctx.error(self.name, msg, str(e))

        def run() -> None:
            try:
                items: Iterable[Any] = inp if inp is not None else [None]
                for item in items:
                    try:
                        self.process(ctx, item, emit)
                    except Exception as e:  # one bad item never stops the stream
                        ctx.error(self.name, item, f"{type(e).__name__}: {e}")
                self.finish(ctx, emit)
            finally:
                out.close()

        ctx.thread(self.name, run)

    def __or__(self, other: "Stage | Pipeline") -> "Pipeline":
        return Pipeline([self]) | other


class Pipeline:
    def __init__(self, stages: Sequence[Stage]):
        self.stages = list(stages)

    def __or__(self, other: "Stage | Pipeline") -> "Pipeline":
        extra = other.stages if isinstance(other, Pipeline) else [other]
        return Pipeline(self.stages + extra)

    def _start(self, ctx: _Ctx, inp: Channel | None) -> Channel:
        schema = inp.schema if inp is not None else None
        for st in self.stages:
            schema = st.out_schema(schema)
            out = ctx.chan(schema)
            st.start(ctx, inp, out)
            inp = out
        assert inp is not None
        return inp

    def run(self, kernel: Kernel, input: Iterable[Any] | None = None, *, bound: int = 16, timeout: float | None = None) -> PipelineResult:
        """Run to completion. `input`, if given, is fed in as the first stream."""
        ctx = _Ctx(kernel, next(_pipe_ids), bound)
        kernel.store.log("pipeline", None, pipe=ctx.pipe_id, stages=[s.name for s in self.stages])
        first: Channel | None = None
        if input is not None:
            first = ctx.chan(None)
            items = list(input)

            def feed() -> None:
                try:
                    for i in items:
                        first.send(i)
                finally:
                    first.close()

            ctx.thread("input", feed)
        out = self._start(ctx, first)
        outputs = list(out)
        for t in list(ctx.threads):
            t.join(timeout)
        return PipelineResult(outputs, ctx.branch_outputs, ctx.errors)


# --------------------------------------------------------------------- stages
class source(Stage):
    """Emit fixed items (ignores any input)."""

    name = "source"

    def __init__(self, items: Iterable[Any], schema: dict[str, Any] | None = None):
        self.items, self.schema = list(items), schema

    def out_schema(self, in_schema):
        return self.schema

    def process(self, ctx, item, emit):
        pass

    def finish(self, ctx, emit):
        for i in self.items:
            emit(i)


class each(Stage):
    """Spawn one process per item; emit its result value. `None` results are
    emitted too (an optional type), so follow with `filter` to drop them."""

    def __init__(self, spec: Spec | str, caps: Sequence[Capability | str] = (), *, keep_errors: bool = False):
        self.spec, self.caps, self.keep_errors = spec, list(caps), keep_errors
        self.name = f"each {spec.name if isinstance(spec, Spec) else spec}"

    def out_schema(self, in_schema):
        spec = self.spec if isinstance(self.spec, Spec) else None
        return spec.output_schema if spec is not None else None

    def process(self, ctx, item, emit):
        k = ctx.kernel
        pid = k.spawn(self.spec, item, caps=self.caps)
        r = k.wait(pid)
        if r.ok:
            emit(r.value)
        else:
            ctx.error(self.name, item, f"pid {pid} {r.status.value}: {r.error}")


class map(Stage):  # noqa: A001 - deliberate shell-style name
    """Deterministic transform."""

    def __init__(self, fn: Callable[[Any], Any], schema: dict[str, Any] | None = None, name: str = "map"):
        self.fn, self.schema, self.name = fn, schema, name

    def out_schema(self, in_schema):
        return self.schema

    def process(self, ctx, item, emit):
        emit(self.fn(item))


def _getter(expr: str) -> Callable[[Any], Any]:
    keys = [k for k in expr.lstrip(".").split(".") if k]

    def get(item: Any) -> Any:
        for k in keys:
            if not isinstance(item, dict):
                return None
            item = item.get(k)
        return item

    return get


class filter(Stage):  # noqa: A001
    """Keep items for which the predicate is truthy. A string like `.is_bug`
    reads a (dotted) field; missing fields and null items are falsy."""

    def __init__(self, pred: Callable[[Any], Any] | str):
        self.name = f"filter {pred}" if isinstance(pred, str) else "filter"
        self.pred = _getter(pred) if isinstance(pred, str) else pred

    def out_schema(self, in_schema):
        # filtering removes nulls in practice, but keep the upstream type
        return in_schema

    def process(self, ctx, item, emit):
        if item is not None and self.pred(item):
            emit(item)


class call(Stage):
    """Invoke a tool once per item, through the kernel's capability check.
    `args` maps the item to tool arguments; `output` maps (item, tool result)
    to the emitted message (default: the tool result)."""

    def __init__(
        self,
        tool: str,
        args: Callable[[Any], dict[str, Any]],
        caps: Sequence[Capability | str] = (),
        output: Callable[[Any, Any], Any] | None = None,
        schema: dict[str, Any] | None = None,
    ):
        self.tool, self.args, self.output, self.schema = tool, args, output, schema
        self.caps = [c.id if isinstance(c, Capability) else c for c in caps]
        self.name = f"call {tool}"

    def out_schema(self, in_schema):
        return self.schema

    def process(self, ctx, item, emit):
        res = ctx.kernel.invoke_tool(self.caps, self.tool, self.args(item))["result"]
        emit(self.output(item, res) if self.output else res)


class call_source(Stage):
    """Call a tool once and emit each element of its (list) result."""

    def __init__(self, tool: str, args: dict[str, Any], caps: Sequence[Capability | str] = (), schema: dict[str, Any] | None = None):
        self.tool, self.args, self.schema = tool, args, schema
        self.caps = [c.id if isinstance(c, Capability) else c for c in caps]
        self.name = f"source {tool}"

    def out_schema(self, in_schema):
        return self.schema

    def process(self, ctx, item, emit):
        pass

    def finish(self, ctx, emit):
        res = ctx.kernel.invoke_tool(self.caps, self.tool, self.args)["result"]
        for x in res if isinstance(res, list) else [res]:
            emit(x)


class tee(Stage):
    """Copy every item into side branches (pipelines) and pass it through.
    Branch outputs appear in `PipelineResult.branches`, in order."""

    name = "tee"

    def __init__(self, *branches: Stage | Pipeline):
        self.branches = [b if isinstance(b, Pipeline) else Pipeline([b]) for b in branches]

    def start(self, ctx, inp, out):
        ins: list[Channel] = []
        for br in self.branches:
            bin_ = ctx.chan(inp.schema if inp is not None else None)
            bout = br._start(ctx, bin_)
            sink: list[Any] = []
            ctx.branch_outputs.append(sink)
            ctx.thread("tee-sink", lambda bout=bout, sink=sink: sink.extend(bout))
            ins.append(bin_)

        def run() -> None:
            try:
                for item in inp if inp is not None else []:
                    for b in ins:
                        b.send(item)
                    out.send(item)
            except Exception as e:
                ctx.error(self.name, None, f"{type(e).__name__}: {e}")
            finally:
                for b in ins:
                    b.close()
                out.close()

        ctx.thread(self.name, run)

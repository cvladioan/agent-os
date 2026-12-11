"""The kernel: deterministic, model-free. It holds every policy decision.

A process is a loop: ask the model for a turn, treat every tool call in the
reply as a proposed syscall, and let the kernel validate, execute and log it.
The model never touches the world directly.
"""

from __future__ import annotations

import itertools
import json
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import jsonschema

from .models import Model, ReplayModel, ToolDef
from .spec import Spec
from .store import Store
from .types import KernelError, Message, ModelReply, Result, Status, ToolCall

EXIT_SCHEMA_ANY: dict[str, Any] = {}


class _Exit(Exception):
    def __init__(self, result: Result):
        self.result = result


@dataclass
class Syscall:
    """A kernel entry point. `handler(proc, args)` returns a JSON-able value."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[["Process", dict[str, Any]], Any]

    def tooldef(self) -> ToolDef:
        return ToolDef(self.name, self.description, self.input_schema)


@dataclass
class Process:
    pid: int
    parent: int | None
    spec: Spec
    spec_hash: str
    input: Any
    input_hash: str
    model: Model
    context: list[Message] = field(default_factory=list)
    result: Result | None = None
    done: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        return "exited" if self.done.is_set() else "running"


class Kernel:
    def __init__(self, store: Store | None = None, models: Mapping[str, Model] | None = None):
        self.store = store or Store()
        self.models: dict[str, Model] = dict(models or {})
        self.procs: dict[int, Process] = {}
        self._pids = itertools.count(1)
        self._lock = threading.RLock()
        self.syscalls: dict[str, Syscall] = {}
        self._register_core_syscalls()

    # ------------------------------------------------------------------ setup
    def register_model(self, name: str, model: Model) -> None:
        self.models[name] = model

    def register_syscall(self, sc: Syscall) -> None:
        if sc.name in self.syscalls:
            raise ValueError(f"syscall {sc.name} already registered")
        self.syscalls[sc.name] = sc

    def _register_core_syscalls(self) -> None:
        self.register_syscall(
            Syscall(
                "exit",
                "Finish this process and return a result to the parent. The result must match "
                "the process's output schema, if it has one.",
                {"type": "object", "properties": {"result": {}}, "required": ["result"]},
                self._sys_exit,
            )
        )

    # ------------------------------------------------------------- lifecycle
    def spawn(self, spec: Spec | str, input: Any = None, *, parent: int | None = None, model: Model | None = None) -> int:
        """Start a process from a spec (object, hash or path). Returns its pid."""
        if isinstance(spec, str):
            spec = Spec.load(self.store, spec)
        spec_hash = self.store.put("spec", spec.to_body())
        input_hash = self.store.put("input", input)
        mdl = model or self.models.get(spec.model)
        if mdl is None:
            raise KernelError(f"no model registered as {spec.model!r}")
        with self._lock:
            pid = next(self._pids)
            proc = Process(pid, parent, spec, spec_hash, input, input_hash, mdl)
            self.procs[pid] = proc
        self.store.log("spawn", pid, parent=parent, spec=spec_hash, input=input_hash, model=mdl.name)
        proc.thread = threading.Thread(target=self._run, args=(proc,), name=f"proc-{pid}", daemon=True)
        proc.thread.start()
        return pid

    def wait(self, pid: int, timeout: float | None = None) -> Result:
        proc = self._proc(pid)
        if not proc.done.wait(timeout):
            raise TimeoutError(f"pid {pid} still running")
        assert proc.result is not None
        return proc.result

    def run(self, spec: Spec | str, input: Any = None, **kw: Any) -> Result:
        """spawn + wait."""
        return self.wait(self.spawn(spec, input, **kw))

    def _proc(self, pid: int) -> Process:
        try:
            return self.procs[pid]
        except KeyError:
            raise KernelError(f"no such pid {pid}") from None

    # ------------------------------------------------------------ main loop
    def _run(self, proc: Process) -> None:
        try:
            result = self._loop(proc)
        except Exception as e:  # a kernel bug or model adapter failure ends the process, never the kernel
            self.store.log("crash", proc.pid, error=repr(e), trace=traceback.format_exc())
            result = Result(Status.ERROR, error=f"crash: {e!r}")
        self._finish(proc, result)

    def _loop(self, proc: Process) -> Result:
        spec = proc.spec
        proc.context.append(Message("user", _render_input(proc.input)))
        tools = [self.syscalls["exit"].tooldef()] + [self.syscalls[t].tooldef() for t in spec.tools if t in self.syscalls]
        system = _system_prompt(spec)
        for turn in range(spec.max_turns):
            reply = proc.model.complete(system, list(proc.context), tools)
            self.store.log("model_reply", proc.pid, turn=turn, reply=reply.to_dict())
            proc.context.append(Message("assistant", reply.text, reply.tool_calls, raw=reply.raw))
            if not reply.tool_calls:
                # Plain text with no schema is an implicit exit; otherwise ask for exit.
                if spec.output_schema is None:
                    return Result(Status.OK, reply.text)
                proc.context.append(
                    Message("user", "Call the exit tool with a result matching the output schema to finish.")
                )
                continue
            try:
                for call in reply.tool_calls:
                    out = self.dispatch(proc, call)
                    proc.context.append(Message("tool", out, tool_call_id=call.id))
            except _Exit as e:
                return e.result
        return Result(Status.BUDGET_EXCEEDED, error=f"max_turns ({spec.max_turns}) reached")

    def dispatch(self, proc: Process, call: ToolCall) -> str:
        """Validate, execute and log one proposed syscall. Returns the text fed back to the model."""
        sc = self.syscalls.get(call.name)
        if sc is None or (call.name != "exit" and call.name not in proc.spec.tools):
            self.store.log("syscall", proc.pid, name=call.name, args=call.args, ok=False, error="no such syscall")
            return _err(f"no such syscall: {call.name}")
        try:
            jsonschema.validate(call.args, sc.input_schema)
            value = sc.handler(proc, call.args)
        except _Exit:
            raise
        except jsonschema.ValidationError as e:
            self.store.log("syscall", proc.pid, name=call.name, args=call.args, ok=False, error=e.message)
            return _err(f"invalid arguments: {e.message}")
        except KernelError as e:
            self.store.log("syscall", proc.pid, name=call.name, args=call.args, ok=False, error=str(e))
            return _err(str(e))
        self.store.log("syscall", proc.pid, name=call.name, args=call.args, ok=True)
        return json.dumps(value, default=str) if not isinstance(value, str) else value

    def _finish(self, proc: Process, result: Result) -> None:
        if result.obj is None and result.status is Status.OK:
            h = self.store.put(
                "result",
                result.value,
                meta={"pid": proc.pid, "spec": proc.spec_hash, "input": proc.input_hash, "model": proc.model.name},
            )
            result = Result(result.status, result.value, result.error, h)
        proc.result = result
        self.store.log("exit", proc.pid, result=result.to_dict())
        proc.done.set()

    # -------------------------------------------------------------- syscalls
    def _sys_exit(self, proc: Process, args: dict[str, Any]) -> Any:
        value = args["result"]
        if proc.spec.output_schema is not None:
            try:
                jsonschema.validate(value, proc.spec.output_schema)
            except jsonschema.ValidationError as e:
                raise KernelError(f"result does not match output schema: {e.message}") from None
        raise _Exit(Result(Status.OK, value))

    # ---------------------------------------------------------------- replay
    def recorded_replies(self, pid: int) -> list[ModelReply]:
        return [ModelReply.from_dict(e.data["reply"]) for e in self.store.events(pid=pid, kind="model_reply")]

    def replay(self, pid: int) -> Result:
        """Re-run a finished process from the log, substituting recorded model replies.

        Everything except the model is deterministic, so the replayed result
        must equal the original one; a difference means the kernel or a driver
        is non-deterministic.
        """
        spawn = next(self.store.events(pid=pid, kind="spawn"))
        spec = Spec.from_body(self.store.get(spawn.data["spec"]).body)
        input_ = self.store.get(spawn.data["input"]).body
        return self.run(spec, input_, model=ReplayModel(self.recorded_replies(pid)))


def _render_input(input: Any) -> str:
    if input is None:
        return "(no input)"
    return input if isinstance(input, str) else json.dumps(input, indent=2, default=str)


def _system_prompt(spec: Spec) -> str:
    parts = [spec.system]
    if spec.output_schema is not None:
        parts.append(
            "When you are done, call the exit tool. Its `result` must match this JSON Schema:\n"
            + json.dumps(spec.output_schema, indent=2)
        )
    return "\n\n".join(parts)


def _err(msg: str) -> str:
    return json.dumps({"error": msg})

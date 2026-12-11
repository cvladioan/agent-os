"""The kernel: deterministic, model-free. It holds every policy decision.

A process is a loop: ask the model for a turn, treat every tool call in the
reply as a proposed syscall, and let the kernel validate, execute and log it.
The model never touches the world directly.
"""

from __future__ import annotations

import collections
import itertools
import re
import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import jsonschema

from .budget import Account, Budget, BudgetExceeded
from .caps import Capability, CapTable
from .channels import CLOSED, Channel
from .drivers import Driver
from .models import Model, ReplayModel, ToolDef
from .spec import Spec
from .store import Store
from .types import KernelError, Message, ModelReply, Result, Status, ToolCall

_NAME_OK = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def tool_name(path: str) -> str:
    """The name a mounted tool is shown to the model under: /tools/jira/create -> tools__jira__create."""
    name = path.strip("/").replace("/", "__")
    if not _NAME_OK.match(name):
        raise ValueError(f"tool path {path!r} does not map to a valid tool name")
    return name


SIGNALS = ("TERM", "STOP", "CONT", "STEER")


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
    caps: list[str] = field(default_factory=list)
    children: set[int] = field(default_factory=set)
    tool_views: dict[str, str] = field(default_factory=dict)  # model-facing name -> tool path
    recorded_tool_results: list[Any] | None = None  # set during replay: drivers are not re-invoked
    account: Account | None = None
    depth: int = 0
    term: bool = False
    running: threading.Event = field(default_factory=threading.Event)  # cleared while STOPped
    steers: collections.deque = field(default_factory=collections.deque)
    context: list[Message] = field(default_factory=list)
    result: Result | None = None
    done: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        if self.done.is_set():
            return "exited"
        return "running" if self.running.is_set() else "stopped"


class Kernel:
    def __init__(self, store: Store | None = None, models: Mapping[str, Model] | None = None):
        self.store = store or Store()
        self.models: dict[str, Model] = dict(models or {})
        self.procs: dict[int, Process] = {}
        self._pids = itertools.count(1)
        self._lock = threading.RLock()
        self.syscalls: dict[str, Syscall] = {}
        self.caps = CapTable()
        self.mounts: dict[str, Driver] = {}
        self.channels: dict[str, Channel] = {}
        self._register_core_syscalls()

    # ------------------------------------------------------------------ setup
    def register_model(self, name: str, model: Model) -> None:
        self.models[name] = model

    def mount(self, prefix: str, driver: Driver) -> None:
        """Mount a driver; its tools appear at `<prefix>/<tool>`."""
        prefix = "/" + prefix.strip("/")
        if prefix in self.mounts:
            raise ValueError(f"{prefix} already mounted")
        for t in driver.tools():
            tool_name(f"{prefix}/{t.name}")  # fail early on unrepresentable names
        self.mounts[prefix] = driver
        self.store.log("mount", None, prefix=prefix, tools=[t.name for t in driver.tools()])

    def mint(self, rights: Any, pattern: str, **kw: Any) -> Capability:
        """Host-only: create a root capability to hand to a process at spawn."""
        cap = self.caps.mint(rights, pattern, **kw)
        self.store.log("mint", None, cap=cap.describe())
        return cap

    def revoke(self, cap: Capability | str) -> list[str]:
        cid = cap.id if isinstance(cap, Capability) else cap
        revoked = self.caps.revoke(cid)
        self.store.log("revoke", None, caps=revoked)
        return revoked

    def channel(self, name: str | None = None, schema: dict[str, Any] | None = None, bound: int = 16) -> Channel:
        """Create a typed, bounded channel at /chan/<name>."""
        with self._lock:
            name = name or f"c{len(self.channels) + 1}"
            if name in self.channels:
                raise ValueError(f"/chan/{name} exists")
            ch = Channel(name, schema, bound)
            self.channels[name] = ch
        self.store.log("channel", None, path=ch.path, schema=schema, bound=bound)
        return ch

    def _chan(self, path: str) -> Channel:
        prefix, _, name = path.rpartition("/")
        if prefix != "/chan" or name not in self.channels:
            raise KernelError(f"no such channel: {path}")
        return self.channels[name]

    def resolve_tool(self, path: str) -> tuple[Driver, ToolDef]:
        prefix, _, name = path.rpartition("/")
        driver = self.mounts.get(prefix)
        if driver is None:
            raise KernelError(f"no driver mounted at {prefix or '/'}")
        for t in driver.tools():
            if t.name == name:
                return driver, t
        raise KernelError(f"no such tool: {path}")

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
        obj_path = {"type": "string", "pattern": "^/"}
        self.register_syscall(Syscall(
            "read", "Read the latest version of an object in the namespace.",
            {"type": "object", "properties": {"path": obj_path}, "required": ["path"], "additionalProperties": False},
            self._sys_read))
        self.register_syscall(Syscall(
            "write", "Write a new version of an object at a path. Returns its content hash.",
            {"type": "object", "properties": {"path": obj_path, "body": {}, "type": {"type": "string"}},
             "required": ["path", "body"], "additionalProperties": False},
            self._sys_write))
        self.register_syscall(Syscall(
            "list", "List object paths under a directory.",
            {"type": "object", "properties": {"path": obj_path}, "required": ["path"], "additionalProperties": False},
            self._sys_list))
        self.register_syscall(Syscall(
            "call", "Invoke a mounted tool by path, e.g. /tools/jira/create.",
            {"type": "object", "properties": {"tool": obj_path, "args": {"type": "object"}},
             "required": ["tool", "args"], "additionalProperties": False},
            self._sys_call))
        self.register_syscall(Syscall(
            "spawn", "Start a child process from a spec path. `caps` lists capabilities to pass on, each "
            "optionally narrowed (rights, pattern, max_calls). Children can never get more than you hold.",
            {"type": "object", "properties": {
                "spec": obj_path, "input": {},
                "caps": {"type": "array", "items": {"type": "object", "properties": {
                    "cap": {"type": "string"}, "rights": {"type": "array", "items": {"type": "string"}},
                    "pattern": {"type": "string"}, "max_calls": {"type": "integer", "minimum": 0}},
                    "required": ["cap"], "additionalProperties": False}},
                "budget": {"type": "object", "properties": {
                    "tokens": {"type": "integer", "minimum": 0}, "tool_calls": {"type": "integer", "minimum": 0},
                    "spawns": {"type": "integer", "minimum": 0}, "wall_seconds": {"type": "number", "minimum": 0},
                    "max_depth": {"type": "integer", "minimum": 0}}, "additionalProperties": False}},
             "required": ["spec"], "additionalProperties": False},
            self._sys_spawn))
        self.register_syscall(Syscall(
            "wait", "Wait for one of your child processes and return its result.",
            {"type": "object", "properties": {"pid": {"type": "integer"}}, "required": ["pid"], "additionalProperties": False},
            self._sys_wait))
        self.register_syscall(Syscall(
            "send", "Send a message on a channel, e.g. /chan/tickets. It must match the channel's schema.",
            {"type": "object", "properties": {"chan": obj_path, "msg": {}}, "required": ["chan", "msg"],
             "additionalProperties": False},
            self._sys_send))
        self.register_syscall(Syscall(
            "recv", "Receive the next message from a channel. Returns {closed: true} when it is closed and empty.",
            {"type": "object", "properties": {"chan": obj_path, "timeout": {"type": "number", "minimum": 0}},
             "required": ["chan"], "additionalProperties": False},
            self._sys_recv))
        self.register_syscall(Syscall(
            "signal", "Send a signal to one of your children: TERM, STOP, CONT, or STEER with a message.",
            {"type": "object", "properties": {"pid": {"type": "integer"}, "sig": {"enum": list(SIGNALS)},
                                              "msg": {"type": "string"}},
             "required": ["pid", "sig"], "additionalProperties": False},
            self._sys_signal))
        self.register_syscall(Syscall(
            "budget", "Show your budget: limits, what you have used, and what is left.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            lambda proc, args: proc.account.snapshot() if proc.account else {}))
        self.register_syscall(Syscall(
            "caps", "List the capabilities you hold.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            self._sys_caps))

    # ------------------------------------------------------------- lifecycle
    def spawn(
        self,
        spec: Spec | str,
        input: Any = None,
        *,
        caps: Sequence[Capability | str] = (),
        parent: int | None = None,
        model: Model | None = None,
        budget: Budget | None = None,
        _recorded_tool_results: list[Any] | None = None,
    ) -> int:
        """Start a process from a spec (object, hash or path). Returns its pid.

        Called by the host, `caps` may be any capabilities. The process gets its
        own derived copy of each, so revoking one process never affects another,
        and everything it held is revoked when it exits.

        `budget` limits tokens, tool calls, spawns, wall time and spawn depth.
        A child's budget is carved out of its parent's remaining allowance and
        everything it spends is charged to its ancestors too."""
        if isinstance(spec, str):
            spec = Spec.load(self.store, spec)
        if spec.input_schema is not None:
            try:
                jsonschema.validate(input, spec.input_schema)
            except jsonschema.ValidationError as e:
                raise KernelError(f"input does not match {spec.name} input schema: {e.message}") from None
        spec_hash = self.store.put("spec", spec.to_body())
        input_hash = self.store.put("input", input)
        mdl = model or self.models.get(spec.model)
        if mdl is None:
            raise KernelError(f"no model registered as {spec.model!r}")
        parent_proc = self.procs.get(parent) if parent is not None else None
        if parent_proc is not None and parent_proc.account is not None:
            pacct = parent_proc.account
            depth_left = pacct.depth_left()
            if depth_left is not None and depth_left < 1:
                raise KernelError("spawn depth limit reached")
            left = pacct.remaining("spawns")
            if left is not None and left < 1:
                raise KernelError("spawn budget exhausted")
        with self._lock:
            pid = next(self._pids)
            proc = Process(pid, parent, spec, spec_hash, input, input_hash, mdl)
            proc.recorded_tool_results = _recorded_tool_results
            proc.running.set()
            if parent_proc is not None and parent_proc.account is not None:
                parent_proc.account.charge("spawns", 1)
                proc.account = parent_proc.account.child(pid, budget)
                proc.depth = parent_proc.depth + 1
            else:
                proc.account = Account.root(pid, budget)
            self.procs[pid] = proc
            if parent_proc is not None:
                parent_proc.children.add(pid)
        for c in caps:
            cid = c.id if isinstance(c, Capability) else c
            proc.caps.append(self.caps.attenuate(cid, holder=pid).id)
        proc.tool_views = self._tool_views(proc)
        self.store.log(
            "spawn", pid, parent=parent, spec=spec_hash, input=input_hash, model=mdl.name,
            caps=[self.caps.get(c).describe() for c in proc.caps], budget=proc.account.limits.to_dict(),
        )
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

    def signal(self, pid: int, sig: str, msg: str | None = None, *, sender: int | None = None) -> None:
        """Deliver a signal. Signals take effect between turns, never mid-call.

        TERM ends the process (status killed) and, with it, its children.
        STOP pauses it before its next turn; CONT resumes. STEER(msg) adds a
        steering message to its context before its next turn."""
        if sig not in SIGNALS:
            raise KernelError(f"unknown signal {sig}")
        proc = self._proc(pid)
        if proc.done.is_set():
            return
        self.store.log("signal", pid, sig=sig, msg=msg, sender=sender)
        if sig == "TERM":
            proc.term = True
            proc.running.set()  # wake a stopped process so it can die
        elif sig == "STOP":
            proc.running.clear()
        elif sig == "CONT":
            proc.running.set()
        elif sig == "STEER":
            if not msg:
                raise KernelError("STEER needs a message")
            proc.steers.append((sender, msg))

    def _deliver(self, proc: Process) -> None:
        """Turn boundary: act on pending signals and check the budget."""
        while not proc.running.is_set() and not proc.term:
            proc.running.wait(0.05)
        if proc.term:
            raise _Exit(Result(Status.KILLED, error="terminated by signal"))
        while proc.steers:
            sender, msg = proc.steers.popleft()
            who = "host" if sender is None else f"pid {sender}"
            proc.context.append(Message("user", f"[steering from {who}] {msg}"))
        assert proc.account is not None
        proc.account.check()
        left = proc.account.remaining("tokens")
        if left is not None and left <= 0:
            raise BudgetExceeded("tokens", 0, -left, proc.pid)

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
        for name, path in proc.tool_views.items():
            _, t = self.resolve_tool(path)
            tools.append(ToolDef(name, f"{t.description} (tool {path})", t.input_schema))
        system = _system_prompt(spec)
        try:
            return self._turns(proc, system, tools)
        except _Exit as e:
            return e.result
        except BudgetExceeded as e:
            self.store.log("budget_exceeded", proc.pid, budget=e.kind, limit=e.limit, used=e.used, owner=e.owner)
            return Result(Status.BUDGET_EXCEEDED, value={"kind": e.kind, "limit": e.limit, "used": e.used}, error=str(e))

    def _turns(self, proc: Process, system: str, tools: list[ToolDef]) -> Result:
        spec = proc.spec
        assert proc.account is not None
        for turn in range(spec.max_turns):
            self._deliver(proc)
            reply = proc.model.complete(system, list(proc.context), tools)
            self.store.log("model_reply", proc.pid, turn=turn, reply=reply.to_dict())
            proc.account.charge("tokens", reply.usage.get("input_tokens", 0) + reply.usage.get("output_tokens", 0))
            proc.context.append(Message("assistant", reply.text, reply.tool_calls, raw=reply.raw))
            if not reply.tool_calls:
                # Plain text with no schema is an implicit exit; otherwise ask for exit.
                if spec.output_schema is None:
                    return Result(Status.OK, reply.text)
                proc.context.append(
                    Message("user", "Call the exit tool with a result matching the output schema to finish.")
                )
                continue
            for call in reply.tool_calls:
                out = self.dispatch(proc, call)
                proc.context.append(Message("tool", out, tool_call_id=call.id))
        return Result(Status.BUDGET_EXCEEDED, value={"kind": "turns", "limit": spec.max_turns},
                      error=f"max_turns ({spec.max_turns}) reached")

    def dispatch(self, proc: Process, call: ToolCall) -> str:
        """Validate, check, execute and log one proposed syscall. Returns the text fed back to the model.

        Nothing the model writes can widen what happens here: an unknown name is
        refused, a direct tool name is just sugar for the `call` syscall, and
        every effect goes through a capability check."""
        name, args = call.name, call.args
        if name in proc.tool_views:
            name, args = "call", {"tool": proc.tool_views[name], "args": call.args}
        sc = self.syscalls.get(name)
        if sc is None or (name != "exit" and name not in proc.spec.tools and call.name not in proc.tool_views):
            self.store.log("syscall", proc.pid, name=call.name, args=call.args, ok=False, error="no such syscall")
            return _err(f"no such syscall: {call.name}")
        if name != "exit" and proc.account is not None:
            proc.account.charge("tool_calls", 1)  # raises BudgetExceeded, which ends the process
        try:
            jsonschema.validate(args, sc.input_schema)
            value = sc.handler(proc, args)
        except _Exit:
            raise
        except jsonschema.ValidationError as e:
            self.store.log("syscall", proc.pid, name=name, args=args, ok=False, error=e.message)
            return _err(f"invalid arguments: {e.message}")
        except KernelError as e:
            self.store.log("syscall", proc.pid, name=name, args=args, ok=False, error=str(e))
            return _err(str(e))
        except Exception as e:  # a driver failure is a failed syscall, not a crash
            self.store.log("syscall", proc.pid, name=name, args=args, ok=False, error=f"driver error: {e!r}")
            return _err(f"driver error: {e}")
        self.store.log("syscall", proc.pid, name=name, args=args, ok=True)
        return json.dumps(value, default=str) if not isinstance(value, str) else value

    def _tool_views(self, proc: Process) -> dict[str, str]:
        """Mounted tools this process could call, shown to it as direct tools.
        A process never learns the names of tools it holds no capability for."""
        views: dict[str, str] = {}
        for prefix, driver in self.mounts.items():
            for t in driver.tools():
                path = f"{prefix}/{t.name}"
                try:
                    self.caps.authorize(proc.caps, "call", path, consume=False)
                except KernelError:
                    continue
                views[tool_name(path)] = path
        return views

    def _finish(self, proc: Process, result: Result) -> None:
        if result.obj is None and result.status is Status.OK:
            h = self.store.put(
                "result",
                result.value,
                meta={"pid": proc.pid, "spec": proc.spec_hash, "input": proc.input_hash, "model": proc.model.name},
            )
            result = Result(result.status, result.value, result.error, h)
        proc.result = result
        for child in list(proc.children):
            c = self.procs.get(child)
            if c is not None and not c.done.is_set():
                self.signal(child, "TERM", sender=proc.pid)
        for cid in proc.caps:
            self.caps.revoke(cid)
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

    def _sys_read(self, proc: Process, args: dict[str, Any]) -> Any:
        path = args["path"]
        self.caps.authorize(proc.caps, "read", path)
        try:
            obj = self.store.get(self.store.resolve(path))
        except KeyError:
            raise KernelError(f"no such object: {path}") from None
        return {"path": path, "hash": obj.hash, "type": obj.type, "body": obj.body}

    def _sys_write(self, proc: Process, args: dict[str, Any]) -> Any:
        path = args["path"]
        self.caps.authorize(proc.caps, "write", path, args.get("body"))
        h = self.store.put(args.get("type", "doc"), args["body"], meta={"pid": proc.pid})
        version = self.store.bind(path, h)
        return {"path": path, "hash": h, "version": version}

    def _sys_list(self, proc: Process, args: dict[str, Any]) -> Any:
        path = args["path"].rstrip("/") or "/"
        self.caps.authorize(proc.caps, "read", path.rstrip("/") + "/*", consume=False)
        return [p for p in self.store.listdir(path) if self._can(proc, "read", p)]

    def _can(self, proc: Process, right: str, path: str) -> bool:
        try:
            self.caps.authorize(proc.caps, right, path, consume=False)
            return True
        except KernelError:
            return False

    def _sys_call(self, proc: Process, args: dict[str, Any]) -> Any:
        return self.invoke_tool(proc.caps, args["tool"], args["args"], pid=proc.pid, recorded=proc.recorded_tool_results)

    def invoke_tool(
        self, held: Sequence[str], path: str, targs: dict[str, Any], *, pid: int | None = None,
        recorded: list[Any] | None = None,
    ) -> dict[str, Any]:
        """The one path to a driver: schema check, capability check, log, call, store.

        Used by the `call` syscall and by deterministic pipeline stages, which
        hold capabilities like any process but have no model."""
        driver, tool = self.resolve_tool(path)
        try:
            jsonschema.validate(targs, tool.input_schema)
        except jsonschema.ValidationError as e:
            raise KernelError(f"invalid tool arguments: {e.message}") from None
        cap = self.caps.authorize(held, "call", path, targs)
        self.store.log("call", pid, tool=path, cap=cap.id, args=targs)
        if recorded is not None:
            if not recorded:
                raise KernelError("replay diverged: no more recorded tool results")
            out = recorded.pop(0)
        else:
            out = driver.call(tool.name, targs)
        h = self.store.put("tool_result", out, meta={"tool": path, "pid": pid})
        self.store.log("call_result", pid, tool=path, hash=h)
        return {"hash": h, "result": out}

    def _sys_send(self, proc: Process, args: dict[str, Any]) -> Any:
        ch = self._chan(args["chan"])
        self.caps.authorize(proc.caps, "write", ch.path, args["msg"])
        ch.send(args["msg"])
        return {"ok": True}

    def _sys_recv(self, proc: Process, args: dict[str, Any]) -> Any:
        ch = self._chan(args["chan"])
        self.caps.authorize(proc.caps, "read", ch.path)
        timeout = args.get("timeout")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:  # poll so that a blocked recv stays interruptible by TERM
            if proc.term:
                raise _Exit(Result(Status.KILLED, error="terminated by signal"))
            step = 0.05 if deadline is None else max(0.0, min(0.05, deadline - time.monotonic()))
            try:
                msg = ch.recv(step)
                break
            except TimeoutError:
                if deadline is not None and time.monotonic() >= deadline:
                    return {"timeout": True}
        return {"closed": True} if msg is CLOSED else {"msg": msg}

    def _sys_spawn(self, proc: Process, args: dict[str, Any]) -> Any:
        spec_path = args["spec"]
        self.caps.authorize(proc.caps, "spawn", spec_path)
        try:
            spec = Spec.load(self.store, spec_path)
        except (KeyError, TypeError) as e:
            raise KernelError(f"cannot exec {spec_path}: {e}") from None
        child_caps: list[Capability] = []
        try:
            for req in args.get("caps", []):
                if req["cap"] not in proc.caps:
                    raise KernelError(f"you do not hold {req['cap']}")
                child_caps.append(self.caps.attenuate(
                    req["cap"], rights=req.get("rights"), pattern=req.get("pattern"), max_calls=req.get("max_calls")))
            pid = self.spawn(spec, args.get("input"), caps=child_caps, parent=proc.pid,
                             budget=Budget.from_dict(args.get("budget")))
        except Exception:
            # the narrowed carriers stay live only while a child depends on them
            for c in child_caps:
                self.caps.revoke(c.id)
            raise
        return {"pid": pid}

    def _sys_wait(self, proc: Process, args: dict[str, Any]) -> Any:
        pid = args["pid"]
        if pid not in proc.children:
            raise KernelError(f"pid {pid} is not your child")
        child = self.procs[pid]
        while not child.done.wait(0.05):
            if proc.term:  # a blocked wait is interruptible by TERM
                raise _Exit(Result(Status.KILLED, error="terminated by signal"))
        return self.wait(pid).to_dict()

    def _sys_signal(self, proc: Process, args: dict[str, Any]) -> Any:
        if args["pid"] not in proc.children:
            raise KernelError(f"pid {args['pid']} is not your child")
        self.signal(args["pid"], args["sig"], args.get("msg"), sender=proc.pid)
        return {"ok": True}

    def _sys_caps(self, proc: Process, args: dict[str, Any]) -> Any:
        return [self.caps.get(c).describe() for c in proc.caps if self.caps.is_live(c)]

    # ---------------------------------------------------------------- replay
    def recorded_replies(self, pid: int) -> list[ModelReply]:
        return [ModelReply.from_dict(e.data["reply"]) for e in self.store.events(pid=pid, kind="model_reply")]

    def replay(self, pid: int) -> Result:
        """Re-run a finished process from the log.

        Model replies and tool results are substituted from the log (drivers are
        not re-invoked, so replay has no side effects), and the process gets
        fresh capabilities with the same shape as the originals. Everything else
        is deterministic, so the replayed result must equal the original; a
        difference means kernel behaviour changed, which is what replay is for.
        """
        spawn = next(self.store.events(pid=pid, kind="spawn"))
        spec = Spec.from_body(self.store.get(spawn.data["spec"]).body)
        input_ = self.store.get(spawn.data["input"]).body
        caps = [
            self.caps.mint(c["rights"], c["pattern"], max_calls=c["max_calls"], args_schema=c["args_schema"])
            for c in spawn.data.get("caps", [])
        ]
        tool_results = [self.store.get(e.data["hash"]).body for e in self.store.events(pid=pid, kind="call_result")]
        return self.run(
            spec, input_, caps=caps, model=ReplayModel(self.recorded_replies(pid)),
            budget=Budget.from_dict(spawn.data.get("budget")), _recorded_tool_results=tool_results,
        )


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

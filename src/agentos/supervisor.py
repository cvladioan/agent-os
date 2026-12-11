"""Supervisors, after Erlang/OTP: restart failed children, bound the restart
rate, and escalate when a child keeps failing.

A supervisor is userland. It uses only the kernel's public process API
(spawn, wait, signal) and holds no policy the kernel doesn't already enforce.
It runs no model, so it is cheap and deterministic.

Restart policies per child:
    permanent  always restart, even after a normal exit
    transient  restart only after an abnormal exit (the default)
    temporary  never restart

Strategies:
    one_for_one  restart only the child that failed
    one_for_all  when one child fails, terminate and restart all of them

If more than `max_restarts` restarts happen within `window` seconds, the
supervisor gives up: it terminates the remaining children, records an
escalation (status needs_human), and calls `on_give_up` if given.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .budget import Budget
from .caps import Capability
from .kernel import Kernel
from .spec import Spec
from .types import Result, Status

RESTARTS = ("permanent", "transient", "temporary")


@dataclass
class Child:
    id: str
    spec: Spec | str
    input: Any = None
    caps: Sequence[Capability | str] = ()
    budget: Budget | None = None
    restart: str = "transient"

    def __post_init__(self) -> None:
        if self.restart not in RESTARTS:
            raise ValueError(f"restart must be one of {RESTARTS}")


@dataclass
class Exit:
    child: str
    pid: int
    status: str
    error: str | None
    value: Any
    restart_no: int


@dataclass
class Report:
    status: str  # "ok" when every child finished, "needs_human" when it gave up, "stopped"
    exits: list[Exit] = field(default_factory=list)
    results: dict[str, Result] = field(default_factory=dict)  # last result per child
    escalation: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class Supervisor:
    def __init__(
        self,
        kernel: Kernel,
        children: Sequence[Child],
        *,
        strategy: str = "one_for_one",
        max_restarts: int = 3,
        window: float = 60.0,
        backoff: float = 0.0,
        on_give_up: Callable[[Report], None] | None = None,
        name: str = "supervisor",
    ):
        if strategy not in ("one_for_one", "one_for_all"):
            raise ValueError("strategy must be one_for_one or one_for_all")
        ids = [c.id for c in children]
        if len(set(ids)) != len(ids):
            raise ValueError("child ids must be unique")
        self.kernel, self.children = kernel, {c.id: c for c in children}
        self.strategy, self.max_restarts, self.window, self.backoff = strategy, max_restarts, window, backoff
        self.on_give_up, self.name = on_give_up, name
        self.pids: dict[str, int] = {}
        self.report = Report("running")
        self._restart_times: deque[float] = deque()
        self._restarts: dict[str, int] = {c: 0 for c in self.children}
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------- control
    def start(self) -> "Supervisor":
        self._log("start", strategy=self.strategy, children=list(self.children))
        for cid in self.children:
            self._spawn(cid)
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Report:
        self._stop.set()
        return self.wait()

    def wait(self, timeout: float | None = None) -> Report:
        if not self._done.wait(timeout):
            raise TimeoutError(f"{self.name} still running")
        return self.report

    def run(self, timeout: float | None = None) -> Report:
        return self.start().wait(timeout)

    # ------------------------------------------------------------ internals
    def _log(self, what: str, **data: Any) -> None:
        self.kernel.store.log("supervisor", None, name=self.name, event=what, **data)

    def _spawn(self, cid: str) -> None:
        c = self.children[cid]
        self.pids[cid] = self.kernel.spawn(c.spec, c.input, caps=c.caps, budget=c.budget)
        self._log("spawn", child=cid, child_pid=self.pids[cid], restart_no=self._restarts[cid])

    def _record(self, cid: str, pid: int, r: Result) -> None:
        self.report.results[cid] = r
        self.report.exits.append(Exit(cid, pid, r.status.value, r.error, r.value, self._restarts[cid]))
        self._log("exit", child=cid, child_pid=pid, status=r.status.value, error=r.error)

    def _should_restart(self, cid: str, r: Result) -> bool:
        policy = self.children[cid].restart
        return policy == "permanent" or (policy == "transient" and r.status is not Status.OK)

    def _intensity_ok(self) -> bool:
        now = time.monotonic()
        self._restart_times.append(now)
        while self._restart_times and now - self._restart_times[0] > self.window:
            self._restart_times.popleft()
        return len(self._restart_times) <= self.max_restarts

    def _terminate(self, cids: Sequence[str]) -> None:
        for cid in cids:
            pid = self.pids.get(cid)
            if pid is not None and not self.kernel.procs[pid].done.is_set():
                self.kernel.signal(pid, "TERM")
        for cid in cids:
            pid = self.pids.get(cid)
            if pid is not None:
                self._record(cid, pid, self.kernel.wait(pid))
                del self.pids[cid]

    def _give_up(self, cid: str, r: Result) -> None:
        self._terminate(list(self.pids))
        self.report.status = Status.NEEDS_HUMAN.value
        self.report.escalation = {
            "reason": f"more than {self.max_restarts} restarts in {self.window}s",
            "last_failure": {"child": cid, "status": r.status.value, "error": r.error, "value": r.value},
        }
        self._log("give_up", **self.report.escalation)
        if self.on_give_up is not None:
            self.on_give_up(self.report)

    def _loop(self) -> None:
        try:
            while self.pids:
                if self._stop.is_set():
                    self._terminate(list(self.pids))
                    self.report.status = "stopped"
                    return
                finished = [(cid, pid) for cid, pid in self.pids.items() if self.kernel.procs[pid].done.is_set()]
                if not finished:
                    time.sleep(0.01)
                    continue
                for cid, pid in finished:
                    if cid not in self.pids:
                        continue  # already handled by a one_for_all sweep
                    r = self.kernel.wait(pid)
                    del self.pids[cid]
                    self._record(cid, pid, r)
                    if not self._should_restart(cid, r):
                        continue
                    if not self._intensity_ok():
                        self._give_up(cid, r)
                        return
                    if self.backoff:
                        time.sleep(self.backoff * 2 ** min(self._restarts[cid], 6))
                    group = [cid]
                    if self.strategy == "one_for_all" and r.status is not Status.OK:
                        others = [o for o in self.pids]
                        self._terminate(others)
                        # temporary children are never restarted, even by one_for_all
                        group += [o for o in others if self.children[o].restart != "temporary"]
                    for g in group:
                        self._restarts[g] += 1
                        self._spawn(g)
            self.report.status = "ok"
        finally:
            self._log("done", status=self.report.status)
            self._done.set()

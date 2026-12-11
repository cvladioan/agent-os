"""Escalation: how a process asks a human (or a policy) for what it lacks.

Two things escalate:
  - a tainted process calling a high-impact tool (its context holds untrusted
    data, so the call might be an injection talking), and
  - the `escalate` syscall, where a process asks for a capability.

The kernel turns either into a `Request` and hands it to the configured
`Approver`. The process blocks until a `Decision` arrives (TERM still
interrupts it). The default approver denies everything.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

_ids = itertools.count(1)


@dataclass(frozen=True)
class Request:
    kind: str  # "call" (a tainted high-impact call) or "grant" (asking for a capability)
    pid: int | None
    spec: str | None
    taint: tuple[str, ...]
    tool: str | None = None
    args: Any = None
    right: str | None = None
    path: str | None = None
    reason: str | None = None
    id: int = field(default_factory=lambda: next(_ids))

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("id", "kind", "pid", "spec", "taint", "tool", "args", "right", "path", "reason")}


@dataclass(frozen=True)
class Decision:
    approved: bool
    reason: str = ""
    by: str = ""
    max_calls: int | None = 1  # for grants: how many uses the new capability allows
    allow_tainted: bool = True  # for grants: may a tainted process use it without asking again

    def to_dict(self) -> dict[str, Any]:
        return {"approved": self.approved, "reason": self.reason, "by": self.by,
                "max_calls": self.max_calls, "allow_tainted": self.allow_tainted}


class Ticket:
    def __init__(self, request: Request):
        self.request = request
        self.decision: Decision | None = None
        self._event = threading.Event()
        self.created = time.monotonic()

    def decide(self, decision: Decision) -> None:
        if self.decision is None:
            self.decision = decision
            self._event.set()

    def wait(self, timeout: float | None = None) -> Decision | None:
        self._event.wait(timeout)
        return self.decision


class Approver(Protocol):
    def submit(self, request: Request) -> Ticket: ...


class DenyAll:
    def submit(self, request: Request) -> Ticket:
        t = Ticket(request)
        t.decide(Decision(False, "no approver configured", by="kernel"))
        return t


class PolicyApprover:
    """Decide synchronously with a function. Useful for tests and for
    automatic rules ("drafts to our own domain are fine")."""

    def __init__(self, fn: Callable[[Request], Decision | bool], name: str = "policy"):
        self.fn, self.name = fn, name

    def submit(self, request: Request) -> Ticket:
        t = Ticket(request)
        d = self.fn(request)
        t.decide(d if isinstance(d, Decision) else Decision(bool(d), by=self.name))
        return t


class QueueApprover:
    """Hold requests until a human decides. A review UI (CLI, web page, chat)
    lists `pending()` and calls `approve` / `deny`. Undecided requests are
    denied after `timeout` seconds, if set."""

    def __init__(self, timeout: float | None = None, on_request: Callable[[Request], None] | None = None):
        self.timeout, self.on_request = timeout, on_request
        self._tickets: dict[int, Ticket] = {}
        self._lock = threading.Lock()

    def submit(self, request: Request) -> Ticket:
        t = Ticket(request)
        with self._lock:
            self._tickets[request.id] = t
        if self.timeout is not None:
            timer = threading.Timer(self.timeout, lambda: t.decide(Decision(False, "timed out", by="timeout")))
            timer.daemon = True
            timer.start()
        if self.on_request is not None:
            self.on_request(request)
        return t

    def pending(self) -> list[Request]:
        with self._lock:
            return [t.request for t in self._tickets.values() if t.decision is None]

    def wait_for_request(self, timeout: float | None = None) -> Request | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            p = self.pending()
            if p:
                return p[0]
            if deadline is not None and time.monotonic() > deadline:
                return None
            time.sleep(0.01)

    def approve(self, request_id: int, reason: str = "", by: str = "human", **kw: Any) -> None:
        self._tickets[request_id].decide(Decision(True, reason, by=by, **kw))

    def deny(self, request_id: int, reason: str = "", by: str = "human") -> None:
        self._tickets[request_id].decide(Decision(False, reason, by=by))

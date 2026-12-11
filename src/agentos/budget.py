"""Budgets: ulimit for agents. Inherited downward, charged upward.

A process's budget account is carved out of its parent's: the child's limits
can never exceed what the parent has left, and every unit the child spends is
also charged to every ancestor. So a runaway grandchild exhausts the whole
subtree's allowance, not just its own, the way a fork bomb hits a ulimit.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

# What can be metered. `tokens` = model input + output tokens; `tool_calls` =
# every syscall except exit; `wall_seconds` is checked between turns.
KINDS = ("tokens", "tool_calls", "spawns")


class BudgetExceeded(Exception):
    def __init__(self, kind: str, limit: float, used: float, owner: int | None):
        super().__init__(f"{kind} budget exceeded ({used} > {limit}) at pid {owner}")
        self.kind, self.limit, self.used, self.owner = kind, limit, used, owner


@dataclass(frozen=True)
class Budget:
    """Limits. None means "whatever the parent has left" (unlimited at root)."""

    tokens: int | None = None
    tool_calls: int | None = None
    spawns: int | None = None
    wall_seconds: float | None = None
    max_depth: int | None = None  # how many levels of descendants this process may create

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens, "tool_calls": self.tool_calls, "spawns": self.spawns,
            "wall_seconds": self.wall_seconds, "max_depth": self.max_depth,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Budget":
        return cls(**(d or {}))


@dataclass
class Account:
    owner: int | None
    limits: Budget
    parent: "Account | None" = None
    used: dict[str, float] = field(default_factory=lambda: {k: 0 for k in KINDS})
    started: float = field(default_factory=time.monotonic)
    deadline: float | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ---------------------------------------------------------- derivation
    def remaining(self, kind: str) -> float | None:
        """What this account can still spend of `kind`, counting every ancestor."""
        best: float | None = None
        acct: Account | None = self
        while acct is not None:
            lim = getattr(acct.limits, kind)
            if lim is not None:
                left = lim - acct.used[kind]
                best = left if best is None else min(best, left)
            acct = acct.parent
        return best

    def depth_left(self) -> int | None:
        best: int | None = None
        acct, hops = self, 0
        while acct is not None:
            if acct.limits.max_depth is not None:
                left = acct.limits.max_depth - hops
                best = left if best is None else min(best, left)
            acct, hops = acct.parent, hops + 1
        return best

    def child(self, owner: int, requested: Budget | None = None) -> "Account":
        """Carve a child account. Requested limits are clamped to what is left."""
        req = requested or Budget()

        def clamp(kind: str) -> Any:
            ask, left = getattr(req, kind), self.remaining(kind)
            if ask is None:
                return None  # share the parent's remaining allowance
            return ask if left is None else min(ask, max(left, 0))

        deadline = self.deadline
        if req.wall_seconds is not None:
            mine = time.monotonic() + req.wall_seconds
            deadline = mine if deadline is None else min(deadline, mine)
        depth_left = self.depth_left()
        max_depth = req.max_depth
        if depth_left is not None:
            max_depth = depth_left - 1 if max_depth is None else min(max_depth, depth_left - 1)
        acct = Account(
            owner,
            Budget(clamp("tokens"), clamp("tool_calls"), clamp("spawns"), req.wall_seconds, max_depth),
            parent=self,
        )
        acct.deadline = deadline
        return acct

    @classmethod
    def root(cls, owner: int | None, limits: Budget | None = None) -> "Account":
        limits = limits or Budget()
        acct = cls(owner, limits)
        if limits.wall_seconds is not None:
            acct.deadline = acct.started + limits.wall_seconds
        return acct

    # ------------------------------------------------------------- charging
    def charge(self, kind: str, n: float) -> None:
        """Spend n units here and in every ancestor. Raises BudgetExceeded if
        any account in the chain goes over (the spend is still recorded)."""
        over: BudgetExceeded | None = None
        acct: Account | None = self
        while acct is not None:
            with acct._lock:
                acct.used[kind] += n
                lim = getattr(acct.limits, kind)
                if over is None and lim is not None and acct.used[kind] > lim:
                    over = BudgetExceeded(kind, lim, acct.used[kind], acct.owner)
            acct = acct.parent
        if over is not None:
            raise over

    def check(self) -> None:
        """Raise if anything is already exhausted or the deadline has passed."""
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise BudgetExceeded("wall_seconds", self.limits.wall_seconds or 0, round(time.monotonic() - self.started, 3), self.owner)
        for kind in KINDS:
            left = self.remaining(kind)
            if left is not None and left < 0:
                raise BudgetExceeded(kind, 0, -left, self.owner)

    def snapshot(self) -> dict[str, Any]:
        return {"limits": self.limits.to_dict(), "used": dict(self.used),
                "remaining": {k: self.remaining(k) for k in KINDS}}

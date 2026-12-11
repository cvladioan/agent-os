"""Capabilities: unforgeable, attenuable, revocable authority.

A capability names a set of rights over a path pattern in the namespace, plus
optional caveats (call quota, expiry, a JSON Schema the arguments must match).
Processes hold capability ids; the kernel holds the capabilities. An id is a
random token, and the kernel only honours ids in the calling process's own
set, so authority cannot be guessed or borrowed.

Patterns are slash-separated. A segment `*` matches exactly one segment; a
final `**` matches any remainder (including nothing). Everything else is
literal.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

import jsonschema

from .types import KernelError

RIGHTS = frozenset({"read", "write", "call", "spawn"})


def _segments(p: str) -> list[str]:
    return [s for s in p.strip("/").split("/") if s] if p.strip("/") else []


def match(pattern: str, path: str) -> bool:
    """Does `pattern` match concrete `path`?"""
    pat, segs = _segments(pattern), _segments(path)
    for i, p in enumerate(pat):
        if p == "**":
            return i == len(pat) - 1
        if i >= len(segs):
            return False
        if p != "*" and p != segs[i]:
            return False
    return len(pat) == len(segs)


def covers(parent: str, child: str) -> bool:
    """Is every path matched by pattern `child` also matched by pattern `parent`?"""
    pp, cc = _segments(parent), _segments(child)
    for i, p in enumerate(pp):
        if p == "**":
            return i == len(pp) - 1
        if i >= len(cc):
            return False
        c = cc[i]
        if c == "**":
            return False  # child reaches deeper than a non-** parent segment allows
        if p == "*":
            continue
        if p != c:
            return False
    return len(pp) == len(cc)


@dataclass(frozen=True)
class Capability:
    id: str
    rights: frozenset[str]
    pattern: str
    max_calls: int | None = None  # quota over the cap's lifetime, shared with nothing
    expires_at: float | None = None
    args_schema: dict[str, Any] | None = None  # caveat: call args must also match this
    parent: str | None = None
    holder: int | None = None  # pid that holds it (None = root/host)
    allow_tainted: bool = False  # may a tainted process use it for high-impact tools without approval

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "rights": sorted(self.rights),
            "pattern": self.pattern,
            "max_calls": self.max_calls,
            "expires_at": self.expires_at,
            "args_schema": self.args_schema,
            "parent": self.parent,
            "allow_tainted": self.allow_tainted,
        }


@dataclass
class _Entry:
    cap: Capability
    used: int = 0
    revoked: bool = False
    children: set[str] = field(default_factory=set)


class CapTable:
    """The kernel's capability table. All authority decisions happen here."""

    def __init__(self) -> None:
        self._caps: dict[str, _Entry] = {}
        self._lock = threading.RLock()

    # minting and attenuation -----------------------------------------
    def mint(
        self,
        rights: Iterable[str],
        pattern: str,
        *,
        max_calls: int | None = None,
        ttl: float | None = None,
        args_schema: dict[str, Any] | None = None,
        holder: int | None = None,
        allow_tainted: bool = False,
    ) -> Capability:
        """Create a root capability. Only the host (not a process) can mint."""
        rights = frozenset(rights)
        if not rights <= RIGHTS:
            raise ValueError(f"unknown rights: {sorted(rights - RIGHTS)}")
        if args_schema is not None:
            jsonschema.Draft202012Validator.check_schema(args_schema)
        cap = Capability(
            id="cap_" + secrets.token_urlsafe(16),
            rights=rights,
            pattern=pattern,
            max_calls=max_calls,
            expires_at=time.time() + ttl if ttl else None,
            args_schema=args_schema,
            holder=holder,
            allow_tainted=allow_tainted,
        )
        with self._lock:
            self._caps[cap.id] = _Entry(cap)
        return cap

    def attenuate(
        self,
        cap_id: str,
        *,
        rights: Iterable[str] | None = None,
        pattern: str | None = None,
        max_calls: int | None = None,
        ttl: float | None = None,
        args_schema: dict[str, Any] | None = None,
        holder: int | None = None,
        allow_tainted: bool | None = None,
    ) -> Capability:
        """Derive a capability that is never stronger than its parent."""
        with self._lock:
            parent = self._live(cap_id)
            new_rights = frozenset(rights) if rights is not None else parent.rights
            if not new_rights <= parent.rights:
                raise KernelError(f"cannot amplify rights: {sorted(new_rights - parent.rights)} not in parent")
            new_pattern = pattern if pattern is not None else parent.pattern
            if not covers(parent.pattern, new_pattern):
                raise KernelError(f"pattern {new_pattern!r} is not within parent {parent.pattern!r}")
            remaining = None if parent.max_calls is None else parent.max_calls - self._caps[cap_id].used
            if max_calls is None:
                new_max = remaining
            elif remaining is not None and max_calls > remaining:
                raise KernelError(f"max_calls {max_calls} exceeds parent's remaining {remaining}")
            else:
                new_max = max_calls
            new_exp = time.time() + ttl if ttl else None
            if parent.expires_at is not None:
                new_exp = parent.expires_at if new_exp is None else min(new_exp, parent.expires_at)
            # caveats only accumulate: the child must satisfy both schemas
            schema = parent.args_schema
            if args_schema is not None:
                jsonschema.Draft202012Validator.check_schema(args_schema)
                schema = args_schema if schema is None else {"allOf": [schema, args_schema]}
            child = Capability(
                id="cap_" + secrets.token_urlsafe(16),
                rights=new_rights,
                pattern=new_pattern,
                max_calls=new_max,
                expires_at=new_exp,
                args_schema=schema,
                parent=cap_id,
                holder=holder,
                allow_tainted=parent.allow_tainted and (allow_tainted is not False),
            )
            self._caps[child.id] = _Entry(child)
            self._caps[cap_id].children.add(child.id)
            return child

    def revoke(self, cap_id: str) -> list[str]:
        """Revoke a capability and, transitively, everything derived from it."""
        out: list[str] = []
        with self._lock:
            stack = [cap_id]
            while stack:
                cid = stack.pop()
                e = self._caps.get(cid)
                if e is None or e.revoked:
                    continue
                e.revoked = True
                out.append(cid)
                stack.extend(e.children)
        return out

    # checks ------------------------------------------------------------
    def get(self, cap_id: str) -> Capability:
        with self._lock:
            return self._caps[cap_id].cap

    def is_live(self, cap_id: str) -> bool:
        try:
            self._live(cap_id)
            return True
        except KernelError:
            return False

    def _live(self, cap_id: str) -> Capability:
        e = self._caps.get(cap_id)
        if e is None:
            raise KernelError("no such capability")
        if e.revoked:
            raise KernelError("capability revoked")
        if e.cap.expires_at is not None and time.time() > e.cap.expires_at:
            raise KernelError("capability expired")
        # a capability is only as live as its whole chain
        if e.cap.parent is not None:
            self._live(e.cap.parent)
        return e.cap

    def authorize(self, held: Iterable[str], right: str, path: str, args: Any = None, *, consume: bool = True) -> Capability:
        """Find a held, live capability granting `right` on `path` whose caveats
        `args` satisfy. Consumes one unit of quota from it (and its ancestors).
        Raises KernelError naming why nothing matched."""
        reasons: list[str] = []
        with self._lock:
            for cid in held:
                try:
                    cap = self._live(cid)
                except KernelError as e:
                    reasons.append(str(e))
                    continue
                if right not in cap.rights or not match(cap.pattern, path):
                    continue
                if cap.args_schema is not None and args is not None:
                    try:
                        jsonschema.validate(args, cap.args_schema)
                    except jsonschema.ValidationError as e:
                        reasons.append(f"caveat failed: {e.message}")
                        continue
                if not self._has_quota(cid):
                    reasons.append("quota exhausted")
                    continue
                if consume:
                    self._consume(cid)
                return cap
        why = f"; {'; '.join(dict.fromkeys(reasons))}" if reasons else ""
        raise KernelError(f"permission denied: no capability for {right} {path}{why}")

    def _has_quota(self, cid: str | None) -> bool:
        while cid is not None:
            e = self._caps[cid]
            if e.cap.max_calls is not None and e.used >= e.cap.max_calls:
                return False
            cid = e.cap.parent
        return True

    def _consume(self, cid: str | None) -> None:
        while cid is not None:
            e = self._caps[cid]
            e.used += 1
            cid = e.cap.parent

    def usage(self, cap_id: str) -> int:
        with self._lock:
            return self._caps[cap_id].used

    def rebind(self, cap: Capability, holder: int) -> Capability:
        with self._lock:
            e = self._caps[cap.id]
            e.cap = replace(e.cap, holder=holder)
            return e.cap

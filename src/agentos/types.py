"""Core value types shared by the kernel and userland."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


class Status(str, enum.Enum):
    """Exit statuses. Richer than an int so supervisors can react differently."""

    OK = "ok"
    ERROR = "error"
    REFUSED = "refused"
    BUDGET_EXCEEDED = "budget_exceeded"
    NEEDS_HUMAN = "needs_human"
    KILLED = "killed"


@dataclass(frozen=True)
class Result:
    """The typed result of a process: what `wait` returns."""

    status: Status
    value: Any = None
    error: str | None = None
    obj: str | None = None  # hash of the stored result object, if any
    taint: frozenset[str] = frozenset()  # labels of untrusted data that flowed into this result

    @property
    def ok(self) -> bool:
        return self.status is Status.OK

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status.value, "value": self.value, "error": self.error, "obj": self.obj,
                "taint": sorted(self.taint)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Result":
        return cls(Status(d["status"]), d.get("value"), d.get("error"), d.get("obj"), frozenset(d.get("taint", ())))


@dataclass(frozen=True)
class ToolCall:
    """A syscall proposed by the model. The kernel decides whether it happens."""

    id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ModelReply:
    """One model turn: optional text plus zero or more proposed tool calls."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    # Provider-native content blocks, echoed back unchanged on the next turn
    # (some providers require their own blocks, e.g. thinking, to be replayed).
    raw: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in self.tool_calls],
            "usage": dict(self.usage),
            "raw": self.raw,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelReply":
        return cls(
            text=d.get("text", ""),
            tool_calls=tuple(ToolCall(c["id"], c["name"], c["args"]) for c in d.get("tool_calls", [])),
            usage=dict(d.get("usage", {})),
            raw=d.get("raw"),
        )


@dataclass
class Message:
    """A context entry. `role` is system, user, assistant or tool."""

    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    raw: Any = None  # provider-native blocks for assistant turns


class KernelError(Exception):
    """A syscall the kernel rejected. Surfaces to the process as a failed call."""

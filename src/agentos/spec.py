"""Agent specs: the executable format. A spec is an object you exec."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .store import Store


@dataclass(frozen=True)
class Spec:
    name: str
    system: str
    model: str = "default"
    output_schema: dict[str, Any] | None = None
    input_schema: dict[str, Any] | None = None  # checked by the kernel at spawn
    max_turns: int = 16
    tools: tuple[str, ...] = field(default_factory=tuple)  # syscalls the model is told about, besides exit

    def to_body(self) -> dict[str, Any]:
        d = asdict(self)
        d["tools"] = list(self.tools)
        return d

    @classmethod
    def from_body(cls, body: dict[str, Any]) -> "Spec":
        body = dict(body)
        body["tools"] = tuple(body.get("tools", ()))
        return cls(**body)

    def save(self, store: Store, path: str | None = None) -> str:
        h = store.put("spec", self.to_body())
        if path:
            store.bind(path, h)
        return h

    @classmethod
    def load(cls, store: Store, ref: str) -> "Spec":
        """Load by hash or by namespace path."""
        h = ref if store.has(ref) else store.resolve(ref)
        obj = store.get(h)
        if obj.type != "spec":
            raise TypeError(f"{ref} is a {obj.type}, not a spec")
        return cls.from_body(obj.body)

"""Typed channels: the pipe. Structured messages, a schema, a bound.

`send` validates against the channel's JSON Schema and blocks when the buffer
is full (backpressure). `recv` blocks until a message arrives or the channel is
closed and drained, in which case it returns `CLOSED`.
"""

from __future__ import annotations

import collections
import threading
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from .types import KernelError


class _Closed:
    def __repr__(self) -> str:
        return "CLOSED"


CLOSED: Any = _Closed()


@dataclass
class Channel:
    name: str
    schema: dict[str, Any] | None = None
    bound: int = 16
    _buf: collections.deque = field(default_factory=collections.deque, repr=False)
    _cv: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _closed: bool = False
    sent: int = 0

    def __post_init__(self) -> None:
        if self.bound < 1:
            raise ValueError("bound must be >= 1")
        if self.schema is not None:
            jsonschema.Draft202012Validator.check_schema(self.schema)

    @property
    def path(self) -> str:
        return f"/chan/{self.name}"

    def validate(self, msg: Any) -> None:
        if self.schema is not None:
            try:
                jsonschema.validate(msg, self.schema)
            except jsonschema.ValidationError as e:
                raise KernelError(f"message does not match {self.path} schema: {e.message}") from None

    def send(self, msg: Any, timeout: float | None = None, taint: frozenset[str] = frozenset()) -> None:
        """Send a message. `taint` travels with it, so untrusted data stays
        labelled as it crosses process boundaries."""
        self.validate(msg)
        with self._cv:
            if not self._cv.wait_for(lambda: self._closed or len(self._buf) < self.bound, timeout):
                raise TimeoutError(f"{self.path} full")
            if self._closed:
                raise KernelError(f"{self.path} is closed")
            self._buf.append((msg, frozenset(taint)))
            self.sent += 1
            self._cv.notify_all()

    def recv_labeled(self, timeout: float | None = None) -> Any:
        """Like recv, but returns (msg, taint) or CLOSED."""
        with self._cv:
            if not self._cv.wait_for(lambda: self._closed or self._buf, timeout):
                raise TimeoutError(f"{self.path} empty")
            if self._buf:
                item = self._buf.popleft()
                self._cv.notify_all()
                return item
            return CLOSED

    def recv(self, timeout: float | None = None) -> Any:
        item = self.recv_labeled(timeout)
        return CLOSED if item is CLOSED else item[0]

    def labeled(self):
        while (item := self.recv_labeled()) is not CLOSED:
            yield item

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    def __iter__(self):
        while (msg := self.recv()) is not CLOSED:
            yield msg

"""Model adapters. A model is the CPU: it proposes, it never enforces.

The kernel only depends on the `Model` protocol. `ScriptedModel` and
`ReplayModel` make runs deterministic for tests and replay; `AnthropicModel`
talks to the Claude API and is imported lazily so the kernel has no hard
dependency on any provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol, Sequence

from .types import Message, ModelReply, ToolCall


@dataclass(frozen=True)
class ToolDef:
    """What the model is told about a syscall it may propose."""

    name: str
    description: str
    input_schema: dict[str, Any]


class Model(Protocol):
    name: str

    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply: ...


class ScriptedModel:
    """Returns pre-baked replies in order. Each item is a ModelReply or a callable
    taking the current messages and returning one, so tests can react to input."""

    def __init__(self, replies: Iterable[ModelReply | Callable[[Sequence[Message]], ModelReply]], name: str = "scripted"):
        self._replies = list(replies)
        self.name = name
        self.calls: list[list[Message]] = []

    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply:
        self.calls.append(list(messages))
        if not self._replies:
            raise RuntimeError("ScriptedModel ran out of replies")
        nxt = self._replies.pop(0)
        return nxt(messages) if callable(nxt) else nxt


class FunctionModel:
    """A stateless model backed by a Python function of (system, messages).
    Safe to share between concurrent processes; handy for tests and mocks."""

    def __init__(self, fn: Callable[[str, Sequence[Message]], ModelReply], name: str = "function"):
        self._fn = fn
        self.name = name

    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply:
        return self._fn(system, messages)


class ReplayModel:
    """Replays the model replies recorded in the event log, in order."""

    def __init__(self, replies: Sequence[ModelReply], name: str = "replay"):
        self._replies = list(replies)
        self.name = name

    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply:
        if not self._replies:
            raise RuntimeError("replay diverged: no more recorded model replies")
        return self._replies.pop(0)


def exit_tool_reply(value: Any, call_id: str = "exit-1", text: str = "") -> ModelReply:
    """Convenience: a reply that proposes exit(value)."""
    return ModelReply(text=text, tool_calls=(ToolCall(call_id, "exit", {"result": value}),))


class AnthropicModel:
    """Claude via the official SDK, using a manual tool loop (the kernel is the harness)."""

    def __init__(self, model: str = "claude-opus-5-5", max_tokens: int = 16000, effort: str | None = None, client: Any = None):
        if client is None:
            import anthropic  # lazy: optional dependency

            client = anthropic.Anthropic()
        self._client = client
        self.name = model
        self._max_tokens = max_tokens
        self._effort = effort

    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply:
        kwargs: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": self._to_api(messages),
        }
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools
            ]
        if self._effort:
            kwargs["output_config"] = {"effort": self._effort}
        resp = self._client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            return ModelReply(text="[refused]", usage=_usage(resp), raw=[b.to_dict() for b in resp.content])
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = tuple(ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use")
        return ModelReply(text=text, tool_calls=calls, usage=_usage(resp), raw=[b.to_dict() for b in resp.content])

    @staticmethod
    def _to_api(messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant":
                content = m.raw if m.raw is not None else _assistant_blocks(m)
                out.append({"role": "assistant", "content": content})
            elif m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # all tool results for one turn go in a single user message
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) and all(
                    b.get("type") == "tool_result" for b in out[-1]["content"]
                ):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": "user", "content": m.content})
        return out


def _assistant_blocks(m: Message) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if m.content:
        blocks.append({"type": "text", "text": m.content})
    blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.tool_calls]
    return blocks


def _usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    return {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0}

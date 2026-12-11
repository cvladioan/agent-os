"""OpenAI-compatible model backend (chat completions + embeddings).

Works with any server that speaks the OpenAI REST API: vLLM, llama.cpp,
Ollama, LiteLLM, hosted proxies. Uses only the standard library, so it adds no
dependency. Configuration comes from the environment (or keyword arguments):

    LLM_MODEL            model name, e.g. gemma4
    OPENAI_BASE_URL      e.g. https://host/llm/v1/
    OPENAI_KEY           bearer token (OPENAI_API_KEY is accepted too)
    EMBEDDINGS_BASE_URL  base URL for /embeddings (defaults to OPENAI_BASE_URL)
    EMBEDDINGS_MODEL     embeddings model name (optional)
    LLM_TOOL_MODE        native (default) or prompt: describe tools in the system
                         prompt and parse a JSON tool call from the reply, for
                         servers without function calling
    LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_TIMEOUT
    LLM_USER_AGENT       defaults to agentos/0.1 (some CDNs block urllib's default)

The key is only ever placed in the Authorization header. It is never logged,
stored in the event log, or included in error messages.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

from .models import ToolDef
from .types import Message, ModelReply, ToolCall

_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_ids = itertools.count(1)


def _env(*names: str, default: str | None = None) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default


class _Http:
    """Minimal JSON-over-HTTPS client with retries. Redacts the key from errors."""

    def __init__(self, base_url: str, api_key: str | None, timeout: float, retries: int):
        if not base_url:
            raise ValueError("no base URL: set OPENAI_BASE_URL")
        self.base_url = base_url.rstrip("/") + "/"
        self._key = api_key
        self.timeout = timeout
        self.retries = retries

    def _redact(self, s: str) -> str:
        return s.replace(self._key, "***") if self._key else s

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, body)

    def get(self, path: str) -> dict[str, Any]:
        return self._request("GET", path, None)

    def _request(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        url = self.base_url + path.lstrip("/")
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "User-Agent": _env("LLM_USER_AGENT", default="agentos/0.1")}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                detail = self._redact(e.read().decode(errors="replace")[:500])
                last = RuntimeError(f"{method} {path}: HTTP {e.code}: {detail}")
                if e.code not in _RETRY_STATUS:
                    raise last from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last = RuntimeError(f"{method} {path}: {self._redact(repr(e))}")
            if attempt < self.retries:
                time.sleep(min(30.0, 1.5 * 2**attempt) + random.random())
        assert last is not None
        raise last


class OpenAIModel:
    """A Model for any OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        tool_mode: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        retries: int = 4,
        extra_body: dict[str, Any] | None = None,
    ):
        self.name = model or _env("LLM_MODEL") or "gpt-4o-mini"
        self._http = _Http(
            base_url or _env("OPENAI_BASE_URL", default="https://api.openai.com/v1/"),
            api_key or _env("OPENAI_KEY", "OPENAI_API_KEY"),
            float(timeout or _env("LLM_TIMEOUT", default="180")),
            retries,
        )
        self.tool_mode = (tool_mode or _env("LLM_TOOL_MODE", default="native")).lower()
        if self.tool_mode not in ("native", "prompt"):
            raise ValueError("tool_mode must be native or prompt")
        t = temperature if temperature is not None else _env("LLM_TEMPERATURE")
        self.temperature = float(t) if t is not None else None
        self.max_tokens = int(max_tokens or _env("LLM_MAX_TOKENS", default="4096"))
        self.extra_body = dict(extra_body or {})

    # ------------------------------------------------------------------ API
    def complete(self, system: str, messages: Sequence[Message], tools: Sequence[ToolDef]) -> ModelReply:
        native = self.tool_mode == "native"
        sys_text = system if native or not tools else system + "\n\n" + _tool_prompt(tools)
        body: dict[str, Any] = {
            "model": self.name,
            "messages": [{"role": "system", "content": sys_text}] + self._to_api(messages, native),
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if native and tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.input_schema}}
                for t in tools
            ]
            body["tool_choice"] = "auto"
        resp = self._http.post("chat/completions", body)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        if isinstance(text, list):  # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        calls = tuple(_parse_native(c) for c in msg.get("tool_calls") or [])
        if not calls and tools:
            # Prompt mode, or a native-mode server that wrote the call as text.
            calls, text = _parse_text_calls(text, {t.name for t in tools})
        u = resp.get("usage") or {}
        usage = {"input_tokens": int(u.get("prompt_tokens") or 0), "output_tokens": int(u.get("completion_tokens") or 0)}
        return ModelReply(text=text, tool_calls=calls, usage=usage)

    @staticmethod
    def _to_api(messages: Sequence[Message], native: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant":
                if native:
                    d: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                    if m.tool_calls:
                        d["tool_calls"] = [
                            {"id": c.id, "type": "function",
                             "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                            for c in m.tool_calls
                        ]
                    if d["content"] is None and not m.tool_calls:
                        d["content"] = ""
                    out.append(d)
                else:
                    calls = "\n".join(json.dumps({"tool": c.name, "args": c.args}) for c in m.tool_calls)
                    out.append({"role": "assistant", "content": "\n".join(x for x in (m.content, calls) if x)})
            elif m.role == "tool":
                if native:
                    out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
                else:
                    out.append({"role": "user", "content": f"Tool result:\n{m.content}"})
            else:
                out.append({"role": "user", "content": m.content})
        return out


class OpenAIEmbeddings:
    """Embeddings from an OpenAI-compatible /embeddings endpoint."""

    def __init__(self, model: str | None = None, *, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 60.0, retries: int = 3):
        self._http = _Http(
            base_url or _env("EMBEDDINGS_BASE_URL", "OPENAI_BASE_URL", default=""),
            api_key or _env("EMBEDDINGS_KEY", "OPENAI_KEY", "OPENAI_API_KEY"),
            timeout, retries,
        )
        self.model = model or _env("EMBEDDINGS_MODEL")

    def _model(self) -> str:
        if not self.model:  # ask the server what it serves
            data = self._http.get("models").get("data") or []
            if not data:
                raise RuntimeError("set EMBEDDINGS_MODEL: the server lists no models")
            self.model = data[0]["id"]
        return self.model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        resp = self._http.post("embeddings", {"model": self._model(), "input": list(texts)})
        rows = sorted(resp.get("data") or [], key=lambda r: r.get("index", 0))
        return [r["embedding"] for r in rows]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------- parsing
def _parse_native(c: dict[str, Any]) -> ToolCall:
    fn = c.get("function") or {}
    raw = fn.get("arguments")
    args = raw if isinstance(raw, dict) else _loads_lenient(raw or "{}")
    if not isinstance(args, dict):
        args = {"_unparseable_arguments": str(raw)[:500]}
    return ToolCall(c.get("id") or f"call-{next(_ids)}", fn.get("name", ""), args)


def _loads_lenient(s: str) -> Any:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _json_objects(text: str) -> list[tuple[int, int, Any]]:
    """Every top-level JSON object embedded in text, with its span."""
    dec = json.JSONDecoder()
    out: list[tuple[int, int, Any]] = []
    i = 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        out.append((i, end, obj))
        i = end
    return out


def _parse_text_calls(text: str, names: set[str]) -> tuple[tuple[ToolCall, ...], str]:
    """Find JSON tool calls written as text: {"tool": name, "args": {...}} or
    {"name": name, "arguments": {...}}. Returns the calls and the remaining text."""
    calls: list[ToolCall] = []
    spans: list[tuple[int, int]] = []
    for start, end, obj in _json_objects(text):
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool") or obj.get("name") or obj.get("function")
        args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
        if isinstance(args, str):
            args = _loads_lenient(args)
        if isinstance(name, str) and name in names and isinstance(args, dict):
            calls.append(ToolCall(f"call-{next(_ids)}", name, args))
            spans.append((start, end))
    for start, end in reversed(spans):
        text = text[:start] + text[end:]
    text = re.sub(r"```(?:json|tool_code)?\s*```", "", text).strip()
    return tuple(calls), text


def _tool_prompt(tools: Sequence[ToolDef]) -> str:
    lines = [
        "You can call tools. To call one, reply with a JSON object on its own line, exactly like:",
        '{"tool": "<name>", "args": {...}}',
        "You may call several tools in one reply, one JSON object per line. Tool results come back "
        "in the next message. Available tools:",
    ]
    for t in tools:
        lines.append(f"- {t.name}: {t.description}\n  args schema: {json.dumps(t.input_schema)}")
    return "\n".join(lines)

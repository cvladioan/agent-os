"""Drivers: adapters between the kernel and the outside world.

A driver is mounted at a prefix such as `/tools/jira`; its tools then live at
`/tools/jira/<tool>`. Only the kernel calls drivers, and only after a
capability check, so a driver never needs to know who is calling.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence, get_type_hints

from .models import ToolDef


class Driver(Protocol):
    def tools(self) -> Sequence[ToolDef]: ...

    def call(self, tool: str, args: dict[str, Any]) -> Any: ...


_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _schema_for(fn: Callable[..., Any]) -> dict[str, Any]:
    hints = get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, p in inspect.signature(fn).parameters.items():
        t = hints.get(name)
        props[name] = {"type": _PY_TO_JSON[t]} if t in _PY_TO_JSON else {}
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


@dataclass
class _Fn:
    fn: Callable[..., Any]
    tooldef: ToolDef


class FunctionDriver:
    """Expose plain Python functions as tools. Schemas come from type hints
    unless given explicitly."""

    def __init__(self) -> None:
        self._fns: dict[str, _Fn] = {}

    def tool(
        self, fn: Callable[..., Any] | None = None, *, name: str | None = None, schema: dict[str, Any] | None = None
    ) -> Any:
        def deco(f: Callable[..., Any]) -> Callable[..., Any]:
            n = name or f.__name__
            self._fns[n] = _Fn(f, ToolDef(n, (f.__doc__ or n).strip(), schema or _schema_for(f)))
            return f

        return deco(fn) if fn is not None else deco

    def tools(self) -> Sequence[ToolDef]:
        return [f.tooldef for f in self._fns.values()]

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        if tool not in self._fns:
            raise KeyError(tool)
        return self._fns[tool].fn(**args)


class MCPDriver:
    """Mount an MCP server (stdio transport) as a driver.

    MCP is effectively a driver ABI: the server lists tools with JSON Schemas,
    and the kernel calls them after its own capability and schema checks. The
    MCP session runs on a private event loop thread so the kernel stays
    synchronous. Requires the `mcp` package (`pip install agentos[mcp]`).
    """

    def __init__(self, command: str, args: Sequence[str] = (), env: dict[str, str] | None = None, timeout: float = 60.0):
        import asyncio
        import threading

        self._timeout = timeout
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._session: Any = None
        self._tools: list[ToolDef] = []
        self._stop: Any = None
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-driver", daemon=True)
        self._thread.start()
        self._main_future = asyncio.run_coroutine_threadsafe(self._main(command, list(args), env), self._loop)
        if not self._ready.wait(timeout):
            self.close()
            raise TimeoutError("MCP server did not initialize in time")
        if self._error is not None:
            self.close()
            raise RuntimeError(f"MCP server failed to start: {self._error!r}") from self._error

    async def _main(self, command: str, args: list[str], env: dict[str, str] | None) -> None:
        import asyncio

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._stop = asyncio.Event()
        try:
            async with stdio_client(StdioServerParameters(command=command, args=args, env=env)) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    self._tools = [
                        ToolDef(t.name, (t.description or t.name).strip(), dict(_attr(t, "input_schema", "inputSchema") or {"type": "object"}))
                        for t in listed.tools
                    ]
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as e:  # surface startup failures to the constructor
            self._error = e
            self._ready.set()

    def tools(self) -> Sequence[ToolDef]:
        return list(self._tools)

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        import asyncio

        fut = asyncio.run_coroutine_threadsafe(self._session.call_tool(tool, args), self._loop)
        res = fut.result(self._timeout)
        if _attr(res, "is_error", "isError"):
            raise RuntimeError(_mcp_text(res) or "MCP tool error")
        structured = _attr(res, "structured_content", "structuredContent")
        return structured if structured is not None else _mcp_text(res)

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._main_future.result(10)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)


def _mcp_text(res: Any) -> str:
    return "\n".join(getattr(b, "text", "") for b in getattr(res, "content", []) if getattr(b, "type", "") == "text")


def _attr(obj: Any, *names: str) -> Any:
    """Field access that works across MCP SDK 1.x (camelCase) and 2.x (snake_case)."""
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    return None

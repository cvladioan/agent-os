import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from agentos import Kernel, ModelReply, ScriptedModel, Spec, Store, ToolCall, exit_tool_reply  # noqa: E402
from agentos.drivers import MCPDriver  # noqa: E402

SERVER = str(Path(__file__).with_name("mcp_echo_server.py"))


@pytest.fixture
def echo():
    d = MCPDriver(sys.executable, [SERVER])
    yield d
    d.close()


def test_mcp_server_mounts_as_driver_and_is_cap_checked(echo):
    k = Kernel(Store())
    k.mount("/tools/echo", echo)
    k.register_model("default", ScriptedModel([
        ModelReply(tool_calls=(ToolCall("c1", "tools__echo__shout", {"text": "hi"}),)),
        lambda msgs: exit_tool_reply(msgs[-1].content),
    ]))
    r = k.run(Spec("s", "x"), None, caps=[k.mint({"call"}, "/tools/echo/shout")])
    assert r.ok and "HI" in r.value

    # same process shape, no capability: the MCP server is never reached
    k.register_model("default", ScriptedModel([
        ModelReply(tool_calls=(ToolCall("c1", "call", {"tool": "/tools/echo/shout", "args": {"text": "hi"}}),)),
        exit_tool_reply("denied"),
    ]))
    calls_before = len(list(k.store.events(kind="call")))
    r = k.run(Spec("s", "x", tools=("call",)), None)
    assert r.ok and len(list(k.store.events(kind="call"))) == calls_before

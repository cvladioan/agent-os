import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentos import Kernel, Spec, Store
from agentos.models import ToolDef
from agentos.openai_compat import OpenAIEmbeddings, OpenAIModel, _parse_text_calls
from agentos.types import Message

KEY = "sk-test-secret-123"


class Fake:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []


@pytest.fixture
def server():
    fake = Fake([])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                  "ua": self.headers.get("User-Agent"), "body": body})
            code, reply = fake.replies.pop(0)
            self._send(code, reply)

        def do_GET(self):
            self._send(200, {"data": [{"id": "embed-1"}]})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{srv.server_port}/v1/"
    yield fake
    srv.shutdown()


def chat(content=None, tool_calls=None, p=10, c=5):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return 200, {"choices": [{"message": msg}], "usage": {"prompt_tokens": p, "completion_tokens": c}}


def test_native_tool_loop_through_kernel(server, monkeypatch):
    monkeypatch.setenv("OPENAI_KEY", KEY)
    server.replies = [
        chat(tool_calls=[{"id": "t1", "type": "function",
                          "function": {"name": "exit", "arguments": json.dumps({"result": {"answer": 4}})}}]),
    ]
    model = OpenAIModel("gemma4", base_url=server.url)
    spec = Spec("q", "Answer.", output_schema={"type": "object", "properties": {"answer": {"type": "integer"}},
                                               "required": ["answer"]})
    r = Kernel(Store(), {"default": model}).run(spec, "2+2?")
    assert r.ok and r.value == {"answer": 4}
    req = server.requests[0]
    assert req["auth"] == f"Bearer {KEY}"
    assert req["ua"] == "agentos/0.1"
    assert req["body"]["model"] == "gemma4"
    assert req["body"]["messages"][0]["role"] == "system"
    assert req["body"]["tools"][0]["function"]["name"] == "exit"


def test_message_conversion_and_usage(server):
    server.replies = [chat("done", p=7, c=3)]
    model = OpenAIModel("m", base_url=server.url, api_key=KEY)
    from agentos.types import ToolCall
    msgs = [Message("user", "hi"), Message("assistant", "", (ToolCall("a", "read", {"path": "/x"}),)),
            Message("tool", '{"ok": 1}', tool_call_id="a")]
    reply = model.complete("sys", msgs, [ToolDef("read", "Read", {"type": "object"})])
    assert reply.text == "done" and reply.usage == {"input_tokens": 7, "output_tokens": 3}
    api = server.requests[0]["body"]["messages"]
    assert api[2]["tool_calls"][0]["function"] == {"name": "read", "arguments": '{"path": "/x"}'}
    assert api[3] == {"role": "tool", "tool_call_id": "a", "content": '{"ok": 1}'}


def test_retry_then_error_is_redacted(server, monkeypatch):
    server.replies = [(503, {"error": "busy"}), (401, {"error": f"bad key {KEY}"})]
    model = OpenAIModel("m", base_url=server.url, api_key=KEY, retries=2)
    import agentos.openai_compat as oc
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as e:
        model.complete("s", [Message("user", "x")], [])
    assert "401" in str(e.value) and KEY not in str(e.value)
    assert len(server.requests) == 2


def test_prompt_mode_parses_text_tool_calls(server):
    server.replies = [chat('Sure.\n```json\n{"tool": "exit", "args": {"result": 1}}\n```')]
    model = OpenAIModel("m", base_url=server.url, api_key=KEY, tool_mode="prompt")
    reply = model.complete("s", [Message("user", "x")], [ToolDef("exit", "Exit", {"type": "object"})])
    assert [(c.name, c.args) for c in reply.tool_calls] == [("exit", {"result": 1})]
    body = server.requests[0]["body"]
    assert "tools" not in body and '"tool": "<name>"' in body["messages"][0]["content"]


def test_text_call_parsing_ignores_unknown_names():
    calls, rest = _parse_text_calls('{"tool": "rm", "args": {}} and {"name": "exit", "arguments": "{\\"result\\": 2}"}',
                                    {"exit"})
    assert [(c.name, c.args) for c in calls] == [("exit", {"result": 2})]
    assert "rm" in rest


def test_embeddings(server):
    server.replies = [(200, {"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})]
    emb = OpenAIEmbeddings(base_url=server.url, api_key=KEY)
    assert emb.embed(["a", "b"]) == [[1, 0], [0, 1]]
    assert server.requests[0]["body"]["model"] == "embed-1"

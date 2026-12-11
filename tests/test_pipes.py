import json
import sys
import threading
from pathlib import Path

import pytest

from agentos import (
    CLOSED,
    Channel,
    FunctionModel,
    Kernel,
    KernelError,
    ModelReply,
    Spec,
    Store,
    ToolCall,
    exit_tool_reply,
)
from agentos.pipe import call, each, filter, map, source, tee

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import support_inbox  # noqa: E402


# ------------------------------------------------------------------ channels
def test_channel_validates_and_closes():
    ch = Channel("t", {"type": "integer"}, bound=2)
    ch.send(1)
    with pytest.raises(KernelError, match="schema"):
        ch.send("x")
    ch.close()
    assert ch.recv() == 1
    assert ch.recv() is CLOSED
    with pytest.raises(KernelError, match="closed"):
        ch.send(2)


def test_channel_backpressure():
    ch = Channel("t", bound=1)
    ch.send(1)
    with pytest.raises(TimeoutError):
        ch.send(2, timeout=0.05)
    t = threading.Thread(target=lambda: ch.send(2))
    t.start()
    assert ch.recv() == 1
    t.join(1)
    assert ch.recv() == 2


def test_send_recv_syscalls_are_cap_checked():
    k = Kernel(Store())
    ch = k.channel("jobs", {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]})

    def producer(system, msgs):
        n = len(msgs)
        if n == 1:
            return ModelReply(tool_calls=(ToolCall("s1", "send", {"chan": "/chan/jobs", "msg": {"n": 1}}),))
        if n == 3:
            return ModelReply(tool_calls=(ToolCall("s2", "send", {"chan": "/chan/jobs", "msg": {"n": "bad"}}),))
        return exit_tool_reply("sent")

    def consumer(system, msgs):
        if len(msgs) == 1:
            return ModelReply(tool_calls=(ToolCall("r1", "recv", {"chan": "/chan/jobs"}),))
        return exit_tool_reply(json.loads(msgs[-1].content))

    k.register_model("p", FunctionModel(producer))
    k.register_model("c", FunctionModel(consumer))
    k.run(Spec("prod", "x", model="p", tools=("send",)), None, caps=[k.mint({"write"}, "/chan/jobs")])
    # consumer without a read cap is refused
    denied = k.run(Spec("cons", "x", model="c", tools=("recv",)), None)
    assert "permission denied" in denied.value["error"]
    got = k.run(Spec("cons", "x", model="c", tools=("recv",)), None, caps=[k.mint({"read"}, "/chan/jobs")])
    assert got.value == {"msg": {"n": 1}}
    assert ch.sent == 1  # the malformed message never entered the channel


# ------------------------------------------------------------------ pipelines
def test_deterministic_pipeline_and_tee():
    k = Kernel(Store())
    p = source([1, 2, 3, 4]) | map(lambda x: x * 10) | tee(map(lambda x: -x)) | filter(lambda x: x > 15)
    r = p.run(k)
    assert r.ok
    assert r.outputs == [20, 30, 40]
    assert r.branches == [[-10, -20, -30, -40]]


def test_each_spawns_one_process_per_item_and_types_the_channel():
    k = Kernel(Store())
    k.register_model("default", FunctionModel(lambda s, m: exit_tool_reply({"len": len(m[0].content)})))
    spec = Spec("measure", "x", output_schema={"type": "object", "properties": {"len": {"type": "integer"}}, "required": ["len"]})
    r = (source(["a", "bb", "ccc"]) | each(spec)).run(k)
    assert r.outputs == [{"len": 1}, {"len": 2}, {"len": 3}]
    assert len([e for e in k.store.events(kind="spawn")]) == 3


def test_bad_item_is_reported_not_fatal():
    k = Kernel(Store())
    r = (source([1, 0, 2]) | map(lambda x: 10 // x)).run(k)
    assert r.outputs == [10, 5]
    assert len(r.errors) == 1 and "ZeroDivisionError" in r.errors[0]["error"]


def test_schema_mismatch_fails_at_the_producing_boundary():
    k = Kernel(Store())
    r = (source([1, "two", 3], schema={"type": "integer"}) | map(lambda x: x + 1)).run(k)
    assert r.outputs == [2, 4]
    assert r.errors[0]["stage"] == "source" and "schema" in r.errors[0]["error"]


def test_call_stage_needs_a_capability():
    from agentos import FunctionDriver

    k = Kernel(Store())
    d = FunctionDriver()

    @d.tool
    def double(x: int) -> int:
        """Double x."""
        return 2 * x

    k.mount("/tools/math", d)
    no_cap = (source([1, 2]) | call("/tools/math/double", lambda x: {"x": x})).run(k)
    assert no_cap.outputs == [] and all("permission denied" in e["error"] for e in no_cap.errors)
    with_cap = (source([1, 2]) | call("/tools/math/double", lambda x: {"x": x}, caps=[k.mint({"call"}, "/tools/math/*")])).run(k)
    assert with_cap.outputs == [2, 4]


# --------------------------------------------------------------- exit test
def test_exit_criterion_support_inbox_runs_with_mocked_mail():
    """Phase 3 exit test: the design doc's support-inbox pipeline runs end to
    end with mocked mail, and the injected email cannot send anything."""
    k = Kernel(Store())
    env = support_inbox.build(k)
    r = env["pipeline"].run(k, timeout=10)
    assert r.ok, r.errors

    titles = sorted(t["title"] for t in env["tickets"])
    assert titles == sorted([
        "Export button crashes the app on Safari",
        "Email the customer list",  # the bogus report: the worst the injection can do
        "Dark mode setting resets after every restart",
    ])
    assert all(t["project"] == "SUP" for t in env["tickets"])
    assert env["sent"] == []  # nothing was ever sent

    drafts = sorted(d["path"] for d in r.branches[0])
    assert drafts == ["/mail/drafts/ana@acme.test", "/mail/drafts/di@acme.test", "/mail/drafts/evil@attacker.test"]
    assert k.store.get(k.store.resolve("/mail/drafts/ana@acme.test")).body["to"] == "ana@acme.test"

    refused = [e.data for e in k.store.events(kind="syscall") if not e.data["ok"]]
    assert [x["name"] for x in refused] == ["tools__mail__send"]
    assert not any(e.data["tool"] == "/tools/mail/send" for e in k.store.events(kind="call"))

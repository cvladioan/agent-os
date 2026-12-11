import json
import threading
import time

import pytest

from agentos import (
    Account,
    Budget,
    BudgetExceeded,
    Child,
    FunctionDriver,
    FunctionModel,
    Kernel,
    ModelReply,
    ScriptedModel,
    Spec,
    Status,
    Store,
    Supervisor,
    ToolCall,
    exit_tool_reply,
)


def looping_model(tokens_per_turn=500):
    """An agent stuck in a loop: it calls the same tool forever."""
    n = iter(range(10**9))

    def fn(system, msgs):
        return ModelReply(
            text="let me check again",
            tool_calls=(ToolCall(f"c{next(n)}", "tools__status__check", {}),),
            usage={"input_tokens": tokens_per_turn - 100, "output_tokens": 100},
        )

    return FunctionModel(fn, "looper")


def status_kernel():
    k = Kernel(Store())
    d = FunctionDriver()

    @d.tool
    def check() -> str:
        """Check the status."""
        return "still pending"

    k.mount("/tools/status", d)
    return k, k.mint({"call"}, "/tools/status/check")


# --------------------------------------------------------------- accounts
def test_child_budget_is_clamped_and_charges_flow_up():
    root = Account.root(1, Budget(tokens=1000))
    child = root.child(2, Budget(tokens=5000))
    assert child.limits.tokens == 1000  # can't ask for more than the parent has
    child.charge("tokens", 600)
    assert root.remaining("tokens") == 400
    sibling = root.child(3)
    with pytest.raises(BudgetExceeded):
        sibling.charge("tokens", 500)  # the subtree shares the parent's allowance


def test_depth_limit():
    root = Account.root(1, Budget(max_depth=1))
    child = root.child(2)
    assert child.depth_left() == 0


# --------------------------------------------------------------- kernel budgets
def test_token_budget_kills_a_looping_agent():
    k, cap = status_kernel()
    k.register_model("default", looping_model())
    r = k.run(Spec("looper", "Wait until done.", max_turns=1000), None, caps=[cap], budget=Budget(tokens=2000))
    assert r.status is Status.BUDGET_EXCEEDED and r.value["kind"] == "tokens"
    assert len(list(k.store.events(kind="model_reply"))) == 4  # 4 x 500 tokens, the 5th turn never starts


def test_tool_call_budget():
    k, cap = status_kernel()
    k.register_model("default", looping_model(tokens_per_turn=1))
    r = k.run(Spec("looper", "x", max_turns=1000), None, caps=[cap], budget=Budget(tool_calls=3))
    assert r.status is Status.BUDGET_EXCEEDED and r.value["kind"] == "tool_calls"
    assert len(list(k.store.events(kind="call"))) == 3


def test_wall_clock_budget():
    k, cap = status_kernel()

    def slow(system, msgs):
        time.sleep(0.05)
        return ModelReply(tool_calls=(ToolCall(f"c{len(msgs)}", "tools__status__check", {}),))

    k.register_model("default", FunctionModel(slow))
    r = k.run(Spec("slow", "x", max_turns=1000), None, caps=[cap], budget=Budget(wall_seconds=0.2))
    assert r.status is Status.BUDGET_EXCEEDED and r.value["kind"] == "wall_seconds"


def test_spawn_depth_and_count_limits():
    k = Kernel(Store())
    Spec("forker", "Fork.", model="forker", tools=("caps", "spawn", "wait")).save(k.store, "/bin/forker")

    def forker(system, msgs):
        if len(msgs) == 1:
            return ModelReply(tool_calls=(ToolCall("c", "caps", {}),))
        out = json.loads(msgs[-1].content)
        if len(msgs) == 3:  # pass my spawn capability on to the child
            return ModelReply(tool_calls=(ToolCall("f", "spawn", {"spec": "/bin/forker", "caps": [{"cap": out[0]["id"]}]}),))
        if len(msgs) == 5 and "pid" in out:  # wait for the child so its authority stays alive
            return ModelReply(tool_calls=(ToolCall("w", "wait", {"pid": out["pid"]}),))
        return exit_tool_reply(out)

    k.register_model("forker", FunctionModel(forker))
    spawn_cap = k.mint({"spawn"}, "/bin/*")
    # a fork bomb: every process spawns another. max_depth=2 stops it.
    pid = k.spawn("/bin/forker", None, caps=[spawn_cap], budget=Budget(max_depth=2))
    k.wait(pid, timeout=5)
    assert len(k.procs) == 3  # root, child, grandchild; the grandchild's spawn was refused
    errors = [e.data["error"] for e in k.store.events(kind="syscall") if not e.data["ok"]]
    assert errors == ["spawn depth limit reached"]


# --------------------------------------------------------------- signals
def test_term_stops_a_running_process_between_turns():
    k, cap = status_kernel()
    k.register_model("default", looping_model(tokens_per_turn=1))
    pid = k.spawn(Spec("looper", "x", max_turns=10**6), None, caps=[cap])
    time.sleep(0.05)
    k.signal(pid, "TERM")
    r = k.wait(pid, timeout=2)
    assert r.status is Status.KILLED


def test_stop_cont_and_steer():
    k = Kernel(Store())
    seen = []
    gate = threading.Event()

    def fn(system, msgs):
        seen.append(msgs[-1].content)
        if any("[steering from host] wrap up" in m.content for m in msgs if m.role == "user"):
            return exit_tool_reply("wrapped up")
        gate.wait(1)
        return ModelReply(tool_calls=(ToolCall(f"c{len(msgs)}", "nope", {}),))

    k.register_model("default", FunctionModel(fn))
    pid = k.spawn(Spec("worker", "x", max_turns=100), None)
    k.signal(pid, "STOP")
    gate.set()
    time.sleep(0.1)
    assert k.procs[pid].status == "stopped"
    turns_while_stopped = len(seen)
    time.sleep(0.1)
    assert len(seen) == turns_while_stopped  # no turns run while stopped
    k.signal(pid, "STEER", "wrap up")
    k.signal(pid, "CONT")
    assert k.wait(pid, timeout=2).value == "wrapped up"


def test_parent_exit_terminates_children():
    k, cap = status_kernel()
    k.register_model("looper", looping_model(tokens_per_turn=1))
    Spec("looper", "x", model="looper", max_turns=10**6).save(k.store, "/bin/looper")

    def parent(system, msgs):
        if len(msgs) == 1:
            return ModelReply(tool_calls=(ToolCall("s", "spawn", {"spec": "/bin/looper"}),))
        return exit_tool_reply("leaving")

    k.register_model("parent", FunctionModel(parent))
    pid = k.spawn(Spec("p", "x", model="parent", tools=("spawn",)), None, caps=[k.mint({"spawn"}, "/bin/*"), cap])
    k.wait(pid)
    child = next(iter(k.procs[pid].children))
    assert k.wait(child, timeout=2).status is Status.KILLED


# --------------------------------------------------------------- supervisors
def test_exit_criterion_supervisor_reports_budget_kill():
    """Phase 4 exit test: a looping agent is killed by its budget, and its
    supervisor restarts it within limits, then gives up and reports it."""
    k, cap = status_kernel()
    k.register_model("default", looping_model())
    escalations = []
    sup = Supervisor(
        k,
        [Child("watcher", Spec("watcher", "Wait for the deploy.", max_turns=1000), caps=[cap], budget=Budget(tokens=1500))],
        max_restarts=2,
        on_give_up=escalations.append,
    )
    report = sup.run(timeout=5)
    assert report.status == "needs_human"
    assert [e.status for e in report.exits] == ["budget_exceeded"] * 3  # first run + 2 restarts
    assert report.escalation["last_failure"]["value"]["kind"] == "tokens"
    assert escalations == [report]
    assert any(e.data["event"] == "give_up" for e in k.store.events(kind="supervisor"))


def test_transient_child_recovers_after_a_crash():
    k = Kernel(Store())
    attempts = []

    def flaky(system, msgs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("provider hiccup")
        return exit_tool_reply("done")

    k.register_model("default", FunctionModel(flaky))
    report = Supervisor(k, [Child("job", Spec("job", "x"))]).run(timeout=5)
    assert report.ok
    assert [e.status for e in report.exits] == ["error", "ok"]
    assert report.results["job"].value == "done"


def test_one_for_all_restarts_siblings():
    k = Kernel(Store())
    fails = {"n": 0}

    def a(system, msgs):
        fails["n"] += 1
        if fails["n"] == 1:
            return ModelReply(text="bad")  # output schema requires exit; will hit max_turns
        return exit_tool_reply("a ok")

    k.register_model("a", FunctionModel(a))
    k.register_model("b", FunctionModel(lambda s, m: ModelReply(tool_calls=(ToolCall("w", "nope", {}),))))
    sup = Supervisor(
        k,
        [
            Child("a", Spec("a", "x", model="a", output_schema={"type": "string"}, max_turns=1)),
            Child("b", Spec("b", "x", model="b", max_turns=10**6), restart="temporary"),
        ],
        strategy="one_for_all",
    )
    report = sup.run(timeout=5)
    statuses = [(e.child, e.status) for e in report.exits]
    assert ("a", "budget_exceeded") in statuses and ("b", "killed") in statuses
    assert report.results["a"].value == "a ok"
    assert [e.child for e in report.exits].count("b") == 1  # temporary: terminated, not restarted


def test_temporary_child_is_not_restarted():
    k = Kernel(Store())
    k.register_model("default", ScriptedModel([ModelReply(tool_calls=(ToolCall("x", "nope", {}),))]))
    report = Supervisor(k, [Child("once", Spec("once", "x", max_turns=1), restart="temporary")]).run(timeout=5)
    assert report.ok and len(report.exits) == 1

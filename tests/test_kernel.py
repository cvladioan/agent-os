from agentos import (
    Kernel,
    ModelReply,
    ScriptedModel,
    Spec,
    Status,
    Store,
    ToolCall,
    exit_tool_reply,
)

SUMMARY = {
    "type": "object",
    "properties": {"summary": {"type": "string", "maxLength": 50}},
    "required": ["summary"],
    "additionalProperties": False,
}


def kernel_with(*replies, name="default"):
    k = Kernel(Store())
    k.register_model(name, ScriptedModel(replies))
    return k


def test_plain_text_exit_without_schema():
    k = kernel_with(ModelReply(text="hello"))
    r = k.run(Spec("greeter", "Say hello."), "hi")
    assert r.status is Status.OK
    assert r.value == "hello"
    assert r.obj and k.store.get(r.obj).type == "result"


def test_exit_validates_output_schema_and_lets_model_retry():
    k = kernel_with(
        exit_tool_reply({"wrong": 1}, "c1"),
        exit_tool_reply({"summary": "short"}, "c2"),
    )
    r = k.run(Spec("summarizer", "Summarize.", output_schema=SUMMARY), "long text")
    assert r.ok and r.value == {"summary": "short"}
    failed = [e for e in k.store.events(kind="syscall") if not e.data["ok"]]
    assert len(failed) == 1 and "output schema" in failed[0].data["error"]


def test_text_reply_with_schema_is_nudged_to_exit():
    k = kernel_with(ModelReply(text="here you go"), exit_tool_reply({"summary": "ok"}))
    r = k.run(Spec("s", "Summarize.", output_schema=SUMMARY), "x")
    assert r.ok and r.value == {"summary": "ok"}


def test_unknown_syscall_is_refused_not_executed():
    k = kernel_with(
        ModelReply(tool_calls=(ToolCall("c1", "send_email", {"to": "x"}),)),
        exit_tool_reply("done"),
    )
    r = k.run(Spec("s", "do it"), None)
    assert r.ok
    ev = next(k.store.events(kind="syscall"))
    assert ev.data == {"name": "send_email", "args": {"to": "x"}, "ok": False, "error": "no such syscall"}


def test_max_turns_is_budget_exceeded():
    k = kernel_with(*[ModelReply(tool_calls=(ToolCall(f"c{i}", "nope", {}),)) for i in range(3)])
    r = k.run(Spec("looper", "loop", max_turns=3), None)
    assert r.status is Status.BUDGET_EXCEEDED


def test_model_crash_ends_process_not_kernel():
    def boom(_messages):
        raise RuntimeError("provider down")

    k = kernel_with(boom)
    r = k.run(Spec("s", "x"), None)
    assert r.status is Status.ERROR and "provider down" in r.error
    assert any(e.kind == "crash" for e in k.store.events())


def test_spawn_from_namespace_path_and_lineage():
    k = kernel_with(ModelReply(text="a"), ModelReply(text="b"))
    Spec("echo", "Echo.").save(k.store, "/bin/echo")
    p1 = k.spawn("/bin/echo", "1")
    k.wait(p1)
    p2 = k.spawn("/bin/echo", "2", parent=p1)
    k.wait(p2)
    spawn2 = next(k.store.events(pid=p2, kind="spawn"))
    assert spawn2.data["parent"] == p1


def test_replay_reproduces_result_from_log():
    k = kernel_with(
        ModelReply(text="thinking", tool_calls=(ToolCall("c1", "bogus", {}),)),
        exit_tool_reply({"summary": "replayable"}, "c2"),
    )
    spec = Spec("summarizer", "Summarize.", output_schema=SUMMARY)
    pid = k.spawn(spec, {"doc": "abc"})
    original = k.wait(pid)
    replayed = k.replay(pid)
    assert replayed.status == original.status
    assert replayed.value == original.value
    assert replayed.obj == original.obj  # same content hash: same value, spec, input


def test_store_is_content_addressed_and_versioned():
    s = Store()
    h1 = s.put("doc", {"a": 1})
    assert s.put("doc", {"a": 1}) == h1
    h2 = s.put("doc", {"a": 2})
    assert s.bind("/mem/x", h1) == 1
    assert s.bind("/mem/x", h2) == 2
    assert s.resolve("/mem/x") == h2
    assert s.resolve("/mem/x", 1) == h1
    assert s.listdir("/mem") == ["/mem/x"]

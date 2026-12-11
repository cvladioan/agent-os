"""Run one spec end to end, then replay it from the log.

    python examples/hello.py            # scripted model, no network
    python examples/hello.py --claude   # real Claude (needs `ant auth login` or ANTHROPIC_API_KEY)
"""

import sys

from agentos import AnthropicModel, Kernel, ScriptedModel, Spec, Store, exit_tool_reply

spec = Spec(
    name="haiku",
    system="Write a haiku about the input topic.",
    output_schema={
        "type": "object",
        "properties": {"lines": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}},
        "required": ["lines"],
    },
)

if "--claude" in sys.argv:
    model = AnthropicModel()
else:
    model = ScriptedModel([exit_tool_reply({"lines": ["small kernel hums", "models propose, it disposes", "the log remembers"]})])

kernel = Kernel(Store("agentos.db"), {"default": model})
pid = kernel.spawn(spec, "operating systems")
result = kernel.wait(pid)
print(f"pid {pid}: {result.status.value}")
print("\n".join(result.value["lines"]) if result.ok else result.error)

again = kernel.replay(pid)
print("replay matches:", again.obj == result.obj)

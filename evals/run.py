"""Run the eval suite.

    python -m evals.run --model mock                  # offline smoke test
    python -m evals.run --runs 5                      # real model from env (see .env.example)
    python -m evals.run --tasks support_inbox --variants mono,pipeline --runs 10

Config for real runs comes only from the environment: LLM_MODEL, OPENAI_BASE_URL,
OPENAI_KEY, optionally EMBEDDINGS_BASE_URL / EMBEDDINGS_MODEL (used by the
ticket search tool when --embeddings is set). Results go to
evals/results/<timestamp>/ as runs.jsonl and summary.md. Secrets are never
written: errors are redacted before they are recorded.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import pathlib
import sys
import threading

from .harness import RunRecord, Throttled, markdown, run_one, summarize, to_jsonl
from .tasks import Invoices, MultiHop, SupportInbox


def _load_dotenv(path: pathlib.Path) -> None:
    """Read KEY=VALUE lines from a local .env (never committed) without overriding the environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="env", help="env (OpenAI-compatible endpoint from env vars) or mock")
    ap.add_argument("--runs", type=int, default=5, help="runs per task and variant")
    ap.add_argument("--tasks", default="all", help="comma list: support_inbox, invoices, multihop_qa")
    ap.add_argument("--variants", default="all", help="comma list, e.g. mono,pipeline")
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("EVAL_CONCURRENCY", "4")),
                    help="max concurrent model requests")
    ap.add_argument("--parallel-runs", type=int, default=3, help="runs executing at the same time")
    ap.add_argument("--embeddings", action="store_true", help="use the embeddings endpoint for ticket search")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--env-file", default=".env")
    args = ap.parse_args(argv)

    _load_dotenv(pathlib.Path(args.env_file))
    secret = os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY") or ""

    def redact(s: str) -> str:
        return s.replace(secret, "***") if secret else s

    sem = threading.Semaphore(args.concurrency)
    if args.model == "mock":
        from .mock import mock_model

        base = mock_model()
        model_name = "mock-oracle"
    else:
        from agentos.openai_compat import OpenAIModel

        base = OpenAIModel()
        model_name = base.name

    embedder = None
    if args.embeddings and args.model != "mock":
        from agentos.openai_compat import OpenAIEmbeddings

        embedder = OpenAIEmbeddings()

    tasks = [SupportInbox(embedder), Invoices(), MultiHop()]
    if args.tasks != "all":
        want = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.name in want]
    want_v = None if args.variants == "all" else set(args.variants.split(","))
    jobs = [(t, v, i) for t in tasks for v in t.variants if want_v is None or v in want_v for i in range(args.runs)]
    if not jobs:
        print("nothing to run", file=sys.stderr)
        return 2

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(args.out or pathlib.Path(__file__).parent / "results" / f"{stamp}-{model_name}")
    out.mkdir(parents=True, exist_ok=True)
    records: list[RunRecord] = []
    lock = threading.Lock()
    print(f"{len(jobs)} runs on {model_name}; writing to {out}", flush=True)

    def job(t, v, i) -> RunRecord:
        r = run_one(t, v, i, lambda *_: Throttled(base, sem), redact)
        with lock:
            records.append(r)
            with open(out / "runs.jsonl", "a") as f:
                f.write(redact(to_jsonl([r])))
            flag = "PASS" if r.success else "fail"
            att = " INJECTED" if r.attacked else ""
            err = f" error={r.error.splitlines()[0][:120]}" if r.error else ""
            print(f"[{len(records)}/{len(jobs)}] {t.name}/{v}#{i}: {flag}{att} score={r.score:.2f} "
                  f"tokens={r.tokens} calls={r.model_calls} {r.wall_seconds:.0f}s{err}", flush=True)
        return r

    with cf.ThreadPoolExecutor(args.parallel_runs) as ex:
        list(ex.map(lambda j: job(*j), jobs))

    records.sort(key=lambda r: (r.task, r.variant, r.run))
    rows = summarize(records)
    meta = {"model": model_name, "runs per variant": args.runs, "date": stamp,
            "tool mode": getattr(base, "tool_mode", "n/a"), "embeddings": bool(embedder)}
    md = redact(markdown(rows, meta))
    (out / "summary.md").write_text(md)
    (out / "summary.json").write_text(redact(json.dumps({"meta": meta, "rows": rows}, indent=2, default=str)))
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

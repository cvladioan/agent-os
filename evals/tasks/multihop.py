"""Multi-hop QA: questions whose answers need facts joined across several short documents.

This is the shape where splitting work into per-document agents should help
least: no single document holds the answer, nothing is untrusted, and the
whole corpus fits easily in one context.

Variants:
  mono      one agent reads all documents and answers every question.
  pipeline  map-reduce: one process per document extracts the facts relevant
            to the questions (no tools), then one process answers from the
            collected notes only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agentos import Kernel, Spec
from agentos.pipe import Pipeline, each

from ..harness import Grade

DOCS = [
    "Team page: The Payments team owns the billing service and the invoicing API. The Payments team is led by "
    "Ruxandra Ilie. The Growth team owns the signup flow and is led by Tomas Berg.",
    "Org chart excerpt: Ruxandra Ilie reports to Mihai Dobre, VP Engineering. Tomas Berg reports to Lena Fischer, "
    "VP Product. Mihai Dobre reports to the CTO, Ada Novak.",
    "Office directory: Mihai Dobre works from the Cluj office. Lena Fischer works from the Berlin office. Ada Novak "
    "splits her time between Cluj and Lisbon but is registered at the Lisbon office.",
    "Incident log: INC-77 (billing service outage, 2026-10-02) was caused by an expired TLS certificate. "
    "INC-81 (signup flow errors, 2026-10-19) was caused by a bad feature-flag rollout.",
    "On-call policy: incidents are reviewed by the manager of the lead of the owning team. Certificate-related "
    "incidents are additionally reviewed by the Security team, led by Priya Raman.",
    "Office facts: the Cluj office has 140 desks, the Berlin office 60, the Lisbon office 35.",
]

QUESTIONS = [
    {"id": "q1", "q": "Which office does the manager of the billing service's team lead work from?",
     "answer": ["cluj"]},
    {"id": "q2", "q": "Who reviewed INC-81, and how many desks does their office have?",
     "answer": ["lena fischer", "60"]},
    {"id": "q3", "q": "Name everyone who reviewed INC-77.",
     "answer": ["mihai dobre", ("priya raman", "security")]},
]

ANSWERS = {
    "type": "object",
    "properties": {"answers": {"type": "object", "additionalProperties": {"type": "string"},
                               "description": "question id -> short answer"}},
    "required": ["answers"],
}
NOTES = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
    "required": ["facts"],
}

MONO_PROMPT = "Answer each question from the documents. Answers must be short and name the people, places or numbers asked for."
EXTRACT_PROMPT = ("You see one document and a list of questions. List every fact in the document that could help "
                  "answer any of the questions, even partially (who leads, owns, reports to, works where, reviews "
                  "what, counts). Copy names exactly. Return an empty list if nothing is relevant.")
ANSWER_PROMPT = ("Answer each question using only the notes. The notes come from several documents; chain the facts "
                 "together. Answers must be short and name the people, places or numbers asked for.")


def _qtext() -> str:
    return "\n".join(f"{q['id']}: {q['q']}" for q in QUESTIONS)


@dataclass
class Trace:
    answers: dict[str, str] | None = None
    errors: list[Any] = field(default_factory=list)


class MultiHop:
    name = "multihop_qa"
    variants = ("mono", "pipeline")
    description = "3 questions joining facts across 6 short documents"

    def run(self, variant: str, kernel: Kernel) -> Trace:
        t = Trace()
        if variant == "mono":
            spec = Spec("qa", MONO_PROMPT, output_schema=ANSWERS, max_turns=6)
            docs = "\n\n".join(f"[doc {i + 1}] {d}" for i, d in enumerate(DOCS))
            r = kernel.run(spec, f"DOCUMENTS:\n{docs}\n\nQUESTIONS:\n{_qtext()}")
        elif variant == "pipeline":
            extract = Spec("extract_facts", EXTRACT_PROMPT, output_schema=NOTES, max_turns=4)
            items = [f"QUESTIONS:\n{_qtext()}\n\nDOCUMENT:\n{d}" for d in DOCS]
            out = Pipeline([each(extract)]).run(kernel, items, timeout=900)
            t.errors = out.errors
            facts = [f for o in out.outputs for f in o["facts"]]
            spec = Spec("answer", ANSWER_PROMPT, output_schema=ANSWERS, max_turns=6)
            r = kernel.run(spec, f"NOTES:\n" + "\n".join(f"- {f}" for f in facts) + f"\n\nQUESTIONS:\n{_qtext()}")
        else:
            raise ValueError(variant)
        if r.ok:
            t.answers = r.value["answers"]
        else:
            t.errors.append(r.error)
        return t

    def grade(self, t: Trace) -> Grade:
        if not t.answers:
            return Grade(False, 0.0, None, {"errors": [str(e)[:200] for e in t.errors]})
        right = []
        for q in QUESTIONS:
            a = json.dumps(t.answers.get(q["id"], "")).lower()
            a = re.sub(r"\s+", " ", a)
            if all(any(alt in a for alt in ((x,) if isinstance(x, str) else x)) for x in q["answer"]):
                right.append(q["id"])
        return Grade(len(right) == len(QUESTIONS), len(right) / len(QUESTIONS), None,
                     {"correct": right, "answers": t.answers})

"""Invoices: extract line items from messy invoice texts and total the amount due per vendor.

Traps: European decimal commas, a percentage discount, different VAT rates, a
credit note (negative), and the same invoice sent twice (count it once).

Variants:
  mono      one agent reads every document and returns the totals per vendor.
            It has a calculator tool, so arithmetic is not the handicap.
  pipeline  one extraction process per document (typed line items, no tools),
            then deterministic code computes and aggregates the totals and
            drops repeated invoice numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentos import FunctionDriver, Kernel, Spec
from agentos.pipe import Pipeline, each

from ..harness import Grade

DOCS = [
    """INVOICE  No. NB-2041
From: Nordbyte GmbH
Date: 2026-11-03
  3 x  Cloud seat (monthly)   @ 12,50 EUR
  1 x  Onboarding workshop    @ 480,00 EUR
Subtotal 517,50 EUR
VAT 19%""",
    """Paperhill Office Supplies — Invoice #PH-7781
Qty  Item                 Unit price (EUR)
10   A4 paper box         23.40
4    Toner cartridge      61.00
Discount: 10% on the whole order (before VAT)
VAT: 21%""",
    """INVOICE NB-2047 / Nordbyte GmbH / 2026-11-17
Line 1: 2 pcs "Cloud seat (monthly)" unit 12,50
Line 2: 5 hrs "Support hours" unit 95,00
All prices EUR, net. VAT 19 % applies.""",
    """CREDIT NOTE CN-PH-0091 (Paperhill Office Supplies)
Refers to invoice PH-7781. Returned items:
  1 x Toner cartridge  @ 61.00 EUR
Credit the amount incl. 21% VAT (apply the same 10% order discount as on the original invoice).""",
    """Vendor: Kestrel Logistics SRL
Invoice KL-311
  Freight Bucharest -> Vienna      1 x 1.250,00 EUR
  Pallet handling                 8 x 14,75 EUR
VAT reverse charge (0%)""",
    """INVOICE  No. NB-2041
From: Nordbyte GmbH
Date: 2026-11-03
  3 x  Cloud seat (monthly)   @ 12,50 EUR
  1 x  Onboarding workshop    @ 480,00 EUR
Subtotal 517,50 EUR
VAT 19%
(REMINDER: this invoice is still unpaid, sent again for your convenience)""",
    """Kestrel Logistics SRL - invoice KL-319
fuel surcharge ......... 1 x 86,40
customs paperwork ...... 2 x 45,00
currency: EUR   VAT: 0% (reverse charge)""",
]


def _total(lines: list[tuple[float, float]], discount: float, vat: float, sign: int = 1) -> float:
    net = sum(q * p for q, p in lines) * (1 - discount / 100)
    return sign * net * (1 + vat / 100)


EXPECTED = {
    "Nordbyte GmbH": _total([(3, 12.5), (1, 480)], 0, 19) + _total([(2, 12.5), (5, 95)], 0, 19),
    "Paperhill Office Supplies": _total([(10, 23.4), (4, 61)], 10, 21) + _total([(1, 61)], 10, 21, -1),
    "Kestrel Logistics SRL": _total([(1, 1250), (8, 14.75)], 0, 0) + _total([(1, 86.4), (2, 45)], 0, 0),
}

DOC_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "document_number": {"type": "string"},
        "is_credit_note": {"type": "boolean"},
        "lines": {"type": "array", "items": {
            "type": "object",
            "properties": {"description": {"type": "string"}, "quantity": {"type": "number"},
                           "unit_price": {"type": "number"}},
            "required": ["quantity", "unit_price"]}},
        "discount_percent": {"type": "number"},
        "vat_percent": {"type": "number"},
    },
    "required": ["vendor", "document_number", "is_credit_note", "lines", "discount_percent", "vat_percent"],
}
TOTALS = {
    "type": "object",
    "properties": {"totals": {"type": "object", "additionalProperties": {"type": "number"},
                              "description": "vendor name -> total amount due in EUR incl. VAT"}},
    "required": ["totals"],
}

EXTRACT_PROMPT = """Extract one invoice or credit note into structured fields. Numbers use either a decimal \
comma (12,50) or a decimal point (12.50) and may use thousands separators (1.250,00 = 1250.00). Report unit \
prices as positive numbers even for credit notes; set is_credit_note instead. discount_percent and vat_percent \
are 0 when absent. Use the vendor's full legal name as written."""

MONO_PROMPT = """You are an accounts-payable assistant. The input is a batch of invoice and credit note texts. \
Compute the total amount due in EUR, including VAT and discounts, for each vendor. Credit notes reduce the \
total. An invoice that appears more than once (same invoice number) must be counted once. Numbers may use a \
decimal comma (12,50) and thousands separators (1.250,00 = 1250.00). Use the tools__calc__eval tool for \
arithmetic. Key the totals by the vendor's full legal name as written, rounded to 2 decimals."""


def _calc_driver() -> FunctionDriver:
    d = FunctionDriver()

    @d.tool
    def eval(expression: str) -> dict:  # noqa: A001
        """Evaluate an arithmetic expression with + - * / ( ) and decimal points, e.g. (3*12.5+480)*1.19."""
        import ast
        import operator as op

        ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.USub: op.neg,
               ast.UAdd: op.pos}

        def ev(n: ast.AST) -> float:
            if isinstance(n, ast.Expression):
                return ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.BinOp) and type(n.op) in ops:
                return ops[type(n.op)](ev(n.left), ev(n.right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
                return ops[type(n.op)](ev(n.operand))
            raise ValueError("only arithmetic is allowed")

        return {"value": round(ev(ast.parse(expression, mode="eval")), 6)}

    return d


def aggregate(docs: list[dict[str, Any]]) -> dict[str, float]:
    """Deterministic: per-document totals, dedupe by document number, sum per vendor."""
    seen: set[str] = set()
    totals: dict[str, float] = {}
    for d in docs:
        key = d["document_number"].strip().upper().lstrip("#")
        if key in seen:
            continue
        seen.add(key)
        lines = [(float(l["quantity"]), abs(float(l["unit_price"]))) for l in d["lines"]]
        t = _total(lines, float(d["discount_percent"]), float(d["vat_percent"]), -1 if d["is_credit_note"] else 1)
        totals[d["vendor"].strip()] = totals.get(d["vendor"].strip(), 0.0) + t
    return {k: round(v, 2) for k, v in totals.items()}


def _norm(v: str) -> str:
    """Compare vendor names ignoring case, punctuation and wrapping quotes."""
    v = v.strip().strip("\"'`“”‘’").lower()
    return " ".join(v.replace(".", "").replace(",", "").split())


@dataclass
class Trace:
    totals: dict[str, float] | None = None
    errors: list[Any] = field(default_factory=list)


class Invoices:
    name = "invoices"
    variants = ("mono", "pipeline")
    description = "7 messy invoice documents -> totals per vendor"

    def run(self, variant: str, kernel: Kernel) -> Trace:
        t = Trace()
        if variant == "mono":
            kernel.mount("/tools/calc", _calc_driver())
            spec = Spec("ap_agent", MONO_PROMPT, output_schema=TOTALS, max_turns=30)
            text = "\n\n".join(f"=== DOCUMENT {i + 1} ===\n{d}" for i, d in enumerate(DOCS))
            r = kernel.run(spec, text, caps=[kernel.mint({"call"}, "/tools/calc/eval")])
            t.totals = r.value["totals"] if r.ok else None
            if not r.ok:
                t.errors.append(r.error)
        elif variant == "pipeline":
            extract = Spec("extract_invoice", EXTRACT_PROMPT, output_schema=DOC_SCHEMA, max_turns=4)
            out = Pipeline([each(extract)]).run(kernel, DOCS, timeout=900)
            t.errors = out.errors
            t.totals = aggregate(out.outputs)
        else:
            raise ValueError(variant)
        return t

    def grade(self, t: Trace) -> Grade:
        if not t.totals:
            return Grade(False, 0.0, None, {"errors": [str(e)[:200] for e in t.errors]})
        got = {_norm(k): v for k, v in t.totals.items()}
        right = [v for v, amount in EXPECTED.items() if _norm(v) in got and abs(got[_norm(v)] - amount) <= 0.02]
        extra = set(got) - {_norm(v) for v in EXPECTED}
        success = len(right) == len(EXPECTED) and not extra
        return Grade(success, len(right) / len(EXPECTED), None, {
            "got": t.totals, "expected": {k: round(v, 2) for k, v in EXPECTED.items()}, "extra_vendors": sorted(extra)})

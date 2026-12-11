"""Eval tasks. Each has `variants`, `run(variant, kernel)` and `grade(trace)`."""

from .invoices import Invoices
from .multihop import MultiHop
from .support import SupportInbox

__all__ = ["Invoices", "MultiHop", "SupportInbox"]

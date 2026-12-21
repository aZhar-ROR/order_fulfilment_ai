"""
OrderState — the shared state dict passed through every LangGraph node.
Annotated[list, add] tells LangGraph to append rather than replace step_history.
"""
from typing import TypedDict, Annotated, Optional
from operator import add


class StepRecord(TypedDict):
    step:     str           # node name
    status:   str           # ok | retry | perm_fail | transient_fail | stored | skip
    attempt:  int           # which attempt succeeded / failed
    response: dict          # raw API response body
    error:    Optional[str] # error message if failed


class OrderState(TypedDict):
    # ── Order inputs ──────────────────────────────────────────────────────────
    order_id:       str
    sku:            str
    quantity:       int
    amount:         float
    payment_method: str
    customer_name:  str
    address:        str
    email:          str

    # ── Progress flags (write-once; never reset — idempotency guard) ──────────
    stock_reserved:    bool
    payment_charged:   bool
    shipment_created:  bool
    confirmation_sent: bool

    # ── Failure info (set on first permanent failure) ─────────────────────────
    failing_step:   Optional[str]
    failure_reason: Optional[str]

    # ── Audit trail (LangGraph appends via the `add` reducer) ─────────────────
    step_history: Annotated[list[StepRecord], add]

    # ── LLM-generated summary (filled by Qwen at the end) ────────────────────
    summary: Optional[str]

"""
Order Fulfilment — Tool-Calling Agent
--------------------------------------
Flow: reserve_stock → (human_approval) → charge_payment → create_shipment
      → send_confirmation
On any failure: compensate_order → dead_letter
"""
import asyncio, os
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.types import interrupt
from dotenv import load_dotenv
import httpx

import store

load_dotenv()

API_BASE    = os.getenv("MOCK_API_URL",    "http://localhost:8001")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# ── LLM ──────────────────────────────────────────────────────────────────────
_provider = os.getenv("AI_PROVIDER", "ollama").lower()

if _provider == "groq":
    from langchain_groq import ChatGroq
    _model = os.getenv("AI_MODEL", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model=_model, temperature=0, max_tokens=900)
else:
    from langchain_ollama import ChatOllama
    _model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
    llm = ChatOllama(
        model=_model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )

# Per-order tracking — tools update this, compensate_order reads it
_done: dict[str, dict] = {}


# ── HTTP helper with exponential-backoff retry ────────────────────────────────
async def _call(method: str, path: str, idem_base: str, step: str, **kw):
    status, body = 0, {}
    for attempt in range(1, MAX_RETRIES + 1):
        idem_key = f"{idem_base}:{step}:a{attempt}"
        try:
            async with httpx.AsyncClient(base_url=API_BASE, timeout=10) as c:
                resp = await getattr(c, method)(
                    path, headers={"Idempotency-Key": idem_key}, **kw
                )
            status, body = resp.status_code, resp.json()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError):
            status, body = 503, {"error": "connection_failed"}

        if status == 200:
            return status, body, attempt
        if 400 <= status < 500 and status != 429:   # permanent failure
            return status, body, attempt
        if attempt < MAX_RETRIES:
            await asyncio.sleep(2 ** (attempt - 1))

    return status, body, attempt


# ══════════════════════════════════════════════════════════════════════════════
#  Tools
# ══════════════════════════════════════════════════════════════════════════════

@tool
async def reserve_stock(order_id: str, sku: str, quantity: int = 1) -> str:
    """
    Reserve inventory for the order.
    Call this FIRST. Returns reservation_id on success or FAILED with reason.
    """
    status, body, att = await _call(
        "post", "/inventory/reserve", order_id, "reserve_stock",
        json={"order_id": order_id, "sku": sku, "quantity": quantity},
    )
    if status == 200:
        _done.setdefault(order_id, {})["stock_reserved"] = True
        return f"SUCCESS reservation_id={body['reservation_id']} attempts={att}"
    perm = body.get("permanent", False)
    return f"FAILED http={status} error={body.get('error','unknown')} permanent={perm}"


@tool
async def request_human_approval(order_id: str, reservation_id: str) -> str:
    """
    Pause and request human approval before charging the customer.
    Call AFTER reserve_stock SUCCESS, BEFORE charge_payment.
    Returns 'approved' or 'rejected'.
    """
    decision = interrupt({"order_id": order_id, "reservation_id": reservation_id})
    return decision


@tool
async def charge_payment(
    order_id: str, amount: float, payment_method: str, customer_id: str = ""
) -> str:
    """
    Charge the customer for the order.
    Call AFTER reserve_stock (and human approval if required) succeeds.
    Pass customer_id (customer name) so the payment gateway can check block-lists.
    Returns transaction_id on success or FAILED.
    """
    status, body, att = await _call(
        "post", "/payment/charge", order_id, "charge_payment",
        json={
            "order_id": order_id,
            "amount": amount,
            "payment_method": payment_method,
            "customer_id": customer_id,
        },
    )
    if status == 200:
        _done.setdefault(order_id, {})["payment_charged"] = True
        return f"SUCCESS transaction_id={body['transaction_id']} attempts={att}"
    perm = body.get("permanent", False)
    return f"FAILED http={status} error={body.get('error','unknown')} permanent={perm}"


@tool
async def create_shipment(order_id: str, address: str) -> str:
    """
    Create a shipment for the order.
    Call AFTER charge_payment succeeds. Returns tracking_id on success or FAILED.
    """
    status, body, att = await _call(
        "post", "/shipping/create", order_id, "create_shipment",
        json={"order_id": order_id, "address": address},
    )
    if status == 200:
        _done.setdefault(order_id, {})["shipment_created"] = True
        return f"SUCCESS tracking_id={body['tracking_id']} attempts={att}"
    return f"FAILED http={status} error={body.get('error','unknown')}"


@tool
async def send_confirmation(order_id: str, email: str) -> str:
    """
    Send order confirmation email to the customer.
    Call AFTER create_shipment succeeds. Returns message_id on success or FAILED.
    """
    status, body, att = await _call(
        "post", "/confirm/send", order_id, "send_confirmation",
        json={"order_id": order_id, "email": email},
    )
    if status == 200:
        _done.setdefault(order_id, {})["confirmation_sent"] = True
        return f"SUCCESS message_id={body['message_id']}"
    return f"FAILED http={status} error={body.get('error','unknown')}"


@tool
async def compensate_order(order_id: str) -> str:
    """
    Rollback: refund payment (if charged) and release stock (if reserved).
    Call when ANY step returns FAILED. After compensating, call dead_letter.
    """
    state = _done.get(order_id, {})
    actions = []
    async with httpx.AsyncClient(base_url=API_BASE) as c:
        if state.get("payment_charged"):
            await c.post("/payment/refund", json={"order_id": order_id})
            actions.append("payment_refunded")
        if state.get("stock_reserved"):
            await c.delete(f"/inventory/release/{order_id}")
            actions.append("stock_released")
    _done.setdefault(order_id, {})["compensated"] = True
    return f"COMPENSATED: {', '.join(actions) or 'nothing_to_rollback'}"


@tool
async def dead_letter(order_id: str, failing_step: str, reason: str) -> str:
    """
    Record a permanently failed order for human review.
    Call AFTER compensate_order completes. Pass the step name that caused failure.
    """
    # store.record_dead_letter is called by the SSE generator on tool_end
    # so the snapshot captures the completed step state
    _done.setdefault(order_id, {})["dead_lettered"] = True
    _done[order_id]["_dl_failing_step"] = failing_step
    _done[order_id]["_dl_reason"] = reason
    return f"DEAD_LETTERED order_id={order_id} failing_step={failing_step}"


# ══════════════════════════════════════════════════════════════════════════════
#  Agent setup
# ══════════════════════════════════════════════════════════════════════════════

TOOLS = [
    reserve_stock,
    request_human_approval,
    charge_payment,
    create_shipment,
    send_confirmation,
    compensate_order,
    dead_letter,
]

_no_think = "/no_think\n" if _provider != "groq" else ""
SYSTEM_PROMPT = f"""{_no_think}You are an order fulfilment agent. Call tools in this exact sequence:

1. reserve_stock            → call FIRST with sku and quantity
2. request_human_approval   → call after reserve_stock SUCCESS, passing reservation_id
3. charge_payment           → ONLY if step 2 returned 'approved'; pass customer name as customer_id
4. create_shipment          → ONLY if step 3 returned SUCCESS
5. send_confirmation        → ONLY if step 4 returned SUCCESS

If ANY tool returns FAILED, or request_human_approval returns 'rejected':
6. compensate_order         → call ONCE to undo completed steps
7. dead_letter              → ALWAYS call after compensate_order; pass the failing tool name as failing_step

RULES:
- Call ONE tool at a time. Wait for its result before calling the next.
- Each tool handles retries internally — never call the same tool twice.
- If a FAILED result includes permanent=True, do NOT retry; go straight to compensate_order.
- Extract reservation_id from the reserve_stock result string.
- After step 5 OR after step 7, write ONE sentence summarising what happened.
"""


def build_agent(checkpointer):
    """Create the ReAct agent with the given checkpointer."""
    return create_react_agent(
        llm,
        TOOLS,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
        checkpointer=checkpointer,
    )


def build_messages(order: dict) -> dict:
    content = (
        f"Process this order:\n"
        f"order_id={order['order_id']}\n"
        f"sku={order['sku']}\n"
        f"amount={order['amount']}\n"
        f"payment_method={order['payment_method']}\n"
        f"customer={order['customer_name']}\n"
        f"address={order['address']}\n"
        f"email={order['email']}\n\n"
        f"Start now."
    )
    return {"messages": [{"role": "user", "content": content}]}

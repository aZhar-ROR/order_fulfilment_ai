"""
Order Fulfilment — Tool-Calling Agent
--------------------------------------
The LLM (Qwen3) decides which tools to call and in what order.
It reads the order, reasons about the next step, and calls the tool.

Flow the LLM discovers on its own:
  reserve_stock → charge_payment → create_shipment → send_confirmation
  If any step FAILS → compensate_order → stop

This is a true ReAct agent: LLM reasons + selects tools autonomously.
"""
import asyncio, os
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from dotenv import load_dotenv
import httpx

load_dotenv()

API_BASE    = os.getenv("MOCK_API_URL",    "http://localhost:8001")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# ── LLM provider selection ────────────────────────────────────────
# Set AI_PROVIDER=groq in .env to use Groq, otherwise defaults to Ollama
_provider = os.getenv("AI_PROVIDER", "ollama").lower()

if _provider == "groq":
    from langchain_groq import ChatGroq
    _model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=_model,
        temperature=0,
    )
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
                resp = await getattr(c, method)(path,
                    headers={"Idempotency-Key": idem_key}, **kw)
            status, body = resp.status_code, resp.json()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError):
            status, body = 503, {"error": "connection_failed"}

        if status == 200:
            return status, body, attempt
        if 400 <= status < 500 and status != 429:   # permanent failure
            return status, body, attempt
        if attempt < MAX_RETRIES:                    # transient — wait and retry
            await asyncio.sleep(2 ** (attempt - 1))

    return status, body, attempt


# ══════════════════════════════════════════════════════════════════════════════
#  Tools — the LLM selects and calls these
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
    return f"FAILED http={status} error={body.get('error', 'unknown')}"


@tool
async def charge_payment(order_id: str, amount: float, payment_method: str) -> str:
    """
    Charge the customer for the order.
    Call AFTER reserve_stock succeeds. Returns transaction_id on success or FAILED.
    """
    status, body, att = await _call(
        "post", "/payment/charge", order_id, "charge_payment",
        json={"order_id": order_id, "amount": amount, "payment_method": payment_method},
    )
    if status == 200:
        _done.setdefault(order_id, {})["payment_charged"] = True
        return f"SUCCESS transaction_id={body['transaction_id']} attempts={att}"
    return f"FAILED http={status} error={body.get('error', 'unknown')}"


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
    return f"FAILED http={status} error={body.get('error', 'unknown')}"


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
    return f"FAILED http={status} error={body.get('error', 'unknown')}"


@tool
async def request_human_approval(order_id: str, reservation_id: str) -> str:
    """
    Pause and request human approval before charging the customer.
    Call this AFTER reserve_stock returns SUCCESS, BEFORE charge_payment.
    Pass the reservation_id from the reserve_stock result.
    Returns 'approved' or 'rejected'.
    """
    decision = interrupt({"order_id": order_id, "reservation_id": reservation_id})
    return decision


@tool
async def compensate_order(order_id: str) -> str:
    """
    Rollback the order: refund payment (if charged) and release stock (if reserved).
    Call this when ANY step returns FAILED to undo completed steps.
    After compensating, stop — do not continue to remaining steps.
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


# ══════════════════════════════════════════════════════════════════════════════
#  Agent setup
# ══════════════════════════════════════════════════════════════════════════════

TOOLS = [reserve_stock, request_human_approval, charge_payment, create_shipment, send_confirmation, compensate_order]

_no_think = "/no_think\n" if _provider != "groq" else ""
SYSTEM_PROMPT = f"""{_no_think}You are an order fulfilment agent. You MUST call tools in this exact sequence:

1. reserve_stock            → wait for result
2. request_human_approval   → call after reserve_stock SUCCESS, passing order_id and the reservation_id
3. charge_payment           → ONLY if step 2 returned 'approved'; if 'rejected', call compensate_order instead
4. create_shipment          → ONLY if step 3 returned SUCCESS
5. send_confirmation        → ONLY if step 4 returned SUCCESS

If ANY tool returns FAILED or if request_human_approval returns 'rejected':
- Call compensate_order ONCE, then write your summary.

STRICT RULES:
- Call ONE tool at a time. Wait for its result before calling the next.
- Do NOT write your final summary until after step 5 (or after compensate_order).
- Do NOT skip any step. Do NOT assume a step succeeded without calling it.
- Each tool handles retries internally — never call the same tool twice.
- For request_human_approval: extract the reservation_id value from the reserve_stock result string.

After all tools are done, write ONE sentence: what happened and whether the order is complete.
"""

checkpointer = MemorySaver()
agent = create_react_agent(
    llm,
    TOOLS,
    prompt=SystemMessage(content=SYSTEM_PROMPT),
    checkpointer=checkpointer,
)


def build_messages(order: dict) -> dict:
    """Build the agent input from order details."""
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

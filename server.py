"""
Order Fulfilment Agent — HTTP API Server
-----------------------------------------
Endpoints:
  GET  /                           → serves frontend/index.html
  GET  /api/health                 → health check
  GET  /api/products               → product catalogue
  POST /api/parse-order            → NLP order parsing
  POST /api/orders                 → create order, returns {order_id}
  GET  /api/orders/{id}/stream     → SSE: LLM tool calls + results live
  GET  /api/orders/{id}            → order status + step history
  POST /api/orders/{id}/resume     → human approval decision
  GET  /api/dead-letters           → failed orders pending review
  GET  /api/stats                  → order counts by final state
  GET  /docs                       → interactive API docs
"""
import asyncio, json, os, random, string, time, re
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from graph import build_agent, build_messages, _done
import store

# ── Checkpointer setup (Postgres → SQLite → Memory) ──────────────────────────
_agent = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    db_url = os.getenv("DATABASE_URL", "")
    # Render (and Heroku) emit postgres:// but psycopg3 needs postgresql://
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://"):]

    if db_url:
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            async with AsyncPostgresSaver.from_conn_string(db_url) as saver:
                await saver.setup()
                _agent = build_agent(saver)
                print("✓ Postgres checkpointer ready")
                yield
                return
        except Exception as e:
            print(f"⚠ Postgres checkpointer failed ({e}), falling back")

    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        db_path = os.getenv("CHECKPOINT_DB", "./checkpoints.db")
        async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
            _agent = build_agent(saver)
            print(f"✓ SQLite checkpointer ready ({db_path})")
            yield
            return
    except Exception as e:
        print(f"⚠ SQLite checkpointer failed ({e}), using in-memory")

    from langgraph.checkpoint.memory import MemorySaver
    _agent = build_agent(MemorySaver())
    print("⚠ In-memory checkpointer — not crash-safe")
    yield


app = FastAPI(title="Order Fulfilment Agent API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PRODUCTS = [
    {"id": 1,  "name": "Samsung Galaxy M34",         "sku": "SKU-SMG-M34",   "price": 18999, "category": "Smartphones",  "emoji": "📱", "brand": "Samsung",   "bg": "#e0e7ff"},
    {"id": 2,  "name": "boAt Rockerz 450 Pro",        "sku": "SKU-BOT-R450",  "price": 1499,  "category": "Audio",        "emoji": "🎧", "brand": "boAt",      "bg": "#f3e8ff"},
    {"id": 3,  "name": "Lenovo IdeaPad Slim 3",       "sku": "SKU-LEN-IPS3",  "price": 43990, "category": "Laptops",      "emoji": "💻", "brand": "Lenovo",    "bg": "#dbeafe"},
    {"id": 4,  "name": "Xiaomi Smart TV 43",          "sku": "SKU-XMI-TV43",  "price": 26999, "category": "Television",   "emoji": "📺", "brand": "Xiaomi",    "bg": "#ccfbf1"},
    {"id": 5,  "name": "Nike Air Max 270",            "sku": "SKU-NKE-AM270", "price": 10795, "category": "Footwear",     "emoji": "👟", "brand": "Nike",      "bg": "#fef3c7"},
    {"id": 6,  "name": "Apple AirPods Pro 2",         "sku": "SKU-APL-APP2",  "price": 24900, "category": "Audio",        "emoji": "🎵", "brand": "Apple",     "bg": "#f1f5f9"},
    {"id": 7,  "name": "OnePlus Nord CE 3",           "sku": "SKU-OPL-NC3",   "price": 22999, "category": "Smartphones",  "emoji": "📲", "brand": "OnePlus",   "bg": "#fee2e2"},
    {"id": 8,  "name": "HP LaserJet 107a",            "sku": "SKU-HP-LJ107",  "price": 8999,  "category": "Printers",     "emoji": "🖨",  "brand": "HP",        "bg": "#d1fae5"},
    {"id": 9,  "name": "Godrej 7kg Washing Machine",  "sku": "SKU-GDJ-WM7",   "price": 19500, "category": "Appliances",   "emoji": "🫧", "brand": "Godrej",    "bg": "#e0f2fe"},
    {"id": 10, "name": "Noise ColorFit Pro 4",        "sku": "SKU-NSE-CFP4",  "price": 2999,  "category": "Wearables",    "emoji": "⌚", "brand": "Noise",     "bg": "#ecfdf5"},
    {"id": 11, "name": "Prestige 3L Pressure Cooker", "sku": "SKU-PRG-PC3",   "price": 1299,  "category": "Kitchen",      "emoji": "🍳", "brand": "Prestige",  "bg": "#fff7ed"},
    {"id": 12, "name": "Dell 24 Monitor S2421H",      "sku": "SKU-DEL-S242",  "price": 15499, "category": "Monitors",     "emoji": "🖥",  "brand": "Dell",      "bg": "#ede9fe"},
    {"id": 13, "name": "Wildcraft 45L Backpack",      "sku": "SKU-WLD-BP45",  "price": 2499,  "category": "Bags",         "emoji": "🎒", "brand": "Wildcraft", "bg": "#fefce8"},
    {"id": 14, "name": "Himalaya Neem Face Wash",     "sku": "SKU-HIM-NFW",   "price": 199,   "category": "Personal Care","emoji": "🧴", "brand": "Himalaya",  "bg": "#f0fdf4"},
    {"id": 15, "name": "Levi's 511 Slim Jeans",       "sku": "SKU-LEV-511",   "price": 3499,  "category": "Clothing",     "emoji": "👖", "brand": "Levi's",    "bg": "#fdf4ff"},
]

_pending: dict[str, dict] = {}
_human_decisions: dict[str, asyncio.Queue] = {}

def _gen_id() -> str:
    return "ORD-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))


# ── Pydantic models ───────────────────────────────────────────────────────────

class OrderRequest(BaseModel):
    sku: str
    amount: float
    payment_method: str
    customer_name: str
    phone: str
    address: str
    city: str
    state: str
    pincode: str
    email: str
    force_fail: bool = False


class ParseRequest(BaseModel):
    prompt: str


class ResumeRequest(BaseModel):
    decision: str = "approved"


# ── Static + health ───────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse("frontend/index.html")

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "agent": "tool-calling",
        "model": os.getenv("GROQ_MODEL", os.getenv("OLLAMA_MODEL", "unknown")),
        "checkpointer": "postgres" if os.getenv("DATABASE_URL") else "sqlite",
    }

@app.get("/api/products")
async def get_products():
    return PRODUCTS


# ── NLP order parsing ─────────────────────────────────────────────────────────

_AI_PROVIDER = os.getenv("AI_PROVIDER", "ollama").lower()

@app.post("/api/parse-order")
async def parse_order(body: ParseRequest):
    products_list = "\n".join(f"- {p['name']} (SKU: {p['sku']})" for p in PRODUCTS)
    no_think = "/no_think\n" if _AI_PROVIDER != "groq" else ""
    system = f"""{no_think}You extract order details from natural language and return a JSON object only.

Available products:
{products_list}

Return exactly this JSON shape (no markdown, no explanation):
{{
  "sku": "<exact SKU from list above>",
  "product_name": "<matched product name>",
  "customer_name": "<full name>",
  "email": "<email>",
  "phone": "<phone number>",
  "address": "<street address line only>",
  "city": "<city>",
  "state": "<state full name>",
  "pincode": "<6-digit pincode>",
  "payment_method": "<one of: UPI, Credit Card, Debit Card, COD, Net Banking>"
}}

Rules:
- Match the product to the closest name in the list by name similarity.
- Separate street address / city / state / pincode into distinct fields.
- Default payment_method to "UPI" if not mentioned.
- For missing fields use empty string "".
"""
    if _AI_PROVIDER == "groq":
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY','')}",
                         "Content-Type": "application/json"},
                json={"model": os.getenv("GROQ_MODEL","llama-3.3-70b-versatile"),
                      "temperature": 0,
                      "messages": [{"role":"system","content":system},
                                   {"role":"user","content":body.prompt}]},
            )
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
    else:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{ollama_url}/api/chat", json={
                "model": os.getenv("OLLAMA_MODEL","qwen3:1.7b"), "stream": False,
                "messages": [{"role":"system","content":system},
                             {"role":"user","content":body.prompt}],
                "options": {"temperature": 0},
            })
            r.raise_for_status()
            content = r.json()["message"]["content"]

    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        raise HTTPException(422, detail=f"LLM returned no JSON: {content[:300]}")
    return json.loads(m.group())


# ── Order lifecycle ───────────────────────────────────────────────────────────

@app.post("/api/orders")
async def create_order(body: OrderRequest):
    order_id = _gen_id()
    _pending[order_id] = body.model_dump()
    return {"order_id": order_id}


@app.get("/api/orders/{order_id}/stream")
async def stream_order(order_id: str):
    body = _pending.pop(order_id, None)
    if not body:
        raise HTTPException(404, "Order not found or already streamed")

    sku = "SKU-BLOCKED" if body["force_fail"] else body["sku"]
    full_address = f"{body['address']}, {body['city']} - {body['pincode']}, {body['state']}"

    order = {
        "order_id": order_id,
        "sku": sku,
        "amount": body["amount"],
        "payment_method": body["payment_method"],
        "customer_name": body["customer_name"],
        "address": full_address,
        "email": body["email"],
    }

    _done.pop(order_id, None)
    if order_id in store._orders:
        store.reset_for_retry(order_id, order)
    else:
        store.init_order(order_id, order)

    agent_input = build_messages(order)
    config = {"configurable": {"thread_id": order_id}}

    async def generate() -> AsyncGenerator[str, None]:
        def sse(data: dict) -> str:
            return f"data: {json.dumps(data)}\n\n"

        def _process(event) -> str | None:
            kind = event.get("event")
            name = event.get("name", "")
            if name == "request_human_approval":
                return None
            if kind == "on_tool_start":
                raw = event.get("data", {}).get("input", {})
                safe = {}
                for k, v in (raw if isinstance(raw, dict) else {}).items():
                    try:
                        json.dumps(v); safe[k] = v
                    except Exception:
                        safe[k] = str(v)
                store.start_step(order_id, name)
                return sse({"type": "tool_call", "tool": name, "args": safe})
            if kind == "on_tool_end":
                out = event.get("data", {}).get("output", "")
                result = out.content if hasattr(out, "content") else (out if isinstance(out, str) else str(out))
                store.finish_step(order_id, name, result)
                # Record dead-letter now that the step is complete (clean snapshot)
                if name == "dead_letter":
                    state = _done.get(order_id, {})
                    store.record_dead_letter(
                        order_id,
                        state.get("_dl_failing_step", "unknown"),
                        state.get("_dl_reason", ""),
                    )
                return sse({"type": "tool_result", "tool": name, "result": result})
            if kind == "on_chat_model_end":
                out = event.get("data", {}).get("output")
                if out and hasattr(out, "content") and out.content and not getattr(out, "tool_calls", None):
                    return sse({"type": "llm_summary", "content": out.content})
            return None

        yield sse({"type": "started", "order_id": order_id})

        # Phase 1: run until graph completes or hits an interrupt
        try:
            async for event in _agent.astream_events(agent_input, config=config, version="v2"):
                chunk = _process(event)
                if chunk:
                    yield chunk
        except Exception as e:
            import traceback; traceback.print_exc()
            yield sse({"type": "error", "message": str(e)})
            store.finish_order(order_id, False)
            return

        # Detect interrupt (waiting for human approval)
        try:
            state = await _agent.aget_state(config)
            all_interrupts = [i for task in (state.tasks or []) for i in getattr(task, "interrupts", [])]
        except Exception as _e:
            print(f"⚠ aget_state failed: {_e}")
            all_interrupts = []

        if all_interrupts:
            interrupt_val = getattr(all_interrupts[0], "value", {}) or {}
            queue: asyncio.Queue = asyncio.Queue()
            _human_decisions[order_id] = queue

            yield sse({
                "type": "human_review_required",
                "order_id": order_id,
                "reservation_id": interrupt_val.get("reservation_id", ""),
            })

            try:
                decision = await asyncio.wait_for(queue.get(), timeout=300)
            except asyncio.TimeoutError:
                decision = "rejected"
                yield sse({"type": "human_timeout", "message": "Review timed out — order rejected"})
            finally:
                _human_decisions.pop(order_id, None)

            yield sse({"type": "human_decision", "decision": decision})

            # Phase 2: resume the graph
            try:
                async for event in _agent.astream_events(Command(resume=decision), config=config, version="v2"):
                    chunk = _process(event)
                    if chunk:
                        yield chunk
            except Exception as e:
                import traceback; traceback.print_exc()
                yield sse({"type": "error", "message": str(e)})
                store.finish_order(order_id, False)
                return

        order_state = _done.get(order_id, {})
        fulfilled = bool(order_state.get("confirmation_sent"))
        store.finish_order(order_id, fulfilled)

        # Safety net: record dead letter if not already done by the agent tool
        if not fulfilled and not order_state.get("dead_lettered"):
            # Find the last failed step from store
            steps = store._orders.get(order_id, {}).get("steps", [])
            failing = next((s["tool"] for s in reversed(steps) if s["status"] == "failed"), "unknown")
            store.record_dead_letter(order_id, failing, "Agent did not complete fulfilment")

        yield sse({"type": "done", "fulfilled": fulfilled, "state": order_state})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.get("/api/orders")
async def list_orders():
    return {
        "count": len(store._orders),
        "items": sorted(store._orders.values(), key=lambda o: o["created_at"], reverse=True),
    }


@app.get("/api/orders/{order_id}")
async def get_order(order_id: str):
    order = store._orders.get(order_id)
    if not order:
        raise HTTPException(404, "Order not found")
    return order


@app.delete("/api/orders/{order_id}")
async def delete_order(order_id: str):
    if order_id not in store._orders:
        raise HTTPException(404, "Order not found")
    order = store._orders.pop(order_id)
    # Also remove from dead-letters if present
    store._dead_letters[:] = [d for d in store._dead_letters if d["order_id"] != order_id]
    # Adjust stats
    if order.get("status") == "fulfilled":
        store._stats["fulfilled"] = max(0, store._stats["fulfilled"] - 1)
    elif order.get("status") == "dead_lettered":
        store._stats["dead_lettered"] = max(0, store._stats["dead_lettered"] - 1)
    store._stats["total"] = max(0, store._stats["total"] - 1)
    return {"status": "deleted", "order_id": order_id}


@app.post("/api/orders/{order_id}/resume")
async def resume_order(order_id: str, body: ResumeRequest):
    if order_id not in _human_decisions:
        raise HTTPException(404, "Order not awaiting human review")
    await _human_decisions[order_id].put(body.decision)
    return {"status": "ok", "decision": body.decision}


@app.get("/api/dead-letters")
async def get_dead_letters():
    # Merge explicit dead-letter records with any orders whose status was set to
    # dead_lettered but whose record_dead_letter was never called (e.g. early exits).
    recorded_ids = {dl["order_id"] for dl in store._dead_letters}
    extras = []
    for oid, o in store._orders.items():
        if o.get("status") == "dead_lettered" and oid not in recorded_ids:
            steps = o.get("steps", [])
            failing = next((s["tool"] for s in reversed(steps) if s["status"] == "failed"), "unknown")
            extras.append({
                "order_id": oid,
                "failing_step": failing,
                "reason": "Order did not complete fulfilment",
                "timestamp": o.get("created_at"),
                "sku": o.get("sku", ""),
                "amount": o.get("amount", 0),
                "customer_name": o.get("customer_name", ""),
                "steps": steps,
            })
    items = store._dead_letters + extras
    return {"count": len(items), "items": items}


@app.get("/api/stats")
async def get_stats():
    in_progress = sum(1 for o in store._orders.values() if o["status"] == "in_progress")
    return {**store._stats, "in_progress": in_progress}


# ── Stretch: retry a dead-lettered order ─────────────────────────────────────

@app.post("/api/dead-letters/{order_id}/retry")
async def retry_dead_letter(order_id: str):
    """Remove from dead-letters and re-queue the order for processing."""
    dl = next((d for d in store._dead_letters if d["order_id"] == order_id), None)
    # Also accept orders that are dead_lettered in _orders but weren't in _dead_letters
    order_data = store._orders.get(order_id, {})
    if not dl and order_data.get("status") != "dead_lettered":
        raise HTTPException(404, "Dead-lettered order not found")
    if dl:
        store._dead_letters.remove(dl)
    source = dl or order_data
    # Re-queue with original data
    _pending[order_id] = {
        "sku": source.get("sku", ""),
        "amount": source.get("amount", 0),
        "payment_method": source.get("payment_method", "UPI"),
        "customer_name": source.get("customer_name", ""),
        "phone": source.get("phone", ""), "address": source.get("address", ""),
        "city": source.get("city", ""), "state": source.get("state", ""),
        "pincode": source.get("pincode", ""), "email": source.get("email", ""),
        "force_fail": False,
    }
    if order_id in store._orders:
        store._orders[order_id]["status"] = "in_progress"
        store._orders[order_id]["steps"] = []
    return {"status": "requeued", "order_id": order_id,
            "stream": f"/api/orders/{order_id}/stream"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", os.getenv("AGENT_API_PORT", "8090")))
    print(f"\n  OrderFlow — Tool-Calling Agent")
    print(f"  App  → http://localhost:{port}")
    print(f"  Docs → http://localhost:{port}/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")

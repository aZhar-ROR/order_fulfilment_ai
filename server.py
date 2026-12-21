"""
Order Fulfilment Agent — HTTP API Server
-----------------------------------------
Run:  python server.py
Port: 8090

Endpoints:
  GET  /                           → serves frontend/index.html
  GET  /api/health                 → health check
  GET  /api/products               → product catalogue
  POST /api/orders                 → create order, returns {order_id}
  GET  /api/orders/{id}/stream     → SSE: LLM tool calls + results live
  GET  /docs                       → interactive API docs
"""
import json, os, random, string, time, re
from typing import AsyncGenerator
import httpx

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from graph import agent, build_messages, _done

app = FastAPI(title="Order Fulfilment Agent API", version="2.0.0")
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

def _gen_id() -> str:
    return "ORD-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))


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


@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse("frontend/index.html")

@app.get("/api/health")
async def health():
    return {"status": "ok", "agent": "tool-calling", "model": os.getenv("OLLAMA_MODEL")}

@app.get("/api/products")
async def get_products():
    return PRODUCTS


class ParseRequest(BaseModel):
    prompt: str

_AI_PROVIDER = os.getenv("AI_PROVIDER", "ollama").lower()

@app.post("/api/parse-order")
async def parse_order(body: ParseRequest):
    products_list = "\n".join(f"- {p['name']} (SKU: {p['sku']})" for p in PRODUCTS)
    no_think = "/no_think\n" if _AI_PROVIDER != "groq" else ""
    system = f"""{no_think}You extract order details from natural language and return a JSON object only.

Available products:
{products_list}

Return exactly this JSON shape (no markdown, no explanation, no extra text):
{{
  "sku": "<exact SKU from list above — match closest product>",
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
        groq_url   = "https://api.groq.com/openai/v1/chat/completions"
        groq_key   = os.getenv("GROQ_API_KEY", "")
        model      = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(groq_url,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={"model": model, "temperature": 0, "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": body.prompt},
                ]},
            )
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
    else:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model      = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{ollama_url}/api/chat", json={
                "model": model, "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": body.prompt},
                ],
                "options": {"temperature": 0},
            })
            r.raise_for_status()
            content = r.json()["message"]["content"]

    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        raise HTTPException(422, detail=f"LLM returned no JSON: {content[:300]}")
    parsed = json.loads(m.group())
    return parsed

@app.post("/api/orders")
async def create_order(body: OrderRequest):
    order_id = _gen_id()
    _pending[order_id] = body.model_dump()
    return {"order_id": order_id}


@app.get("/api/orders/{order_id}/stream")
async def stream_order(order_id: str):
    body = _pending.pop(order_id, None)
    if not body:
        raise HTTPException(status_code=404, detail="Order not found or already streamed")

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

    # Clean up any prior state for this order
    _done.pop(order_id, None)

    agent_input = build_messages(order)
    config = {"configurable": {"thread_id": order_id}}

    async def generate() -> AsyncGenerator[str, None]:
        def sse(data: dict) -> str:
            return f"data: {json.dumps(data)}\n\n"

        yield sse({"type": "started", "order_id": order_id})

        try:
            async for event in agent.astream_events(agent_input, config=config, version="v2"):
                kind = event.get("event")
                name = event.get("name", "")

                # LLM decided to call a tool
                if kind == "on_tool_start":
                    raw_input = event.get("data", {}).get("input", {})
                    safe_input = {}
                    for k, v in (raw_input if isinstance(raw_input, dict) else {}).items():
                        try:
                            json.dumps(v); safe_input[k] = v
                        except Exception:
                            safe_input[k] = str(v)
                    yield sse({"type": "tool_call", "tool": name, "args": safe_input})

                # Tool returned a result
                elif kind == "on_tool_end":
                    output = event.get("data", {}).get("output", "")
                    if hasattr(output, "content"):
                        result = output.content
                    elif isinstance(output, str):
                        result = output
                    else:
                        result = str(output)
                    yield sse({"type": "tool_result", "tool": name, "result": result})

                # Final LLM message (after all tool calls)
                elif kind == "on_chat_model_end":
                    out = event.get("data", {}).get("output")
                    if out and hasattr(out, "content") and out.content:
                        # Only emit if no tool calls (it's the final summary)
                        if not getattr(out, "tool_calls", None):
                            yield sse({"type": "llm_summary", "content": out.content})

        except Exception as e:
            import traceback
            traceback.print_exc()
            yield sse({"type": "error", "message": str(e)})

        # Final status
        order_state = _done.get(order_id, {})
        fulfilled = order_state.get("confirmation_sent", False)
        yield sse({"type": "done", "fulfilled": fulfilled, "state": order_state})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", os.getenv("AGENT_API_PORT", "8090")))
    print(f"\n  OrderFlow — Tool-Calling Agent")
    print(f"  App  → http://localhost:{port}")
    print(f"  Docs → http://localhost:{port}/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")

"""
Mock Order Services API
-----------------------
Simulates inventory, payment, shipping, and confirmation services.
Configurable failure rates via environment variables.
Idempotency: same key → same response (no double charges on retry).
"""
import os, random, asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Mock Order Services", version="1.0.0")

# ── In-memory idempotency store ───────────────────────────────────────────────
_idem: dict[str, dict] = {}

# ── Failure profile (tune via env) ────────────────────────────────────────────
SERVER_ERR_RATE = float(os.getenv("SERVER_ERR_RATE", "0.3"))   # 500 internal errors
RATE_LIMIT_RATE = float(os.getenv("RATE_LIMIT_RATE", "0.1"))   # 429 rate-limit
TIMEOUT_DELAY   = float(os.getenv("TIMEOUT_DELAY",   "0.0"))   # extra seconds of lag
PERM_REJECT_SKUS = set(filter(None, os.getenv("PERM_REJECT_SKUS", "").split(",")))


def _simulate_failure(service: str) -> Optional[tuple[int, str]]:
    """Return (status_code, error_msg) or None for success."""
    r = random.random()
    if r < SERVER_ERR_RATE:
        return 500, f"{service}: internal server error (transient)"
    if r < SERVER_ERR_RATE + RATE_LIMIT_RATE:
        return 429, f"{service}: rate limit exceeded (transient)"
    return None


def _idem_get(key: Optional[str]) -> Optional[dict]:
    return _idem.get(key) if key else None


def _idem_set(key: Optional[str], data: dict):
    if key:
        _idem[key] = data


# ── Request schemas ───────────────────────────────────────────────────────────

class ReserveReq(BaseModel):
    order_id: str
    sku: str
    quantity: int = 1

class ChargeReq(BaseModel):
    order_id: str
    amount: float
    payment_method: str

class ShipReq(BaseModel):
    order_id: str
    address: str

class ConfirmReq(BaseModel):
    order_id: str
    email: str

class RefundReq(BaseModel):
    order_id: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/inventory/reserve")
async def reserve_stock(body: ReserveReq, req: Request):
    key = req.headers.get("Idempotency-Key")
    if cached := _idem_get(key):
        return cached

    if TIMEOUT_DELAY:
        await asyncio.sleep(TIMEOUT_DELAY)

    # Permanent rejection for blocked SKUs
    if body.sku in PERM_REJECT_SKUS:
        return JSONResponse(status_code=422, content={
            "error": "sku_not_in_catalogue", "permanent": True
        })

    if err := _simulate_failure("inventory"):
        return JSONResponse(status_code=err[0], content={"error": err[1]})

    result = {
        "status": "reserved",
        "reservation_id": f"RES-{random.randint(10000, 99999)}",
        "sku": body.sku,
        "quantity": body.quantity,
    }
    _idem_set(key, result)
    return result


@app.post("/payment/charge")
async def charge_payment(body: ChargeReq, req: Request):
    key = req.headers.get("Idempotency-Key")
    if cached := _idem_get(key):
        return cached

    if TIMEOUT_DELAY:
        await asyncio.sleep(TIMEOUT_DELAY)

    if err := _simulate_failure("payment"):
        return JSONResponse(status_code=err[0], content={"error": err[1]})

    result = {
        "status": "charged",
        "transaction_id": f"TXN-{random.randint(10000, 99999)}",
        "amount": body.amount,
        "method": body.payment_method,
    }
    _idem_set(key, result)
    return result


@app.post("/shipping/create")
async def create_shipment(body: ShipReq, req: Request):
    key = req.headers.get("Idempotency-Key")
    if cached := _idem_get(key):
        return cached

    if TIMEOUT_DELAY:
        await asyncio.sleep(TIMEOUT_DELAY)

    if err := _simulate_failure("shipping"):
        return JSONResponse(status_code=err[0], content={"error": err[1]})

    result = {
        "status": "created",
        "tracking_id": f"SHP-{random.randint(10000, 99999)}",
        "address": body.address,
    }
    _idem_set(key, result)
    return result


@app.post("/confirm/send")
async def send_confirmation(body: ConfirmReq, req: Request):
    key = req.headers.get("Idempotency-Key")
    if cached := _idem_get(key):
        return cached

    # Confirmation always succeeds (email is best-effort)
    result = {
        "status": "sent",
        "message_id": f"MSG-{random.randint(10000, 99999)}",
        "email": body.email,
    }
    _idem_set(key, result)
    return result


@app.delete("/inventory/release/{order_id}")
async def release_stock(order_id: str):
    return {"status": "released", "order_id": order_id}


@app.post("/payment/refund")
async def refund_payment(body: RefundReq):
    return {"status": "refunded", "order_id": body.order_id}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "idempotency_keys_stored": len(_idem),
        "failure_profile": {
            "server_err_rate": SERVER_ERR_RATE,
            "rate_limit_rate": RATE_LIMIT_RATE,
        },
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", os.getenv("MOCK_API_PORT", "8001")))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")

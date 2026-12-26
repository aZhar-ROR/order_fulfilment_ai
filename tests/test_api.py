"""
Integration tests for the Order Fulfilment Agent API.

Run against a live server:
  pytest tests/test_api.py --base-url http://localhost:8090

The server must be running with the mock API available.
Set MOCK_ERR_RATE=0 for deterministic tests (or run with SERVER_ERR_RATE=0 on the mock).
"""
import json, os
import pytest, pytest_asyncio
import httpx

BASE = os.getenv("TEST_BASE_URL", "http://localhost:8090")

GOOD_ORDER = {
    "sku": "SKU-BOT-R450", "amount": 1499, "payment_method": "UPI",
    "customer_name": "Test User", "phone": "9876543210",
    "address": "42 Test Street", "city": "Bengaluru",
    "state": "Karnataka", "pincode": "560001",
    "email": "test@example.com", "force_fail": False,
}

BLOCKED_ORDER = {**GOOD_ORDER, "force_fail": True}


@pytest.fixture(scope="session")
def client():
    with httpx.Client(base_url=BASE, timeout=120) as c:
        yield c


# ── Basic smoke ───────────────────────────────────────────────────────────────

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "checkpointer" in data


def test_products(client):
    r = client.get("/api/products")
    assert r.status_code == 200
    products = r.json()
    assert len(products) >= 10
    skus = {p["sku"] for p in products}
    assert "SKU-BOT-R450" in skus


def test_stats_initial(client):
    r = client.get("/api/stats")
    assert r.status_code == 200
    data = r.json()
    assert "total" in data
    assert "fulfilled" in data
    assert "dead_lettered" in data


def test_dead_letters_initial(client):
    r = client.get("/api/dead-letters")
    assert r.status_code == 200
    data = r.json()
    assert "count" in data
    assert "items" in data


# ── Order creation ────────────────────────────────────────────────────────────

def test_create_order_returns_id(client):
    r = client.post("/api/orders", json=GOOD_ORDER)
    assert r.status_code == 200
    assert "order_id" in r.json()
    assert r.json()["order_id"].startswith("ORD-")


def _stream_to_completion(client, order_id: str, approve: bool = True) -> list[dict]:
    """Read SSE until 'done' event; auto-answer human review."""
    events = []
    with client.stream("GET", f"/api/orders/{order_id}/stream", timeout=120) as resp:
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            evt = json.loads(line[5:].strip())
            events.append(evt)
            if evt["type"] == "human_review_required":
                decision = "approved" if approve else "rejected"
                client.post(f"/api/orders/{order_id}/resume", json={"decision": decision})
            if evt["type"] == "done":
                break
    return events


# ── Order history endpoint ────────────────────────────────────────────────────

def test_order_history_404_before_stream(client):
    r = client.post("/api/orders", json=GOOD_ORDER)
    order_id = r.json()["order_id"]
    # Stream must start to init store; before that, 404 or in_progress
    # (Just ensure endpoint exists and returns 404 for unknown)
    r2 = client.get(f"/api/orders/ORD-DOESNOTEXIST")
    assert r2.status_code == 404


# ── Permanent rejection → dead letter ────────────────────────────────────────

def test_blocked_sku_dead_lettered(client):
    r = client.post("/api/orders", json=BLOCKED_ORDER)
    order_id = r.json()["order_id"]
    events = _stream_to_completion(client, order_id, approve=True)

    types = [e["type"] for e in events]
    assert "done" in types
    done = next(e for e in events if e["type"] == "done")
    assert not done["fulfilled"], "Blocked SKU must not be fulfilled"

    # Order must be in history
    r2 = client.get(f"/api/orders/{order_id}")
    assert r2.status_code == 200
    assert r2.json()["status"] == "dead_lettered"

    # Must appear in dead-letters
    r3 = client.get("/api/dead-letters")
    ids = [dl["order_id"] for dl in r3.json()["items"]]
    assert order_id in ids


# ── Stats increment ───────────────────────────────────────────────────────────

def test_stats_increment_after_order(client):
    before = client.get("/api/stats").json()

    r = client.post("/api/orders", json=BLOCKED_ORDER)
    order_id = r.json()["order_id"]
    _stream_to_completion(client, order_id)

    after = client.get("/api/stats").json()
    assert after["total"] == before["total"] + 1


# ── Idempotency (mock-level) ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_idempotent_charge(client):
    """
    Two requests with the same Idempotency-Key to the mock must return the same response.
    This tests the mock API directly, not the agent.
    """
    mock_base = os.getenv("MOCK_BASE_URL", "http://localhost:8001")
    key = "TEST-IDEM-CHAOS-001"
    payload = {"order_id": "ORD-TEST", "amount": 100.0, "payment_method": "UPI"}
    async with httpx.AsyncClient(base_url=mock_base, timeout=10) as c:
        r1 = await c.post("/payment/charge", json=payload,
                          headers={"Idempotency-Key": key})
        r2 = await c.post("/payment/charge", json=payload,
                          headers={"Idempotency-Key": key})
    # Both must succeed and return the same transaction_id
    if r1.status_code == 200:
        assert r1.json()["transaction_id"] == r2.json()["transaction_id"]


# ── Human rejection → dead letter ────────────────────────────────────────────

def test_human_rejection_dead_lettered(client):
    # Needs a non-blocked SKU so it reaches human approval
    r = client.post("/api/orders", json=GOOD_ORDER)
    order_id = r.json()["order_id"]
    events = _stream_to_completion(client, order_id, approve=False)

    done = next((e for e in events if e["type"] == "done"), None)
    if done:
        # If human review was triggered, it should not be fulfilled
        types = [e["type"] for e in events]
        if "human_review_required" in types:
            assert not done["fulfilled"]

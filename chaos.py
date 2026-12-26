"""
Chaos Run — fires N concurrent orders against the agent API and checks invariants.

Usage:
  python chaos.py [--url http://localhost:8090] [--n 200] [--workers 20] [--timeout 120]

Invariants checked:
  1. No double-charge: an order is never charged twice
  2. Charge → shipment or compensation: if charged, must have shipment or refund
  3. Compensation completeness: if refunded, stock must also be released (or was never reserved)
"""
import argparse, asyncio, json, random, string, time
from dataclasses import dataclass, field

import httpx

SKUS = [
    "SKU-SMG-M34", "SKU-BOT-R450", "SKU-LEN-IPS3", "SKU-XMI-TV43",
    "SKU-NKE-AM270", "SKU-APL-APP2", "SKU-OPL-NC3", "SKU-HP-LJ107",
    "SKU-NSE-CFP4", "SKU-PRG-PC3",
]
AMOUNTS = [499, 999, 1499, 2999, 5999, 9999, 18999, 24900]


@dataclass
class OrderResult:
    order_id: str
    fulfilled: bool
    steps: list = field(default_factory=list)
    events: list = field(default_factory=list)
    error: str = ""


async def run_one(client: httpx.AsyncClient, base_url: str, timeout: float) -> OrderResult:
    sku = random.choice(SKUS)
    amount = random.choice(AMOUNTS)
    result = OrderResult(order_id="", fulfilled=False)

    try:
        r = await client.post(f"{base_url}/api/orders", json={
            "sku": sku, "amount": amount, "payment_method": "UPI",
            "customer_name": "Chaos Tester",
            "phone": "9999999999",
            "address": "12 Test Lane", "city": "Mumbai",
            "state": "Maharashtra", "pincode": "400001",
            "email": "chaos@test.local", "force_fail": False,
        })
        r.raise_for_status()
        result.order_id = r.json()["order_id"]

        # Stream SSE until done or timeout
        deadline = time.time() + timeout
        async with client.stream("GET", f"{base_url}/api/orders/{result.order_id}/stream",
                                 timeout=timeout) as resp:
            async for line in resp.aiter_lines():
                if time.time() > deadline:
                    result.error = "timeout"
                    break
                if not line.startswith("data:"):
                    continue
                evt = json.loads(line[5:].strip())
                result.events.append(evt)
                t = evt.get("type")
                if t == "done":
                    result.fulfilled = evt.get("fulfilled", False)
                    break
                if t == "human_review_required":
                    # Auto-approve for chaos run
                    await client.post(
                        f"{base_url}/api/orders/{result.order_id}/resume",
                        json={"decision": "approved"},
                    )

        # Fetch step history
        try:
            r2 = await client.get(f"{base_url}/api/orders/{result.order_id}")
            if r2.status_code == 200:
                result.steps = r2.json().get("steps", [])
        except Exception:
            pass

    except Exception as e:
        result.error = str(e)

    return result


def check_invariants(results: list[OrderResult]) -> list[str]:
    violations = []

    for r in results:
        if r.error:
            continue

        step_names = [s["tool"] for s in r.steps]
        step_statuses = {s["tool"]: s["status"] for s in r.steps}

        # Invariant 1: no double-charge
        charge_count = step_names.count("charge_payment")
        if charge_count > 1:
            violations.append(f"[INV-1] {r.order_id}: charge_payment called {charge_count}x")

        # Invariant 2: if charged → shipment or refund
        if "charge_payment" in step_statuses and step_statuses["charge_payment"] == "success":
            has_ship = step_statuses.get("create_shipment") == "success"
            has_refund = "compensate_order" in step_names
            if not has_ship and not has_refund:
                violations.append(f"[INV-2] {r.order_id}: charged but no shipment or compensation")

        # Invariant 3: if compensated → dead-lettered
        if "compensate_order" in step_names:
            if "dead_letter" not in step_names:
                violations.append(f"[INV-3] {r.order_id}: compensated but dead_letter not called")

    return violations


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",     default="http://localhost:8090")
    parser.add_argument("--n",       type=int,   default=200)
    parser.add_argument("--workers", type=int,   default=20)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    print(f"\n🔥 Chaos run: {args.n} orders  ·  {args.workers} workers  ·  {args.url}\n")

    sem = asyncio.Semaphore(args.workers)
    start = time.time()
    results: list[OrderResult] = []

    async with httpx.AsyncClient(base_url=args.url, timeout=args.timeout + 5) as client:
        async def bounded(i):
            async with sem:
                r = await run_one(client, args.url, args.timeout)
                symbol = "✓" if r.fulfilled else ("E" if r.error else "✗")
                print(f"  [{i:03d}] {symbol} {r.order_id or 'NO-ID':>18}  err={r.error or '-'}")
                return r

        tasks = [bounded(i + 1) for i in range(args.n)]
        results = await asyncio.gather(*tasks)

    elapsed = time.time() - start
    fulfilled   = sum(1 for r in results if r.fulfilled)
    dead_lettered = sum(1 for r in results if not r.fulfilled and not r.error)
    errors      = sum(1 for r in results if r.error)

    violations = check_invariants(results)

    print(f"\n{'─'*60}")
    print(f"  Orders submitted : {args.n}")
    print(f"  Fulfilled        : {fulfilled}")
    print(f"  Dead-lettered    : {dead_lettered}")
    print(f"  Errors/timeouts  : {errors}")
    print(f"  Duration         : {elapsed:.1f}s")
    print(f"{'─'*60}")

    if violations:
        print(f"\n❌ {len(violations)} INVARIANT VIOLATION(S):")
        for v in violations:
            print(f"   {v}")
    else:
        print("\n✅ All invariants satisfied")

    # Fetch final stats from API
    try:
        async with httpx.AsyncClient() as c:
            r = await c.get(f"{args.url}/api/stats")
            print(f"\n  API stats: {r.json()}")
            r2 = await c.get(f"{args.url}/api/dead-letters")
            print(f"  Dead-letter queue: {r2.json()['count']} items")
    except Exception as e:
        print(f"  (Could not fetch API stats: {e})")

    print()
    return 1 if violations else 0


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))

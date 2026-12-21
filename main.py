"""
Order Fulfilment CLI — Tool-Calling Agent
------------------------------------------
Usage:
  python main.py                      # random order, random outcome
  python main.py --sku SKU-SMG-M34 --amount 18999
  python main.py --order-id ORD-TEST1 --fail   # force permanent failure
  python main.py --batch 5            # run 5 orders concurrently
"""
import asyncio, argparse, random, string, os
from dotenv import load_dotenv
from graph import agent, build_messages, _done

load_dotenv()

PRODUCTS = [
    {"name": "Samsung Galaxy M34",    "sku": "SKU-SMG-M34",   "price": 18999.0},
    {"name": "boAt Rockerz 450 Pro",  "sku": "SKU-BOT-R450",  "price": 1499.0},
    {"name": "Lenovo IdeaPad Slim 3", "sku": "SKU-LEN-IPS3",  "price": 43990.0},
    {"name": "Xiaomi Smart TV 43",    "sku": "SKU-XMI-TV43",  "price": 26999.0},
    {"name": "Nike Air Max 270",      "sku": "SKU-NKE-AM270", "price": 10795.0},
]
PAYMENT_METHODS = ["UPI", "Credit Card", "COD"]


def _gen_id() -> str:
    return "ORD-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))


async def run_one(
    order_id: str = None,
    sku: str = None,
    amount: float = None,
    payment_method: str = None,
    customer_name: str = "Rahul Sharma",
    address: str = "12, MG Road, Koramangala, Bengaluru - 560001",
    email: str = "rahul@example.com",
) -> dict:
    product = random.choice(PRODUCTS)
    order = {
        "order_id":       order_id or _gen_id(),
        "sku":            sku or product["sku"],
        "amount":         amount or product["price"],
        "payment_method": payment_method or random.choice(PAYMENT_METHODS),
        "customer_name":  customer_name,
        "address":        address,
        "email":          email,
    }

    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  ORDER   {order['order_id']}")
    print(f"  SKU     {order['sku']}    Amount ₹{order['amount']}")
    print(f"  PAY     {order['payment_method']}    Customer {order['customer_name']}")
    print(sep)

    _done.pop(order["order_id"], None)
    config = {"configurable": {"thread_id": order["order_id"]}}

    # Stream events so we can print tool calls live
    async for event in agent.astream_events(build_messages(order), config=config, version="v2"):
        kind = event.get("event")
        name = event.get("name", "")
        if kind == "on_tool_start":
            args = event.get("data", {}).get("input", {})
            print(f"  → {name}({', '.join(f'{k}={v}' for k,v in args.items() if k!='order_id')})")
        elif kind == "on_tool_end":
            result = event.get("data", {}).get("output", "")
            print(f"    {result}")

    state = _done.get(order["order_id"], {})
    print(f"\n{sep}")
    outcome = "✓ FULFILLED" if state.get("confirmation_sent") else "✕ DEAD-LETTERED"
    print(f"  RESULT  {outcome}")
    print(sep)
    return state


async def run_batch(n: int) -> list:
    print(f"\n▶ Running {n} orders concurrently…")
    tasks = [run_one() for _ in range(n)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    ok   = sum(1 for r in results if isinstance(r, dict) and r.get("confirmation_sent"))
    fail = n - ok
    print(f"\n{'─'*60}")
    print(f"  BATCH DONE  {ok} fulfilled  |  {fail} dead-lettered  |  total {n}")
    print(f"{'─'*60}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Order Fulfilment — LLM Tool-Calling Agent")
    parser.add_argument("--order-id", help="Custom order ID (auto-generated if omitted)")
    parser.add_argument("--sku",      help="Product SKU")
    parser.add_argument("--amount",   type=float, help="Order amount in INR")
    parser.add_argument("--payment",  default=None, help="Payment method")
    parser.add_argument("--customer", default="Rahul Sharma")
    parser.add_argument("--fail",     action="store_true",
                        help="Force permanent failure (uses blocked SKU)")
    parser.add_argument("--batch",    type=int, default=0,
                        help="Run N orders concurrently")
    args = parser.parse_args()

    if args.fail:
        sku = "SKU-BLOCKED"
        print("⚠  --fail flag set: using blocked SKU to trigger permanent failure")
    else:
        sku = args.sku

    if args.batch:
        asyncio.run(run_batch(args.batch))
    else:
        asyncio.run(run_one(
            order_id=args.order_id,
            sku=sku,
            amount=args.amount,
            payment_method=args.payment,
            customer_name=args.customer,
        ))


if __name__ == "__main__":
    main()

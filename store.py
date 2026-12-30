"""
Shared in-memory store for order history, dead letters, and stats.
Imported by both graph.py (for dead_letter tool) and server.py (for endpoints).
"""
import time

_orders: dict[str, dict] = {}
_dead_letters: list[dict] = []
_stats: dict[str, int] = {"total": 0, "fulfilled": 0, "dead_lettered": 0}


def init_order(order_id: str, data: dict):
    _orders[order_id] = {
        "order_id": order_id,
        "status": "in_progress",
        "created_at": time.time(),
        "steps": [],
        **data,
    }
    _stats["total"] += 1


def start_step(order_id: str, tool: str):
    if order_id not in _orders:
        return
    _orders[order_id]["steps"].append({
        "tool": tool,
        "status": "running",
        "result": "",
        "started_at": time.time(),
        "completed_at": None,
    })


def finish_step(order_id: str, tool: str, result: str):
    if order_id not in _orders:
        return
    for s in reversed(_orders[order_id]["steps"]):
        if s["tool"] == tool and s["status"] == "running":
            ok = isinstance(result, str) and result.startswith("SUCCESS")
            if tool == "compensate_order":
                s["status"] = "rollback"
            elif tool == "dead_letter":
                s["status"] = "recorded"
            else:
                s["status"] = "success" if ok else "failed"
            s["result"] = result
            s["completed_at"] = time.time()
            return


def reset_for_retry(order_id: str, data: dict):
    """Reset an existing order for a retry run without touching the total count."""
    if order_id not in _orders:
        return
    old_status = _orders[order_id].get("status")
    if old_status == "fulfilled":
        _stats["fulfilled"] = max(0, _stats["fulfilled"] - 1)
    elif old_status == "dead_lettered":
        _stats["dead_lettered"] = max(0, _stats["dead_lettered"] - 1)
    created_at = _orders[order_id].get("created_at", time.time())
    _orders[order_id] = {
        "order_id": order_id,
        "status": "in_progress",
        "created_at": created_at,
        "steps": [],
        **data,
    }


def finish_order(order_id: str, fulfilled: bool):
    if order_id not in _orders:
        return
    _orders[order_id]["status"] = "fulfilled" if fulfilled else "dead_lettered"
    if fulfilled:
        _stats["fulfilled"] += 1
    else:
        _stats["dead_lettered"] += 1


def record_dead_letter(order_id: str, failing_step: str, reason: str):
    order = _orders.get(order_id, {})
    # Avoid duplicate entries
    for dl in _dead_letters:
        if dl["order_id"] == order_id:
            return
    _dead_letters.append({
        "order_id": order_id,
        "failing_step": failing_step,
        "reason": reason,
        "timestamp": time.time(),
        "sku": order.get("sku", ""),
        "amount": order.get("amount", 0),
        "customer_name": order.get("customer_name", ""),
        "steps": [
            {k: v for k, v in s.items()} for s in order.get("steps", [])
        ],
    })

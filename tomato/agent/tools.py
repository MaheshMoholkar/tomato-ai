"""The refund agent's tools: plain functions over the mock orders database.

The important design rule: THE MODEL PROPOSES, THE TOOL DECIDES. The refund
policy lives in code here, not in the prompt. `issue_refund` re-checks
eligibility itself, so even a confused or manipulated model cannot refund
more than the policy allows.
"""
from tomato import db

LATE_MINUTES = 45
HUMAN_REVIEW_ABOVE_INR = 1000

# The tool descriptions the model sees (OpenAI function-calling format).
TOOLS = [
    {"type": "function", "function": {
        "name": "get_order",
        "description": "Look up an order by its id (like ORD-1001). Returns items, amount, status and any logged issue.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    }},
    {"type": "function", "function": {
        "name": "check_refund_eligibility",
        "description": "Apply Tomato's refund policy to an order. Returns whether it is eligible, the maximum refund in rupees, the reason, and whether a human must review it.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    }},
    {"type": "function", "function": {
        "name": "issue_refund",
        "description": "Refund an eligible order. The amount must not exceed the maximum from check_refund_eligibility.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"},
            "amount_inr": {"type": "number"},
            "reason": {"type": "string"},
        }, "required": ["order_id", "amount_inr", "reason"]},
    }},
    {"type": "function", "function": {
        "name": "escalate_to_human",
        "description": "Hand the case to a human support agent. Use when the policy check says a human is needed.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"},
            "summary": {"type": "string"},
        }, "required": ["order_id", "summary"]},
    }},
]


async def _order(order_id: str) -> dict | None:
    row = await db.pool().fetchrow("SELECT * FROM orders WHERE id = $1", (order_id or "").strip().upper())
    return dict(row) if row else None


async def get_order(order_id: str) -> dict:
    order = await _order(order_id)
    if order is None:
        return {"error": f"No order with id {order_id}."}
    refund = await db.pool().fetchrow("SELECT amount_inr, status FROM refunds WHERE order_id = $1", order["id"])
    return {
        "order_id": order["id"], "customer_name": order["customer_name"],
        # The phone is returned on purpose: the gateway redacts it before any provider sees this tool result.
        "customer_phone": order["customer_phone"],
        "restaurant": order["restaurant"], "items": order["items"],
        "amount_inr": float(order["amount_inr"]), "status": order["status"],
        "logged_issue": order["issue"], "delivered_late_minutes": order["delivered_late_min"],
        "existing_refund": {"amount_inr": float(refund["amount_inr"]), "status": refund["status"]} if refund else None,
    }


async def check_refund_eligibility(order_id: str) -> dict:
    order = await _order(order_id)
    if order is None:
        return {"eligible": False, "reason": f"No order with id {order_id}."}
    amount, issue = float(order["amount_inr"]), order["issue"] or ""

    def verdict(eligible: bool, share: float, reason: str, needs_human: bool = False) -> dict:
        return {"order_id": order["id"], "eligible": eligible, "max_refund_inr": round(amount * share, 2),
                "needs_human": needs_human, "reason": reason}

    if await db.pool().fetchval("SELECT 1 FROM refunds WHERE order_id = $1", order["id"]):
        return verdict(False, 0, "This order already has a refund or an open escalation.")
    if order["status"] == "in_transit":
        return verdict(False, 0, "The order has not been delivered yet.")
    if "foreign object" in issue or "allergy" in issue or "illness" in issue:
        return verdict(False, 0, "Health or safety issue: a human must review this case.", needs_human=True)
    if amount > HUMAN_REVIEW_ABOVE_INR:
        return verdict(False, 0, f"Orders above ₹{HUMAN_REVIEW_ABOVE_INR} need human review.", needs_human=True)
    if issue.startswith("cancelled_by_restaurant"):
        return verdict(True, 1.0, "The restaurant cancelled the order: full refund.")
    if issue.startswith("wrong_item"):
        return verdict(True, 1.0, "The wrong item was delivered: full refund.")
    if issue.startswith("items_missing"):
        return verdict(True, 0.3, "Items were missing: refund 30% of the order.")
    if order["delivered_late_min"] > LATE_MINUTES:
        return verdict(True, 0.2, f"Delivered {order['delivered_late_min']} minutes late: refund 20% of the order.")
    return verdict(False, 0, "No issue was logged for this order, so it is not eligible for a refund.")


async def issue_refund(order_id: str, amount_inr: float, reason: str) -> dict:
    check = await check_refund_eligibility(order_id)  # never trust the caller: re-check
    if not check.get("eligible"):
        return {"refunded": False, "reason": check.get("reason")}
    if amount_inr <= 0 or amount_inr > check["max_refund_inr"]:
        return {"refunded": False, "reason": f"Amount must be between ₹1 and ₹{check['max_refund_inr']}."}
    inserted = await db.pool().fetchval(
        """INSERT INTO refunds (order_id, amount_inr, reason) VALUES ($1, $2, $3)
           ON CONFLICT (order_id) DO NOTHING RETURNING id""",
        check["order_id"], amount_inr, reason[:300],
    )
    if inserted is None:  # the UNIQUE constraint caught a double refund (e.g. a retried tool call)
        return {"refunded": False, "reason": "This order was already refunded."}
    return {"refunded": True, "order_id": check["order_id"], "amount_inr": amount_inr, "refund_id": inserted}


async def escalate_to_human(order_id: str, summary: str) -> dict:
    order = await _order(order_id)
    if order is None:
        return {"escalated": False, "reason": f"No order with id {order_id}."}
    await db.pool().execute(
        """INSERT INTO refunds (order_id, amount_inr, reason, status) VALUES ($1, 0, $2, 'escalated')
           ON CONFLICT (order_id) DO NOTHING""",
        order["id"], summary[:300],
    )
    return {"escalated": True, "order_id": order["id"], "message": "A human agent will respond within 24 hours."}


HANDLERS = {
    "get_order": get_order,
    "check_refund_eligibility": check_refund_eligibility,
    "issue_refund": issue_refund,
    "escalate_to_human": escalate_to_human,
}

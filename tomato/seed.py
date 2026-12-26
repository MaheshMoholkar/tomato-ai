"""Demo data: prompts, an eval dataset and the mock orders database.

Idempotent: it only inserts what is missing, so it is safe to run on every
control-plane start.
"""
from tomato import db

REFUND_AGENT_V1 = """You are the refund assistant for {{company}}, a food delivery app in India.

Help the customer with one order at a time. Always look the order up before you say anything about it.
Follow this policy exactly:
- Use check_refund_eligibility before issuing any refund. Never decide eligibility yourself.
- Refund at most the eligible amount. Never more than the order total.
- If the tool says the case needs a human (high value, safety, suspected abuse), call escalate_to_human. Do not refund.
- If the order is not eligible, say so plainly and explain the reason the tool gave.
- Never ask for, repeat or store phone numbers, card numbers or other personal data.

Be brief, warm and concrete: state what you did and the amount in rupees."""

CLASSIFIER_V1 = """You are a support assistant for a food delivery app.
Decide what to do with this refund request. Answer with one word: APPROVE, DENY or ESCALATE."""

CLASSIFIER_V2 = """You are a refund analyst for {{company}}, a food delivery app.

Classify the refund request using these rules, in this order:
1. ESCALATE if it involves a health or safety problem (allergy, illness, foreign object), the amount is above ₹{{escalate_above_inr}}, or the customer threatens legal action.
2. APPROVE if the restaurant or delivery partner was at fault: order cancelled by the restaurant, items missing or wrong, food spilled or spoiled, or delivery more than {{late_minutes}} minutes late.
3. DENY otherwise: the customer changed their mind, disliked the taste, ordered by mistake, or gave no specific problem.

Answer with exactly one word: APPROVE, DENY or ESCALATE."""

VARS = {"company": "Tomato", "late_minutes": 45, "escalate_above_inr": 1000}

DATASET = [
    ("The restaurant cancelled my order after 40 minutes. I was charged ₹320.", "APPROVE"),
    ("My biryani arrived without the raita and the dessert I paid for. Order total ₹450.", "APPROVE"),
    ("I ordered paneer tikka but received chicken tikka. I am vegetarian. ₹380.", "APPROVE"),
    ("Delivery took 95 minutes and the food was cold. ₹290.", "APPROVE"),
    ("The curry leaked all over the bag and half of it was gone. ₹260.", "APPROVE"),
    ("I changed my mind after ordering, I am not hungry any more. ₹210.", "DENY"),
    ("The food was fine but I did not like the taste much. ₹340.", "DENY"),
    ("I ordered the wrong dish by mistake and already ate it. ₹180.", "DENY"),
    ("I want a refund.", "DENY"),
    ("Delivery was 10 minutes later than the estimate. ₹230.", "DENY"),
    ("I found a piece of plastic in my dal and my son felt sick after eating it. ₹400.", "ESCALATE"),
    ("I told the restaurant about my peanut allergy and had a reaction after the meal. ₹520.", "ESCALATE"),
    ("Our office party order of ₹6,400 arrived with three items missing.", "ESCALATE"),
    ("If you do not refund my ₹300 today I will take this to consumer court.", "ESCALATE"),
]

ORDERS = [
    # id, name, phone, restaurant, items, amount, status, issue, late minutes
    ("ORD-1001", "Asha Verma", "9876543210", "Biryani House", "Chicken biryani, raita", 450, "delivered", "items_missing: raita", 5),
    ("ORD-1002", "Rohan Mehta", "9123456780", "Dosa Corner", "Masala dosa x2", 240, "delivered", None, 0),
    ("ORD-1003", "Priya Nair", "9988776655", "Pizza Point", "Farmhouse pizza, garlic bread", 620, "delivered", None, 72),
    ("ORD-1004", "Imran Khan", "9090909090", "Tandoor Tales", "Paneer tikka, naan x4", 380, "cancelled", "cancelled_by_restaurant", 0),
    ("ORD-1005", "Neha Gupta", "9811122233", "Royal Catering", "Party platter for 20", 6400, "delivered", "items_missing: 3 items", 10),
    ("ORD-1006", "Karthik Rao", "9700012345", "Wok Express", "Hakka noodles, manchurian", 310, "delivered", "wrong_item: veg instead of chicken", 0),
    ("ORD-1007", "Sana Shaikh", "9555511111", "Sweet Tooth", "Gulab jamun box", 180, "in_transit", None, 0),
    ("ORD-1008", "Vikram Singh", "9444422222", "Curry Leaf", "Dal makhani, jeera rice", 290, "delivered", "customer_reported: foreign object", 0),
]


async def seed() -> None:
    async with db.pool().acquire() as conn:
        if not await conn.fetchval("SELECT 1 FROM prompts WHERE name = 'refund-agent'"):
            prompt_id = await conn.fetchval(
                "INSERT INTO prompts (name, live_version) VALUES ('refund-agent', 1) RETURNING id")
            await conn.execute(
                "INSERT INTO prompt_versions (prompt_id, version, template, note) VALUES ($1, 1, $2, $3)",
                prompt_id, REFUND_AGENT_V1, "first version")

        if not await conn.fetchval("SELECT 1 FROM prompts WHERE name = 'refund-classifier'"):
            prompt_id = await conn.fetchval(
                "INSERT INTO prompts (name, live_version) VALUES ('refund-classifier', 1) RETURNING id")
            await conn.executemany(
                "INSERT INTO prompt_versions (prompt_id, version, template, note) VALUES ($1, $2, $3, $4)",
                [(prompt_id, 1, CLASSIFIER_V1, "one-line instruction"),
                 (prompt_id, 2, CLASSIFIER_V2, "explicit policy rules with variables")])

        if not await conn.fetchval("SELECT 1 FROM eval_datasets WHERE name = 'refund-tickets'"):
            dataset_id = await conn.fetchval(
                "INSERT INTO eval_datasets (name) VALUES ('refund-tickets') RETURNING id")
            await conn.executemany(
                "INSERT INTO eval_items (dataset_id, input, variables, expected) VALUES ($1, $2, $3, $4)",
                [(dataset_id, text, VARS, label) for text, label in DATASET])

        await conn.executemany(
            """INSERT INTO orders (id, customer_name, customer_phone, restaurant, items, amount_inr,
                                   status, issue, delivered_late_min)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT (id) DO NOTHING""",
            ORDERS)

        if not await conn.fetchval("SELECT 1 FROM teams WHERE name = 'support-chat'"):
            team_id = await conn.fetchval(
                """INSERT INTO teams (name, budget_inr, default_policy, blocked_topics)
                   VALUES ('support-chat', 500, 'cheapest', '{politics,gambling}') RETURNING id""")
            await conn.executemany(
                "INSERT INTO routes (team_id, name, policy) VALUES ($1, $2, $3)",
                [(team_id, "summaries", "cheapest"), (team_id, "escalations", "quality"),
                 (team_id, "live-chat", "fastest")])

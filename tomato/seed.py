"""Demo data: prompts and an eval dataset.

Idempotent: it only inserts what is missing, so it is safe to run on every
control-plane start.
"""
from tomato import db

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

async def seed() -> None:
    async with db.pool().acquire() as conn:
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

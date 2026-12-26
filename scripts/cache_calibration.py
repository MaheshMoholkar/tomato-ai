"""Measure the semantic cache on real embeddings: which paraphrases hit, and
whether any look-alike question is ever served another question's answer.

    uv run python scripts/cache_calibration.py [--url http://localhost:8080]

Unlike grader.py this reads our own X-Tomato-Cache-* headers: it is a tuning
tool. Each group has one seed question, paraphrases of it (should hit) and
similar questions with a different answer (must miss).
"""
import argparse
import time

import httpx

GROUPS = [
    ("how do i get a refund for a late delivery",
     ["what is the process to get refunded when my delivery is late", "how can i get a refund if my order arrives late",
      "my delivery was late, how do i get my money back"],
     ["how do i get a refund for a wrong item", "how do i get a refund for a cancelled order", "how do i report a late delivery"]),
    ("what are your delivery hours on sunday",
     ["when do you deliver on sundays", "what time do you deliver on sunday"],
     ["what are your delivery hours on monday", "what are your delivery charges on sunday", "what are your opening hours on sunday"]),
    ("can i change my delivery address after ordering",
     ["can i update the delivery address once i have placed the order", "is it possible to change where my order is delivered after ordering"],
     ["can i change my phone number after ordering", "can i cancel my order after ordering"]),
    ("is the paneer tikka spicy",
     ["how spicy is the paneer tikka"],
     ["is the paneer tikka vegan", "is the chicken tikka spicy"]),
    ("how do i apply a coupon code",
     ["how can i use a coupon code", "where do i enter a promo code"],
     ["how do i get a coupon code", "how do i remove a coupon code"]),
    ("what is the capital of france",
     ["which city is the capital of france", "What is the capital of France?"],
     ["what is the capital of germany", "what is the largest city in france", "what is the currency of france"]),
    ("who founded microsoft",
     ["who started microsoft", "who was the founder of microsoft"],
     ["who founded apple", "when was microsoft founded", "who is the ceo of microsoft"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    args = parser.parse_args()
    http = httpx.Client(timeout=120)
    api_key = http.post(f"{args.url}/api/eval/team", json={}).json()["api_key"]

    def ask(question: str) -> tuple[str, str]:
        reply = http.post(f"{args.url}/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json={
            "model": "auto", "messages": [{"role": "system", "content": "Answer in one short sentence."},
                                          {"role": "user", "content": question}]})
        return reply.headers.get("x-tomato-cache-kind", "?"), reply.headers.get("x-tomato-cache-similarity", "  -   ")

    for seed, _, _ in GROUPS:
        ask(seed)
    time.sleep(3)  # cache writes are asynchronous

    hits = total_p = wrong = total_d = 0
    for seed, paraphrases, different in GROUPS:
        print(f"\nseed: {seed}")
        for question in paraphrases:
            kind, similarity = ask(question)
            total_p += 1
            hits += kind.startswith("hit")
            print(f"  paraphrase  {similarity}  {kind:13} {question}")
        for question in different:
            kind, similarity = ask(question)
            total_d += 1
            wrong += kind.startswith("hit")
            print(f"  DIFFERENT   {similarity}  {kind:13} {question}" + ("   <-- WRONG HIT" if kind.startswith("hit") else ""))
    print(f"\nparaphrases served from cache: {hits}/{total_p}")
    print(f"different questions wrongly served from cache: {wrong}/{total_d}")


if __name__ == "__main__":
    main()

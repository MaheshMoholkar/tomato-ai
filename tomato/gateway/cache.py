"""Semantic cache: answer a question we have already paid for.

A stored answer has to pass FIVE gates before it is served. Each gate exists
to stop one specific way of serving a wrong answer:

  1. team      Only this team's entries are searched. Another team's answer
               may contain another team's data.
  2. scope     A hash of everything that shapes the answer except the last
               user message: model, system prompt, earlier turns, max_tokens,
               temperature, response format. Same question under a different
               system prompt is a different question.
  3. guard     The numbers in the question, and whether it is negated, must
               match EXACTLY. Embeddings are bad at these: "refund for order
               1234" and "refund for order 1235" are almost the same vector.
  4. meaning   Cosine similarity of the embeddings >= the team's threshold.
  5. confirm   Unless the text is identical, a small model is asked "would the
               same answer be correct for both questions?".
               Measured on real embeddings, paraphrases and merely-similar
               questions overlap in similarity, so no threshold alone is safe.
               Embeddings propose; a model disposes.

Two tiers, cheapest first: identical text (one Redis GET, no model call), and
a confirmed paraphrase (one embedding call plus one tiny completion).
"""
import asyncio
import hashlib
import json
import re
import time

from tomato import db, kv
from tomato.auth import KeyContext
from tomato.config import settings
from tomato.gateway import embeddings
from tomato.gateway.guardrails import last_user_text, text_of

NEGATIONS = re.compile(r"\b(?:not|no|never|without|except|cannot|can't|don't|doesn't|isn't|won't|didn't)\b")


def guard_signature(text: str) -> str:
    """The parts of a question that must match exactly for two questions to be
    'the same question': every number or id containing a digit, and negation.
    Case-insensitive, so "ORD-1001" and "ord-1001" agree."""
    lowered = text.lower()
    numbers = sorted({token.strip(".,-") for token in re.findall(r"[\w₹$%.,-]*\d[\w%.,-]*", lowered)})
    return json.dumps([numbers, bool(NEGATIONS.search(lowered))])


SAME_QUESTION_SYSTEM = (
    "You compare two user questions for a response cache. Answer YES only if a complete, correct "
    "answer to question A would also be a complete, correct answer to question B: same intent, same "
    "subject, same names, places, dates and quantities, same constraints on the answer's form. "
    "If anything differs in a way that could change the answer, say NO. Reply with one word: YES or NO."
)


def same_question_messages(stored: str, new: str) -> list[dict]:
    return [{"role": "system", "content": SAME_QUESTION_SYSTEM},
            {"role": "user", "content": f"Question A: {stored[:2000]}\n\nQuestion B: {new[:2000]}"}]


def scope_hash(key: KeyContext, body: dict, policy: str) -> str:
    """Fingerprint of the request minus its last user message."""
    messages = body.get("messages", [])
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    context = [
        {"role": m.get("role"), "content": text_of(m.get("content"))}
        for i, m in enumerate(messages) if i != last_user
    ]
    fingerprint = json.dumps({
        "model": body.get("model"), "policy": policy, "context": context,
        "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens"),
        "temperature": body.get("temperature"),
        "response_format": body.get("response_format"),
    }, sort_keys=True)
    return hashlib.sha256(fingerprint.encode()).hexdigest()


def is_cacheable(body: dict) -> bool:
    """Tool conversations are never cached: a tool call reads or changes live
    data (an order's status, a refund), so replaying an old one is wrong."""
    messages = body.get("messages", [])
    return (
        not body.get("tools")
        and not any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)
        and (body.get("n") or 1) == 1
        and bool(last_user_text(messages).strip())
    )


def _exact_key(team_id: str, scope: str, question: str) -> str:
    normalised = " ".join(question.lower().split())
    digest = hashlib.sha256(f"{scope}\n{normalised}".encode()).hexdigest()
    return kv.k(f"cache:{team_id}:{digest}")


def _vector_literal(vector: list[float]) -> str:
    """pgvector reads vectors as text like "[0.1, 0.2, ...]", which is exactly
    how Python prints a list of floats. str() does it in C, ~10x faster than
    formatting 1536 numbers one by one."""
    return str(vector)


class Lookup:
    """Result of a lookup. On a miss it keeps the scope and embedding so that
    store() does not have to compute them a second time."""

    def __init__(self, scope: str, question: str):
        self.scope = scope
        self.question = question
        self.guard = guard_signature(question)
        self.embedding: str | None = None   # as a pgvector literal, built once and reused by store()
        self.response: dict | None = None
        self.kind = "miss"            # hit-exact | hit-semantic | hit-verified | miss
        self.similarity: float | None = None
        self.embed_ms = 0.0
        self.embed_cost_inr = 0.0


async def lookup(key: KeyContext, body: dict, policy: str, confirm=None) -> Lookup:
    """`confirm(stored_question, new_question) -> bool` asks a small model whether
    the two questions are the same. It is injected by the caller; None means no
    model is available, and then unconfirmed matches are treated as misses."""
    result = Lookup(scope_hash(key, body, policy), last_user_text(body["messages"]))

    # Tier 1: identical text. One Redis GET, no embedding call.
    try:
        exact = await kv.client().get(_exact_key(key.team_id, result.scope, result.question))
    except Exception:
        exact = None
    if exact:
        result.response, result.kind, result.similarity = json.loads(exact), "hit-exact", 1.0
        return result

    # Tier 2: similar meaning. Needs an embedding (a provider call) and a vector search.
    started = time.perf_counter()
    try:
        # Bounded: a slow embedding service must not hold up a request that can simply go to the model.
        result.embedding = _vector_literal(
            await asyncio.wait_for(embeddings.embed(result.question), settings.embedding_timeout_s))
    except Exception:
        return result  # no embedding, no semantic cache: just a miss
    finally:
        result.embed_ms = (time.perf_counter() - started) * 1000
    if embeddings.embedding_provider():
        result.embed_cost_inr = embeddings.cost_inr(result.question)

    # `<=>` is pgvector's cosine DISTANCE (0 = identical), so similarity = 1 - distance.
    try:
        row = await db.pool().fetchrow(
            """SELECT id, prompt, response, 1 - (embedding <=> $4::vector) AS similarity
               FROM semantic_cache
               WHERE team_id = $1 AND scope = $2 AND guard = $3 AND expires_at > now()
               ORDER BY embedding <=> $4::vector
               LIMIT 1""",
            key.team_id, result.scope, result.guard, result.embedding,
        )
    except Exception:
        return result  # the cache store is unreachable: a miss, never a failed request
    if row is None:
        return result
    result.similarity = float(row["similarity"])
    if result.similarity < key.cache_threshold:
        return result

    # Tier 3: a plausible match that is not near-identical must be confirmed.
    if result.similarity >= settings.cache_verify_below:
        result.kind = "hit-semantic"
    elif confirm is not None:
        started = time.perf_counter()
        try:
            if await confirm(row["prompt"], result.question):
                result.kind = "hit-verified"
        except Exception:
            pass  # the confirmer failed: fail safe, treat as a miss
        result.embed_ms += (time.perf_counter() - started) * 1000
    if result.kind != "miss":
        result.response = row["response"]
        try:
            await db.pool().execute("UPDATE semantic_cache SET hits = hits + 1 WHERE id = $1", row["id"])
        except Exception:
            pass  # the hit counter is a statistic; the answer is already in hand
    return result


async def store(key: KeyContext, found: Lookup, response: dict, model: str) -> None:
    """Save a fresh answer in both tiers. Awaited just before the response ends
    (a few milliseconds), so an immediate repeat of the question already hits."""
    try:
        await kv.client().set(
            _exact_key(key.team_id, found.scope, found.question), json.dumps(response), ex=key.cache_ttl_s
        )
        if found.embedding is None:
            return
        await db.pool().execute(
            """INSERT INTO semantic_cache (team_id, scope, guard, prompt, embedding, response, model, expires_at)
               VALUES ($1, $2, $3, $4, $5::vector, $6, $7, now() + make_interval(secs => $8))""",
            key.team_id, found.scope, found.guard, found.question,
            found.embedding, response, model, float(key.cache_ttl_s),
        )
    except Exception:
        pass  # a failed cache write only costs a future cache miss

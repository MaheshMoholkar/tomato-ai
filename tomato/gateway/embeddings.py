"""Text -> vector, for the semantic cache.

An embedding is a list of numbers that places a text as a point in space, so
that texts with similar meaning land close together. "Close" is measured by
cosine similarity: 1.0 means same direction, 0 means unrelated.
"""
import hashlib
import math
import re

from tomato.config import settings
from tomato.gateway.providers import PROVIDERS
from tomato.gateway.providers.base import estimate_tokens

DIMENSIONS = 1536  # the size of OpenAI's text-embedding-3-small; the pgvector column matches


def hash_embedding(text: str) -> list[float]:
    """A dependency-free stand-in used when no embedding provider is configured
    (tests, local runs without keys). Each word and word-pair is hashed to a
    position in the vector. It measures word overlap, not meaning, so it is a
    test double, not a production embedder."""
    words = re.findall(r"\w+", text.lower())
    features = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    vector = [0.0] * DIMENSIONS
    for feature in features:
        digest = hashlib.md5(feature.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % DIMENSIONS
        vector[index] += 1.0 if digest[4] % 2 else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def embedding_provider() -> str | None:
    for name in ("openai", "openrouter"):   # both serve OpenAI's embedding models
        if name in PROVIDERS:
            return name
    return None


async def embed(text: str) -> list[float]:
    provider = embedding_provider()
    if provider is None:
        return hash_embedding(text)
    return await PROVIDERS[provider].embed(text)


def cost_inr(text: str) -> float:
    """What one embedding call costs. The embeddings API reports token counts,
    but an estimate is enough at this price (a fraction of a paisa)."""
    return estimate_tokens(text) * settings.embedding_usd_per_million / 1_000_000 * settings.usd_inr

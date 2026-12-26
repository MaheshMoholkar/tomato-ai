"""Routing: turn (policy, requested model) into an ordered list of candidates.

The first candidate is the model we want. The rest are the fallback chain,
walked in order by resilience.py when something fails.
"""
import zlib

from tomato.auth import KeyContext
from tomato.catalog import MODELS, ModelInfo

POLICY_ALIASES = {
    "cheapest": "cheapest", "cheap": "cheapest", "cost": "cheapest",
    "fastest": "fastest", "fast": "fastest", "latency": "fastest",
    "quality": "quality", "best_quality": "quality", "best-quality": "quality", "best": "quality",
}

# Live latency per model: an exponentially weighted moving average, so the
# "fastest" policy follows what providers are doing right now, not a guess.
_latency_ms: dict[str, float] = {}
EWMA_ALPHA = 0.2  # weight of the newest sample


def observe_latency(model_id: str, ms: float) -> None:
    previous = _latency_ms.get(model_id)
    _latency_ms[model_id] = ms if previous is None else (1 - EWMA_ALPHA) * previous + EWMA_ALPHA * ms


def latency_of(model: ModelInfo) -> float:
    return _latency_ms.get(model.id, float(model.latency_ms))


def normalize_policy(policy: str | None) -> str:
    return POLICY_ALIASES.get((policy or "").lower(), "cheapest")


def _rank(models: list[ModelInfo], policy: str) -> list[ModelInfo]:
    if policy == "fastest":
        return sorted(models, key=latency_of)
    if policy == "quality":
        return sorted(models, key=lambda m: (-m.quality, m.input_usd + m.output_usd))
    return sorted(models, key=lambda m: (m.input_usd + m.output_usd, -m.quality))


def _spread_providers(ranked: list[ModelInfo]) -> list[ModelInfo]:
    """Keep the winner first, then the best model of every *other* provider,
    then the rest. A fallback only helps if it lands on a different provider:
    when OpenAI is down, a second OpenAI model is down too."""
    if not ranked:
        return []
    chain, seen = [ranked[0]], {ranked[0].provider}
    for model in ranked[1:]:
        if model.provider not in seen:
            chain.append(model)
            seen.add(model.provider)
    return chain + [m for m in ranked if m not in chain]


def plan(
    key: KeyContext, policy: str, requested_model: str | None, enabled_providers: set[str], sticky: str = ""
) -> tuple[list[ModelInfo], str | None]:
    """Return (candidates, ab_variant)."""
    available = [m for m in MODELS.values() if m.provider in enabled_providers]
    real = [m for m in available if not m.provider.startswith("mock")]
    if real:
        # The mock providers are test doubles. Next to a real provider they are
        # only reachable by naming a mock model explicitly, never by policy.
        available = real
    ranked = _rank(available, normalize_policy(policy))
    variant = None

    known = MODELS.get(requested_model or "")
    if known is None and key.ab_model_a in MODELS and key.ab_model_b in MODELS and key.ab_percent_b > 0:
        # A/B routing for "auto" traffic. Hashing a sticky id (session or key)
        # keeps one caller on one arm, so a conversation never flips models.
        bucket = zlib.crc32((sticky or key.key_id).encode()) % 100
        variant = "B" if bucket < key.ab_percent_b else "A"
        known = MODELS[key.ab_model_b if variant == "B" else key.ab_model_a]

    if known is not None and known.provider in enabled_providers:
        # The caller named a model: honour it, then fall back to its equivalents
        # (same tier) on other providers before anything else.
        others = [m for m in ranked if m.id != known.id]
        same_tier = [m for m in others if m.tier == known.tier and m.provider != known.provider]
        rest = [m for m in others if m not in same_tier]
        return [known] + same_tier + rest, variant

    # Unknown model name (the tests send "auto"): route purely by policy.
    return _spread_providers(ranked), variant

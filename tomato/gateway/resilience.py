"""Retries, backoff, fallback and the circuit breaker, in one loop.

`execute()` walks the candidate list from router.plan(). For each candidate:

  1. ask the provider's circuit breaker whether we may call it;
  2. call it, with a timeout;
  3. on a transient failure (timeout, 5xx) retry ONCE on the same provider
     after a short randomised backoff;
  4. on any provider fault move on to the next candidate (fallback), and skip
     every later candidate served by that same provider: if Anthropic just
     failed, Anthropic's other model will fail too;
  5. on a caller mistake (400 bad request) stop: another provider would
     reject it too, so falling back would only waste money.

Chaos testing (the X-Tomato-Chaos header) plugs in at step 2: a chaos-failed
provider raises a synthetic 503 at exactly the point where a real call would
have failed. Everything downstream (retry, breaker, fallback, the trace) is
the real code path, which is the point of the exercise.
"""
import asyncio
import random
import time
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable, TypeVar

from tomato.catalog import ModelInfo
from tomato.config import settings
from tomato.gateway import router
from tomato.gateway.breaker import breaker_for
from tomato.gateway.providers.base import ProviderError

T = TypeVar("T")


@dataclass
class Attempt:
    provider: str
    model: str
    ok: bool
    status: int
    error: str
    ms: float

    def as_dict(self) -> dict:
        return asdict(self)


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[Attempt]):
        super().__init__("all providers failed")
        self.attempts = attempts


class UpstreamRejected(Exception):
    """The provider said the *request* is wrong (4xx). Not retried, not a fallback case."""

    def __init__(self, error: ProviderError, attempts: list[Attempt]):
        super().__init__(error.message)
        self.error = error
        self.attempts = attempts


def backoff_seconds(retry_number: int) -> float:
    """Exponential backoff with full jitter: wait a random time between 0 and
    base * 2^n. The randomness stops many gateways that failed at the same
    moment from retrying at the same moment (a 'thundering herd')."""
    return random.uniform(0, settings.backoff_base_s * (2 ** retry_number))


async def _call_candidate(
    candidate: ModelInfo,
    call: Callable[[ModelInfo], Awaitable[T]],
    chaos: set[str],
    attempts: list[Attempt],
    timeout_s: float,
    is_probe: bool,
) -> tuple[bool, T | None, ProviderError | None]:
    breaker = breaker_for(candidate.provider)
    # A half-open probe gets a single try: we are testing the provider, not nursing it.
    tries = 1 if is_probe else 1 + settings.same_provider_retries
    for attempt_number in range(tries):
        started = time.perf_counter()
        try:
            if candidate.provider in chaos:
                raise ProviderError(503, "chaos: provider forced to fail", candidate.provider)
            result = await asyncio.wait_for(call(candidate), timeout=timeout_s)
        except (ProviderError, asyncio.TimeoutError) as raw:
            error = raw if isinstance(raw, ProviderError) else ProviderError(0, "timeout", candidate.provider)
            elapsed = (time.perf_counter() - started) * 1000
            attempts.append(Attempt(candidate.provider, candidate.id, False, error.status, error.message[:300], elapsed))
            if not error.is_provider_fault:
                raise UpstreamRejected(error, attempts) from raw
            if not error.is_model_specific:   # an unknown model id or an empty answer says nothing about the provider's health
                breaker.record_failure()
            if error.retry_same_provider and attempt_number < tries - 1:
                await asyncio.sleep(backoff_seconds(attempt_number))
                continue
            return False, None, error
        elapsed = (time.perf_counter() - started) * 1000
        breaker.record_success()
        router.observe_latency(candidate.id, elapsed)
        attempts.append(Attempt(candidate.provider, candidate.id, True, 200, "", elapsed))
        return True, result, None
    return False, None, None


async def execute(
    candidates: list[ModelInfo],
    call: Callable[[ModelInfo], Awaitable[T]],
    chaos: set[str] = frozenset(),
    timeout_s: float | None = None,
) -> tuple[T, ModelInfo, list[Attempt]]:
    """Return (result, the candidate that served it, every attempt made)."""
    timeout_s = timeout_s or settings.provider_timeout_s
    attempts: list[Attempt] = []
    skipped: list[ModelInfo] = []
    dead: set[str] = set()   # providers that failed (or were skipped) during THIS request

    for candidate in candidates:
        if candidate.provider in dead:
            continue
        breaker = breaker_for(candidate.provider)
        was_open = breaker.state != "closed"
        if not breaker.allow():
            skipped.append(candidate)
            dead.add(candidate.provider)
            attempts.append(Attempt(candidate.provider, candidate.id, False, 0, "circuit open: skipped", 0.0))
            continue
        ok, result, error = await _call_candidate(candidate, call, chaos, attempts, timeout_s, is_probe=was_open)
        if ok:
            return result, candidate, attempts
        if error is None or error.soft or not error.is_model_specific:
            dead.add(candidate.provider)   # (an empty answer also moves us to the next provider)

    # Last resort. Every candidate failed or was skipped. A breaker being open is
    # a *prediction* that the provider is down; when the alternative is a certain
    # error for the caller, it is worth testing that prediction once.
    for candidate in skipped:
        if candidate.provider in chaos:
            continue
        ok, result, _ = await _call_candidate(candidate, call, chaos, attempts, timeout_s, is_probe=True)
        if ok:
            return result, candidate, attempts

    raise AllProvidersFailed(attempts)

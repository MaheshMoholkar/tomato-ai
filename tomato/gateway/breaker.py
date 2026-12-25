"""Circuit breaker: stop calling a provider that keeps failing.

Without a breaker, every request during an outage first waits on the dead
provider (up to the full timeout) and only then falls back. The breaker
remembers recent failures so later requests skip the provider instantly.

Three states:

    CLOSED     normal. Failures are counted in a sliding time window.
       | 5 failures within 30 s
       v
    OPEN       the provider is skipped. No calls at all.
       | after a 20 s cooldown
       v
    HALF_OPEN  exactly one request is let through as a probe.
       | probe succeeds -> CLOSED          probe fails -> OPEN again

State lives in this process's memory. With several gateway replicas each one
learns about an outage on its own (a handful of failed calls each). That is
the deliberate trade-off: no network hop on the hot path, at the cost of
slightly slower detection across the fleet.
"""
import time
from collections import deque

from tomato.config import settings

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


class CircuitBreaker:
    def __init__(self, name: str, clock=time.monotonic):
        self.name = name
        self.clock = clock  # injectable so tests can move time forward
        self.state = CLOSED
        self.failures: deque[float] = deque()
        self.opened_at = 0.0
        self.probe_started = 0.0

    def allow(self) -> bool:
        """May a request call this provider right now?"""
        now = self.clock()
        if self.state == CLOSED:
            return True
        if self.state == OPEN:
            if now - self.opened_at >= settings.breaker_cooldown_s:
                self.state = HALF_OPEN
                self.probe_started = now
                return True  # this caller is the probe
            return False
        # HALF_OPEN: one probe is already out. If it never reported back
        # (e.g. the client disconnected), allow a new probe after a timeout.
        if now - self.probe_started > settings.provider_timeout_s:
            self.probe_started = now
            return True
        return False

    def record_success(self) -> None:
        self.state = CLOSED
        self.failures.clear()

    def record_failure(self) -> None:
        now = self.clock()
        if self.state == HALF_OPEN:
            self._open(now)  # the probe failed: back to OPEN for a full cooldown
            return
        self.failures.append(now)
        while self.failures and now - self.failures[0] > settings.breaker_window_s:
            self.failures.popleft()
        if self.state == CLOSED and len(self.failures) >= settings.breaker_failure_threshold:
            self._open(now)

    def _open(self, now: float) -> None:
        self.state = OPEN
        self.opened_at = now
        self.failures.clear()

    def snapshot(self) -> dict:
        return {"state": self.state, "recent_failures": len(self.failures)}


_breakers: dict[str, CircuitBreaker] = {}


def breaker_for(provider: str) -> CircuitBreaker:
    if provider not in _breakers:
        _breakers[provider] = CircuitBreaker(provider)
    return _breakers[provider]


def reset_all() -> None:
    _breakers.clear()

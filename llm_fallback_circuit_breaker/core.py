"""Core sliding-window circuit breaker and SLO-aware multi-provider LLM router."""
from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple


class CircuitState:
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class AllProvidersOpenError(RuntimeError):
    """Raised when every configured LLM provider circuit is OPEN and no probe slot is available."""


@dataclass
class ProviderConfig:
    name: str
    priority: int = 1
    latency_slo_ms: float = 2000.0
    cost_per_1k_tokens: float = 0.005

    def __post_init__(self) -> None:
        if not self.name or self.latency_slo_ms <= 0:
            raise ValueError("Invalid ProviderConfig")


@dataclass
class BreakerPolicy:
    window_seconds: float = 60.0
    min_requests: int = 5
    error_rate_threshold: float = 0.5
    slo_violation_threshold: float = 0.6
    open_cooldown_seconds: float = 30.0
    half_open_max_probes: int = 2
    half_open_success_threshold: int = 2

    def __post_init__(self) -> None:
        if self.window_seconds <= 0 or self.min_requests < 1:
            raise ValueError("Invalid window_seconds or min_requests")
        if not (0.0 < self.error_rate_threshold <= 1.0) or not (0.0 < self.slo_violation_threshold <= 1.0):
            raise ValueError("Thresholds must be in (0, 1]")
        if self.open_cooldown_seconds <= 0 or self.half_open_max_probes < 1 or self.half_open_success_threshold < 1:
            raise ValueError("Invalid cooldown or half-open probe configuration")


@dataclass
class ProviderStatus:
    name: str
    state: str
    window_requests: int
    error_rate: float
    slo_violation_rate: float
    p95_latency_ms: float
    cooldown_remaining_s: float


@dataclass
class RouteDecision:
    selected_provider: str
    fallback_chain: List[str]
    skipped_providers: Dict[str, str]
    reason: str


@dataclass
class _ProviderRuntime:
    config: ProviderConfig
    state: str = CircuitState.CLOSED
    events: Deque[Tuple[float, bool, float]] = field(default_factory=deque)  # (ts, success, latency_ms)
    opened_at: float = 0.0
    half_open_probes_issued: int = 0
    half_open_successes: int = 0


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return round(s[idx], 3)


class LLMFallbackCircuitBreaker:
    """Routes LLM calls across providers with sliding-window error/SLO circuit breaking."""

    def __init__(
        self,
        providers: Sequence[ProviderConfig],
        policy: Optional[BreakerPolicy] = None,
    ) -> None:
        if not providers:
            raise ValueError("At least one ProviderConfig is required")
        self.policy = policy or BreakerPolicy()
        self._runtimes: Dict[str, _ProviderRuntime] = {}
        for p in providers:
            if p.name in self._runtimes:
                raise ValueError(f"Duplicate provider name: {p.name!r}")
            self._runtimes[p.name] = _ProviderRuntime(config=p)

    def _prune(self, rt: _ProviderRuntime, now: float) -> None:
        cutoff = now - self.policy.window_seconds
        while rt.events and rt.events[0][0] < cutoff:
            rt.events.popleft()

    def _refresh_state(self, rt: _ProviderRuntime, now: float) -> None:
        self._prune(rt, now)
        if rt.state == CircuitState.OPEN:
            if now - rt.opened_at >= self.policy.open_cooldown_seconds:
                rt.state = CircuitState.HALF_OPEN
                rt.half_open_probes_issued = 0
                rt.half_open_successes = 0

    def _build_status(self, rt: _ProviderRuntime, now: float) -> ProviderStatus:
        self._refresh_state(rt, now)
        n = len(rt.events)
        if n == 0:
            err_rate = 0.0
            slo_rate = 0.0
            p95 = 0.0
        else:
            errors = sum(1 for _, ok, _ in rt.events if not ok)
            slo_breaches = sum(1 for _, _, lat in rt.events if lat > rt.config.latency_slo_ms)
            err_rate = round(errors / n, 4)
            slo_rate = round(slo_breaches / n, 4)
            p95 = _p95([lat for _, _, lat in rt.events])

        rem = 0.0
        if rt.state == CircuitState.OPEN:
            rem = round(max(0.0, self.policy.open_cooldown_seconds - (now - rt.opened_at)), 3)

        return ProviderStatus(
            name=rt.config.name,
            state=rt.state,
            window_requests=n,
            error_rate=err_rate,
            slo_violation_rate=slo_rate,
            p95_latency_ms=p95,
            cooldown_remaining_s=rem,
        )

    def select_provider(self, now: Optional[float] = None, prefer_cost: bool = False) -> RouteDecision:
        ts = time.monotonic() if now is None else float(now)
        ordered = sorted(
            self._runtimes.values(),
            key=lambda rt: (
                (rt.config.cost_per_1k_tokens, rt.config.priority)
                if prefer_cost
                else (rt.config.priority, rt.config.cost_per_1k_tokens)
            ),
        )

        eligible: List[_ProviderRuntime] = []
        skipped: Dict[str, str] = {}

        for rt in ordered:
            self._refresh_state(rt, ts)
            if rt.state == CircuitState.CLOSED:
                eligible.append(rt)
            elif rt.state == CircuitState.HALF_OPEN:
                if rt.half_open_probes_issued < self.policy.half_open_max_probes:
                    eligible.append(rt)
                else:
                    skipped[rt.config.name] = "HALF_OPEN_PROBE_BUDGET_EXHAUSTED"
            else:
                skipped[rt.config.name] = "CIRCUIT_OPEN"

        if not eligible:
            raise AllProvidersOpenError(f"All providers unavailable: {skipped}")

        chosen = eligible[0]
        if chosen.state == CircuitState.HALF_OPEN:
            chosen.half_open_probes_issued += 1
            reason = "half_open_recovery_probe"
        elif skipped:
            reason = "fallback_failover"
        else:
            reason = "primary_healthy"

        return RouteDecision(
            selected_provider=chosen.config.name,
            fallback_chain=[rt.config.name for rt in eligible],
            skipped_providers=skipped,
            reason=reason,
        )

    def record_outcome(
        self,
        provider: str,
        success: bool,
        latency_ms: float,
        now: Optional[float] = None,
    ) -> ProviderStatus:
        if provider not in self._runtimes:
            raise KeyError(f"Unknown provider: {provider!r}")
        ts = time.monotonic() if now is None else float(now)
        rt = self._runtimes[provider]
        self._refresh_state(rt, ts)
        rt.events.append((ts, bool(success), max(0.0, float(latency_ms))))

        if rt.state == CircuitState.HALF_OPEN:
            if not success or latency_ms > rt.config.latency_slo_ms:
                rt.state = CircuitState.OPEN
                rt.opened_at = ts
                rt.half_open_probes_issued = 0
                rt.half_open_successes = 0
            else:
                rt.half_open_successes += 1
                if rt.half_open_successes >= self.policy.half_open_success_threshold:
                    rt.state = CircuitState.CLOSED
                    rt.events.clear()
                    rt.events.append((ts, True, max(0.0, float(latency_ms))))
                    rt.half_open_probes_issued = 0
                    rt.half_open_successes = 0
            return self._build_status(rt, ts)

        if rt.state == CircuitState.CLOSED:
            self._prune(rt, ts)
            n = len(rt.events)
            if n >= self.policy.min_requests:
                err_rate = sum(1 for _, ok, _ in rt.events if not ok) / n
                slo_rate = sum(1 for _, _, lat in rt.events if lat > rt.config.latency_slo_ms) / n
                if err_rate >= self.policy.error_rate_threshold or slo_rate >= self.policy.slo_violation_threshold:
                    rt.state = CircuitState.OPEN
                    rt.opened_at = ts

        return self._build_status(rt, ts)

    def get_status(self, now: Optional[float] = None) -> Dict[str, ProviderStatus]:
        ts = time.monotonic() if now is None else float(now)
        return {name: self._build_status(rt, ts) for name, rt in self._runtimes.items()}

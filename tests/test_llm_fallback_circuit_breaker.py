import contextlib
import io
import json
import unittest
from llm_fallback_circuit_breaker import (
    AllProvidersOpenError,
    BreakerPolicy,
    CircuitState,
    LLMFallbackCircuitBreaker,
    ProviderConfig,
)
from llm_fallback_circuit_breaker.cli import main


class TestLLMFallbackCircuitBreaker(unittest.TestCase):
    def _make_router(self):
        return LLMFallbackCircuitBreaker(
            providers=[
                ProviderConfig("primary", priority=1, latency_slo_ms=1000.0, cost_per_1k_tokens=0.01),
                ProviderConfig("backup", priority=2, latency_slo_ms=1200.0, cost_per_1k_tokens=0.004),
            ],
            policy=BreakerPolicy(
                window_seconds=30.0,
                min_requests=3,
                error_rate_threshold=0.5,
                slo_violation_threshold=0.6,
                open_cooldown_seconds=10.0,
                half_open_max_probes=1,
                half_open_success_threshold=2,
            ),
        )

    def test_error_rate_trips_and_fails_over(self):
        r = self._make_router()
        r.record_outcome("primary", True, 200.0, now=10.0)
        r.record_outcome("primary", False, 500.0, now=11.0)
        status = r.record_outcome("primary", False, 500.0, now=12.0)
        self.assertEqual(status.state, CircuitState.OPEN)
        decision = r.select_provider(now=13.0)
        self.assertEqual(decision.selected_provider, "backup")
        self.assertEqual(decision.reason, "fallback_failover")

    def test_slo_latency_breach_trips_circuit(self):
        r = self._make_router()
        for t in (1.0, 2.0, 3.0):
            status = r.record_outcome("primary", True, 1800.0, now=t)
        self.assertEqual(status.state, CircuitState.OPEN)
        self.assertEqual(status.slo_violation_rate, 1.0)

    def test_half_open_probe_budget_and_recovery(self):
        r = self._make_router()
        for t in (1.0, 2.0, 3.0):
            r.record_outcome("primary", False, 500.0, now=t)
        # Cooldown=10s -> at t=14 primary becomes HALF_OPEN with max_probes=1
        d1 = r.select_provider(now=14.0)
        self.assertEqual(d1.selected_provider, "primary")
        self.assertEqual(d1.reason, "half_open_recovery_probe")
        # Second concurrent call while probe budget exhausted falls back to backup
        d2 = r.select_provider(now=14.1)
        self.assertEqual(d2.selected_provider, "backup")
        # First probe succeeds -> still HALF_OPEN (needs 2 successes)
        s1 = r.record_outcome("primary", True, 300.0, now=14.5)
        self.assertEqual(s1.state, CircuitState.HALF_OPEN)
        # Wait / record second probe success -> CLOSED
        s2 = r.record_outcome("primary", True, 250.0, now=15.0)
        self.assertEqual(s2.state, CircuitState.CLOSED)

    def test_all_providers_open_raises(self):
        r = self._make_router()
        for t in (1.0, 2.0, 3.0):
            r.record_outcome("primary", False, 100.0, now=t)
            r.record_outcome("backup", False, 100.0, now=t)
        with self.assertRaises(AllProvidersOpenError):
            r.select_provider(now=5.0)

    def test_sliding_window_prunes_stale_errors(self):
        r = self._make_router()
        r.record_outcome("primary", False, 100.0, now=0.0)
        r.record_outcome("primary", False, 100.0, now=1.0)
        # 40s later (> window_seconds=30), stale errors have expired
        status = r.record_outcome("primary", True, 150.0, now=40.0)
        self.assertEqual(status.window_requests, 1)
        self.assertEqual(status.state, CircuitState.CLOSED)

    def test_cli_runs_default_failover_demo(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--prefer-cost"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["decision"]["selected_provider"], "gemini-flash")

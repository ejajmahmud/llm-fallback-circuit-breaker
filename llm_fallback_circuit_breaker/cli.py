"""CLI for LLM Fallback Circuit Breaker."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import BreakerPolicy, LLMFallbackCircuitBreaker, ProviderConfig


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Simulate or evaluate multi-provider LLM circuit-breaker failover")
    parser.add_argument("--events-json", help="Optional JSON file of {provider, success, latency_ms, now} events")
    parser.add_argument("--prefer-cost", action="store_true", help="Rank healthy providers by cost first")
    args = parser.parse_args(argv)

    router = LLMFallbackCircuitBreaker(
        providers=[
            ProviderConfig("openai-gpt4o", priority=1, latency_slo_ms=1500.0, cost_per_1k_tokens=0.005),
            ProviderConfig("anthropic-sonnet", priority=2, latency_slo_ms=1800.0, cost_per_1k_tokens=0.006),
            ProviderConfig("gemini-flash", priority=3, latency_slo_ms=1000.0, cost_per_1k_tokens=0.001),
        ],
        policy=BreakerPolicy(window_seconds=60.0, min_requests=3, error_rate_threshold=0.5, open_cooldown_seconds=20.0),
    )

    if args.events_json:
        with open(args.events_json, "r", encoding="utf-8") as fh:
            events = json.load(fh)
        last_now = 0.0
        for ev in events:
            last_now = float(ev.get("now", last_now + 1.0))
            router.record_outcome(ev["provider"], bool(ev["success"]), float(ev["latency_ms"]), now=last_now)
        decision = router.select_provider(now=last_now + 0.1, prefer_cost=args.prefer_cost)
        statuses = {k: asdict(v) for k, v in router.get_status(now=last_now + 0.1).items()}
    else:
        for i in range(3):
            router.record_outcome("openai-gpt4o", False, 2400.0, now=100.0 + i)
        decision = router.select_provider(now=105.0, prefer_cost=args.prefer_cost)
        statuses = {k: asdict(v) for k, v in router.get_status(now=105.0).items()}

    print(json.dumps({"decision": asdict(decision), "statuses": statuses}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

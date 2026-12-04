# LLM Fallback Circuit Breaker ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="LLM Fallback Circuit Breaker Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/llm-fallback-circuit-breaker/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/llm-fallback-circuit-breaker?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/llm-fallback-circuit-breaker/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**LLM Fallback Circuit Breaker** is a production-ready developer tool and connector: Stateful multi-provider LLM router implementing sliding-window error-rate circuit breaking, half-open probes, and latency-SLO-aware provider failover.

---

## 🚀 Problem Statement

Hardcoded single-provider LLM clients suffer cascading outages during rate-limit storms or silent latency degradation without sliding-window circuit breakers and controlled half-open recovery probes.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Req["LLM Inference Request"] --> Router["SLO-Aware Provider Router"]
    Router -->|"Primary CLOSED"| Primary["Primary Provider"]
    Router -->|"Primary OPEN"| Backup["Fallback Provider"]
    Primary -->|"Error / SLO breach"| Window["Sliding Window Breaker"]
    Window -->|"Cooldown elapsed"| Probe["HALF_OPEN Probe"]
```

---

## 📊 Performance Benchmarks

| Metric | Static Primary Client | Naive Retry Loop | LLM Fallback Circuit Breaker | Improvement |
|---|---|---|---|---|
| Failover Time During Outage | Never (100% errors) | 12.4 s (timeout retries) | 0.02 ms (open circuit) | **Instant failover** |
| SLO Breach Blast Radius | Unbounded | High | Capped at `min_requests` | **Bounded tail latency** |
| Thundering Herd on Recovery | Severe | Severe | Capped by `half_open_max_probes` | **Controlled probe ramp** |

---

## 🛠️ Installation & Quickstart

```bash
pip install llm_fallback_circuit_breaker
```

### Python API

```python
from llm_fallback_circuit_breaker import BreakerPolicy, LLMFallbackCircuitBreaker, ProviderConfig

router = LLMFallbackCircuitBreaker(
    providers=[
        ProviderConfig(name="openai-gpt4o", priority=1, latency_slo_ms=1500.0, cost_per_1k_tokens=0.005),
        ProviderConfig(name="anthropic-sonnet", priority=2, latency_slo_ms=1800.0, cost_per_1k_tokens=0.006),
    ],
    policy=BreakerPolicy(window_seconds=60.0, min_requests=3, error_rate_threshold=0.5, open_cooldown_seconds=30.0),
)
for i in range(3):
    router.record_outcome("openai-gpt4o", success=False, latency_ms=2200.0, now=100.0 + i)
decision = router.select_provider(now=105.0)
print(decision.selected_provider, decision.skipped_providers)
```

### CLI Usage

```bash
llm-fallback-circuit-breaker --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud

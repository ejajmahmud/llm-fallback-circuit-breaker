"""LLM Fallback Circuit Breaker: sliding-window, latency-SLO-aware multi-provider LLM routing."""
from .core import (
    AllProvidersOpenError,
    BreakerPolicy,
    CircuitState,
    LLMFallbackCircuitBreaker,
    ProviderConfig,
    ProviderStatus,
    RouteDecision,
)

__version__ = "0.1.0"
__all__ = [
    "AllProvidersOpenError",
    "BreakerPolicy",
    "CircuitState",
    "LLMFallbackCircuitBreaker",
    "ProviderConfig",
    "ProviderStatus",
    "RouteDecision",
]

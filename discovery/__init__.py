"""Lag-aware causal discovery (PCMCI-style and Granger baseline) and validation metrics."""

from discovery.granger import run_granger
from discovery.metrics import DiscoveryMetrics, evaluate_discovery
from discovery.pcmci import CausalGraphResult, DiscoveredEdge, run_pcmci

__all__ = [
    "CausalGraphResult",
    "DiscoveredEdge",
    "DiscoveryMetrics",
    "evaluate_discovery",
    "run_granger",
    "run_pcmci",
]

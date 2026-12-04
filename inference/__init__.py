"""Structural equation fitting, do() graph-surgery inference, backdoor checks, and comparison."""

from inference.comparison import CausalVsCorrelationRow, compare_correlation_vs_causal
from inference.intervention import (
    BackdoorCheckResult,
    InterventionResult,
    check_backdoor_adjustment,
    estimate_do_effect,
)
from inference.structural import NodeEquation, StructuralCausalModel

__all__ = [
    "BackdoorCheckResult",
    "CausalVsCorrelationRow",
    "InterventionResult",
    "NodeEquation",
    "StructuralCausalModel",
    "check_backdoor_adjustment",
    "compare_correlation_vs_causal",
    "estimate_do_effect",
]

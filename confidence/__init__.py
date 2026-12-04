"""Bootstrap edge stability, intervention confidence intervals, and plain-language explanations."""

from confidence.bootstrap import (
    InterventionConfidenceInterval,
    bootstrap_edge_stability,
    estimate_intervention_ci,
)
from confidence.explainer import ExplanationReport, generate_explanation

__all__ = [
    "ExplanationReport",
    "InterventionConfidenceInterval",
    "bootstrap_edge_stability",
    "estimate_intervention_ci",
    "generate_explanation",
]

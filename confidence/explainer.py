"""Plain-language causal explanation generator covering evidence, confounders, and uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import networkx as nx
import pandas as pd

from confidence.bootstrap import InterventionConfidenceInterval
from discovery.pcmci import CausalGraphResult
from inference.intervention import BackdoorCheckResult

if TYPE_CHECKING:
    from recommend.optimizer import RecommendationReport


@dataclass
class ExplanationReport:
    """Structured human-readable causal explanation for an intervention recommendation."""

    headline: str
    evidence_points: List[str]
    confounder_points: List[str]
    uncertainty_points: List[str]
    full_markdown: str


def _lookup_edge_boot(
    bootstrap_df: Optional[pd.DataFrame],
    source: str,
    target: str,
) -> Optional[float]:
    if bootstrap_df is None or len(bootstrap_df) == 0:
        return None
    match = bootstrap_df[(bootstrap_df["source"] == source) & (bootstrap_df["target"] == target)]
    if len(match) == 0:
        return None
    return float(match.iloc[0]["bootstrap_freq"])


def generate_explanation(
    recommendation: RecommendationReport,
    graph: CausalGraphResult,
    backdoor_checks: Sequence[BackdoorCheckResult] = (),
    bootstrap_edges_df: Optional[pd.DataFrame] = None,
    intervention_ci: Optional[InterventionConfidenceInterval] = None,
    history_df: Optional[pd.DataFrame] = None,
    regime_label: Optional[str] = None,
) -> ExplanationReport:
    """Generate a plain-language causal explanation grounded in live discovery & bootstrap data."""
    best = recommendation.best_option
    evidence_points: List[str] = []
    confounder_points: List[str] = []
    uncertainty_points: List[str] = []

    if regime_label:
        evidence_points.append(f"Active causal regime: **{regime_label}**.")

    g_sum = graph.to_networkx(summary=True)

    if best is not None:
        # Trace shortest directed causal pathways from recommended lever to failure
        if best.variable in g_sum and "failure" in g_sum and nx.has_path(g_sum, best.variable, "failure"):
            paths = list(nx.all_simple_paths(g_sum, source=best.variable, target="failure", cutoff=4))
            paths.sort(key=len)
            for path in paths[:2]:
                hop_strs = []
                for u, v in zip(path[:-1], path[1:]):
                    data = g_sum[u][v]
                    freq = _lookup_edge_boot(bootstrap_edges_df, u, v)
                    freq_txt = f", stability={freq*100:.0f}%" if freq is not None else ""
                    hop_strs.append(
                        f"`{u}` -> `{v}` (lag {data['best_lag']}, r={data['weight']:+.2f}{freq_txt})"
                    )
                evidence_points.append("Causal pathway: " + " -> ".join(hop_strs))
        else:
            evidence_points.append(
                f"Variable `{best.variable}` has a direct or indirect structural effect on failure drivers."
            )

        # Cite key downstream changes predicted under the recommended do() intervention
        if best.downstream_summary:
            notable = [
                f"`{k}` ({v:+.2f})"
                for k, v in best.downstream_summary.items()
                if k in {"motor_temp", "vibration", "bearing_wear", "pressure", "power_draw"}
                and abs(v) >= 0.05
            ]
            if notable:
                evidence_points.append(
                    f"Expected downstream physical shift over {recommendation.horizon} steps: "
                    + ", ".join(notable)
                    + "."
                )

    if history_df is not None and len(history_df) > 0:
        latest = history_df.iloc[-1]
        drivers = [
            f"`{col}`={float(latest[col]):.1f}"
            for col in ("motor_temp", "vibration", "bearing_wear", "load", "coolant_flow")
            if col in latest.index
        ]
        if drivers:
            evidence_points.append("Current system state at decision step: " + ", ".join(drivers) + ".")

    # Confounders & spurious correlation traps
    for bd in backdoor_checks:
        if bd.confounded:
            confounder_points.append(
                f"**Confounder detected on `{bd.treatment}` -> `{bd.outcome}`**: naive observational "
                f"slope was `{bd.naive_coef:+.3f}`, whereas backdoor adjustment for "
                f"`{', '.join(bd.backdoor_set[:4])}` recovered `{bd.adjusted_coef:+.3f}`."
            )
        else:
            confounder_points.append(
                f"Checked `{bd.treatment}` -> `{bd.outcome}`: low confounding bias "
                f"(naive `{bd.naive_coef:+.3f}` vs adjusted `{bd.adjusted_coef:+.3f}`)."
            )

    corr_base = recommendation.correlation_baseline
    if corr_base.is_wrong_intervention:
        confounder_points.append(
            f"**Spurious correlation trap avoided**: a correlation-only baseline ranked "
            f"`{corr_base.recommended_variable}` (r={corr_base.correlation_with_failure:+.3f} with failure), "
            f"but `do({corr_base.recommended_variable})` yields only "
            f"`{corr_base.actual_causal_reduction_abs*100:.1f}` percentage-point risk reduction."
        )

    for neg in recommendation.negligible_options:
        confounder_points.append(
            f"Negligible lever: changing `{neg.variable}` has minimal causal effect "
            f"(`{neg.risk_reduction_abs*100:+.1f}` pp) in this regime."
        )

    # Uncertainty & confidence intervals
    if intervention_ci is not None:
        ci_pct = int(round(intervention_ci.ci_level * 100))
        uncertainty_points.append(
            f"Baseline {intervention_ci.horizon}-step failure risk: "
            f"**{intervention_ci.point_baseline_prob*100:.1f}%** "
            f"({ci_pct}% CI: {intervention_ci.baseline_ci[0]*100:.1f}%–{intervention_ci.baseline_ci[1]*100:.1f}%)."
        )
        uncertainty_points.append(
            f"Post-intervention risk: **{intervention_ci.point_intervened_prob*100:.1f}%** "
            f"({ci_pct}% CI: {intervention_ci.intervened_ci[0]*100:.1f}%–{intervention_ci.intervened_ci[1]*100:.1f}%), "
            f"yielding **{intervention_ci.point_reduction_abs*100:.1f} pp** reduction "
            f"({ci_pct}% CI: {intervention_ci.reduction_ci[0]*100:.1f}–{intervention_ci.reduction_ci[1]*100:.1f} pp) "
            f"across {intervention_ci.n_boot} block-bootstrap models."
        )

    if bootstrap_edges_df is not None and len(bootstrap_edges_df) > 0 and best is not None:
        if best.variable in g_sum and "failure" in g_sum and nx.has_path(g_sum, best.variable, "failure"):
            path = nx.shortest_path(g_sum, best.variable, "failure")
            freqs = [
                f
                for u, v in zip(path[:-1], path[1:])
                for f in [_lookup_edge_boot(bootstrap_edges_df, u, v)]
                if f is not None
            ]
            if freqs:
                uncertainty_points.append(
                    f"Bootstrap structural stability along primary causal path: "
                    f"**{min(freqs)*100:.0f}%** min / **{sum(freqs)/len(freqs)*100:.0f}%** mean edge frequency."
                )

    lines = [
        f"### CausalTwin Recommendation",
        f"**{recommendation.headline_summary}**",
        "",
        "#### 1. Causal Evidence & Pathways",
        *(f"- {p}" for p in evidence_points),
        "",
        "#### 2. Confounders Adjusted & Spurious Traps",
        *(f"- {p}" for p in (confounder_points or ["No active confounding alerts."])),
        "",
        "#### 3. Confidence & Uncertainty",
        *(f"- {p}" for p in (uncertainty_points or ["Point estimates computed via Monte-Carlo rollout."])),
    ]

    return ExplanationReport(
        headline=recommendation.headline_summary,
        evidence_points=evidence_points,
        confounder_points=confounder_points,
        uncertainty_points=uncertainty_points,
        full_markdown="\n".join(lines),
    )

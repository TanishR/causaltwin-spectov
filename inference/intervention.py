"""Interventional do() estimation via graph surgery + Monte-Carlo rollouts and backdoor checks."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from discovery.pcmci import CausalGraphResult
from inference.structural import StructuralCausalModel


@dataclass
class InterventionResult:
    """Estimated baseline vs intervened horizon risk and downstream trajectories."""

    interventions: Dict[str, float]
    horizon: int
    baseline_failure_prob: float
    intervened_failure_prob: float
    risk_reduction_abs: float
    risk_reduction_rel: float
    baseline_step_probs: List[float]
    intervened_step_probs: List[float]
    downstream_effects: Dict[str, Dict[str, float]]
    baseline_trajectories: Dict[str, List[float]]
    intervened_trajectories: Dict[str, List[float]]


@dataclass
class BackdoorCheckResult:
    """Backdoor adjustment check comparing naive vs confounder-adjusted causal effects."""

    treatment: str
    outcome: str
    lag: int
    backdoor_set: List[str]
    naive_coef: float
    adjusted_coef: float
    confounding_bias: float
    sign_flipped: bool
    confounded: bool
    explanation: str


def _rollout_mc(
    scm_model: StructuralCausalModel,
    tail_df: pd.DataFrame,
    interventions: Dict[str, float],
    horizon: int,
    z_normals: np.ndarray,
    u_uniforms: np.ndarray,
) -> Tuple[float, np.ndarray, Dict[str, np.ndarray]]:
    """Run vectorized Monte-Carlo rollout with pre-drawn CRN innovations."""
    n_mc = z_normals.shape[0]
    max_lag = scm_model.max_lag
    cont_vars = [v for v in scm_model.variables if v != "failure"]

    buf: Dict[str, np.ndarray] = {}
    for var in scm_model.variables:
        arr = np.zeros((n_mc, max_lag + horizon), dtype=float)
        arr[:, :max_lag] = tail_df[var].to_numpy(dtype=float)[None, :]
        buf[var] = arr

    survival = np.ones(n_mc, dtype=float)
    step_probs = np.zeros(horizon, dtype=float)
    traj_means: Dict[str, np.ndarray] = {}

    for h_idx in range(horizon):
        t_idx = max_lag + h_idx
        draws = {var: z_normals[:, h_idx, j] for j, var in enumerate(cont_vars)}
        vals, p_fail = scm_model.predict_step_batch(
            buf,
            t_idx=t_idx,
            n_mc=n_mc,
            interventions=interventions,
            noise_draws=draws,
            u_uniform=u_uniforms[:, h_idx],
        )
        for var, arr in vals.items():
            buf[var][:, t_idx] = arr
        step_probs[h_idx] = float(np.mean(p_fail))
        survival *= 1.0 - p_fail

    any_fail_prob = float(np.mean(1.0 - survival))
    for var in scm_model.variables:
        traj_means[var] = buf[var][:, max_lag:].mean(axis=0)

    return any_fail_prob, step_probs, traj_means


def estimate_do_effect(
    scm_model: StructuralCausalModel,
    history_df: pd.DataFrame,
    interventions: Dict[str, float],
    horizon: int = 8,
    n_mc: int = 300,
    seed: int = 42,
) -> InterventionResult:
    """Estimate interventional effect of ``do(interventions)`` over ``horizon`` steps.

    Uses graph surgery (incoming edges to intervened nodes severed, values clamped)
    and Common Random Numbers (CRN) across baseline and intervened Monte-Carlo rollouts.
    """
    max_lag = scm_model.max_lag
    if len(history_df) < max_lag:
        raise ValueError(f"Need at least {max_lag} history rows, got {len(history_df)}.")

    tail_df = history_df.iloc[-max_lag:].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    cont_vars = [v for v in scm_model.variables if v != "failure"]
    z_normals = rng.standard_normal((n_mc, horizon, len(cont_vars)))
    u_uniforms = rng.random((n_mc, horizon))

    base_prob, base_steps, base_traj = _rollout_mc(
        scm_model, tail_df, {}, horizon, z_normals, u_uniforms
    )
    int_prob, int_steps, int_traj = _rollout_mc(
        scm_model, tail_df, interventions, horizon, z_normals, u_uniforms
    )

    abs_red = base_prob - int_prob
    rel_red = abs_red / max(base_prob, 1e-9)

    downstream: Dict[str, Dict[str, float]] = {}
    for var in scm_model.variables:
        b_mean = float(np.mean(base_traj[var]))
        i_mean = float(np.mean(int_traj[var]))
        delta = i_mean - b_mean
        pct = 100.0 * delta / abs(b_mean) if abs(b_mean) > 1e-9 else 0.0
        downstream[var] = {
            "baseline_mean": b_mean,
            "intervened_mean": i_mean,
            "delta": delta,
            "pct_change": pct,
        }

    return InterventionResult(
        interventions=dict(interventions),
        horizon=horizon,
        baseline_failure_prob=base_prob,
        intervened_failure_prob=int_prob,
        risk_reduction_abs=float(abs_red),
        risk_reduction_rel=float(rel_red),
        baseline_step_probs=[float(x) for x in base_steps],
        intervened_step_probs=[float(x) for x in int_steps],
        downstream_effects=downstream,
        baseline_trajectories={v: [float(x) for x in arr] for v, arr in base_traj.items()},
        intervened_trajectories={v: [float(x) for x in arr] for v, arr in int_traj.items()},
    )


def check_backdoor_adjustment(
    df: pd.DataFrame,
    graph: CausalGraphResult,
    treatment: str,
    outcome: str,
    lag: int = 1,
) -> BackdoorCheckResult:
    """Identify backdoor confounders in ``graph`` and compare naive vs adjusted regression slopes."""
    g_sum = graph.to_networkx(summary=True)
    descendants: Set[str] = nx.descendants(g_sum, treatment) if treatment in g_sum else set()

    # Collect backdoor variables from discovered lagged parents of treatment (shifted by lag)
    # and non-descendant parents of outcome.
    backdoor_lags: Set[Tuple[str, int]] = set()
    for edge in graph.edges:
        if edge.target == treatment and edge.source not in descendants and edge.source != treatment:
            shifted_lag = edge.lag + lag
            if shifted_lag <= graph.max_lag + 2:
                backdoor_lags.add((edge.source, shifted_lag))
                # Also include same-lag proxy if AR process connects shifted_lag and lag
                backdoor_lags.add((edge.source, lag))
        if (
            edge.target == outcome
            and edge.source != treatment
            and edge.source not in descendants
        ):
            backdoor_lags.add((edge.source, edge.lag))

    # Include outcome self-lag(1) as baseline dynamical control if continuous
    if outcome != "failure":
        backdoor_lags.add((outcome, 1))

    max_needed_lag = max([lag, *(l for _, l in backdoor_lags)], default=lag)
    n = len(df)
    if n <= max_needed_lag + 10:
        raise ValueError("Insufficient rows for backdoor adjustment regression.")

    y = df[outcome].to_numpy(dtype=float)[max_needed_lag:]
    x_treat = df[treatment].to_numpy(dtype=float)[max_needed_lag - lag : n - lag]
    ones = np.ones((len(y), 1), dtype=float)

    # 1. Naive unadjusted slope
    X_naive = np.column_stack([ones, x_treat])
    beta_naive, _, _, _ = np.linalg.lstsq(X_naive, y, rcond=None)
    naive_coef = float(beta_naive[1])

    # 2. Backdoor-adjusted slope
    sorted_bd = sorted(backdoor_lags, key=lambda pair: (pair[1], pair[0]))
    if sorted_bd:
        bd_cols = [
            df[src].to_numpy(dtype=float)[max_needed_lag - l : n - l]
            for src, l in sorted_bd
        ]
        X_adj = np.column_stack([ones, x_treat, *bd_cols])
        beta_adj, _, _, _ = np.linalg.lstsq(X_adj, y, rcond=None)
        adjusted_coef = float(beta_adj[1])
    else:
        adjusted_coef = naive_coef

    bias = naive_coef - adjusted_coef
    sign_flipped = (naive_coef * adjusted_coef < 0.0) and (abs(adjusted_coef) > 1e-4)
    rel_bias = abs(bias) / max(abs(adjusted_coef), 1e-6)
    confounded = bool(len(sorted_bd) > 0 and (sign_flipped or (abs(bias) > 0.05 and rel_bias > 0.25)))

    bd_names = [f"{s}(t-{l})" for s, l in sorted_bd]
    confounder_vars = sorted({s for s, _ in sorted_bd if s != outcome})
    if confounded:
        explanation = (
            f"Confounded link {treatment}(t-{lag}) -> {outcome}(t): naive slope={naive_coef:+.3f} "
            f"vs backdoor-adjusted slope={adjusted_coef:+.3f} after controlling for "
            f"{', '.join(confounder_vars) if confounder_vars else 'lagged parents'}."
        )
    else:
        explanation = (
            f"Low confounding bias for {treatment}(t-{lag}) -> {outcome}(t): naive={naive_coef:+.3f}, "
            f"adjusted={adjusted_coef:+.3f}."
        )

    return BackdoorCheckResult(
        treatment=treatment,
        outcome=outcome,
        lag=lag,
        backdoor_set=bd_names,
        naive_coef=naive_coef,
        adjusted_coef=adjusted_coef,
        confounding_bias=float(bias),
        sign_flipped=bool(sign_flipped),
        confounded=confounded,
        explanation=explanation,
    )

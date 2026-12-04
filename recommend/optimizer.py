"""Minimum-intervention search over controllable variables and correlation-baseline trap check."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from confidence.bootstrap import (
    _bias_corrected_ci,
    fit_bootstrap_scms,
)
from discovery.pcmci import CausalGraphResult, run_pcmci
from inference.intervention import estimate_do_effect
from inference.structural import StructuralCausalModel
from sim.metadata import CONTROLLABLE_VARIABLES, VARIABLE_SPECS
from simulator.what_if import WhatIfResult, WhatIfSimulator


@dataclass
class InterventionOption:
    """Evaluated intervention candidate on a single controllable variable."""

    variable: str
    direction: str
    baseline_value: float
    recommended_value: float
    relative_change_pct: float
    abs_relative_change_pct: float
    baseline_failure_prob: float
    predicted_failure_prob: float
    risk_reduction_abs: float
    risk_reduction_rel: float
    meets_target: bool
    efficiency_per_pct: float
    negligible: bool
    status: str
    downstream_summary: Dict[str, float]
    ci_low: float = 0.0
    ci_high: float = 0.0


@dataclass
class CorrelationBaselineRecommendation:
    """Naive recommendation produced by ranking controllable variables by correlation with failure."""

    recommended_variable: str
    correlation_with_failure: float
    proposed_change_pct: float
    proposed_value: float
    actual_causal_baseline_prob: float
    actual_causal_intervened_prob: float
    actual_causal_reduction_abs: float
    is_wrong_intervention: bool


@dataclass
class RecommendationReport:
    """Full intervention recommendation report with ranked levers and baseline comparison."""

    baseline_failure_prob: float
    target_failure_prob: float
    horizon: int
    best_option: Optional[InterventionOption]
    ranked_options: List[InterventionOption]
    negligible_options: List[InterventionOption]
    correlation_baseline: CorrelationBaselineRecommendation
    headline_summary: str

    def to_dataframe(self) -> pd.DataFrame:
        """Return ranked controllable intervention options as a DataFrame."""
        rows = [
            {
                "variable": opt.variable,
                "direction": opt.direction,
                "baseline_value": round(opt.baseline_value, 3),
                "recommended_value": round(opt.recommended_value, 3),
                "relative_change_pct": round(opt.relative_change_pct, 2),
                "baseline_failure_prob": round(opt.baseline_failure_prob, 4),
                "predicted_failure_prob": round(opt.predicted_failure_prob, 4),
                "ci_low": round(opt.ci_low, 4),
                "ci_high": round(opt.ci_high, 4),
                "risk_reduction_abs": round(opt.risk_reduction_abs, 4),
                "risk_reduction_rel": round(opt.risk_reduction_rel, 4),
                "meets_target": opt.meets_target,
                "negligible": opt.negligible,
                "status": opt.status,
                "efficiency_per_pct": round(opt.efficiency_per_pct, 5),
            }
            for opt in self.ranked_options
        ]
        return pd.DataFrame(rows)


def _fit_bootstrap_ensemble(
    df: pd.DataFrame,
    graph: CausalGraphResult,
    scm_model: StructuralCausalModel,
    n_boot: int = 16,
    block_size: int = 45,
    seed: int = 42,
) -> List[StructuralCausalModel]:
    """Fit moving-block bootstrap SCMs, re-running discovery and outcome refit per resample."""
    return fit_bootstrap_scms(
        df=df,
        graph=graph,
        model_type=scm_model.model_type,
        n_boot=n_boot,
        block_size=block_size,
        seed=seed,
    )


def _bootstrap_interval_for_value(
    boot_models: Sequence[StructuralCausalModel],
    point_est: float,
    history_df: pd.DataFrame,
    variable: str,
    intervened_val: float,
    horizon: int,
    seed: int,
    n_mc: int = 250,
) -> Tuple[float, float]:
    """Compute 90% bias-corrected (Efron BC) CI on intervened failure prob using matched CRN."""
    if not boot_models:
        return point_est, point_est
    probs = [
        estimate_do_effect(
            m,
            history_df,
            interventions={variable: intervened_val},
            horizon=horizon,
            n_mc=n_mc,
            seed=seed,
        ).intervened_failure_prob
        for m in boot_models
    ]
    return _bias_corrected_ci(point_est, probs, ci_level=0.90)


def _refine_threshold_crossing(
    sim: WhatIfSimulator,
    history_df: pd.DataFrame,
    variable: str,
    lo_pct: float,
    hi_pct: float,
    target_prob: float,
    horizon: int,
    n_mc: int,
    seed: int,
    boot_models: Sequence[StructuralCausalModel] = (),
    conservative: bool = True,
    n_iter: int = 5,
) -> Tuple[WhatIfResult, float, float]:
    """Binary-search between ``lo_pct`` and ``hi_pct`` for smallest change meeting target."""
    best_res = sim.simulate(
        history_df, variable, hi_pct, mode="percent", horizon=horizon, n_mc=n_mc, seed=seed
    )
    if conservative and boot_models:
        best_lo, best_hi = _bootstrap_interval_for_value(
            boot_models,
            best_res.intervened_failure_prob,
            history_df,
            variable,
            best_res.intervened_value,
            horizon,
            seed,
            n_mc=n_mc,
        )
    else:
        best_lo, best_hi = best_res.intervened_failure_prob, best_res.intervened_failure_prob

    a, b = lo_pct, hi_pct
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        res_mid = sim.simulate(
            history_df, variable, mid, mode="percent", horizon=horizon, n_mc=n_mc, seed=seed
        )
        if conservative and boot_models:
            mid_lo, mid_hi = _bootstrap_interval_for_value(
                boot_models,
                res_mid.intervened_failure_prob,
                history_df,
                variable,
                res_mid.intervened_value,
                horizon,
                seed,
                n_mc=n_mc,
            )
            criterion = mid_hi
        else:
            mid_lo, mid_hi = res_mid.intervened_failure_prob, res_mid.intervened_failure_prob
            criterion = res_mid.intervened_failure_prob

        if criterion <= target_prob:
            best_res, best_lo, best_hi = res_mid, mid_lo, mid_hi
            b = mid
        else:
            a = mid
    return best_res, best_lo, best_hi


def _search_variable_option(
    sim: WhatIfSimulator,
    history_df: pd.DataFrame,
    variable: str,
    target_failure_prob: float,
    horizon: int,
    max_pct_change: float,
    coarse_step_pct: float,
    negligible_tol: float,
    n_mc: int,
    seed: int,
    boot_models: Sequence[StructuralCausalModel] = (),
    conservative: bool = True,
) -> InterventionOption:
    """Find smallest relative change on ``variable`` whose upper 90% CI meets ``target_failure_prob``."""
    baseline_val = float(history_df[variable].iloc[-1])
    base_res = sim.simulate(
        history_df, variable, 0.0, mode="percent", horizon=horizon, n_mc=n_mc, seed=seed
    )
    base_prob = base_res.baseline_failure_prob

    n_steps = max(1, int(round(max_pct_change / coarse_step_pct)))
    pct_grid = [i * coarse_step_pct for i in range(1, n_steps + 1)]

    best_overall: WhatIfResult = base_res
    best_feasible: Optional[Tuple[WhatIfResult, float, float]] = None

    for sign in (1.0, -1.0):
        prev_pct = 0.0
        prev_val = baseline_val
        for mag in pct_grid:
            pct = sign * mag
            res = sim.simulate(
                history_df, variable, pct, mode="percent", horizon=horizon, n_mc=n_mc, seed=seed
            )
            if res.abs_reduction > best_overall.abs_reduction:
                best_overall = res

            if abs(res.intervened_value - prev_val) < 1e-6 and mag > coarse_step_pct:
                break

            if conservative and boot_models:
                # Only compute bootstrap CI once point estimate is near or below target
                if res.intervened_failure_prob <= target_failure_prob:
                    _, ci_hi = _bootstrap_interval_for_value(
                        boot_models,
                        res.intervened_failure_prob,
                        history_df,
                        variable,
                        res.intervened_value,
                        horizon,
                        seed,
                        n_mc=n_mc,
                    )
                    crossed = ci_hi <= target_failure_prob
                else:
                    crossed = False
            else:
                crossed = res.intervened_failure_prob <= target_failure_prob

            if crossed:
                refined, r_lo, r_hi = _refine_threshold_crossing(
                    sim,
                    history_df,
                    variable,
                    lo_pct=prev_pct,
                    hi_pct=pct,
                    target_prob=target_failure_prob,
                    horizon=horizon,
                    n_mc=n_mc,
                    seed=seed,
                    boot_models=boot_models,
                    conservative=conservative,
                )
                if best_feasible is None or abs(refined.actual_pct_change) < abs(
                    best_feasible[0].actual_pct_change
                ):
                    best_feasible = (refined, r_lo, r_hi)
                break

            prev_pct = pct
            prev_val = res.intervened_value

    is_negligible = best_overall.abs_reduction < negligible_tol

    if best_feasible is not None and not is_negligible:
        chosen, ci_lo, ci_hi = best_feasible
        meets_target = True
        status = "feasible"
    elif not is_negligible:
        chosen = best_overall
        if boot_models:
            ci_lo, ci_hi = _bootstrap_interval_for_value(
                boot_models,
                chosen.intervened_failure_prob,
                history_df,
                variable,
                chosen.intervened_value,
                horizon,
                seed,
                n_mc=n_mc,
            )
        else:
            ci_lo, ci_hi = chosen.intervened_failure_prob, chosen.intervened_failure_prob
        meets_target = bool(
            (ci_hi <= target_failure_prob)
            if (conservative and boot_models)
            else (chosen.intervened_failure_prob <= target_failure_prob)
        )
        status = "sub_target"
    else:
        chosen = sim.simulate(
            history_df, variable, -20.0, mode="percent", horizon=horizon, n_mc=n_mc, seed=seed
        )
        if best_overall.abs_reduction > chosen.abs_reduction:
            chosen = best_overall
        if boot_models:
            ci_lo, ci_hi = _bootstrap_interval_for_value(
                boot_models,
                chosen.intervened_failure_prob,
                history_df,
                variable,
                chosen.intervened_value,
                horizon,
                seed,
                n_mc=n_mc,
            )
        else:
            ci_lo, ci_hi = chosen.intervened_failure_prob, chosen.intervened_failure_prob
        meets_target = False
        status = "negligible"

    rel_pct = float(chosen.actual_pct_change)
    abs_pct = abs(rel_pct)
    direction = "increase" if rel_pct > 0.05 else ("decrease" if rel_pct < -0.05 else "none")
    efficiency = chosen.abs_reduction / max(abs_pct, 1e-6)
    downstream_summary = {
        k: round(float(v["delta"]), 3)
        for k, v in chosen.downstream_effects.items()
        if k != "failure"
    }

    return InterventionOption(
        variable=variable,
        direction=direction,
        baseline_value=chosen.baseline_value,
        recommended_value=chosen.intervened_value,
        relative_change_pct=rel_pct,
        abs_relative_change_pct=abs_pct,
        baseline_failure_prob=base_prob,
        predicted_failure_prob=chosen.intervened_failure_prob,
        risk_reduction_abs=chosen.abs_reduction,
        risk_reduction_rel=chosen.rel_reduction,
        meets_target=meets_target,
        efficiency_per_pct=float(efficiency),
        negligible=is_negligible,
        status=status,
        downstream_summary=downstream_summary,
        ci_low=ci_lo,
        ci_high=ci_hi,
    )


def _evaluate_correlation_baseline(
    df: pd.DataFrame,
    sim: WhatIfSimulator,
    history_df: pd.DataFrame,
    controllable_vars: Sequence[str],
    max_lag: int,
    horizon: int,
    n_mc: int,
    seed: int,
    best_causal_var: Optional[str],
) -> CorrelationBaselineRecommendation:
    """Compute what a naive correlation baseline recommends and test it under the causal model."""
    best_var = controllable_vars[0]
    best_signed_corr = 0.0
    best_abs_corr = -1.0

    for var in controllable_vars:
        if var not in df.columns:
            continue
        for lag in range(1, max_lag + 1):
            c = float(df[var].shift(lag).corr(df["failure"]))
            if np.isfinite(c) and abs(c) > best_abs_corr:
                best_abs_corr = abs(c)
                best_signed_corr = c
                best_var = var

    # Naive correlation moves variable opposite to its correlation with failure (20% adjustment)
    naive_pct = -20.0 if best_signed_corr >= 0 else 20.0
    res = sim.simulate(
        history_df, best_var, naive_pct, mode="percent", horizon=horizon, n_mc=n_mc, seed=seed
    )
    is_wrong = (best_var != best_causal_var) or (res.abs_reduction < 0.02)

    return CorrelationBaselineRecommendation(
        recommended_variable=best_var,
        correlation_with_failure=float(best_signed_corr),
        proposed_change_pct=naive_pct,
        proposed_value=res.intervened_value,
        actual_causal_baseline_prob=res.baseline_failure_prob,
        actual_causal_intervened_prob=res.intervened_failure_prob,
        actual_causal_reduction_abs=res.abs_reduction,
        is_wrong_intervention=bool(is_wrong),
    )


def _format_headline(
    best_option: Optional[InterventionOption],
    negligible_options: List[InterventionOption],
    target_failure_prob: float = 0.15,
    max_pct_change: float = 40.0,
) -> str:
    if best_option is None:
        return "No actionable causal intervention identified."

    verb = "Increasing" if best_option.relative_change_pct >= 0 else "Reducing"
    pct_str = f"{best_option.abs_relative_change_pct:.1f}%"
    base_pct = best_option.baseline_failure_prob * 100.0
    pred_pct = best_option.predicted_failure_prob * 100.0
    ci_lo_pct = best_option.ci_low * 100.0
    ci_hi_pct = best_option.ci_high * 100.0
    drop_pp = best_option.risk_reduction_abs * 100.0
    target_pct = target_failure_prob * 100.0

    if best_option.meets_target:
        main = (
            f"{verb} {best_option.variable} by {pct_str} "
            f"({best_option.baseline_value:.1f} -> {best_option.recommended_value:.1f}) "
            f"reduces failure probability from {base_pct:.1f}% (drop {drop_pp:.1f} pp) "
            f"to predicted {pred_pct:.1f}% (90% CI {ci_lo_pct:.1f}% to {ci_hi_pct:.1f}%)"
        )
    else:
        main = (
            f"Limited by the allowed range (+/-{max_pct_change:.0f}%): target (<= {target_pct:.0f}%) "
            f"is not reliably achievable; best achievable is {verb.lower()} {best_option.variable} by {pct_str} "
            f"({best_option.baseline_value:.1f} -> {best_option.recommended_value:.1f}), "
            f"reducing failure probability from {base_pct:.1f}% (drop {drop_pp:.1f} pp) "
            f"to predicted {pred_pct:.1f}% (90% CI {ci_lo_pct:.1f}% to {ci_hi_pct:.1f}%)"
        )
    if negligible_options:
        neg_names = ", ".join(opt.variable for opt in negligible_options)
        main += f", while changing {neg_names} produces negligible improvement."
    else:
        main += "."
    return main


def recommend_interventions(
    df: pd.DataFrame,
    scm_model: StructuralCausalModel,
    history_df: pd.DataFrame,
    graph: CausalGraphResult,
    target_failure_prob: float = 0.15,
    horizon: int = 8,
    controllable_vars: Sequence[str] = CONTROLLABLE_VARIABLES,
    max_pct_change: float = 40.0,
    coarse_step_pct: float = 4.0,
    negligible_tol: float = 0.02,
    n_mc: int = 250,
    seed: int = 42,
    conservative: bool = True,
    n_boot: int = 16,
    boot_models: Optional[Sequence[StructuralCausalModel]] = None,
) -> RecommendationReport:
    """Search controllable levers for the smallest relative change meeting ``target_failure_prob``."""
    sim = WhatIfSimulator(scm_model)
    valid_vars = [v for v in controllable_vars if v in scm_model.variables]
    ensemble = (
        list(boot_models)
        if boot_models is not None
        else (
            _fit_bootstrap_ensemble(df, graph, scm_model, n_boot=n_boot, block_size=45, seed=seed)
            if conservative
            else []
        )
    )

    options = [
        _search_variable_option(
            sim=sim,
            history_df=history_df,
            variable=var,
            target_failure_prob=target_failure_prob,
            horizon=horizon,
            max_pct_change=max_pct_change,
            coarse_step_pct=coarse_step_pct,
            negligible_tol=negligible_tol,
            n_mc=n_mc,
            seed=seed,
            boot_models=ensemble,
            conservative=conservative,
        )
        for var in valid_vars
    ]

    # Sort: meets_target first -> smallest abs_relative_change_pct -> largest risk reduction
    ranked = sorted(
        options,
        key=lambda o: (
            not o.meets_target,
            o.negligible,
            o.abs_relative_change_pct if o.meets_target else -o.risk_reduction_abs,
            -o.risk_reduction_abs,
        ),
    )

    best_option: Optional[InterventionOption] = None
    if ranked and not ranked[0].negligible:
        if ranked[0].meets_target:
            ranked[0].status = "optimal"
        else:
            ranked[0].status = "limited_by_allowed_range"
        best_option = ranked[0]

    negligible_options = [o for o in ranked if o.negligible]
    base_prob = ranked[0].baseline_failure_prob if ranked else 0.0

    corr_baseline = _evaluate_correlation_baseline(
        df=df,
        sim=sim,
        history_df=history_df,
        controllable_vars=valid_vars,
        max_lag=graph.max_lag,
        horizon=horizon,
        n_mc=n_mc,
        seed=seed,
        best_causal_var=best_option.variable if best_option else None,
    )

    headline = _format_headline(
        best_option,
        negligible_options,
        target_failure_prob=target_failure_prob,
        max_pct_change=max_pct_change,
    )
    return RecommendationReport(
        baseline_failure_prob=base_prob,
        target_failure_prob=target_failure_prob,
        horizon=horizon,
        best_option=best_option,
        ranked_options=ranked,
        negligible_options=negligible_options,
        correlation_baseline=corr_baseline,
        headline_summary=headline,
    )

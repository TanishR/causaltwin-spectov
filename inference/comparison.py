"""Compare correlation/predictive ranking vs interventional causal-effect ranking."""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from discovery.pcmci import CausalGraphResult
from inference.intervention import check_backdoor_adjustment, estimate_do_effect
from inference.structural import StructuralCausalModel
from sim.metadata import CONTROLLABLE_VARIABLES, VARIABLE_SPECS


@dataclass
class CausalVsCorrelationRow:
    """Comparison metrics for a controllable lever under correlation vs causal inference."""

    variable: str
    current_value: float
    test_direction: str
    test_target_value: float
    max_lag_corr_failure: float
    corr_motor_temp: float
    causal_risk_reduction: float
    causal_intervened_prob: float
    has_causal_path_to_failure: bool
    confounded_flag: bool
    status_flag: str
    correlation_rank: int
    causal_rank: int


def compare_correlation_vs_causal(
    df: pd.DataFrame,
    scm_model: StructuralCausalModel,
    history_df: pd.DataFrame,
    graph: CausalGraphResult,
    controllable_vars: Sequence[str] = CONTROLLABLE_VARIABLES,
    horizon: int = 8,
    perturbation_pct: float = 0.20,
    n_mc: int = 250,
    seed: int = 42,
) -> pd.DataFrame:
    """Rank controllable variables by observational correlation vs causal ``do()`` impact.

    Flags:
      - ``spurious_symptom``: High correlation with failure/motor_temp, no causal path to failure.
      - ``confounded_causal_driver``: Causal path exists and backdoor adjustment detects confounding.
      - ``causal_driver``: Active causal path reduces failure risk.
      - ``negligible``: Minimal interventional effect under current regime.
    """
    g_sum = graph.to_networkx(summary=True)
    current_row = history_df.iloc[-1]

    records = []
    for var in controllable_vars:
        if var not in df.columns or var not in scm_model.variables:
            continue

        # 1. Observational correlation across lags 1..max_lag with failure (and motor_temp)
        lag_corrs = [
            abs(float(df[var].shift(lag).corr(df["failure"])))
            for lag in range(1, graph.max_lag + 1)
        ]
        max_corr_fail = float(np.nanmax(lag_corrs)) if lag_corrs else 0.0
        corr_mt = abs(float(df[var].shift(1).corr(df["motor_temp"])))

        # 2. Evaluate both +perturbation_pct and -perturbation_pct under do()
        cur_val = float(current_row[var])
        lo, hi = VARIABLE_SPECS[var].bounds if var in VARIABLE_SPECS else scm_model.bounds[var]
        up_val = float(np.clip(cur_val * (1.0 + perturbation_pct), lo, hi))
        dn_val = float(np.clip(cur_val * (1.0 - perturbation_pct), lo, hi))

        res_up = estimate_do_effect(
            scm_model, history_df, {var: up_val}, horizon=horizon, n_mc=n_mc, seed=seed
        )
        res_dn = estimate_do_effect(
            scm_model, history_df, {var: dn_val}, horizon=horizon, n_mc=n_mc, seed=seed
        )

        if res_up.risk_reduction_abs >= res_dn.risk_reduction_abs:
            best_res = res_up
            direction = f"+{int(perturbation_pct * 100)}%"
            target_val = up_val
        else:
            best_res = res_dn
            direction = f"-{int(perturbation_pct * 100)}%"
            target_val = dn_val

        has_path = (
            var in g_sum and "failure" in g_sum and nx.has_path(g_sum, var, "failure")
        )

        # Backdoor confounding check against motor_temp (primary thermal mediator) if edge exists
        bd_check = check_backdoor_adjustment(df, graph, treatment=var, outcome="motor_temp", lag=1)
        confounded = bd_check.confounded

        red = max(0.0, best_res.risk_reduction_abs)
        if not has_path and max_corr_fail >= 0.08:
            flag = "spurious_symptom"
        elif has_path and red >= 0.03 and confounded:
            flag = "confounded_causal_driver"
        elif has_path and red >= 0.03:
            flag = "causal_driver"
        else:
            flag = "negligible"

        records.append(
            {
                "variable": var,
                "current_value": round(cur_val, 3),
                "test_direction": direction,
                "test_target_value": round(target_val, 3),
                "max_lag_corr_failure": round(max_corr_fail, 4),
                "corr_motor_temp": round(corr_mt, 4),
                "baseline_failure_prob": round(best_res.baseline_failure_prob, 4),
                "causal_intervened_prob": round(best_res.intervened_failure_prob, 4),
                "causal_risk_reduction": round(red, 4),
                "has_causal_path_to_failure": bool(has_path),
                "confounded_flag": bool(confounded),
                "status_flag": flag,
            }
        )

    out = pd.DataFrame(records)
    if len(out) > 0:
        out["correlation_rank"] = (
            out["max_lag_corr_failure"].rank(ascending=False, method="min").astype(int)
        )
        out["causal_rank"] = (
            out["causal_risk_reduction"].rank(ascending=False, method="min").astype(int)
        )
        out = out.sort_values("causal_rank").reset_index(drop=True)
    return out

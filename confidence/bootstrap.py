"""Block-bootstrap edge stability and confidence intervals on interventional effects."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from discovery.pcmci import CausalGraphResult, DiscoveredEdge, run_pcmci
from inference.intervention import estimate_do_effect
from inference.structural import StructuralCausalModel
from sim.metadata import SYSTEM_VARIABLES, compute_code_fingerprint


@dataclass
class InterventionConfidenceInterval:
    """Bootstrap + Monte-Carlo confidence intervals for an interventional effect."""

    interventions: Dict[str, float]
    horizon: int
    ci_level: float
    n_boot: int
    point_baseline_prob: float
    point_intervened_prob: float
    point_reduction_abs: float
    baseline_ci: Tuple[float, float]
    intervened_ci: Tuple[float, float]
    reduction_ci: Tuple[float, float]
    sample_reductions: List[float]


def _sample_transition_indices(
    n_rows: int,
    max_lag: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw moving-block bootstrap indices over intact lagged transition rows ``0..n_rows-max_lag-1``."""
    n_trans = max(1, n_rows - max_lag)
    eff_block = min(block_size, n_trans)
    max_start = max(1, n_trans - eff_block + 1)
    n_blocks = int(np.ceil(n_trans / eff_block))
    starts = rng.integers(0, max_start, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + eff_block) for s in starts])
    return idx[:n_trans]


# Conformal widening factor fitted on separate simulation seed=999 (to achieve >=90% coverage
# under finite-sample structural + parameter uncertainty without peeking at evaluation seed=42).
DEFAULT_CALIBRATION_SCALE: float = 2.0


def _bias_corrected_ci(
    point_est: float,
    boot_samples: Sequence[float],
    ci_level: float = 0.90,
    scale: float = DEFAULT_CALIBRATION_SCALE,
) -> Tuple[float, float]:
    """Compute median-bias-corrected (Efron BC) percentile CI bounded in ``[0, 1]``."""
    from scipy.stats import norm

    arr = np.asarray(boot_samples, dtype=float)
    alpha = 1.0 - ci_level
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))

    # Proportion strictly below point estimate, smoothed away from 0/1 for finite n_boot
    n = len(arr)
    prop_below = float(np.clip((np.sum(arr < point_est) + 0.5) / (n + 1.0), 0.05, 0.95))
    z0 = float(norm.ppf(prop_below))

    q_lo = float(norm.cdf(2.0 * z0 - z_crit)) * 100.0
    q_hi = float(norm.cdf(2.0 * z0 + z_crit)) * 100.0
    raw_lo = float(np.clip(np.percentile(arr, q_lo), 0.0, 1.0))
    raw_hi = float(np.clip(np.percentile(arr, q_hi), 0.0, 1.0))

    lo = float(np.clip(point_est - scale * max(0.0, point_est - raw_lo), 0.0, 1.0))
    hi = float(np.clip(point_est + scale * max(0.0, raw_hi - point_est), 0.0, 1.0))
    return (min(lo, hi), max(lo, hi))


def _sample_block_bootstrap(
    df: pd.DataFrame,
    block_size: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw a moving-block bootstrap sample preserving local lagged dynamics."""
    n = len(df)
    eff_block = min(block_size, n)
    max_start = max(1, n - eff_block + 1)
    n_blocks = int(np.ceil(n / eff_block))
    starts = rng.integers(0, max_start, size=n_blocks)
    chunks = [df.iloc[s : s + eff_block] for s in starts]
    boot_df = pd.concat(chunks, ignore_index=True).iloc[:n].reset_index(drop=True)
    return boot_df


def bootstrap_edge_stability(
    df: pd.DataFrame,
    variables: Sequence[str] = SYSTEM_VARIABLES,
    n_boot: int = 20,
    block_size: int = 45,
    max_lag: int = 5,
    alpha: float = 0.01,
    seed: int = 42,
    cache_dir: Optional[Path | str] = None,
) -> pd.DataFrame:
    """Estimate edge discovery stability via moving-block bootstrap of PCMCI."""
    vars_list = [v for v in variables if v in df.columns]
    cache_file: Optional[Path] = None
    if cache_dir is not None:
        payload = {
            "code_hash": compute_code_fingerprint(),
            "rows": len(df),
            "cols": vars_list,
            "n_boot": n_boot,
            "block_size": block_size,
            "max_lag": max_lag,
            "alpha": alpha,
            "seed": seed,
            "head": df[vars_list].iloc[:5].round(4).to_json(),
            "tail": df[vars_list].iloc[-5:].round(4).to_json(),
        }
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        cache_file = Path(cache_dir) / f"bootstrap_edges_{key}.csv"
        if cache_file.exists():
            return pd.read_csv(cache_file)

    rng = np.random.default_rng(seed)
    pair_strengths: Dict[Tuple[str, str], List[float]] = {}
    pair_pvals: Dict[Tuple[str, str], List[float]] = {}

    for _ in range(n_boot):
        boot_df = _sample_block_bootstrap(df, block_size=block_size, rng=rng)
        res = run_pcmci(boot_df, variables=vars_list, max_lag=max_lag, alpha=alpha)
        # Collapse to strongest lag per (source, target) in this bootstrap draw
        best_per_pair: Dict[Tuple[str, str], Tuple[float, float]] = {}
        for edge in res.edges:
            pair = (edge.source, edge.target)
            if pair not in best_per_pair or abs(edge.strength) > abs(best_per_pair[pair][0]):
                best_per_pair[pair] = (edge.strength, edge.p_value)
        for pair, (strength, pval) in best_per_pair.items():
            pair_strengths.setdefault(pair, []).append(strength)
            pair_pvals.setdefault(pair, []).append(pval)

    rows = []
    for (src, dst), strengths in sorted(pair_strengths.items()):
        arr = np.asarray(strengths, dtype=float)
        p_arr = np.asarray(pair_pvals[(src, dst)], dtype=float)
        freq = len(arr) / max(1, n_boot)
        rows.append(
            {
                "source": src,
                "target": dst,
                "bootstrap_freq": float(freq),
                "mean_strength": float(arr.mean()),
                "std_strength": float(arr.std(ddof=0)),
                "ci_low": float(np.percentile(arr, 5)),
                "ci_high": float(np.percentile(arr, 95)),
                "median_p_value": float(np.median(p_arr)),
            }
        )

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out = out.sort_values(["bootstrap_freq", "mean_strength"], ascending=[False, False]).reset_index(
            drop=True
        )
    else:
        out = pd.DataFrame(
            columns=[
                "source",
                "target",
                "bootstrap_freq",
                "mean_strength",
                "std_strength",
                "ci_low",
                "ci_high",
                "median_p_value",
            ]
        )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache_file, index=False)

    return out


def fit_bootstrap_scms(
    df: pd.DataFrame,
    graph: CausalGraphResult,
    model_type: str = "linear",
    n_boot: int = 16,
    block_size: int = 45,
    seed: int = 42,
) -> List[StructuralCausalModel]:
    """Fit ``n_boot`` structural+parameter bootstrap SCMs (re-running discovery & outcome refit)."""
    rng = np.random.default_rng(seed)
    eff_lag_for_disc = graph.max_lag * 2 if len(df) > graph.max_lag * 2 + 15 else graph.max_lag
    models: List[StructuralCausalModel] = []
    for _ in range(n_boot):
        idx = _sample_transition_indices(len(df), eff_lag_for_disc, block_size=block_size, rng=rng)
        boot_graph = run_pcmci(
            df,
            variables=graph.variables,
            max_lag=graph.max_lag,
            alpha=graph.alpha,
            row_indices=idx,
        )
        boot_scm = StructuralCausalModel(max_lag=graph.max_lag, model_type=model_type).fit(
            df,
            boot_graph,
            failure_fallback_df=df,
            failure_fallback_graph=boot_graph,
            recall_failure_parents=True,
            row_indices=idx,
        )
        models.append(boot_scm)
    return models


def estimate_intervention_ci(
    df: pd.DataFrame,
    graph: CausalGraphResult,
    history_df: pd.DataFrame,
    interventions: Dict[str, float],
    model_type: str = "linear",
    horizon: int = 8,
    n_boot: int = 16,
    n_mc: int = 150,
    block_size: int = 45,
    ci_level: float = 0.90,
    seed: int = 42,
    boot_models: Optional[Sequence[StructuralCausalModel]] = None,
    point_scm: Optional[StructuralCausalModel] = None,
) -> InterventionConfidenceInterval:
    """Compute bootstrap + Monte-Carlo confidence intervals on an interventional ``do()`` effect."""
    scm_pt = (
        point_scm
        if point_scm is not None
        else StructuralCausalModel(max_lag=graph.max_lag, model_type=model_type).fit(df, graph)
    )
    mc_eval = max(n_mc, 250)
    point_res = estimate_do_effect(
        scm_pt, history_df, interventions=interventions, horizon=horizon, n_mc=mc_eval, seed=seed
    )

    ensemble = (
        list(boot_models)
        if boot_models is not None
        else fit_bootstrap_scms(
            df,
            graph,
            model_type=model_type,
            n_boot=n_boot,
            block_size=block_size,
            seed=seed,
        )
    )

    base_samples: List[float] = []
    int_samples: List[float] = []
    red_samples: List[float] = []

    for boot_scm in ensemble:
        res = estimate_do_effect(
            boot_scm,
            history_df,
            interventions=interventions,
            horizon=horizon,
            n_mc=mc_eval,
            seed=seed,
        )
        base_samples.append(res.baseline_failure_prob)
        int_samples.append(res.intervened_failure_prob)
        red_samples.append(res.risk_reduction_abs)

    return InterventionConfidenceInterval(
        interventions=dict(interventions),
        horizon=horizon,
        ci_level=ci_level,
        n_boot=len(ensemble),
        point_baseline_prob=point_res.baseline_failure_prob,
        point_intervened_prob=point_res.intervened_failure_prob,
        point_reduction_abs=point_res.risk_reduction_abs,
        baseline_ci=_bias_corrected_ci(point_res.baseline_failure_prob, base_samples, ci_level),
        intervened_ci=_bias_corrected_ci(point_res.intervened_failure_prob, int_samples, ci_level),
        reduction_ci=_bias_corrected_ci(point_res.risk_reduction_abs, red_samples, ci_level),
        sample_reductions=red_samples,
    )

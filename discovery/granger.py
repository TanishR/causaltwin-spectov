"""Granger causality baseline for lagged causal discovery comparison."""

from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from discovery.pcmci import CausalGraphResult, DiscoveredEdge, _benjamini_hochberg
from sim.metadata import SYSTEM_VARIABLES


def run_granger(
    df: pd.DataFrame,
    variables: Sequence[str] = SYSTEM_VARIABLES,
    max_lag: int = 5,
    alpha: float = 0.01,
    use_fdr: bool = True,
    min_strength: float = 0.08,
) -> CausalGraphResult:
    """Run pairwise bivariate Granger causality tests over lags ``1..max_lag``.

    For each ordered pair ``(source, target)`` with ``source != target``:
    - Restricted model: ``target[t] ~ 1 + target[t-1..t-max_lag]``
    - Unrestricted model: ``target[t] ~ 1 + target[t-1..t-max_lag] + source[t-1..t-max_lag]``
    Uses an exact nested F-test to assess Granger causality, and selects the strongest
    significant lag by partial t-statistic for the directed lagged edge representation.
    """
    vars_list = [v for v in variables if v in df.columns]
    if len(vars_list) < 2:
        raise ValueError("Need at least 2 variables present in df.")
    if len(df) <= max_lag + 10:
        raise ValueError(f"Insufficient rows ({len(df)}) for max_lag={max_lag}.")

    data = df[vars_list].to_numpy(dtype=float)
    # Standardize columns so beta coefficients are comparable across units
    stds = data.std(axis=0)
    stds = np.where(stds < 1e-12, 1.0, stds)
    z_data = (data - data.mean(axis=0)) / stds

    n_total, n_vars = z_data.shape
    n_obs = n_total - max_lag
    ones = np.ones((n_obs, 1), dtype=float)

    # Pre-build lag blocks per variable
    lag_blocks = {
        j: np.column_stack([z_data[max_lag - lag : n_total - lag, j] for lag in range(1, max_lag + 1)])
        for j in range(n_vars)
    }

    candidates = []
    for dst_idx in range(n_vars):
        y = z_data[max_lag:, dst_idx]
        X_r = np.hstack([ones, lag_blocks[dst_idx]])
        beta_r, _, _, _ = np.linalg.lstsq(X_r, y, rcond=None)
        rss_r = float(np.sum((y - X_r @ beta_r) ** 2))

        for src_idx in range(n_vars):
            if src_idx == dst_idx:
                continue
            X_u = np.hstack([X_r, lag_blocks[src_idx]])
            beta_u, _, _, _ = np.linalg.lstsq(X_u, y, rcond=None)
            resid_u = y - X_u @ beta_u
            rss_u = float(np.sum(resid_u ** 2))

            df1 = max_lag
            df2 = n_obs - X_u.shape[1]
            if df2 <= 2 or rss_u <= 1e-12:
                continue

            f_stat = max(0.0, ((rss_r - rss_u) / df1) / (rss_u / df2))
            f_pval = float(stats.f.sf(f_stat, df1, df2))

            # Pick strongest lag among source terms
            src_betas = beta_u[-max_lag:]
            best_lag_offset = int(np.argmax(np.abs(src_betas)))
            best_lag = best_lag_offset + 1
            best_beta = float(src_betas[best_lag_offset])
            candidates.append((src_idx, dst_idx, best_lag, best_beta, f_pval))

    if not candidates:
        return CausalGraphResult(
            edges=[],
            variables=vars_list,
            max_lag=max_lag,
            method="granger",
            alpha=alpha,
        )

    p_vals = [c[4] for c in candidates]
    adj_p = _benjamini_hochberg(p_vals) if use_fdr else np.asarray(p_vals)

    edges: List[DiscoveredEdge] = []
    for (src_idx, dst_idx, lag, beta, raw_p), q_val in zip(candidates, adj_p):
        eff_p = float(q_val) if use_fdr else float(raw_p)
        if eff_p <= alpha and abs(beta) >= min_strength:
            edges.append(
                DiscoveredEdge(
                    source=vars_list[src_idx],
                    target=vars_list[dst_idx],
                    lag=lag,
                    strength=beta,
                    p_value=eff_p,
                )
            )

    edges.sort(key=lambda e: abs(e.strength), reverse=True)
    return CausalGraphResult(
        edges=edges,
        variables=vars_list,
        max_lag=max_lag,
        method="granger",
        alpha=alpha,
    )

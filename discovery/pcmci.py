"""PCMCI-style lag-aware causal discovery using conditional partial correlation and logistic tests."""

import warnings
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from sim.metadata import SYSTEM_VARIABLES


@dataclass(frozen=True)
class DiscoveredEdge:
    """Directed lagged causal edge discovered from time-series data."""

    source: str
    target: str
    lag: int
    strength: float  # Signed partial correlation (or standardized log-odds effect / sqrt(1+z^2))
    p_value: float


@dataclass
class CausalGraphResult:
    """Container for a discovered lagged causal graph."""

    edges: List[DiscoveredEdge]
    variables: List[str]
    max_lag: int
    method: str
    alpha: float

    def summary_pairs(self) -> Set[Tuple[str, str]]:
        """Return unique directed (source, target) pairs across all lags."""
        return {(e.source, e.target) for e in self.edges}

    def lagged_triples(self) -> Set[Tuple[str, str, int]]:
        """Return unique (source, target, lag) triples."""
        return {(e.source, e.target, e.lag) for e in self.edges}

    def to_dataframe(self) -> pd.DataFrame:
        """Return edges sorted by |strength| descending as a DataFrame."""
        if not self.edges:
            return pd.DataFrame(columns=["source", "target", "lag", "strength", "p_value"])
        rows = [
            {
                "source": e.source,
                "target": e.target,
                "lag": e.lag,
                "strength": e.strength,
                "p_value": e.p_value,
            }
            for e in self.edges
        ]
        df = pd.DataFrame(rows)
        return df.reindex(df["strength"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def to_networkx(self, summary: bool = True) -> nx.DiGraph:
        """Convert to a NetworkX DiGraph (summary collapses multiple lags per pair)."""
        g = nx.DiGraph()
        for var in self.variables:
            g.add_node(var)

        if summary:
            grouped: Dict[Tuple[str, str], List[DiscoveredEdge]] = {}
            for edge in self.edges:
                grouped.setdefault((edge.source, edge.target), []).append(edge)
            for (src, dst), group in grouped.items():
                best = max(group, key=lambda e: abs(e.strength))
                g.add_edge(
                    src,
                    dst,
                    weight=best.strength,
                    abs_weight=abs(best.strength),
                    best_lag=best.lag,
                    lags=sorted(e.lag for e in group),
                    p_value=min(e.p_value for e in group),
                )
        else:
            for edge in self.edges:
                g.add_edge(
                    edge.source,
                    edge.target,
                    lag=edge.lag,
                    weight=edge.strength,
                    p_value=edge.p_value,
                )
        return g


def _partial_corr_from_corr(
    corr_matrix: np.ndarray,
    i: int,
    j: int,
    cond_indices: Sequence[int],
    n_samples: int,
) -> Tuple[float, float]:
    """Compute partial correlation and two-sided Student-t p-value from a correlation matrix."""
    k = len(cond_indices)
    df_dof = n_samples - k - 2
    if df_dof <= 2:
        return 0.0, 1.0

    if k == 0:
        r = float(np.clip(corr_matrix[i, j], -0.999999, 0.999999))
    else:
        idx = [i, j, *cond_indices]
        sub = corr_matrix[np.ix_(idx, idx)]
        try:
            prec = np.linalg.pinv(sub, rcond=1e-10)
            denom = np.sqrt(max(prec[0, 0] * prec[1, 1], 1e-15))
            r = float(np.clip(-prec[0, 1] / denom, -0.999999, 0.999999))
        except np.linalg.LinAlgError:
            return 0.0, 1.0

    t_stat = r * np.sqrt(df_dof / max(1.0 - r * r, 1e-12))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_dof))
    return r, p_val


def _logistic_cond_test(
    y_bin: np.ndarray,
    x_cand: np.ndarray,
    Z_cond: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Conditional independence test for a binary target using logistic regression Wald test.

    Returns ``(signed_effect_strength, p_value)`` where strength is mapped to ``[-1, 1]``
    via ``z / sqrt(z^2 + n)`` (a partial-correlation-equivalent effect size).
    """
    n = len(y_bin)
    if y_bin.sum() < 4 or (n - y_bin.sum()) < 4:
        return 0.0, 1.0

    X = x_cand[:, None] if Z_cond is None or Z_cond.shape[1] == 0 else np.column_stack([x_cand, Z_cond])
    X_const = sm.add_constant(X, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = sm.GLM(y_bin, X_const, family=sm.families.Binomial()).fit(disp=False, maxiter=50)
            z_stat = float(fit.tvalues[1])
            p_val = float(fit.pvalues[1])
            if not np.isfinite(z_stat) or not np.isfinite(p_val):
                raise ValueError("Non-finite GLM result")
        except Exception:
            try:
                fit = sm.Logit(y_bin, X_const).fit_regularized(
                    method="l1", alpha=0.2, disp=False, maxiter=80
                )
                z_stat = float(fit.tvalues[1])
                p_val = float(fit.pvalues[1])
            except Exception:
                return 0.0, 1.0

    if not np.isfinite(z_stat) or not np.isfinite(p_val):
        return 0.0, 1.0
    strength = float(z_stat / np.sqrt(z_stat * z_stat + n))
    return strength, float(np.clip(p_val, 0.0, 1.0))


def _benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * m / np.arange(1, m + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty_like(q_ranked)
    q[order] = q_ranked
    return q


def run_pcmci(
    df: pd.DataFrame,
    variables: Sequence[str] = SYSTEM_VARIABLES,
    max_lag: int = 5,
    alpha: float = 0.01,
    pc_alpha: float = 0.05,
    max_cond_set: int = 5,
    max_combos_per_level: int = 12,
    use_fdr: bool = True,
    min_strength: float = 0.08,
    include_self_lags: bool = False,
    row_indices: Optional[np.ndarray] = None,
) -> CausalGraphResult:
    """Run PCMCI-style lag-aware causal discovery (PC1 + full-lag parent rescue + MCI tests).

    Stage 1 combines PC1 iterative pruning with full-lag precision screening so direct edges
    masked marginally by confounders (e.g. ``coolant_flow -> motor_temp`` under ``ambient_temp``)
    enter the conditioning sets.
    Stage 2 runs Momentary Conditional Independence (MCI) tests on each ``(source, lag) -> target``
    conditioning on parents of both target and shifted source (using logistic Wald tests for
    binary outcome nodes such as ``failure``).
    """
    vars_list = [v for v in variables if v in df.columns]
    if len(vars_list) < 2:
        raise ValueError("Need at least 2 variables present in df.")

    effective_max_lag = max_lag * 2
    if len(df) <= effective_max_lag + 15:
        effective_max_lag = max_lag
    if len(df) <= max_lag + 10:
        raise ValueError(f"Insufficient rows ({len(df)}) for max_lag={max_lag}.")

    raw_data = df[vars_list].to_numpy(dtype=float)
    n_total, n_vars = raw_data.shape
    n_samples = n_total - effective_max_lag

    is_binary = {
        j: set(np.unique(raw_data[:, j])).issubset({0.0, 1.0})
        for j in range(n_vars)
    }

    cols: List[np.ndarray] = [raw_data[effective_max_lag:, j] for j in range(n_vars)]
    col_index: Dict[Tuple[int, int], int] = {(j, 0): j for j in range(n_vars)}

    idx_cursor = n_vars
    for lag in range(1, effective_max_lag + 1):
        start = effective_max_lag - lag
        end = n_total - lag
        for j in range(n_vars):
            cols.append(raw_data[start:end, j])
            col_index[(j, lag)] = idx_cursor
            idx_cursor += 1

    joint = np.column_stack(cols)
    if row_indices is not None:
        valid_idx = row_indices[row_indices < len(joint)]
        joint = joint[valid_idx]
        n_samples = len(joint)
    stds = joint.std(axis=0)
    stds = np.where(stds < 1e-12, 1.0, stds)
    standardized = (joint - joint.mean(axis=0)) / stds
    corr_matrix = np.nan_to_num(np.corrcoef(standardized, rowvar=False), nan=0.0)

    # All lag 1..max_lag column indices for full-lag parent rescue
    lag_1_to_max: List[Tuple[int, int]] = [
        (src_idx, lag) for lag in range(1, max_lag + 1) for src_idx in range(n_vars)
    ]
    lag_col_indices = [col_index[c] for c in lag_1_to_max]

    # Stage 1: PC1 parent discovery augmented by full-lag precision screening
    parents: Dict[int, List[Tuple[int, int]]] = {}
    for target_idx in range(n_vars):
        # Full-lag conditional screening via precision matrix of [target, all lag 1..max_lag]
        full_idx = [target_idx, *lag_col_indices]
        full_sub = corr_matrix[np.ix_(full_idx, full_idx)]
        full_prec = np.linalg.pinv(full_sub, rcond=1e-10)
        dof_full = max(n_samples - len(lag_col_indices) - 2, 5)
        full_sig: Set[Tuple[int, int]] = set()
        full_abs_r: Dict[Tuple[int, int], float] = {}
        for k_pos, cand in enumerate(lag_1_to_max, start=1):
            denom = np.sqrt(max(full_prec[0, 0] * full_prec[k_pos, k_pos], 1e-15))
            r_full = float(np.clip(-full_prec[0, k_pos] / denom, -0.999999, 0.999999))
            t_full = r_full * np.sqrt(dof_full / max(1.0 - r_full * r_full, 1e-12))
            p_full = float(2.0 * stats.t.sf(abs(t_full), df=dof_full))
            full_abs_r[cand] = abs(r_full)
            if p_full <= pc_alpha:
                full_sig.add(cand)

        # Standard PC1 pruning starting from marginal correlation, rescuing full_sig
        last_abs_corr: Dict[Tuple[int, int], float] = {}
        kept: List[Tuple[int, int]] = []
        for cand in lag_1_to_max:
            r, p = _partial_corr_from_corr(
                corr_matrix, target_idx, col_index[cand], [], n_samples
            )
            last_abs_corr[cand] = max(abs(r), full_abs_r[cand] if cand in full_sig else 0.0)
            if p <= pc_alpha or cand in full_sig:
                kept.append(cand)
        candidates = sorted(kept, key=lambda c: last_abs_corr[c], reverse=True)

        for q in range(1, max_cond_set + 1):
            if len(candidates) - 1 < q:
                break
            next_kept: List[Tuple[int, int]] = []
            for cand in candidates:
                other = [c for c in candidates if c != cand]
                if len(other) < q:
                    next_kept.append(cand)
                    continue
                pool = other[: min(len(other), q + 4)]
                eliminated = False
                min_abs_r = last_abs_corr[cand]
                for combo_idx, cond_pair in enumerate(combinations(pool, q)):
                    if combo_idx >= max_combos_per_level:
                        break
                    cond_cols = [col_index[c] for c in cond_pair]
                    r, p = _partial_corr_from_corr(
                        corr_matrix, target_idx, col_index[cand], cond_cols, n_samples
                    )
                    min_abs_r = min(min_abs_r, abs(r))
                    if p > pc_alpha and cand not in full_sig:
                        eliminated = True
                        break
                if not eliminated:
                    last_abs_corr[cand] = min_abs_r
                    next_kept.append(cand)
            candidates = sorted(next_kept, key=lambda c: last_abs_corr[c], reverse=True)

        parents[target_idx] = candidates

    # Stage 2: MCI tests across candidate (src, lag) -> target pairs
    raw_results: List[Tuple[int, int, int, float, float]] = []
    for target_idx in range(n_vars):
        target_parents = parents[target_idx]
        target_is_binary = is_binary[target_idx]
        y_bin = joint[:, target_idx] if target_is_binary else None

        # For binary targets, focus on Stage-1 parents + lag 1..max_lag of key drivers
        # using logistic regression Wald tests conditioning on target_parents
        for lag in range(1, max_lag + 1):
            for src_idx in range(n_vars):
                if not include_self_lags and src_idx == target_idx:
                    continue

                cond_set: List[int] = []
                seen_cols: Set[int] = {target_idx, col_index[(src_idx, lag)]}

                for p_var, p_lag in target_parents:
                    if (p_var, p_lag) == (src_idx, lag):
                        continue
                    c_idx = col_index[(p_var, p_lag)]
                    if c_idx not in seen_cols:
                        cond_set.append(c_idx)
                        seen_cols.add(c_idx)

                if not target_is_binary:
                    for sp_var, sp_lag in parents[src_idx][:4]:
                        shifted_lag = sp_lag + lag
                        if shifted_lag <= effective_max_lag:
                            c_idx = col_index[(sp_var, shifted_lag)]
                            if c_idx not in seen_cols:
                                cond_set.append(c_idx)
                                seen_cols.add(c_idx)

                    r, p = _partial_corr_from_corr(
                        corr_matrix, target_idx, col_index[(src_idx, lag)], cond_set, n_samples
                    )
                else:
                    # Logistic conditional test for binary failure target
                    cond_limited = cond_set[:6]
                    Z_cond = standardized[:, cond_limited] if cond_limited else None
                    x_cand = standardized[:, col_index[(src_idx, lag)]]
                    r, p = _logistic_cond_test(y_bin, x_cand, Z_cond)

                raw_results.append((src_idx, target_idx, lag, r, p))

    if not raw_results:
        return CausalGraphResult(
            edges=[],
            variables=vars_list,
            max_lag=max_lag,
            method="pcmci",
            alpha=alpha,
        )

    p_vals = [row[4] for row in raw_results]
    adj_p = _benjamini_hochberg(p_vals) if use_fdr else np.asarray(p_vals)

    edges: List[DiscoveredEdge] = []
    for (src_idx, dst_idx, lag, r, raw_p), q_val in zip(raw_results, adj_p):
        eff_p = float(q_val) if use_fdr else float(raw_p)
        if eff_p <= alpha and abs(r) >= min_strength:
            edges.append(
                DiscoveredEdge(
                    source=vars_list[src_idx],
                    target=vars_list[dst_idx],
                    lag=lag,
                    strength=float(r),
                    p_value=eff_p,
                )
            )

    edges.sort(key=lambda e: abs(e.strength), reverse=True)
    return CausalGraphResult(
        edges=edges,
        variables=vars_list,
        max_lag=max_lag,
        method="pcmci",
        alpha=alpha,
    )

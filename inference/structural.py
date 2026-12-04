"""Per-node structural equation models (Linear/Ridge and Gradient Boosting) on a discovered graph."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from discovery.pcmci import CausalGraphResult, run_pcmci
from sim.metadata import VARIABLE_SPECS


@dataclass
class NodeEquation:
    """Fitted structural equation for one node given its discovered lagged parents."""

    target: str
    parent_lags: List[Tuple[str, int]]
    model_type: str
    model: object
    residual_std: float
    fit_score: float
    is_binary: bool
    base_rate: float = 0.0


class StructuralCausalModel:
    """Temporal Structural Causal Model fitted on a discovered ``CausalGraphResult``."""

    def __init__(self, max_lag: int = 5, model_type: str = "linear") -> None:
        if model_type not in {"linear", "gbr"}:
            raise ValueError(f"Unsupported model_type '{model_type}'; use 'linear' or 'gbr'.")
        self.max_lag = max_lag
        self.model_type = model_type
        self.variables: List[str] = []
        self.equations: Dict[str, NodeEquation] = {}
        self.bounds: Dict[str, Tuple[float, float]] = {}

    @staticmethod
    def _build_design(
        df: pd.DataFrame,
        parent_lags: Sequence[Tuple[str, int]],
        max_lag: int,
    ) -> np.ndarray:
        n = len(df)
        if not parent_lags:
            return np.empty((n - max_lag, 0), dtype=float)
        cols = [
            df[src].to_numpy(dtype=float)[max_lag - lag : n - lag]
            for src, lag in parent_lags
        ]
        return np.column_stack(cols)

    def fit(
        self,
        df: pd.DataFrame,
        graph: CausalGraphResult,
        include_self_lags: bool = True,
        ridge_alpha: float = 0.5,
        failure_fallback_df: Optional[pd.DataFrame] = None,
        failure_fallback_graph: Optional[CausalGraphResult] = None,
        recall_failure_parents: bool = True,
        row_indices: Optional[np.ndarray] = None,
    ) -> "StructuralCausalModel":
        """Fit structural equations per variable using parents from ``graph``."""
        self.variables = list(graph.variables)
        self.max_lag = graph.max_lag
        self.equations = {}

        for var in self.variables:
            if var in VARIABLE_SPECS:
                self.bounds[var] = VARIABLE_SPECS[var].bounds
            else:
                col = df[var].to_numpy(dtype=float)
                self.bounds[var] = (float(col.min()), float(col.max()))

            # Collect discovered lagged parents for this target
            parent_lags: List[Tuple[str, int]] = sorted(
                {(e.source, e.lag) for e in graph.edges if e.target == var},
                key=lambda x: (x[1], x[0]),
            )

            is_binary = var == "failure" or set(np.unique(df[var].to_numpy())).issubset({0.0, 1.0})

            fit_df = df
            if is_binary and recall_failure_parents:
                # Recall-oriented parent set for binary failure outcome (no global FDR penalty)
                # to prevent omitted-variable bias when sparse discovery drops weaker hazard edges.
                src_df = failure_fallback_df if (df[var].iloc[self.max_lag :].sum() < 4 and failure_fallback_df is not None) else df
                fit_df = src_df
                if len(src_df) > self.max_lag + 15 and src_df[var].sum() >= 4:
                    recall_graph = run_pcmci(
                        src_df,
                        variables=self.variables,
                        max_lag=self.max_lag,
                        alpha=0.01,
                        use_fdr=False,
                        min_strength=0.08,
                        row_indices=row_indices if fit_df is df else None,
                    )
                    parent_lags = sorted(
                        set(parent_lags)
                        | {(e.source, e.lag) for e in recall_graph.edges if e.target == var},
                        key=lambda x: (x[1], x[0]),
                    )
            elif is_binary and not parent_lags and failure_fallback_graph is not None:
                parent_lags = sorted(
                    {(e.source, e.lag) for e in failure_fallback_graph.edges if e.target == var},
                    key=lambda x: (x[1], x[0]),
                )
                if failure_fallback_df is not None:
                    fit_df = failure_fallback_df
            elif is_binary and df[var].iloc[self.max_lag :].sum() < 4 and failure_fallback_df is not None:
                fit_df = failure_fallback_df

            if include_self_lags and not is_binary and (var, 1) not in parent_lags:
                parent_lags = [(var, 1), *parent_lags]

            y_full = fit_df[var].to_numpy(dtype=float)[self.max_lag :]
            X_full = self._build_design(fit_df, parent_lags, self.max_lag)
            if row_indices is not None and fit_df is df:
                valid_idx = row_indices[row_indices < len(y_full)]
                y = y_full[valid_idx]
                X = X_full[valid_idx]
            else:
                y = y_full
                X = X_full

            if is_binary:
                base_rate = float(np.mean(y))
                n_pos = int(np.sum(y))
                if X.shape[1] == 0 or n_pos < 3 or n_pos == len(y):
                    self.equations[var] = NodeEquation(
                        target=var,
                        parent_lags=parent_lags,
                        model_type=self.model_type,
                        model=None,
                        residual_std=0.0,
                        fit_score=0.5,
                        is_binary=True,
                        base_rate=base_rate,
                    )
                    continue

                if self.model_type == "linear":
                    clf = Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            ("logit", LogisticRegression(C=5.0, max_iter=1000, random_state=42)),
                        ]
                    )
                else:
                    clf = GradientBoostingClassifier(
                        n_estimators=80,
                        max_depth=3,
                        learning_rate=0.08,
                        random_state=42,
                    )
                clf.fit(X, y.astype(int))
                probs = clf.predict_proba(X)[:, 1]
                score = float(roc_auc_score(y.astype(int), probs)) if len(np.unique(y)) > 1 else 0.5
                self.equations[var] = NodeEquation(
                    target=var,
                    parent_lags=parent_lags,
                    model_type=self.model_type,
                    model=clf,
                    residual_std=0.0,
                    fit_score=score,
                    is_binary=True,
                    base_rate=base_rate,
                )
            else:
                if X.shape[1] == 0:
                    mean_val = float(np.mean(y))
                    resid_std = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
                    self.equations[var] = NodeEquation(
                        target=var,
                        parent_lags=[],
                        model_type=self.model_type,
                        model=mean_val,
                        residual_std=resid_std,
                        fit_score=0.0,
                        is_binary=False,
                    )
                    continue

                if self.model_type == "linear":
                    reg = Ridge(alpha=ridge_alpha)
                else:
                    reg = GradientBoostingRegressor(
                        n_estimators=80,
                        max_depth=3,
                        learning_rate=0.08,
                        random_state=42,
                    )
                reg.fit(X, y)
                preds = reg.predict(X)
                resid = y - preds
                dof = max(1, len(y) - X.shape[1] - 1)
                resid_std = float(np.sqrt(np.sum(resid ** 2) / dof))
                score = float(r2_score(y, preds))
                self.equations[var] = NodeEquation(
                    target=var,
                    parent_lags=parent_lags,
                    model_type=self.model_type,
                    model=reg,
                    residual_std=resid_std,
                    fit_score=score,
                    is_binary=False,
                )

        return self

    def predict_step(
        self,
        history_buf: Dict[str, np.ndarray],
        t_idx: int,
        interventions: Optional[Dict[str, float]] = None,
        noise_draws: Optional[Dict[str, float]] = None,
        rng: Optional[np.random.Generator] = None,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, float], float]:
        """Predict one step forward at index ``t_idx`` under graph surgery ``do(interventions)``."""
        interventions = interventions or {}
        values: Dict[str, float] = {}
        failure_prob = 0.0

        for var in self.variables:
            lo, hi = self.bounds[var]
            if var in interventions:
                val = float(np.clip(interventions[var], lo, hi))
                values[var] = val
                if var == "failure":
                    failure_prob = float(np.clip(val, 0.0, 1.0))
                continue

            eq = self.equations[var]
            if eq.parent_lags:
                x_vec = np.array(
                    [[float(history_buf[src][max(0, t_idx - lag)]) for src, lag in eq.parent_lags]],
                    dtype=float,
                )
            else:
                x_vec = None

            if eq.is_binary:
                if eq.model is None or x_vec is None:
                    p = eq.base_rate
                else:
                    p = float(eq.model.predict_proba(x_vec)[0, 1])
                failure_prob = float(np.clip(p, 0.0, 1.0))
                if deterministic:
                    values[var] = failure_prob
                elif rng is not None:
                    values[var] = float(rng.binomial(1, failure_prob))
                else:
                    values[var] = 1.0 if failure_prob >= 0.5 else 0.0
            else:
                if eq.model is None or not isinstance(eq.parent_lags, list) or len(eq.parent_lags) == 0:
                    mean_pred = float(eq.model) if isinstance(eq.model, (int, float)) else 0.0
                else:
                    mean_pred = float(eq.model.predict(x_vec)[0])

                if deterministic:
                    eps = 0.0
                elif noise_draws is not None and var in noise_draws:
                    eps = float(noise_draws[var]) * eq.residual_std
                elif rng is not None:
                    eps = float(rng.normal(0.0, eq.residual_std))
                else:
                    eps = 0.0

                values[var] = float(np.clip(mean_pred + eps, lo, hi))

        return values, failure_prob

    def predict_step_batch(
        self,
        history_buf: Dict[str, np.ndarray],
        t_idx: int,
        n_mc: int,
        interventions: Optional[Dict[str, float]] = None,
        noise_draws: Optional[Dict[str, np.ndarray]] = None,
        u_uniform: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Vectorized batch step across ``n_mc`` trajectories at index ``t_idx``."""
        interventions = interventions or {}
        values: Dict[str, np.ndarray] = {}
        failure_prob = np.zeros(n_mc, dtype=float)

        for var in self.variables:
            lo, hi = self.bounds[var]
            if var in interventions:
                val = np.full(n_mc, float(np.clip(interventions[var], lo, hi)), dtype=float)
                values[var] = val
                if var == "failure":
                    failure_prob = np.clip(val, 0.0, 1.0)
                continue

            eq = self.equations[var]
            if eq.parent_lags:
                X_mat = np.column_stack(
                    [history_buf[src][:, max(0, t_idx - lag)] for src, lag in eq.parent_lags]
                )
            else:
                X_mat = None

            if eq.is_binary:
                if eq.model is None or X_mat is None:
                    p = np.full(n_mc, eq.base_rate, dtype=float)
                else:
                    p = np.clip(eq.model.predict_proba(X_mat)[:, 1], 0.0, 1.0)
                failure_prob = p
                if u_uniform is not None:
                    values[var] = (u_uniform < p).astype(float)
                elif rng is not None:
                    values[var] = rng.binomial(1, p).astype(float)
                else:
                    values[var] = (p >= 0.5).astype(float)
            else:
                if eq.model is None or len(eq.parent_lags) == 0 or X_mat is None:
                    mean_pred = np.full(
                        n_mc,
                        float(eq.model) if isinstance(eq.model, (int, float)) else 0.0,
                        dtype=float,
                    )
                else:
                    mean_pred = eq.model.predict(X_mat)

                if noise_draws is not None and var in noise_draws:
                    eps = noise_draws[var] * eq.residual_std
                elif rng is not None:
                    eps = rng.normal(0.0, eq.residual_std, size=n_mc)
                else:
                    eps = 0.0

                values[var] = np.clip(mean_pred + eps, lo, hi)

        return values, failure_prob

    def fit_summary_dataframe(self) -> pd.DataFrame:
        """Return summary of fitted structural equations per node."""
        rows = [
            {
                "target": eq.target,
                "n_parents": len(eq.parent_lags),
                "parents": ", ".join(f"{s}(t-{l})" for s, l in eq.parent_lags),
                "model_type": eq.model_type,
                "metric_name": "AUC" if eq.is_binary else "R2",
                "fit_score": round(eq.fit_score, 4),
                "residual_std": round(eq.residual_std, 4),
            }
            for eq in self.equations.values()
        ]
        return pd.DataFrame(rows)

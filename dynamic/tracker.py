"""Sliding-window causal graph versioning, stability tracking, drift detection, and diffing."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from discovery.pcmci import CausalGraphResult, DiscoveredEdge, run_pcmci
from sim.metadata import SYSTEM_VARIABLES, compute_code_fingerprint


@dataclass
class GraphSnapshot:
    """Versioned causal graph estimated on a sliding time window."""

    version: int
    start_step: int
    end_step: int
    start_time: Optional[str]
    end_time: Optional[str]
    graph: CausalGraphResult
    structural_drift: float = 0.0
    residual_drift: float = 0.0
    drift_score: float = 0.0
    drift_detected: bool = False


@dataclass
class GraphDiff:
    """Structured diff between two causal graph versions."""

    from_version: int
    to_version: int
    added_edges: List[Tuple[str, str]]
    removed_edges: List[Tuple[str, str]]
    strengthened_edges: List[Dict[str, object]]
    weakened_edges: List[Dict[str, object]]
    unchanged_edges: List[Tuple[str, str]]
    jaccard_similarity: float
    weight_l1_distance: float


@dataclass
class DynamicCausalReport:
    """Full output of dynamic sliding-window causal discovery and drift tracking."""

    snapshots: List[GraphSnapshot]
    edge_stability: pd.DataFrame
    drift_steps: List[int]
    window_size: int
    step_size: int

    def get_version(self, version: int) -> GraphSnapshot:
        """Return snapshot for a specific version index."""
        for snap in self.snapshots:
            if snap.version == version:
                return snap
        raise KeyError(f"Unknown graph version: {version}")

    def snapshot_for_step(self, step: int) -> GraphSnapshot:
        """Return the latest snapshot whose window covers or precedes ``step``."""
        candidates = [s for s in self.snapshots if s.end_step <= step]
        if candidates:
            return candidates[-1]
        containing = [s for s in self.snapshots if s.start_step <= step <= s.end_step]
        if containing:
            return containing[-1]
        return self.snapshots[0]

    def summary_dataframe(self) -> pd.DataFrame:
        """Return per-window summary table of edge counts and drift metrics."""
        rows = [
            {
                "version": s.version,
                "start_step": s.start_step,
                "end_step": s.end_step,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "n_edges_summary": len(s.graph.summary_pairs()),
                "n_edges_lagged": len(s.graph.edges),
                "structural_drift": round(s.structural_drift, 4),
                "residual_drift": round(s.residual_drift, 4),
                "drift_score": round(s.drift_score, 4),
                "drift_detected": s.drift_detected,
            }
            for s in self.snapshots
        ]
        return pd.DataFrame(rows)


def _summary_weight_map(graph: CausalGraphResult) -> Dict[Tuple[str, str], float]:
    """Collapse lagged edges into (source, target) -> signed strength of strongest lag."""
    grouped: Dict[Tuple[str, str], List[DiscoveredEdge]] = {}
    for edge in graph.edges:
        grouped.setdefault((edge.source, edge.target), []).append(edge)
    return {
        pair: max(edges, key=lambda e: abs(e.strength)).strength
        for pair, edges in grouped.items()
    }


def diff_graphs(
    old_graph: CausalGraphResult,
    new_graph: CausalGraphResult,
    from_version: int = 0,
    to_version: int = 1,
    strength_change_tol: float = 0.15,
) -> GraphDiff:
    """Compute topological and strength diff between two ``CausalGraphResult`` objects."""
    old_map = _summary_weight_map(old_graph)
    new_map = _summary_weight_map(new_graph)

    old_keys = set(old_map.keys())
    new_keys = set(new_map.keys())
    union_keys = old_keys | new_keys
    inter_keys = old_keys & new_keys

    added = sorted(new_keys - old_keys)
    removed = sorted(old_keys - new_keys)

    strengthened: List[Dict[str, object]] = []
    weakened: List[Dict[str, object]] = []
    unchanged: List[Tuple[str, str]] = []

    for pair in sorted(inter_keys):
        w_old = old_map[pair]
        w_new = new_map[pair]
        delta_abs = abs(w_new) - abs(w_old)
        if delta_abs >= strength_change_tol:
            strengthened.append(
                {
                    "source": pair[0],
                    "target": pair[1],
                    "old_strength": round(w_old, 4),
                    "new_strength": round(w_new, 4),
                    "delta_abs": round(delta_abs, 4),
                }
            )
        elif -delta_abs >= strength_change_tol:
            weakened.append(
                {
                    "source": pair[0],
                    "target": pair[1],
                    "old_strength": round(w_old, 4),
                    "new_strength": round(w_new, 4),
                    "delta_abs": round(delta_abs, 4),
                }
            )
        else:
            unchanged.append(pair)

    jaccard = len(inter_keys) / len(union_keys) if union_keys else 1.0
    l1_dist = (
        sum(abs(new_map.get(k, 0.0) - old_map.get(k, 0.0)) for k in union_keys) / len(union_keys)
        if union_keys
        else 0.0
    )

    return GraphDiff(
        from_version=from_version,
        to_version=to_version,
        added_edges=added,
        removed_edges=removed,
        strengthened_edges=strengthened,
        weakened_edges=weakened,
        unchanged_edges=unchanged,
        jaccard_similarity=float(jaccard),
        weight_l1_distance=float(l1_dist),
    )


def compute_edge_stability(snapshots: Sequence[GraphSnapshot]) -> pd.DataFrame:
    """Compute presence frequency and strength stability of each (source, target) edge across windows."""
    if not snapshots:
        return pd.DataFrame(
            columns=[
                "source",
                "target",
                "frequency",
                "window_count",
                "mean_strength",
                "std_strength",
                "min_strength",
                "max_strength",
                "first_version",
                "last_version",
                "transient",
            ]
        )

    n_windows = len(snapshots)
    edge_records: Dict[Tuple[str, str], List[Tuple[int, float]]] = {}
    for snap in snapshots:
        w_map = _summary_weight_map(snap.graph)
        for pair, strength in w_map.items():
            edge_records.setdefault(pair, []).append((snap.version, strength))

    rows = []
    for (src, dst), obs in sorted(edge_records.items()):
        versions = [v for v, _ in obs]
        strengths = np.array([s for _, s in obs], dtype=float)
        freq = len(obs) / n_windows
        rows.append(
            {
                "source": src,
                "target": dst,
                "frequency": float(freq),
                "window_count": len(obs),
                "mean_strength": float(strengths.mean()),
                "std_strength": float(strengths.std(ddof=0)),
                "min_strength": float(strengths.min()),
                "max_strength": float(strengths.max()),
                "first_version": int(min(versions)),
                "last_version": int(max(versions)),
                "transient": bool(0.0 < freq < 0.85),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values(["frequency", "mean_strength"], ascending=[False, False]).reset_index(drop=True)


def _window_residual_drift(
    prev_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    variables: Sequence[str],
) -> float:
    """Measure structural mechanism (lag-1 VAR coefficient) shift between consecutive windows.

    Comparing standardized regression coefficients rather than raw RMSE prevents exogenous
    distributional spikes (e.g., overload episodes) from triggering false structural drift.
    """
    cont_vars = [v for v in variables if v != "failure" and v in prev_df.columns]
    if len(cont_vars) < 2 or len(prev_df) < 20 or len(curr_df) < 20:
        return 0.0

    def fit_std_beta(frame: pd.DataFrame) -> np.ndarray:
        arr = frame[cont_vars].to_numpy(dtype=float)
        mu = arr.mean(axis=0)
        sd = np.where(arr.std(axis=0) < 1e-8, 1.0, arr.std(axis=0))
        z = (arr - mu) / sd
        X = z[:-1]
        Y = z[1:]
        # Mild Ridge regularization for numerical stability
        gram = X.T @ X + 1.0 * np.eye(X.shape[1])
        return np.linalg.solve(gram, X.T @ Y)

    beta_prev = fit_std_beta(prev_df)
    beta_curr = fit_std_beta(curr_df)
    delta = np.abs(beta_curr - beta_prev)
    # Focus on strongest mechanism changes (top-5 coefficient deltas)
    top_deltas = np.sort(delta.ravel())[-min(5, delta.size) :]
    return float(np.mean(top_deltas))


class DynamicCausalTracker:
    """Sliding-window causal graph estimator with disk caching and regime-drift detection."""

    def __init__(
        self,
        window_size: int = 350,
        step_size: int = 125,
        max_lag: int = 5,
        alpha: float = 0.01,
        drift_threshold: float = 0.20,
    ) -> None:
        self.window_size = window_size
        self.step_size = step_size
        self.max_lag = max_lag
        self.alpha = alpha
        self.drift_threshold = drift_threshold

    def _compute_cache_key(self, df: pd.DataFrame, variables: Sequence[str]) -> str:
        payload = {
            "code_hash": compute_code_fingerprint(),
            "rows": len(df),
            "cols": list(variables),
            "window_size": self.window_size,
            "step_size": self.step_size,
            "max_lag": self.max_lag,
            "alpha": self.alpha,
            "head": df[list(variables)].iloc[:5].round(4).to_json(),
            "tail": df[list(variables)].iloc[-5:].round(4).to_json(),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return digest

    def _save_cache(self, cache_file: Path, snapshots: List[GraphSnapshot]) -> None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            "snapshots": [
                {
                    "version": s.version,
                    "start_step": s.start_step,
                    "end_step": s.end_step,
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "structural_drift": s.structural_drift,
                    "residual_drift": s.residual_drift,
                    "drift_score": s.drift_score,
                    "drift_detected": s.drift_detected,
                    "variables": s.graph.variables,
                    "max_lag": s.graph.max_lag,
                    "method": s.graph.method,
                    "alpha": s.graph.alpha,
                    "edges": [asdict(e) for e in s.graph.edges],
                }
                for s in snapshots
            ]
        }
        cache_file.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    def _load_cache(self, cache_file: Path) -> Optional[List[GraphSnapshot]]:
        if not cache_file.exists():
            return None
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            snapshots: List[GraphSnapshot] = []
            for item in raw["snapshots"]:
                edges = [DiscoveredEdge(**e) for e in item["edges"]]
                graph = CausalGraphResult(
                    edges=edges,
                    variables=item["variables"],
                    max_lag=item["max_lag"],
                    method=item["method"],
                    alpha=item["alpha"],
                )
                snapshots.append(
                    GraphSnapshot(
                        version=item["version"],
                        start_step=item["start_step"],
                        end_step=item["end_step"],
                        start_time=item["start_time"],
                        end_time=item["end_time"],
                        graph=graph,
                        structural_drift=item["structural_drift"],
                        residual_drift=item["residual_drift"],
                        drift_score=item["drift_score"],
                        drift_detected=item["drift_detected"],
                    )
                )
            return snapshots
        except Exception:
            return None

    def fit(
        self,
        df: pd.DataFrame,
        variables: Sequence[str] = SYSTEM_VARIABLES,
        cache_dir: Optional[Path | str] = None,
    ) -> DynamicCausalReport:
        """Estimate sliding-window causal graphs, track edge stability, and detect drift."""
        vars_list = [v for v in variables if v in df.columns]
        n = len(df)
        if n < self.window_size:
            raise ValueError(f"DataFrame length ({n}) must be >= window_size ({self.window_size}).")

        cache_file: Optional[Path] = None
        if cache_dir is not None:
            key = self._compute_cache_key(df, vars_list)
            cache_file = Path(cache_dir) / f"dynamic_graphs_{key}.json"
            cached = self._load_cache(cache_file)
            if cached is not None:
                drift_steps = [
                    (s.start_step + s.end_step) // 2 for s in cached if s.drift_detected
                ]
                return DynamicCausalReport(
                    snapshots=cached,
                    edge_stability=compute_edge_stability(cached),
                    drift_steps=drift_steps,
                    window_size=self.window_size,
                    step_size=self.step_size,
                )

        starts = list(range(0, n - self.window_size + 1, self.step_size))
        if starts[-1] + self.window_size < n:
            starts.append(n - self.window_size)

        has_ts = "timestamp" in df.columns
        has_step = "step" in df.columns
        snapshots: List[GraphSnapshot] = []
        prev_window_df: Optional[pd.DataFrame] = None

        for ver, s_idx in enumerate(starts):
            e_idx = s_idx + self.window_size
            win_df = df.iloc[s_idx:e_idx].reset_index(drop=True)
            graph = run_pcmci(
                win_df,
                variables=vars_list,
                max_lag=self.max_lag,
                alpha=self.alpha,
            )

            start_step = int(win_df["step"].iloc[0]) if has_step else s_idx
            end_step = int(win_df["step"].iloc[-1]) if has_step else e_idx - 1
            start_time = str(win_df["timestamp"].iloc[0]) if has_ts else None
            end_time = str(win_df["timestamp"].iloc[-1]) if has_ts else None

            if ver == 0 or prev_window_df is None:
                struct_drift = 0.0
                resid_drift = 0.0
                drift_score = 0.0
                drift_flag = False
            else:
                diff = diff_graphs(snapshots[-1].graph, graph, from_version=ver - 1, to_version=ver)
                struct_drift = 0.65 * (1.0 - diff.jaccard_similarity) + 0.35 * min(
                    1.0, diff.weight_l1_distance
                )
                resid_drift = _window_residual_drift(prev_window_df, win_df, vars_list)
                drift_score = 0.75 * struct_drift + 0.25 * min(1.0, resid_drift)
                drift_flag = bool(drift_score >= self.drift_threshold)

            snapshots.append(
                GraphSnapshot(
                    version=ver,
                    start_step=start_step,
                    end_step=end_step,
                    start_time=start_time,
                    end_time=end_time,
                    graph=graph,
                    structural_drift=float(struct_drift),
                    residual_drift=float(resid_drift),
                    drift_score=float(drift_score),
                    drift_detected=drift_flag,
                )
            )
            prev_window_df = win_df

        if cache_file is not None:
            self._save_cache(cache_file, snapshots)

        drift_steps = [(s.start_step + s.end_step) // 2 for s in snapshots if s.drift_detected]
        return DynamicCausalReport(
            snapshots=snapshots,
            edge_stability=compute_edge_stability(snapshots),
            drift_steps=drift_steps,
            window_size=self.window_size,
            step_size=self.step_size,
        )

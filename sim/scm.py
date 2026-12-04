"""Known ground-truth lagged Structural Causal Model (SCM) and oracle do() simulator."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sim.metadata import SYSTEM_VARIABLES, VARIABLE_SPECS


@dataclass(frozen=True)
class EdgeSpec:
    """Directed lagged edge in the ground-truth SCM."""

    source: str
    target: str
    lag: int
    weight: float
    regime: str  # "all", "pre_shift", or "post_shift"


def _sigmoid(x: float) -> float:
    x_clipped = float(np.clip(x, -30.0, 30.0))
    return 1.0 / (1.0 + float(np.exp(-x_clipped)))


class GroundTruthSCM:
    """Ground-truth temporal SCM with confounding, spurious trap, logistic failure, and regime shift.

    Regimes:
      - ``pre_shift`` (t < shift_step): ``coolant_flow[t-1] -> motor_temp[t]`` is strong (-0.80);
        ``load[t-1] -> vibration[t]`` is absent (0.0).
      - ``post_shift`` (t >= shift_step): heat exchanger fouls so ``coolant_flow -> motor_temp`` drops
        to 0.0, while mechanical coupling ``load[t-1] -> vibration[t]`` activates (+0.14).
    """

    max_lag: int = 5

    def __init__(self, shift_step: int = 750) -> None:
        self.shift_step = shift_step
        self.variables = list(SYSTEM_VARIABLES)
        self.edges: List[EdgeSpec] = [
            # Confounder: ambient_temp drives both coolant_flow and motor_temp
            EdgeSpec("ambient_temp", "coolant_flow", lag=1, weight=0.90, regime="all"),
            EdgeSpec("ambient_temp", "motor_temp", lag=1, weight=2.00, regime="all"),
            EdgeSpec("ambient_temp", "fan_noise", lag=2, weight=0.25, regime="all"),
            # Load downstream mechanics & electrical draw
            EdgeSpec("load", "power_draw", lag=1, weight=1.15, regime="all"),
            EdgeSpec("load", "pressure", lag=1, weight=0.035, regime="all"),
            EdgeSpec("load", "motor_temp", lag=2, weight=0.20, regime="all"),
            EdgeSpec("load", "bearing_wear", lag=3, weight=0.14, regime="all"),
            # Coolant & pressure coupling
            EdgeSpec("coolant_flow", "pressure", lag=2, weight=0.040, regime="all"),
            EdgeSpec("pressure", "power_draw", lag=2, weight=3.50, regime="all"),
            EdgeSpec("pressure", "vibration", lag=2, weight=0.80, regime="all"),
            # Wear & vibration feedback loop (spectral radius < 1)
            EdgeSpec("bearing_wear", "vibration", lag=1, weight=0.08, regime="all"),
            EdgeSpec("bearing_wear", "motor_temp", lag=3, weight=0.22, regime="all"),
            EdgeSpec("vibration", "bearing_wear", lag=2, weight=0.80, regime="all"),
            EdgeSpec("vibration", "motor_temp", lag=4, weight=0.90, regime="all"),
            # Spurious controllable trap: motor_temp drives fan_noise, fan_noise drives nothing
            EdgeSpec("motor_temp", "fan_noise", lag=1, weight=0.90, regime="all"),
            # Failure logistic hazard (lags 1, 2, 5)
            EdgeSpec("motor_temp", "failure", lag=1, weight=0.38, regime="all"),
            EdgeSpec("vibration", "failure", lag=2, weight=1.55, regime="all"),
            EdgeSpec("bearing_wear", "failure", lag=5, weight=0.32, regime="all"),
            # Regime-specific edges
            EdgeSpec("coolant_flow", "motor_temp", lag=1, weight=-0.80, regime="pre_shift"),
            EdgeSpec("load", "vibration", lag=1, weight=0.14, regime="post_shift"),
        ]

    def regime_at(self, step: int) -> str:
        """Return regime identifier ('pre_shift' or 'post_shift') for a time index."""
        return "pre_shift" if step < self.shift_step else "post_shift"

    def get_true_edges(
        self,
        regime: str = "pre_shift",
        include_self_lags: bool = False,
    ) -> List[EdgeSpec]:
        """Return ground-truth active edges for the requested regime."""
        if regime not in {"pre_shift", "post_shift"}:
            raise ValueError(f"Unknown regime: {regime}")
        active = [e for e in self.edges if e.regime in {"all", regime}]
        if include_self_lags:
            ar_weights = {
                "ambient_temp": 0.80,
                "load": 0.70,
                "coolant_flow": 0.45,
                "pressure": 0.45,
                "power_draw": 0.35,
                "bearing_wear": 0.82,
                "vibration": 0.40,
                "motor_temp": 0.40,
                "fan_noise": 0.30,
            }
            for var, w in ar_weights.items():
                active.append(EdgeSpec(var, var, lag=1, weight=w, regime=regime))
        return active

    def get_summary_adjacency(self, regime: str = "pre_shift") -> Dict[Tuple[str, str], float]:
        """Return collapsed (source, target) -> max-abs-weight map over lags 1..max_lag."""
        summary: Dict[Tuple[str, str], float] = {}
        for edge in self.get_true_edges(regime=regime, include_self_lags=False):
            pair = (edge.source, edge.target)
            if pair not in summary or abs(edge.weight) > abs(summary[pair]):
                summary[pair] = edge.weight
        return summary

    def step_state(
        self,
        history: Dict[str, np.ndarray],
        t: int,
        rng: np.random.Generator,
        regime: str,
        interventions: Optional[Dict[str, float]] = None,
        exogenous_offsets: Optional[Dict[str, float]] = None,
        deterministic: bool = False,
        noise_draws: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, float], float]:
        """Advance the SCM by one step at index ``t`` given buffer ``history`` containing 0..t-1.

        Any variable present in ``interventions`` has its incoming structural edges severed
        and its value clamped to ``interventions[var]`` (graph surgery).
        Returns ``(new_values, failure_prob)``.
        """
        interventions = interventions or {}
        exogenous_offsets = exogenous_offsets or {}

        def h(var: str, lag: int) -> float:
            idx = max(0, t - lag)
            return float(history[var][idx])

        def noise(var: str, std: float) -> float:
            if deterministic:
                return 0.0
            if noise_draws is not None and var in noise_draws:
                return float(noise_draws[var]) * std
            return float(rng.normal(0.0, std))

        def clip(var: str, val: float) -> float:
            lo, hi = VARIABLE_SPECS[var].bounds
            return float(np.clip(val, lo, hi))

        # 1. Exogenous drivers
        if "ambient_temp" in interventions:
            ambient_temp = clip("ambient_temp", interventions["ambient_temp"])
        else:
            ambient_target = 24.0 + exogenous_offsets.get("ambient_temp", 0.0)
            ambient_temp = clip(
                "ambient_temp",
                ambient_target + 0.75 * (h("ambient_temp", 1) - ambient_target) + noise("ambient_temp", 0.95),
            )

        if "load" in interventions:
            load = clip("load", interventions["load"])
        else:
            load_target = 65.0 + exogenous_offsets.get("load", 0.0)
            load = clip(
                "load",
                load_target + 0.70 * (h("load", 1) - load_target) + noise("load", 4.0),
            )

        # 2. Coolant flow (confounded by ambient_temp unless intervened)
        if "coolant_flow" in interventions:
            coolant_flow = clip("coolant_flow", interventions["coolant_flow"])
        else:
            coolant_flow = clip(
                "coolant_flow",
                50.0
                + 0.45 * (h("coolant_flow", 1) - 50.0)
                + 0.90 * (h("ambient_temp", 1) - 24.0)
                + noise("coolant_flow", 1.4),
            )

        # 3. Pressure & Power draw
        if "pressure" in interventions:
            pressure = clip("pressure", interventions["pressure"])
        else:
            pressure = clip(
                "pressure",
                4.5
                + 0.45 * (h("pressure", 1) - 4.5)
                + 0.035 * (h("load", 1) - 65.0)
                + 0.040 * (h("coolant_flow", 2) - 50.0)
                + noise("pressure", 0.12),
            )

        if "power_draw" in interventions:
            power_draw = clip("power_draw", interventions["power_draw"])
        else:
            power_draw = clip(
                "power_draw",
                120.0
                + 0.35 * (h("power_draw", 1) - 120.0)
                + 1.15 * (h("load", 1) - 65.0)
                + 3.50 * (h("pressure", 2) - 4.5)
                + noise("power_draw", 1.5),
            )

        # 4. Bearing wear & Vibration
        if "bearing_wear" in interventions:
            bearing_wear = clip("bearing_wear", interventions["bearing_wear"])
        else:
            bearing_wear = clip(
                "bearing_wear",
                20.0
                + 0.80 * (h("bearing_wear", 1) - 20.0)
                + 0.80 * (h("vibration", 2) - 2.5)
                + 0.14 * (h("load", 3) - 65.0)
                + exogenous_offsets.get("bearing_wear", 0.0)
                + noise("bearing_wear", 0.55),
            )

        if "vibration" in interventions:
            vibration = clip("vibration", interventions["vibration"])
        else:
            load_vib_weight = 0.14 if regime == "post_shift" else 0.0
            vibration = clip(
                "vibration",
                2.5
                + 0.40 * (h("vibration", 1) - 2.5)
                + 0.08 * (h("bearing_wear", 1) - 20.0)
                + 0.80 * (h("pressure", 2) - 4.5)
                + load_vib_weight * (h("load", 1) - 65.0)
                + noise("vibration", 0.18),
            )

        # 5. Motor temperature
        if "motor_temp" in interventions:
            motor_temp = clip("motor_temp", interventions["motor_temp"])
        else:
            coolant_weight = -0.80 if regime == "pre_shift" else 0.0
            motor_temp = clip(
                "motor_temp",
                70.0
                + 0.40 * (h("motor_temp", 1) - 70.0)
                + 2.00 * (h("ambient_temp", 1) - 24.0)
                + coolant_weight * (h("coolant_flow", 1) - 50.0)
                + 0.20 * (h("load", 2) - 65.0)
                + 0.22 * (h("bearing_wear", 3) - 20.0)
                + 0.90 * (h("vibration", 4) - 2.5)
                + noise("motor_temp", 0.75),
            )

        # 6. Spurious trap: fan_noise (driven by motor_temp & ambient_temp; affects nothing)
        if "fan_noise" in interventions:
            fan_noise = clip("fan_noise", interventions["fan_noise"])
        else:
            fan_noise = clip(
                "fan_noise",
                55.0
                + 0.30 * (h("fan_noise", 1) - 55.0)
                + 0.90 * (h("motor_temp", 1) - 70.0)
                + 0.25 * (h("ambient_temp", 2) - 24.0)
                + noise("fan_noise", 0.70),
            )

        # 7. Binary failure node via logistic hazard of lagged motor_temp, vibration, bearing_wear
        logit = (
            -4.7
            + 0.38 * (h("motor_temp", 1) - 73.0)
            + 1.55 * (h("vibration", 2) - 3.0)
            + 0.32 * (h("bearing_wear", 5) - 22.0)
        )
        failure_prob = _sigmoid(logit)
        if "failure" in interventions:
            failure = float(np.clip(round(interventions["failure"]), 0, 1))
        elif deterministic:
            failure = float(failure_prob)
        else:
            failure = float(rng.binomial(1, failure_prob))

        values = {
            "ambient_temp": ambient_temp,
            "load": load,
            "coolant_flow": coolant_flow,
            "pressure": pressure,
            "power_draw": power_draw,
            "bearing_wear": bearing_wear,
            "vibration": vibration,
            "motor_temp": motor_temp,
            "fan_noise": fan_noise,
            "failure": failure,
        }
        return values, failure_prob

    def oracle_do(
        self,
        history_df: pd.DataFrame,
        interventions: Optional[Dict[str, float]] = None,
        horizon: int = 8,
        regime: str = "pre_shift",
        n_mc: int = 400,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Compute the true SCM failure probability & downstream trajectories under ``do(interventions)``.

        Uses Monte-Carlo forward simulation of the ground-truth SCM from the tail of ``history_df``.
        Failure probability over ``horizon`` is computed via Rao-Blackwellized survival:
        ``1 - prod_{h=1..H} (1 - p_{t+h})`` averaged across MC rollouts.
        """
        if len(history_df) < self.max_lag:
            raise ValueError(f"Need at least {self.max_lag} history rows, got {len(history_df)}")

        rng = np.random.default_rng(seed)
        tail = history_df.iloc[-self.max_lag :].reset_index(drop=True)
        interventions = interventions or {}

        any_fail_probs = np.zeros(n_mc, dtype=float)
        step_probs = np.zeros((n_mc, horizon), dtype=float)
        trajectories: Dict[str, np.ndarray] = {
            var: np.zeros((n_mc, horizon), dtype=float) for var in self.variables
        }

        # Pre-draw standard normal innovations for Common Random Numbers (CRN)
        cont_vars = [v for v in self.variables if v != "failure"]
        z_normals = rng.standard_normal((n_mc, horizon, len(cont_vars)))
        u_uniforms = rng.random((n_mc, horizon))

        for m in range(n_mc):
            buf: Dict[str, np.ndarray] = {}
            for var in self.variables:
                arr = np.zeros(self.max_lag + horizon, dtype=float)
                arr[: self.max_lag] = tail[var].to_numpy(dtype=float)
                buf[var] = arr

            survival = 1.0
            for h_idx in range(horizon):
                t_idx = self.max_lag + h_idx
                draws = {var: float(z_normals[m, h_idx, j]) for j, var in enumerate(cont_vars)}
                vals, p_fail = self.step_state(
                    buf,
                    t=t_idx,
                    rng=rng,
                    regime=regime,
                    interventions=interventions,
                    deterministic=False,
                    noise_draws=draws,
                )
                if "failure" not in interventions:
                    vals["failure"] = 1.0 if u_uniforms[m, h_idx] < p_fail else 0.0
                for var, v in vals.items():
                    buf[var][t_idx] = v
                    trajectories[var][m, h_idx] = v
                step_probs[m, h_idx] = p_fail
                survival *= 1.0 - p_fail
            any_fail_probs[m] = 1.0 - survival

        mean_trajectory = {
            var: trajectories[var].mean(axis=0) for var in self.variables
        }
        return {
            "failure_prob": float(any_fail_probs.mean()),
            "failure_prob_std": float(any_fail_probs.std(ddof=1)),
            "step_probs": step_probs.mean(axis=0),
            "final_means": {var: float(arr[-1]) for var, arr in mean_trajectory.items()},
            "trajectories": mean_trajectory,
        }

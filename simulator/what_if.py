"""What-if interventional simulator returning failure probabilities and downstream effects."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from inference.intervention import InterventionResult, estimate_do_effect
from inference.structural import StructuralCausalModel
from sim.metadata import VARIABLE_SPECS


@dataclass
class WhatIfResult:
    """Output of a single or multi-variable what-if intervention simulation."""

    variable: str
    baseline_value: float
    intervened_value: float
    requested_change: float
    mode: str
    actual_pct_change: float
    horizon: int
    baseline_failure_prob: float
    intervened_failure_prob: float
    abs_reduction: float
    rel_reduction: float
    baseline_step_probs: List[float]
    intervened_step_probs: List[float]
    downstream_effects: Dict[str, Dict[str, float]]
    baseline_trajectories: Dict[str, List[float]]
    intervened_trajectories: Dict[str, List[float]]

    @classmethod
    def from_intervention(
        cls,
        variable: str,
        baseline_value: float,
        intervened_value: float,
        requested_change: float,
        mode: str,
        res: InterventionResult,
    ) -> "WhatIfResult":
        pct = (
            100.0 * (intervened_value - baseline_value) / abs(baseline_value)
            if abs(baseline_value) > 1e-9
            else 0.0
        )
        return cls(
            variable=variable,
            baseline_value=baseline_value,
            intervened_value=intervened_value,
            requested_change=requested_change,
            mode=mode,
            actual_pct_change=float(pct),
            horizon=res.horizon,
            baseline_failure_prob=res.baseline_failure_prob,
            intervened_failure_prob=res.intervened_failure_prob,
            abs_reduction=res.risk_reduction_abs,
            rel_reduction=res.risk_reduction_rel,
            baseline_step_probs=res.baseline_step_probs,
            intervened_step_probs=res.intervened_step_probs,
            downstream_effects=res.downstream_effects,
            baseline_trajectories=res.baseline_trajectories,
            intervened_trajectories=res.intervened_trajectories,
        )


class WhatIfSimulator:
    """High-level what-if simulation engine backed by a fitted ``StructuralCausalModel``."""

    def __init__(self, scm_model: StructuralCausalModel) -> None:
        self.scm_model = scm_model

    def simulate(
        self,
        history_df: pd.DataFrame,
        variable: str,
        change: float,
        mode: str = "percent",
        horizon: int = 8,
        n_mc: int = 300,
        seed: int = 42,
    ) -> WhatIfResult:
        """Simulate ``do(variable = new_val)`` over ``horizon`` steps.

        Args:
            history_df: Recent history containing at least ``scm_model.max_lag`` rows.
            variable: Variable name to intervene on.
            change: Signed change (percentage if ``mode="percent"``, e.g. ``+15`` or ``-10``,
                or raw delta in variable units if ``mode="absolute"``).
            mode: ``"percent"`` or ``"absolute"`` (or ``"value"`` to set directly).
            horizon: Forward simulation steps.
        """
        if variable not in self.scm_model.variables:
            raise KeyError(f"Unknown variable '{variable}'.")

        baseline_val = float(history_df[variable].iloc[-1])
        lo, hi = (
            VARIABLE_SPECS[variable].bounds
            if variable in VARIABLE_SPECS
            else self.scm_model.bounds[variable]
        )

        if mode == "percent":
            raw_target = baseline_val * (1.0 + change / 100.0)
        elif mode == "absolute":
            raw_target = baseline_val + change
        elif mode == "value":
            raw_target = change
        else:
            raise ValueError(f"Unsupported mode '{mode}'; use 'percent', 'absolute', or 'value'.")

        intervened_val = float(np.clip(raw_target, lo, hi))
        res = estimate_do_effect(
            self.scm_model,
            history_df,
            interventions={variable: intervened_val},
            horizon=horizon,
            n_mc=n_mc,
            seed=seed,
        )
        return WhatIfResult.from_intervention(
            variable=variable,
            baseline_value=baseline_val,
            intervened_value=intervened_val,
            requested_change=change,
            mode=mode,
            res=res,
        )

    def simulate_multi(
        self,
        history_df: pd.DataFrame,
        interventions: Dict[str, float],
        horizon: int = 8,
        n_mc: int = 300,
        seed: int = 42,
    ) -> InterventionResult:
        """Simulate simultaneous interventions ``do(X1=x1, X2=x2, ...)``."""
        clamped: Dict[str, float] = {}
        for var, val in interventions.items():
            if var not in self.scm_model.variables:
                raise KeyError(f"Unknown variable '{var}'.")
            lo, hi = (
                VARIABLE_SPECS[var].bounds
                if var in VARIABLE_SPECS
                else self.scm_model.bounds[var]
            )
            clamped[var] = float(np.clip(val, lo, hi))
        return estimate_do_effect(
            self.scm_model,
            history_df,
            interventions=clamped,
            horizon=horizon,
            n_mc=n_mc,
            seed=seed,
        )

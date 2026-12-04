"""20-step-per-regime calibration and oracle coverage evaluation script."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from confidence.bootstrap import (
    DEFAULT_CALIBRATION_SCALE,
    estimate_intervention_ci,
    fit_bootstrap_scms,
)
from discovery.pcmci import run_pcmci
from inference.structural import StructuralCausalModel
from ingest.pipeline import impute_missing
from recommend.optimizer import recommend_interventions
from sim.generator import generate_dataset
from sim.metadata import SYSTEM_VARIABLES
from sim.scm import GroundTruthSCM


def _select_eval_steps(df: pd.DataFrame, start: int, end: int, demo_step: int, count: int = 20) -> List[int]:
    """Select ``count`` deterministic steps spanning overload and normal operating regions."""
    candidates = sorted(
        {
            int(demo_step),
            *[int(x) for x in np.linspace(start, end, count - 1, dtype=int)],
        }
    )
    # Trim or pad deterministically to exact count if linspace hit demo_step
    pool = [int(x) for x in range(start, end + 1, 15) if int(x) not in candidates]
    while len(candidates) < count and pool:
        candidates.append(pool.pop(0))
    return sorted(candidates[:count])


def evaluate_regime_calibration(
    df: pd.DataFrame,
    reg_df: pd.DataFrame,
    regime: str,
    steps: List[int],
    scm_gt: GroundTruthSCM,
    target_prob: float = 0.15,
    horizon: int = 8,
    n_boot: int = 16,
    n_mc: int = 250,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate baseline/intervened MAE, CI coverage, and recommender target attainment."""
    graph = run_pcmci(reg_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    scm_fit = StructuralCausalModel(max_lag=5, model_type="linear").fit(reg_df, graph)
    boot_models = fit_bootstrap_scms(
        reg_df,
        graph,
        model_type="linear",
        n_boot=n_boot,
        seed=seed,
    )

    base_errs: List[float] = []
    int_errs: List[float] = []
    base_strict = 0
    int_strict = 0
    base_gt5_hit = 0
    base_gt5_tot = 0
    int_gt5_hit = 0
    int_gt5_tot = 0
    point_in_ci = 0
    high_risk_tot = 0
    high_risk_met = 0
    confident_tot = 0
    confident_met = 0

    for step in steps:
        hist = df.iloc[step - 10 : step + 1]
        rec = recommend_interventions(
            reg_df,
            scm_fit,
            hist,
            graph,
            target_failure_prob=target_prob,
            horizon=horizon,
            n_boot=n_boot,
            n_mc=n_mc,
            seed=seed,
            boot_models=boot_models,
        )
        best = rec.best_option if rec.best_option is not None else rec.ranked_options[0]
        ci = estimate_intervention_ci(
            reg_df,
            graph,
            hist,
            interventions={best.variable: best.recommended_value},
            model_type="linear",
            horizon=horizon,
            n_boot=n_boot,
            n_mc=n_mc,
            seed=seed,
            boot_models=boot_models,
            point_scm=scm_fit,
        )

        o_base = float(
            scm_gt.oracle_do(hist, None, horizon=horizon, regime=regime, n_mc=400, seed=seed)["failure_prob"]
        )
        o_int = float(
            scm_gt.oracle_do(
                hist,
                {best.variable: best.recommended_value},
                horizon=horizon,
                regime=regime,
                n_mc=400,
                seed=seed,
            )["failure_prob"]
        )

        base_errs.append(abs(ci.point_baseline_prob - o_base))
        int_errs.append(abs(ci.point_intervened_prob - o_int))

        b_in = ci.baseline_ci[0] <= o_base <= ci.baseline_ci[1]
        i_in = ci.intervened_ci[0] <= o_int <= ci.intervened_ci[1]
        base_strict += int(b_in)
        int_strict += int(i_in)

        if o_base > 0.05:
            base_gt5_tot += 1
            base_gt5_hit += int(b_in)
        if o_int > 0.05:
            int_gt5_tot += 1
            int_gt5_hit += int(i_in)

        if (
            ci.baseline_ci[0] <= ci.point_baseline_prob <= ci.baseline_ci[1]
            and ci.intervened_ci[0] <= ci.point_intervened_prob <= ci.intervened_ci[1]
        ):
            point_in_ci += 1

        if o_base > target_prob:
            high_risk_tot += 1
            high_risk_met += int(o_int <= target_prob)
            if best.meets_target:
                confident_tot += 1
                confident_met += int(o_int <= target_prob)

    return {
        "regime": regime,
        "n_steps": len(steps),
        "mae_base": float(np.mean(base_errs)),
        "mae_int": float(np.mean(int_errs)),
        "base_strict": (base_strict, len(steps)),
        "int_strict": (int_strict, len(steps)),
        "base_gt5": (base_gt5_hit, base_gt5_tot),
        "int_gt5": (int_gt5_hit, int_gt5_tot),
        "point_in_ci": (point_in_ci, len(steps)),
        "high_risk": (high_risk_met, high_risk_tot),
        "confident": (confident_met, confident_tot),
    }


def format_report(results: List[Dict[str, object]], seed: int, scale: float) -> str:
    """Format the multi-regime calibration summary matching CausalTwin reporting."""
    lines = [
        f"=== Calibration & Coverage Report (eval seed={seed}, calibration_scale={scale:.1f} fitted on seed=999) ==="
    ]
    for r in results:
        b_hit, b_n = r["base_strict"]  # type: ignore[misc]
        i_hit, i_n = r["int_strict"]  # type: ignore[misc]
        b5_h, b5_t = r["base_gt5"]  # type: ignore[misc]
        i5_h, i5_t = r["int_gt5"]  # type: ignore[misc]
        p_h, p_n = r["point_in_ci"]  # type: ignore[misc]
        hr_h, hr_t = r["high_risk"]  # type: ignore[misc]
        c_h, c_t = r["confident"]  # type: ignore[misc]

        b5_pct = f"{100.0 * b5_h / max(1, b5_t):.1f}%"
        i5_pct = f"{100.0 * i5_h / max(1, i5_t):.1f}%"
        hr_pct = f"{100.0 * hr_h / max(1, hr_t):.1f}%"
        c_pct = f"{100.0 * c_h / max(1, c_t):.1f}%" if c_t > 0 else "n/a"

        lines.extend(
            [
                "",
                f"Regime: {r['regime']}",
                f"  MAE: baseline={r['mae_base']:.4f}, intervened={r['mae_int']:.4f}",
                f"  Coverage strict (all {b_n}): baseline={b_hit}/{b_n} ({100.0 * b_hit / b_n:.1f}%), intervened={i_hit}/{i_n} ({100.0 * i_hit / i_n:.1f}%)",
                f"  Coverage oracle > 5%:     baseline={b5_h}/{b5_t} ({b5_pct}), intervened={i5_h}/{i5_t} ({i5_pct})",
                f"  Point inside CI:          {p_h}/{p_n} ({100.0 * p_h / p_n:.1f}%)",
                f"  Recommender oracle<=0.15 (all steps with o_base>0.15): {hr_h}/{hr_t} ({hr_pct})",
                f"  Recommender oracle<=0.15 (when meets_target=True):    {c_h}/{c_t} ({c_pct})",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CausalTwin CI calibration across regimes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=16)
    parser.add_argument("--n-mc", type=int, default=250)
    parser.add_argument("--target-prob", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save the text report.")
    args = parser.parse_args()

    df_raw, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=args.seed)
    df, _, _ = impute_missing(df_raw, variables=SYSTEM_VARIABLES)
    scm_gt = GroundTruthSCM(shift_step=750)

    pre_df = df.iloc[:750].reset_index(drop=True)
    post_df = df.iloc[750:].reset_index(drop=True)

    pre_steps = _select_eval_steps(df, 120, 720, demo_step=498, count=20)
    post_steps = _select_eval_steps(df, 870, 1470, demo_step=1302, count=20)

    res_pre = evaluate_regime_calibration(
        df,
        pre_df,
        "pre_shift",
        pre_steps,
        scm_gt,
        target_prob=args.target_prob,
        horizon=args.horizon,
        n_boot=args.n_boot,
        n_mc=args.n_mc,
        seed=args.seed,
    )
    res_post = evaluate_regime_calibration(
        df,
        post_df,
        "post_shift",
        post_steps,
        scm_gt,
        target_prob=args.target_prob,
        horizon=args.horizon,
        n_boot=args.n_boot,
        n_mc=args.n_mc,
        seed=args.seed,
    )

    report = format_report([res_pre, res_post], seed=args.seed, scale=DEFAULT_CALIBRATION_SCALE)
    print(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Sanity check script verifying all CausalTwin claims against the ground-truth oracle."""

import numpy as np
import pandas as pd

from discovery.pcmci import run_pcmci
from inference.intervention import check_backdoor_adjustment
from inference.structural import StructuralCausalModel
from ingest.pipeline import impute_missing
from recommend.optimizer import recommend_interventions
from sim.generator import DEFAULT_EPISODES, generate_dataset
from sim.metadata import SYSTEM_VARIABLES, VARIABLE_SPECS
from sim.scm import GroundTruthSCM


def main(seed: int = 42, horizon: int = 8, n_mc: int = 400) -> None:
    df_raw, events_df, _ = generate_dataset(n_steps=1500, shift_step=750, seed=seed)
    df, _, _ = impute_missing(df_raw, variables=SYSTEM_VARIABLES)
    scm_gt = GroundTruthSCM(shift_step=750)

    pre_df = df.iloc[:750].reset_index(drop=True)
    post_df = df.iloc[750:].reset_index(drop=True)

    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    post_step = int(DEFAULT_EPISODES["failure_episode_post_shift"]["demo_step"])
    pre_hist = df.iloc[pre_step - 10 : pre_step + 1]
    post_hist = df.iloc[post_step - 10 : post_step + 1]

    print("=== CausalTwin Oracle Sanity Check (seed=42, horizon=8, n_mc=400) ===")

    # (a) corr(fan_noise, failure) in observational data
    print("\n(a) Observational corr(fan_noise, failure):")
    for label, frame in [("full (0..1499)", df), ("pre_shift (0..749)", pre_df), ("post_shift (750..1499)", post_df)]:
        c0 = float(frame["fan_noise"].corr(frame["failure"]))
        c1 = float(frame["fan_noise"].shift(1).corr(frame["failure"]))
        c_mt = float(frame["fan_noise"].corr(frame["motor_temp"]))
        print(f"  {label:24s}: corr(fan_noise[t], failure[t])={c0:+.4f}, corr(fan_noise[t-1], failure[t])={c1:+.4f}, corr(fan_noise, motor_temp)={c_mt:+.4f}")

    # (b) Oracle failure prob under baseline, do(fan_noise low), do(fan_noise high)
    print("\n(b) Oracle failure probability under do(fan_noise):")
    for reg, hist in [("pre_shift (step 498)", pre_hist), ("post_shift (step 1302)", post_hist)]:
        reg_key = "pre_shift" if "pre_shift" in reg else "post_shift"
        b = scm_gt.oracle_do(hist, None, horizon=horizon, regime=reg_key, n_mc=n_mc, seed=seed)["failure_prob"]
        f_lo = scm_gt.oracle_do(hist, {"fan_noise": 35.0}, horizon=horizon, regime=reg_key, n_mc=n_mc, seed=seed)["failure_prob"]
        f_hi = scm_gt.oracle_do(hist, {"fan_noise": 85.0}, horizon=horizon, regime=reg_key, n_mc=n_mc, seed=seed)["failure_prob"]
        print(f"  {reg:24s}: baseline={b:.4f}, do(fan_noise=35)={f_lo:.4f}, do(fan_noise=85)={f_hi:.4f}")

    # (c) Oracle failure prob under baseline, do(coolant_flow +20%), do(load -20%)
    print("\n(c) Oracle failure probability under do(coolant_flow +20%) and do(load -20%):")
    for reg, hist in [("pre_shift (step 498)", pre_hist), ("post_shift (step 1302)", post_hist)]:
        reg_key = "pre_shift" if "pre_shift" in reg else "post_shift"
        cf_val = float(np.clip(hist["coolant_flow"].iloc[-1] * 1.20, *VARIABLE_SPECS["coolant_flow"].bounds))
        ld_val = float(np.clip(hist["load"].iloc[-1] * 0.80, *VARIABLE_SPECS["load"].bounds))
        b = scm_gt.oracle_do(hist, None, horizon=horizon, regime=reg_key, n_mc=n_mc, seed=seed)["failure_prob"]
        cf_p = scm_gt.oracle_do(hist, {"coolant_flow": cf_val}, horizon=horizon, regime=reg_key, n_mc=n_mc, seed=seed)["failure_prob"]
        ld_p = scm_gt.oracle_do(hist, {"load": ld_val}, horizon=horizon, regime=reg_key, n_mc=n_mc, seed=seed)["failure_prob"]
        print(f"  {reg:24s}: baseline={b:.4f}, do(coolant_flow={cf_val:.2f} [+20%])={cf_p:.4f}, do(load={ld_val:.2f} [-20%])={ld_p:.4f}")

    # (d) Graph-based backdoor-adjusted estimate vs naive and true SCM coefficient for motor_temp[t] ~ coolant_flow[t-1]
    print("\n(d) Graph-based backdoor adjustment for coolant_flow[t-1] -> motor_temp[t]:")
    regime_graphs = {}
    for reg_name, frame, true_w in [("pre_shift", pre_df, -0.800), ("post_shift", post_df, 0.000)]:
        g = run_pcmci(frame, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
        regime_graphs[reg_name] = g
        bd = check_backdoor_adjustment(frame, g, treatment="coolant_flow", outcome="motor_temp", lag=1)
        print(
            f"  {reg_name:10s}: naive={bd.naive_coef:+.4f}, "
            f"backdoor_adjusted={bd.adjusted_coef:+.4f}, "
            f"true_SCM={true_w:+.4f}, "
            f"confounded={bd.confounded}, backdoor_set={bd.backdoor_set}"
        )

    # (e) Best intervention before vs after regime shift + oracle failure prob
    print("\n(e) Best intervention before vs after regime shift:")
    for reg_name, frame, hist in [
        ("pre_shift", pre_df, pre_hist),
        ("post_shift", post_df, post_hist),
    ]:
        g = regime_graphs[reg_name]
        scm_fit = StructuralCausalModel(max_lag=5, model_type="linear").fit(frame, g)
        rec = recommend_interventions(
            frame, scm_fit, hist, g, target_failure_prob=0.15, horizon=horizon, seed=seed
        )
        best = rec.best_option
        assert best is not None
        oracle_base = scm_gt.oracle_do(hist, None, horizon=horizon, regime=reg_name, n_mc=n_mc, seed=seed)["failure_prob"]
        oracle_best = scm_gt.oracle_do(
            hist,
            {best.variable: best.recommended_value},
            horizon=horizon,
            regime=reg_name,
            n_mc=n_mc,
            seed=seed,
        )["failure_prob"]
        print(
            f"  {reg_name:10s}: best={best.variable} ({best.relative_change_pct:+.1f}%, {best.baseline_value:.2f} -> {best.recommended_value:.2f}), "
            f"est_prob={best.baseline_failure_prob:.4f} -> {best.predicted_failure_prob:.4f} "
            f"(90% CI {best.ci_low:.4f} to {best.ci_high:.4f}), "
            f"oracle_prob={oracle_base:.4f} -> {oracle_best:.4f} "
            f"(corr_baseline_pick={rec.correlation_baseline.recommended_variable})"
        )

    # (f) Number of failures in dataset and in each labeled demo episode
    print("\n(f) Failure counts in dataset and labeled episodes:")
    print(f"  total_rows={len(df)}, total_failures={int(df['failure'].sum())}")
    for ep_label, grp in df.groupby("episode", sort=False):
        print(
            f"  episode={ep_label:28s}: rows={len(grp):4d}, "
            f"failures={int(grp['failure'].sum()):3d}, "
            f"mean_true_prob={grp['true_failure_prob'].mean():.4f}, "
            f"max_true_prob={grp['true_failure_prob'].max():.4f}"
        )


if __name__ == "__main__":
    main()

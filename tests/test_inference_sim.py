"""Milestone 4 tests for structural inference, do() rollouts, backdoor checks, and simulator."""

from discovery.pcmci import run_pcmci
from inference.comparison import compare_correlation_vs_causal
from inference.intervention import check_backdoor_adjustment, estimate_do_effect
from inference.structural import StructuralCausalModel
from ingest.pipeline import impute_missing
from sim.generator import DEFAULT_EPISODES, generate_dataset
from sim.metadata import SYSTEM_VARIABLES
from sim.scm import GroundTruthSCM
from simulator.what_if import WhatIfSimulator


def _prepare_regimes():
    df, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    clean_df, _, _ = impute_missing(df, variables=SYSTEM_VARIABLES)
    pre_df = clean_df.iloc[:750].reset_index(drop=True)
    post_df = clean_df.iloc[750:].reset_index(drop=True)
    pre_graph = run_pcmci(pre_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    post_graph = run_pcmci(post_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    return clean_df, pre_df, post_df, pre_graph, post_graph


def test_structural_models_linear_and_gbr_and_what_if_vs_oracle() -> None:
    clean_df, pre_df, post_df, pre_graph, post_graph = _prepare_regimes()
    gt = GroundTruthSCM(shift_step=750)

    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    post_step = int(DEFAULT_EPISODES["failure_episode_post_shift"]["demo_step"])
    pre_hist = clean_df.iloc[pre_step - 10 : pre_step + 1]
    post_hist = clean_df.iloc[post_step - 10 : post_step + 1]

    for model_type in ("linear", "gbr"):
        scm_pre = StructuralCausalModel(max_lag=5, model_type=model_type).fit(pre_df, pre_graph)
        sim_pre = WhatIfSimulator(scm_pre)

        res_cool = sim_pre.simulate(pre_hist, "coolant_flow", 20.0, mode="percent", horizon=8, n_mc=300, seed=42)
        res_fan = sim_pre.simulate(pre_hist, "fan_noise", -30.0, mode="percent", horizon=8, n_mc=300, seed=42)
        oracle_cool = gt.oracle_do(pre_hist, {"coolant_flow": res_cool.intervened_value}, horizon=8, regime="pre_shift", n_mc=300, seed=42)

        assert res_cool.abs_reduction > 0.25
        if model_type == "linear":
            assert abs(res_cool.intervened_failure_prob - oracle_cool["failure_prob"]) < 0.15
        assert res_cool.downstream_effects["motor_temp"]["delta"] < -2.0
        assert abs(res_fan.abs_reduction) < 1e-6

        scm_post = StructuralCausalModel(max_lag=5, model_type=model_type).fit(post_df, post_graph)
        sim_post = WhatIfSimulator(scm_post)

        res_cool_post = sim_post.simulate(post_hist, "coolant_flow", 20.0, mode="percent", horizon=8, n_mc=300, seed=42)
        res_load_post = sim_post.simulate(post_hist, "load", -25.0, mode="percent", horizon=8, n_mc=300, seed=42)
        oracle_load = gt.oracle_do(post_hist, {"load": res_load_post.intervened_value}, horizon=8, regime="post_shift", n_mc=300, seed=42)

        assert res_cool_post.abs_reduction <= 0.05  # Post-shift coolant fouling (negligible vs load)
        assert res_load_post.abs_reduction > 0.30
        if model_type == "linear":
            assert abs(res_load_post.intervened_failure_prob - oracle_load["failure_prob"]) < 0.10
        assert res_load_post.downstream_effects["vibration"]["delta"] < -0.5


def test_absolute_and_multi_variable_interventions() -> None:
    clean_df, pre_df, _, pre_graph, _ = _prepare_regimes()
    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    pre_hist = clean_df.iloc[pre_step - 10 : pre_step + 1]

    scm_pre = StructuralCausalModel(max_lag=5, model_type="linear").fit(pre_df, pre_graph)
    sim_pre = WhatIfSimulator(scm_pre)

    abs_res = sim_pre.simulate(pre_hist, "coolant_flow", 10.0, mode="absolute", horizon=8, n_mc=250, seed=42)
    assert abs(abs_res.intervened_value - (abs_res.baseline_value + 10.0)) < 1e-6
    assert abs_res.abs_reduction > 0.25

    multi_res = sim_pre.simulate_multi(
        pre_hist,
        {"coolant_flow": abs_res.baseline_value + 10.0, "load": 55.0},
        horizon=8,
        n_mc=250,
        seed=42,
    )
    assert multi_res.intervened_failure_prob <= abs_res.intervened_failure_prob + 0.02


def test_backdoor_adjustment_detects_ambient_confounding() -> None:
    _, pre_df, _, pre_graph, _ = _prepare_regimes()
    bd = check_backdoor_adjustment(pre_df, pre_graph, treatment="coolant_flow", outcome="motor_temp", lag=1)

    assert bd.confounded is True
    assert bd.sign_flipped is True
    assert bd.naive_coef > -0.10
    assert abs(bd.adjusted_coef - (-0.80)) < 0.12
    assert any("ambient_temp" in s for s in bd.backdoor_set)


def test_correlation_vs_causal_comparison_flags_spurious_fan_noise() -> None:
    clean_df, pre_df, post_df, pre_graph, post_graph = _prepare_regimes()
    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    post_step = int(DEFAULT_EPISODES["failure_episode_post_shift"]["demo_step"])
    pre_hist = clean_df.iloc[pre_step - 10 : pre_step + 1]
    post_hist = clean_df.iloc[post_step - 10 : post_step + 1]

    scm_pre = StructuralCausalModel(max_lag=5, model_type="linear").fit(pre_df, pre_graph)
    comp_pre = compare_correlation_vs_causal(pre_df, scm_pre, pre_hist, pre_graph, horizon=8)
    fan_pre = comp_pre[comp_pre["variable"] == "fan_noise"].iloc[0]
    cool_pre = comp_pre[comp_pre["variable"] == "coolant_flow"].iloc[0]

    assert fan_pre["status_flag"] == "spurious_symptom"
    assert fan_pre["causal_risk_reduction"] < 0.01
    assert fan_pre["correlation_rank"] < cool_pre["correlation_rank"]  # Correlation ranks fan_noise higher than coolant_flow!
    assert cool_pre["causal_rank"] == 1
    assert bool(cool_pre["confounded_flag"]) is True

    scm_post = StructuralCausalModel(max_lag=5, model_type="linear").fit(post_df, post_graph)
    comp_post = compare_correlation_vs_causal(post_df, scm_post, post_hist, post_graph, horizon=8)
    load_post = comp_post[comp_post["variable"] == "load"].iloc[0]
    cool_post = comp_post[comp_post["variable"] == "coolant_flow"].iloc[0]

    assert load_post["causal_rank"] == 1
    assert cool_post["status_flag"] == "negligible"

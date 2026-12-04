"""Milestone 5 tests for recommendation engine, bootstrap CIs, and plain-language explanation."""

import time

from confidence.bootstrap import bootstrap_edge_stability, estimate_intervention_ci
from confidence.explainer import generate_explanation
from discovery.pcmci import run_pcmci
from inference.intervention import check_backdoor_adjustment
from inference.structural import StructuralCausalModel
from ingest.pipeline import impute_missing
from recommend.optimizer import recommend_interventions
from sim.generator import DEFAULT_EPISODES, generate_dataset
from sim.metadata import SYSTEM_VARIABLES


def _prepare_regimes():
    df, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    clean_df, _, _ = impute_missing(df, variables=SYSTEM_VARIABLES)
    pre_df = clean_df.iloc[:750].reset_index(drop=True)
    post_df = clean_df.iloc[750:].reset_index(drop=True)
    pre_graph = run_pcmci(pre_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    post_graph = run_pcmci(post_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    return clean_df, pre_df, post_df, pre_graph, post_graph


def test_recommender_switches_across_regime_shift_and_beats_correlation_baseline() -> None:
    clean_df, pre_df, post_df, pre_graph, post_graph = _prepare_regimes()
    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    post_step = int(DEFAULT_EPISODES["failure_episode_post_shift"]["demo_step"])
    pre_hist = clean_df.iloc[pre_step - 10 : pre_step + 1]
    post_hist = clean_df.iloc[post_step - 10 : post_step + 1]

    scm_pre = StructuralCausalModel(max_lag=5, model_type="linear").fit(pre_df, pre_graph)
    rec_pre = recommend_interventions(
        pre_df, scm_pre, pre_hist, pre_graph, target_failure_prob=0.15, horizon=8, seed=42
    )

    assert rec_pre.best_option is not None
    assert rec_pre.best_option.variable == "coolant_flow"
    assert rec_pre.best_option.direction == "increase"
    assert rec_pre.best_option.meets_target is True
    assert rec_pre.best_option.ci_low <= rec_pre.best_option.predicted_failure_prob <= rec_pre.best_option.ci_high
    assert rec_pre.best_option.ci_high <= 0.15
    assert rec_pre.best_option.predicted_failure_prob <= 0.15
    assert "90% CI" in rec_pre.headline_summary
    assert any(o.variable == "fan_noise" and o.negligible for o in rec_pre.ranked_options)
    # Correlation baseline recommends the wrong variable (fan_noise) with ~0 actual reduction
    assert rec_pre.correlation_baseline.recommended_variable == "fan_noise"
    assert rec_pre.correlation_baseline.is_wrong_intervention is True
    assert rec_pre.correlation_baseline.actual_causal_reduction_abs < 0.01

    scm_post = StructuralCausalModel(max_lag=5, model_type="linear").fit(post_df, post_graph)
    rec_post = recommend_interventions(
        post_df, scm_post, post_hist, post_graph, target_failure_prob=0.15, horizon=8, seed=42
    )

    assert rec_post.best_option is not None
    assert rec_post.best_option.variable == "load"
    assert rec_post.best_option.direction == "decrease"
    assert rec_post.best_option.ci_low <= rec_post.best_option.predicted_failure_prob <= rec_post.best_option.ci_high
    assert rec_post.best_option.predicted_failure_prob <= 0.15
    assert "90% CI" in rec_post.headline_summary
    if not rec_post.best_option.meets_target:
        assert "limited by the allowed range" in rec_post.headline_summary.lower()
        assert rec_post.best_option.status == "limited_by_allowed_range"
    assert "fan_noise" in {o.variable for o in rec_post.negligible_options}
    cool_post_opt = [o for o in rec_post.ranked_options if o.variable == "coolant_flow"][0]
    assert cool_post_opt.meets_target is False
    assert cool_post_opt.risk_reduction_abs < 0.10
    assert rec_post.correlation_baseline.recommended_variable == "fan_noise"
    assert rec_post.correlation_baseline.is_wrong_intervention is True


def test_bootstrap_edge_stability_and_disk_cache(tmp_path) -> None:
    _, pre_df, _, _, _ = _prepare_regimes()

    t0 = time.perf_counter()
    boot1 = bootstrap_edge_stability(
        pre_df, variables=SYSTEM_VARIABLES, n_boot=10, block_size=45, max_lag=5, alpha=0.01, cache_dir=tmp_path
    )
    dt1 = time.perf_counter() - t0

    t1 = time.perf_counter()
    boot2 = bootstrap_edge_stability(
        pre_df, variables=SYSTEM_VARIABLES, n_boot=10, block_size=45, max_lag=5, alpha=0.01, cache_dir=tmp_path
    )
    dt2 = time.perf_counter() - t1

    assert len(boot1) > 0
    cool_edge = boot1[(boot1["source"] == "coolant_flow") & (boot1["target"] == "motor_temp")].iloc[0]
    assert cool_edge["bootstrap_freq"] >= 0.80
    assert cool_edge["mean_strength"] < -0.50
    assert dt2 < dt1
    assert dt2 < 0.1
    assert len(boot1) == len(boot2)


def test_intervention_ci_and_plain_language_explainer(tmp_path) -> None:
    clean_df, pre_df, _, pre_graph, _ = _prepare_regimes()
    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    pre_hist = clean_df.iloc[pre_step - 10 : pre_step + 1]

    scm_pre = StructuralCausalModel(max_lag=5, model_type="linear").fit(pre_df, pre_graph)
    rec_pre = recommend_interventions(
        pre_df, scm_pre, pre_hist, pre_graph, target_failure_prob=0.15, horizon=8, seed=42
    )
    assert rec_pre.best_option is not None

    ci = estimate_intervention_ci(
        pre_df,
        pre_graph,
        pre_hist,
        interventions={rec_pre.best_option.variable: rec_pre.best_option.recommended_value},
        model_type="linear",
        horizon=8,
        n_boot=16,
        n_mc=250,
        seed=42,
    )
    assert ci.baseline_ci[0] <= ci.point_baseline_prob <= ci.baseline_ci[1]
    assert ci.intervened_ci[0] <= ci.point_intervened_prob <= ci.intervened_ci[1]
    assert ci.reduction_ci[0] <= ci.point_reduction_abs <= ci.reduction_ci[1]
    assert ci.reduction_ci[0] > 0.15
    assert ci.reduction_ci[1] >= ci.reduction_ci[0]

    boot_df = bootstrap_edge_stability(
        pre_df, variables=SYSTEM_VARIABLES, n_boot=8, block_size=45, cache_dir=tmp_path
    )
    bd_cool = check_backdoor_adjustment(pre_df, pre_graph, "coolant_flow", "motor_temp", lag=1)
    explanation = generate_explanation(
        recommendation=rec_pre,
        graph=pre_graph,
        backdoor_checks=[bd_cool],
        bootstrap_edges_df=boot_df,
        intervention_ci=ci,
        history_df=pre_hist,
        regime_label="Pre-Shift (Active Cooling)",
    )

    assert "coolant_flow" in explanation.headline
    assert "fan_noise" in explanation.headline
    assert any("ambient_temp" in p for p in explanation.confounder_points)
    assert any("CI:" in p for p in explanation.uncertainty_points)
    assert "Causal Evidence" in explanation.full_markdown

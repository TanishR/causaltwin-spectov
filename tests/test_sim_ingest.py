"""Milestone 1 tests for ground-truth SCM, synthetic data generator, and ingestion."""

import numpy as np
import pandas as pd

from ingest.pipeline import build_lagged_features, load_and_prepare
from sim.generator import DEFAULT_EPISODES, generate_dataset, save_dataset
from sim.metadata import CONTROLLABLE_VARIABLES, SYSTEM_VARIABLES, is_controllable
from sim.scm import GroundTruthSCM


def test_metadata_variables_and_controllability() -> None:
    assert len(SYSTEM_VARIABLES) == 10
    assert set(CONTROLLABLE_VARIABLES) == {"load", "coolant_flow", "fan_noise"}
    assert is_controllable("fan_noise") is True
    assert is_controllable("coolant_flow") is True
    assert is_controllable("load") is True
    assert is_controllable("ambient_temp") is False
    assert is_controllable("failure") is False


def test_scm_edges_lags_and_regime_shift() -> None:
    scm = GroundTruthSCM(shift_step=750)
    pre_edges = scm.get_true_edges("pre_shift")
    post_edges = scm.get_true_edges("post_shift")

    lags = {e.lag for e in pre_edges}
    assert lags == {1, 2, 3, 4, 5}

    # fan_noise is a pure sink (zero outgoing edges)
    assert all(e.source != "fan_noise" for e in pre_edges)
    assert all(e.source != "fan_noise" for e in post_edges)

    pre_map = {(e.source, e.target, e.lag): e.weight for e in pre_edges}
    post_map = {(e.source, e.target, e.lag): e.weight for e in post_edges}

    assert ("coolant_flow", "motor_temp", 1) in pre_map
    assert ("coolant_flow", "motor_temp", 1) not in post_map
    assert ("load", "vibration", 1) not in pre_map
    assert ("load", "vibration", 1) in post_map


def test_reproducible_generation_and_episodes() -> None:
    df1, ev1, meta1 = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    df2, ev2, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)

    pd.testing.assert_frame_equal(df1, df2)
    pd.testing.assert_frame_equal(ev1, ev2)
    assert len(df1) == 1500
    assert set(ev1["event_type"].unique()) == {"alarm", "maintenance"}
    assert meta1["shift_step"] == 750

    # Failure episodes reach elevated true failure probability
    for ep_name, ep_cfg in DEFAULT_EPISODES.items():
        ep_df = df1[df1["episode"] == ep_name]
        assert len(ep_df) > 10
        assert ep_df["true_failure_prob"].max() > 0.50
        assert int(ep_cfg["demo_step"]) in ep_df["step"].to_numpy()


def test_oracle_do_interventions_and_spurious_trap() -> None:
    scm = GroundTruthSCM(shift_step=750)
    df, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    df_clean = df.ffill().bfill()

    # Pre-shift episode: coolant_flow works, fan_noise does nothing
    pre_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
    pre_hist = df_clean.iloc[pre_step - 10 : pre_step + 1]

    base_pre = scm.oracle_do(pre_hist, interventions=None, horizon=8, regime="pre_shift", n_mc=300, seed=7)
    cool_pre = scm.oracle_do(pre_hist, interventions={"coolant_flow": 68.0}, horizon=8, regime="pre_shift", n_mc=300, seed=7)
    fan_pre = scm.oracle_do(pre_hist, interventions={"fan_noise": 35.0}, horizon=8, regime="pre_shift", n_mc=300, seed=7)

    assert base_pre["failure_prob"] > 0.45
    assert cool_pre["failure_prob"] < base_pre["failure_prob"] - 0.25
    assert abs(fan_pre["failure_prob"] - base_pre["failure_prob"]) < 1e-6

    # Post-shift episode: coolant_flow no longer cools, load reduction works, fan_noise still zero
    post_step = int(DEFAULT_EPISODES["failure_episode_post_shift"]["demo_step"])
    post_hist = df_clean.iloc[post_step - 10 : post_step + 1]

    base_post = scm.oracle_do(post_hist, interventions=None, horizon=8, regime="post_shift", n_mc=300, seed=7)
    cool_post = scm.oracle_do(post_hist, interventions={"coolant_flow": 68.0}, horizon=8, regime="post_shift", n_mc=300, seed=7)
    load_post = scm.oracle_do(post_hist, interventions={"load": 48.0}, horizon=8, regime="post_shift", n_mc=300, seed=7)
    fan_post = scm.oracle_do(post_hist, interventions={"fan_noise": 35.0}, horizon=8, regime="post_shift", n_mc=300, seed=7)

    assert base_post["failure_prob"] > 0.45
    assert cool_post["failure_prob"] >= base_post["failure_prob"] - 0.05
    assert load_post["failure_prob"] < base_post["failure_prob"] - 0.25
    assert abs(fan_post["failure_prob"] - base_post["failure_prob"]) < 1e-6


def test_confounding_and_spurious_correlation_trap() -> None:
    df, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    pre_df = df.iloc[:750].dropna().reset_index(drop=True)

    # Spurious trap: fan_noise strongly correlates with lagged failure / motor_temp
    corr_fan_temp = pre_df["fan_noise"].corr(pre_df["motor_temp"])
    assert corr_fan_temp > 0.70

    # Confounding: ambient_temp makes naive corr(coolant_flow[t-1], motor_temp[t]) misleadingly positive/weak
    naive_corr = pre_df["coolant_flow"].shift(1).corr(pre_df["motor_temp"])
    assert naive_corr > -0.15  # True causal effect is negative (-0.80), but confounding hides/flips it!


def test_ingest_pipeline_and_lag_builder(tmp_path) -> None:
    ts_path, ev_path, _ = save_dataset(output_dir=tmp_path, n_steps=400, shift_step=200, seed=42)
    ingested = load_and_prepare(ts_path, ev_path)

    assert len(ingested.df) == 400
    assert sum(ingested.missing_before.values()) > 0
    assert sum(ingested.missing_after.values()) == 0
    for col in ("event_alarm", "event_maintenance", "steps_since_maintenance"):
        assert col in ingested.df.columns

    X, y = build_lagged_features(ingested.df, variables=SYSTEM_VARIABLES, max_lag=5, target="failure")
    assert X.shape == (400 - 5, 10 * 5)
    assert y is not None and len(y) == 400 - 5
    assert "motor_temp_lag1" in X.columns
    assert "bearing_wear_lag5" in X.columns

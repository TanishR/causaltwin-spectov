"""Milestone 3 tests for dynamic causal graph tracking, stability, drift, and diffs."""

import time

from dynamic.tracker import DynamicCausalTracker, diff_graphs
from ingest.pipeline import impute_missing
from sim.generator import generate_dataset
from sim.metadata import SYSTEM_VARIABLES


def _get_clean_data():
    df, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    clean_df, _, _ = impute_missing(df, variables=SYSTEM_VARIABLES)
    return clean_df


def test_dynamic_sliding_windows_and_regime_drift(tmp_path) -> None:
    df = _get_clean_data()
    tracker = DynamicCausalTracker(
        window_size=350,
        step_size=125,
        max_lag=5,
        alpha=0.01,
        drift_threshold=0.20,
    )
    report = tracker.fit(df, variables=SYSTEM_VARIABLES, cache_dir=tmp_path)

    assert len(report.snapshots) >= 10
    assert len(report.drift_steps) >= 1

    # Peak drift must occur in the regime-shift transition (around step 750)
    peak_snap = max(report.snapshots, key=lambda s: s.drift_score)
    assert peak_snap.drift_detected is True
    assert 500 <= peak_snap.start_step <= 800

    # Summary DataFrame & snapshot lookup
    summary_df = report.summary_dataframe()
    assert len(summary_df) == len(report.snapshots)
    pre_snap = report.snapshot_for_step(501)
    post_snap = report.snapshot_for_step(1302)
    assert ("coolant_flow", "motor_temp") in pre_snap.graph.summary_pairs()
    assert ("coolant_flow", "motor_temp") not in post_snap.graph.summary_pairs()
    assert ("load", "vibration") not in pre_snap.graph.summary_pairs()
    assert ("load", "vibration") in post_snap.graph.summary_pairs()


def test_graph_diff_and_edge_stability(tmp_path) -> None:
    df = _get_clean_data()
    tracker = DynamicCausalTracker(window_size=350, step_size=125, max_lag=5, alpha=0.01)
    report = tracker.fit(df, variables=SYSTEM_VARIABLES, cache_dir=tmp_path)

    early = report.get_version(1)
    late = report.get_version(len(report.snapshots) - 1)
    diff = diff_graphs(early.graph, late.graph, from_version=early.version, to_version=late.version)

    assert ("load", "vibration") in diff.added_edges
    assert ("coolant_flow", "motor_temp") in diff.removed_edges
    assert 0.0 < diff.jaccard_similarity < 1.0

    # Edge stability marks persistent vs transient regime-sensitive edges
    stab = report.edge_stability
    cool_row = stab[(stab["source"] == "coolant_flow") & (stab["target"] == "motor_temp")].iloc[0]
    load_vib_row = stab[(stab["source"] == "load") & (stab["target"] == "vibration")].iloc[0]
    fan_row = stab[(stab["source"] == "motor_temp") & (stab["target"] == "fan_noise")].iloc[0]

    assert bool(cool_row["transient"]) is True
    assert bool(load_vib_row["transient"]) is True
    assert fan_row["frequency"] == 1.0
    assert bool(fan_row["transient"]) is False


def test_disk_cache_speeds_up_reload(tmp_path) -> None:
    df = _get_clean_data()
    tracker = DynamicCausalTracker(window_size=350, step_size=125, max_lag=5, alpha=0.01)

    t0 = time.perf_counter()
    rep1 = tracker.fit(df, variables=SYSTEM_VARIABLES, cache_dir=tmp_path)
    first_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    rep2 = tracker.fit(df, variables=SYSTEM_VARIABLES, cache_dir=tmp_path)
    second_elapsed = time.perf_counter() - t1

    assert len(rep1.snapshots) == len(rep2.snapshots)
    assert rep1.snapshots[-1].graph.summary_pairs() == rep2.snapshots[-1].graph.summary_pairs()
    assert second_elapsed < first_elapsed
    assert second_elapsed < 0.25

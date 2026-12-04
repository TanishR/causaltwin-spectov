"""Milestone 2 tests for PCMCI discovery, Granger baseline, and ground-truth metrics."""

from discovery.granger import run_granger
from discovery.metrics import evaluate_discovery
from discovery.pcmci import run_pcmci
from ingest.pipeline import impute_missing
from sim.generator import generate_dataset
from sim.metadata import SYSTEM_VARIABLES
from sim.scm import GroundTruthSCM


def _get_clean_data():
    df, _, _ = generate_dataset(n_steps=1500, shift_step=750, seed=42)
    clean_df, _, _ = impute_missing(df, variables=SYSTEM_VARIABLES)
    return clean_df


def test_pcmci_pre_and_post_shift_accuracy() -> None:
    df = _get_clean_data()
    scm = GroundTruthSCM(shift_step=750)

    for regime, sl in [("pre_shift", slice(0, 750)), ("post_shift", slice(750, 1500))]:
        sub = df.iloc[sl].reset_index(drop=True)
        res = run_pcmci(sub, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
        metrics_sum = evaluate_discovery(res, scm.get_true_edges(regime), level="summary")
        metrics_lag = evaluate_discovery(res, scm.get_true_edges(regime), level="lagged")

        assert metrics_sum.f1 >= 0.78, f"{regime} summary F1 too low: {metrics_sum}"
        assert metrics_sum.precision >= 0.75
        assert metrics_sum.recall >= 0.75
        assert metrics_sum.shd <= 8
        assert metrics_lag.f1 >= 0.65


def test_pcmci_outperforms_granger_baseline() -> None:
    df = _get_clean_data()
    scm = GroundTruthSCM(shift_step=750)

    for regime, sl in [("pre_shift", slice(0, 750)), ("post_shift", slice(750, 1500))]:
        sub = df.iloc[sl].reset_index(drop=True)
        true_edges = scm.get_true_edges(regime)

        pcmci_res = run_pcmci(sub, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
        granger_res = run_granger(sub, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)

        m_pcmci = evaluate_discovery(pcmci_res, true_edges, level="summary")
        m_granger = evaluate_discovery(granger_res, true_edges, level="summary")

        assert m_pcmci.precision > m_granger.precision + 0.25
        assert m_pcmci.f1 > m_granger.f1 + 0.15
        assert m_pcmci.shd < m_granger.shd


def test_pcmci_detects_regime_shift_and_rejects_spurious_fan_noise() -> None:
    df = _get_clean_data()
    pre_res = run_pcmci(df.iloc[:750].reset_index(drop=True), variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    post_res = run_pcmci(df.iloc[750:].reset_index(drop=True), variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)

    pre_map = {(e.source, e.target, e.lag): e.strength for e in pre_res.edges}
    post_map = {(e.source, e.target, e.lag): e.strength for e in post_res.edges}

    # Pre-shift has active cooling edge; post-shift loses it and gains load -> vibration
    assert ("coolant_flow", "motor_temp", 1) in pre_map
    assert pre_map[("coolant_flow", "motor_temp", 1)] < -0.40
    assert ("coolant_flow", "motor_temp") not in post_res.summary_pairs()

    assert ("load", "vibration") not in pre_res.summary_pairs()
    assert ("load", "vibration", 1) in post_map
    assert post_map[("load", "vibration", 1)] > 0.25

    # Spurious trap: fan_noise must have no causal edges to motor_temp or failure
    assert ("fan_noise", "motor_temp") not in pre_res.summary_pairs()
    assert ("fan_noise", "failure") not in pre_res.summary_pairs()
    assert ("fan_noise", "motor_temp") not in post_res.summary_pairs()
    assert ("fan_noise", "failure") not in post_res.summary_pairs()


def test_graph_conversions_and_dataframe_export() -> None:
    df = _get_clean_data()
    res = run_pcmci(df.iloc[:750].reset_index(drop=True), variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)

    edge_df = res.to_dataframe()
    assert set(edge_df.columns) == {"source", "target", "lag", "strength", "p_value"}
    assert len(edge_df) == len(res.edges)

    g_sum = res.to_networkx(summary=True)
    assert set(g_sum.nodes()) == set(SYSTEM_VARIABLES)
    assert g_sum.number_of_edges() == len(res.summary_pairs())

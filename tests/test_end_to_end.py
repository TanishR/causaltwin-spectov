"""End-to-end pipeline and headless Streamlit AppTest verification."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from confidence.bootstrap import bootstrap_edge_stability, estimate_intervention_ci
from confidence.explainer import generate_explanation
from discovery.metrics import evaluate_discovery
from discovery.pcmci import run_pcmci
from dynamic.tracker import DynamicCausalTracker, diff_graphs
from inference.intervention import check_backdoor_adjustment
from inference.structural import StructuralCausalModel
from ingest.pipeline import load_and_prepare
from recommend.optimizer import recommend_interventions
from sim.generator import DEFAULT_EPISODES, save_dataset
from sim.metadata import SYSTEM_VARIABLES
from sim.scm import GroundTruthSCM


def test_full_end_to_end_pipeline(tmp_path: Path) -> None:
    # 1. Generate & ingest
    ts_path, ev_path, _ = save_dataset(output_dir=tmp_path, n_steps=1500, shift_step=750, seed=42)
    ingested = load_and_prepare(ts_path, ev_path)
    df = ingested.df
    assert len(df) == 1500

    # 2. Dynamic graph tracking & regime-shift detection
    tracker = DynamicCausalTracker(window_size=350, step_size=125, max_lag=5, alpha=0.01)
    dyn_report = tracker.fit(df, variables=SYSTEM_VARIABLES, cache_dir=tmp_path / "cache")
    assert len(dyn_report.drift_steps) >= 1

    early = dyn_report.get_version(1)
    late = dyn_report.get_version(len(dyn_report.snapshots) - 1)
    g_diff = diff_graphs(early.graph, late.graph, early.version, late.version)
    assert ("coolant_flow", "motor_temp") in g_diff.removed_edges
    assert ("load", "vibration") in g_diff.added_edges

    # 3. Pre-shift vs Post-shift recommendation + ground-truth validation + explanation
    gt = GroundTruthSCM(shift_step=750)
    for regime, sl, ep_name, expected_var in [
        ("pre_shift", slice(0, 750), "failure_episode_pre_shift", "coolant_flow"),
        ("post_shift", slice(750, 1500), "failure_episode_post_shift", "load"),
    ]:
        sub_df = df.iloc[sl].reset_index(drop=True)
        graph = run_pcmci(sub_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
        metrics = evaluate_discovery(graph, gt.get_true_edges(regime), level="summary")
        assert metrics.f1 >= 0.78

        scm = StructuralCausalModel(max_lag=5, model_type="linear").fit(sub_df, graph)
        step = int(DEFAULT_EPISODES[ep_name]["demo_step"])
        hist = df.iloc[step - 10 : step + 1]

        rec = recommend_interventions(
            sub_df, scm, hist, graph, target_failure_prob=0.15, horizon=8, seed=42
        )
        assert rec.best_option is not None
        assert rec.best_option.variable == expected_var
        assert rec.correlation_baseline.is_wrong_intervention is True

        boot = bootstrap_edge_stability(
            sub_df, variables=SYSTEM_VARIABLES, n_boot=6, block_size=45, cache_dir=tmp_path / "cache"
        )
        ci = estimate_intervention_ci(
            sub_df,
            graph,
            hist,
            interventions={rec.best_option.variable: rec.best_option.recommended_value},
            horizon=8,
            n_boot=6,
            n_mc=100,
            seed=42,
        )
        bd = check_backdoor_adjustment(sub_df, graph, "coolant_flow", "motor_temp", lag=1)
        expl = generate_explanation(rec, graph, [bd], boot, ci, hist, regime_label=regime)
        assert expected_var in expl.headline
        assert len(expl.full_markdown) > 100


def test_streamlit_dashboard_renders_without_error() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
    assert any("CausalTwin" in t.value for t in at.title)

    # Switch scenario to post-shift episode and verify clean re-render
    at.sidebar.selectbox[0].select("Post-Shift Mechanical/Thermal Overload (step 1302)").run()
    assert not at.exception
    msgs = [s.value for s in at.success] + [w.value for w in at.warning]
    assert any("load" in m for m in msgs)

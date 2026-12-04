"""CausalTwin interactive Streamlit dashboard (6-tab Causal Digital Twin)."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from confidence.bootstrap import bootstrap_edge_stability, estimate_intervention_ci
from confidence.explainer import generate_explanation
from discovery.granger import run_granger
from discovery.metrics import evaluate_discovery
from discovery.pcmci import CausalGraphResult, run_pcmci
from dynamic.tracker import DynamicCausalTracker, diff_graphs
from inference.comparison import compare_correlation_vs_causal
from inference.intervention import check_backdoor_adjustment
from inference.structural import StructuralCausalModel
from ingest.pipeline import IngestedDataset, load_and_prepare
from recommend.optimizer import recommend_interventions
from sim.generator import DEFAULT_EPISODES, save_dataset
from sim.metadata import CONTROLLABLE_VARIABLES, SYSTEM_VARIABLES, VARIABLE_SPECS, compute_code_fingerprint
from sim.scm import GroundTruthSCM
from simulator.what_if import WhatIfSimulator

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"

# Deterministic layered coordinates so graph evolution across time windows stays readable
NODE_LAYOUT: Dict[str, Tuple[float, float]] = {
    "ambient_temp": (0.0, 2.2),
    "load": (0.0, 0.2),
    "coolant_flow": (1.4, 2.4),
    "pressure": (1.4, 1.0),
    "power_draw": (2.8, 0.0),
    "bearing_wear": (2.7, 1.2),
    "vibration": (3.8, 1.5),
    "motor_temp": (3.8, 2.6),
    "fan_noise": (5.2, 2.9),
    "failure": (5.3, 1.6),
}


@st.cache_data(show_spinner="Loading & aligning sensor + event data...")
def load_cached_dataset(ts_path: str, ev_path: str, code_hash: str) -> IngestedDataset:
    if not Path(ts_path).exists():
        save_dataset(output_dir=DATA_DIR, n_steps=1500, shift_step=750, seed=42)
    return load_and_prepare(ts_path, ev_path)


@st.cache_resource(show_spinner="Running sliding-window causal discovery...")
def load_dynamic_report(
    _df: pd.DataFrame,
    code_hash: str,
    window_size: int = 350,
    step_size: int = 125,
    alpha: float = 0.01,
):
    tracker = DynamicCausalTracker(
        window_size=window_size,
        step_size=step_size,
        max_lag=5,
        alpha=alpha,
        drift_threshold=0.20,
    )
    return tracker.fit(_df, variables=SYSTEM_VARIABLES, cache_dir=CACHE_DIR)


@st.cache_resource(show_spinner="Fitting structural causal models...")
def fit_regime_models(_df: pd.DataFrame, regime: str, model_type: str, code_hash: str):
    if regime == "pre_shift":
        sub = _df.iloc[:750].reset_index(drop=True)
    else:
        sub = _df.iloc[750:].reset_index(drop=True)
    graph = run_pcmci(sub, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)
    scm = StructuralCausalModel(max_lag=5, model_type=model_type).fit(sub, graph)
    return sub, graph, scm


@st.cache_data(show_spinner="Computing bootstrap edge stability...")
def load_bootstrap_edges(_sub_df: pd.DataFrame, regime: str, code_hash: str, n_boot: int = 16):
    return bootstrap_edge_stability(
        _sub_df,
        variables=SYSTEM_VARIABLES,
        n_boot=n_boot,
        block_size=45,
        max_lag=5,
        alpha=0.01,
        seed=42,
        cache_dir=CACHE_DIR,
    )


@st.cache_data(show_spinner="Searching minimal causal interventions...")
def run_cached_recommendation(
    _sub_df: pd.DataFrame,
    _scm: StructuralCausalModel,
    _history_df: pd.DataFrame,
    _graph: CausalGraphResult,
    regime: str,
    model_type: str,
    step: int,
    target_prob: float,
    horizon: int,
    code_hash: str,
):
    return recommend_interventions(
        _sub_df,
        _scm,
        _history_df,
        _graph,
        target_failure_prob=target_prob,
        horizon=horizon,
        n_mc=250,
        seed=42,
    )


def _plot_causal_graph(
    graph: CausalGraphResult,
    title: str,
    highlight_edges: set = frozenset(),
) -> go.Figure:
    g_sum = graph.to_networkx(summary=True)
    fig = go.Figure()

    # Draw edges with color by sign (+ blue/teal, - orange/red) and highlight regime-changed edges
    for u, v, data in g_sum.edges(data=True):
        x0, y0 = NODE_LAYOUT.get(u, (0.0, 0.0))
        x1, y1 = NODE_LAYOUT.get(v, (1.0, 1.0))
        w = float(data["weight"])
        is_hl = (u, v) in highlight_edges
        color = "#f59e0b" if is_hl else ("#0284c7" if w >= 0 else "#dc2626")
        width = 4.0 if is_hl else max(1.5, min(4.5, abs(w) * 4.5))

        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color=color),
                hoverinfo="text",
                text=f"{u} -> {v} (lag {data['best_lag']}, r={w:+.3f}, p={data['p_value']:.2e})",
                showlegend=False,
            )
        )
        # Arrowhead annotation near target
        fig.add_annotation(
            x=x0 + 0.82 * (x1 - x0),
            y=y0 + 0.82 * (y1 - y0),
            ax=x0 + 0.65 * (x1 - x0),
            ay=y0 + 0.65 * (y1 - y0),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=max(1.5, width * 0.6),
            arrowcolor=color,
        )

    role_colors = {
        "controllable": "#10b981",
        "confounder": "#6366f1",
        "spurious_trap": "#f97316",
        "target": "#ef4444",
        "sensor": "#3b82f6",
        "state": "#8b5cf6",
    }

    node_x, node_y, node_text, node_color, node_hover = [], [], [], [], []
    for var in SYSTEM_VARIABLES:
        x, y = NODE_LAYOUT.get(var, (0.0, 0.0))
        spec = VARIABLE_SPECS[var]
        node_x.append(x)
        node_y.append(y)
        tag = " [CTL]" if spec.controllable else ""
        node_text.append(f"{var}{tag}")
        node_color.append(role_colors.get(spec.role, "#64748b"))
        node_hover.append(
            f"<b>{var}</b> ({spec.unit})<br>Role: {spec.role}<br>"
            f"Controllable: {spec.controllable}<br>{spec.description}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker=dict(size=28, color=node_color, line=dict(width=2, color="#ffffff")),
            text=node_text,
            textposition="top center",
            hovertext=node_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=title,
        height=480,
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.7, 6.0]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 3.5]),
        plot_bgcolor="rgba(248,250,252,0.7)",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="CausalTwin | Causal Digital Twin AI",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("CausalTwin — Causal Digital Twin AI")
    st.caption(
        "Separates correlation from interventional causality, tracks regime drift, simulates what-if do() interventions, and recommends the smallest fix."
    )

    code_hash = compute_code_fingerprint()
    ts_path = str(DATA_DIR / "timeseries.csv")
    ev_path = str(DATA_DIR / "events.csv")
    dataset = load_cached_dataset(ts_path, ev_path, code_hash=code_hash)
    df = dataset.df

    # Sidebar controls
    with st.sidebar:
        st.header("Twin Controls")
        scenario_choice = st.selectbox(
            "Demo Episode Scenario",
            options=[
                "Pre-Shift Thermal Overload (step 498)",
                "Post-Shift Mechanical/Thermal Overload (step 1302)",
                "Custom Time Step",
            ],
            index=0,
        )
        if scenario_choice.startswith("Pre-Shift"):
            active_regime = "pre_shift"
            selected_step = int(DEFAULT_EPISODES["failure_episode_pre_shift"]["demo_step"])
        elif scenario_choice.startswith("Post-Shift"):
            active_regime = "post_shift"
            selected_step = int(DEFAULT_EPISODES["failure_episode_post_shift"]["demo_step"])
        else:
            selected_step = int(st.slider("Select Decision Step", min_value=20, max_value=len(df) - 1, value=498))
            active_regime = "pre_shift" if selected_step < 750 else "post_shift"

        model_type = st.radio("Structural Equation Model", options=["linear", "gbr"], index=0, horizontal=True)
        horizon = int(st.slider("Prediction Horizon (steps)", min_value=3, max_value=14, value=8))
        target_prob = float(st.slider("Target Max Failure Risk (%)", min_value=5, max_value=35, value=15)) / 100.0

        st.divider()
        if st.button("Regenerate Synthetic Dataset (seed=42)"):
            save_dataset(output_dir=DATA_DIR, n_steps=1500, shift_step=750, seed=42)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    dyn_report = load_dynamic_report(df, code_hash=code_hash)
    sub_df, active_graph, active_scm = fit_regime_models(df, active_regime, model_type, code_hash=code_hash)
    history_df = df.iloc[max(0, selected_step - 12) : selected_step + 1].copy()
    simulator = WhatIfSimulator(active_scm)

    st.info(
        f"**Active Scenario**: Step `{selected_step}` | Regime `{active_regime}` | "
        f"Structural Model `{model_type}` | Horizon `{horizon}` steps | Target Risk `<= {target_prob*100:.0f}%`"
    )

    tabs = st.tabs(
        [
            "1. Data & Events",
            "2. Dynamic Causal Graph",
            "3. What-If Simulator",
            "4. Recommendations",
            "5. Explanation & Confidence",
            "6. Validation vs Ground Truth",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: DATA & EVENTS
    # ------------------------------------------------------------------
    with tabs[0]:
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Aligned Steps", len(df))
        col_m2.metric("Missing Imputed", sum(dataset.missing_before.values()))
        col_m3.metric("Failure Events", int(df["failure"].sum()))
        col_m4.metric("Discrete Events", len(dataset.events))

        plot_vars = st.multiselect(
            "Sensor Variables to Plot",
            options=[v for v in SYSTEM_VARIABLES if v != "failure"],
            default=["motor_temp", "vibration", "coolant_flow", "load", "fan_noise"],
        )
        if plot_vars:
            fig_ts = px.line(
                df,
                x="step",
                y=plot_vars,
                title="System Time Series with Regime Shift (step 750) & Failure Episodes",
            )
            fig_ts.add_vline(x=750, line_dash="dash", line_color="red", annotation_text="Regime Shift (750)")
            fig_ts.add_vrect(x0=490, x1=514, fillcolor="orange", opacity=0.15, line_width=0, annotation_text="Pre-shift Episode")
            fig_ts.add_vrect(x0=1290, x1=1314, fillcolor="purple", opacity=0.15, line_width=0, annotation_text="Post-shift Episode")
            fig_ts.add_vline(x=selected_step, line_dash="dot", line_color="black", annotation_text=f"Decision Step ({selected_step})")
            st.plotly_chart(fig_ts, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Variable Specifications & Controllability")
            spec_rows = [
                {
                    "variable": s.name,
                    "unit": s.unit,
                    "controllable": s.controllable,
                    "role": s.role,
                    "bounds": f"{s.bounds[0]}..{s.bounds[1]}",
                }
                for s in VARIABLE_SPECS.values()
            ]
            st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)
        with c2:
            st.subheader("Recent Discrete Events (Alarms & Maintenance)")
            st.dataframe(dataset.events.tail(25), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: DYNAMIC CAUSAL GRAPH
    # ------------------------------------------------------------------
    with tabs[1]:
        n_versions = len(dyn_report.snapshots)
        ver_idx = st.slider(
            "Time Window Version (drag to see graph evolution across regime shift at step 750)",
            min_value=0,
            max_value=n_versions - 1,
            value=1 if active_regime == "pre_shift" else n_versions - 1,
        )
        snap = dyn_report.get_version(ver_idx)

        c_g1, c_g2 = st.columns([2, 1])
        with c_g1:
            hl_edges = set()
            if ver_idx > 0:
                prev_diff = diff_graphs(dyn_report.get_version(ver_idx - 1).graph, snap.graph, ver_idx - 1, ver_idx)
                hl_edges = set(prev_diff.added_edges)
            st.plotly_chart(
                _plot_causal_graph(
                    snap.graph,
                    title=f"Version {snap.version}: Steps {snap.start_step}..{snap.end_step} | Drift Score={snap.drift_score:.3f}"
                    + (" [DRIFT DETECTED]" if snap.drift_detected else ""),
                    highlight_edges=hl_edges,
                ),
                width="stretch",
            )
        with c_g2:
            st.subheader("Regime Drift Timeline")
            sum_df = dyn_report.summary_dataframe()
            fig_drift = px.line(sum_df, x="end_step", y=["structural_drift", "drift_score"], markers=True)
            fig_drift.add_hline(y=0.20, line_dash="dash", line_color="red", annotation_text="Drift Threshold")
            fig_drift.update_layout(height=250, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_drift, width="stretch")
            st.dataframe(snap.graph.to_dataframe().head(12), width="stretch", hide_index=True)

        st.subheader("Version Diff & Edge Stability Across Windows")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            v_from = st.selectbox("Compare From Version", options=list(range(n_versions)), index=1)
        with d_col2:
            v_to = st.selectbox("Compare To Version", options=list(range(n_versions)), index=n_versions - 1)
        g_diff = diff_graphs(dyn_report.get_version(v_from).graph, dyn_report.get_version(v_to).graph, v_from, v_to)
        st.write(
            f"**Jaccard Similarity**: `{g_diff.jaccard_similarity:.3f}` | "
            f"**Added**: `{g_diff.added_edges}` | **Removed**: `{g_diff.removed_edges}`"
        )
        st.dataframe(dyn_report.edge_stability, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: WHAT-IF SIMULATOR
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Interactive Interventional do(X = x) Simulator")
        sim_col1, sim_col2, sim_col3 = st.columns(3)
        with sim_col1:
            sim_var = st.selectbox("Controllable Parameter", options=CONTROLLABLE_VARIABLES, index=1)
        with sim_col2:
            sim_mode = st.radio("Change Mode", options=["percent", "absolute"], horizontal=True)
        with sim_col3:
            if sim_mode == "percent":
                sim_change = float(st.slider("Intervention (% change)", -40.0, 40.0, 15.0, step=1.0))
            else:
                sim_change = float(st.slider("Intervention (absolute delta)", -25.0, 25.0, 8.0, step=0.5))

        wif = simulator.simulate(history_df, sim_var, sim_change, mode=sim_mode, horizon=horizon, n_mc=300, seed=42)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{sim_var} (Baseline -> do)", f"{wif.baseline_value:.1f} -> {wif.intervened_value:.1f}")
        k2.metric("Baseline Failure Prob", f"{wif.baseline_failure_prob*100:.1f}%")
        k3.metric("Intervened Failure Prob", f"{wif.intervened_failure_prob*100:.1f}%", delta=f"{-wif.abs_reduction*100:+.1f} pp", delta_color="inverse")
        k4.metric("Relative Risk Drop", f"{wif.rel_reduction*100:.1f}%")

        p1, p2 = st.columns(2)
        with p1:
            steps_axis = list(range(1, horizon + 1))
            fig_haz = go.Figure()
            fig_haz.add_trace(go.Scatter(x=steps_axis, y=[p * 100 for p in wif.baseline_step_probs], mode="lines+markers", name="No Intervention"))
            fig_haz.add_trace(go.Scatter(x=steps_axis, y=[p * 100 for p in wif.intervened_step_probs], mode="lines+markers", name=f"do({sim_var}={wif.intervened_value:.1f})"))
            fig_haz.update_layout(title="Per-Step Failure Hazard (%)", xaxis_title="Horizon Step", yaxis_title="Failure Prob (%)")
            st.plotly_chart(fig_haz, width="stretch")

        with p2:
            downstream_rows = [
                {
                    "variable": var,
                    "baseline_mean": round(vals["baseline_mean"], 3),
                    "intervened_mean": round(vals["intervened_mean"], 3),
                    "delta": round(vals["delta"], 3),
                    "pct_change": round(vals["pct_change"], 2),
                }
                for var, vals in wif.downstream_effects.items()
                if var != "failure"
            ]
            st.subheader("Downstream Variable Effects")
            st.dataframe(pd.DataFrame(downstream_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: RECOMMENDATIONS
    # ------------------------------------------------------------------
    rec_report = run_cached_recommendation(
        sub_df,
        active_scm,
        history_df,
        active_graph,
        regime=active_regime,
        model_type=model_type,
        step=selected_step,
        target_prob=target_prob,
        horizon=horizon,
        code_hash=code_hash,
    )
    with tabs[3]:
        if rec_report.best_option is not None and not rec_report.best_option.meets_target:
            st.warning(rec_report.headline_summary)
        else:
            st.success(rec_report.headline_summary)

        rc1, rc2 = st.columns([3, 2])
        with rc1:
            st.subheader("Ranked Controllable Interventions (Smallest Fix First)")
            st.dataframe(rec_report.to_dataframe(), width="stretch", hide_index=True)
        with rc2:
            st.subheader("Correlation Baseline Trap vs CausalTwin")
            cb = rec_report.correlation_baseline
            st.warning(
                f"**Correlation Baseline picks `{cb.recommended_variable}`** "
                f"(r={cb.correlation_with_failure:+.3f} with failure), proposing `{cb.proposed_change_pct:+.0f}%`. "
                f"Actual causal risk drop: **`{cb.actual_causal_reduction_abs*100:.1f} pp`**."
            )
            comp_df = compare_correlation_vs_causal(sub_df, active_scm, history_df, active_graph, horizon=horizon)
            st.dataframe(
                comp_df[["variable", "max_lag_corr_failure", "correlation_rank", "causal_risk_reduction", "causal_rank", "status_flag"]],
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 5: EXPLANATION & CONFIDENCE
    # ------------------------------------------------------------------
    with tabs[4]:
        boot_edges = load_bootstrap_edges(sub_df, active_regime, code_hash=code_hash, n_boot=16)

        bd_checks = [
            check_backdoor_adjustment(sub_df, active_graph, treatment="coolant_flow", outcome="motor_temp", lag=1),
            check_backdoor_adjustment(sub_df, active_graph, treatment="load", outcome="vibration", lag=1),
        ]

        int_ci = None
        if rec_report.best_option is not None:
            int_ci = estimate_intervention_ci(
                sub_df,
                active_graph,
                history_df,
                interventions={rec_report.best_option.variable: rec_report.best_option.recommended_value},
                model_type=model_type,
                horizon=horizon,
                n_boot=16,
                n_mc=120,
                seed=42,
                point_scm=active_scm,
            )

        explanation = generate_explanation(
            recommendation=rec_report,
            graph=active_graph,
            backdoor_checks=bd_checks,
            bootstrap_edges_df=boot_edges,
            intervention_ci=int_ci,
            history_df=history_df,
            regime_label=active_regime,
        )

        st.markdown(explanation.full_markdown)

        ex1, ex2 = st.columns(2)
        with ex1:
            st.subheader("Bootstrap Edge Stability")
            st.dataframe(boot_edges.head(15), width="stretch", hide_index=True)
        with ex2:
            if int_ci is not None:
                st.subheader("Bootstrap Risk-Reduction Distribution (pp)")
                fig_ci = px.histogram(
                    x=[r * 100 for r in int_ci.sample_reductions],
                    nbins=10,
                    labels={"x": "Failure Risk Reduction (percentage points)"},
                )
                fig_ci.add_vline(x=int_ci.point_reduction_abs * 100, line_color="green", annotation_text="Point Est")
                st.plotly_chart(fig_ci, width="stretch")

    # ------------------------------------------------------------------
    # TAB 6: VALIDATION VS GROUND TRUTH
    # ------------------------------------------------------------------
    with tabs[5]:
        gt = GroundTruthSCM(shift_step=750)
        true_edges = gt.get_true_edges(active_regime)
        granger_graph = run_granger(sub_df, variables=SYSTEM_VARIABLES, max_lag=5, alpha=0.01)

        m_pcmci_sum = evaluate_discovery(active_graph, true_edges, level="summary")
        m_pcmci_lag = evaluate_discovery(active_graph, true_edges, level="lagged")
        m_granger_sum = evaluate_discovery(granger_graph, true_edges, level="summary")

        st.subheader(f"Graph Discovery Accuracy vs Known SCM ({active_regime})")
        val_rows = [
            {
                "Method": "PCMCI (summary)",
                "Precision": round(m_pcmci_sum.precision, 3),
                "Recall": round(m_pcmci_sum.recall, 3),
                "F1": round(m_pcmci_sum.f1, 3),
                "SHD": m_pcmci_sum.shd,
            },
            {
                "Method": "PCMCI (lagged)",
                "Precision": round(m_pcmci_lag.precision, 3),
                "Recall": round(m_pcmci_lag.recall, 3),
                "F1": round(m_pcmci_lag.f1, 3),
                "SHD": m_pcmci_lag.shd,
            },
            {
                "Method": "Granger Baseline (summary)",
                "Precision": round(m_granger_sum.precision, 3),
                "Recall": round(m_granger_sum.recall, 3),
                "F1": round(m_granger_sum.f1, 3),
                "SHD": m_granger_sum.shd,
            },
        ]
        st.dataframe(pd.DataFrame(val_rows), width="stretch", hide_index=True)

        st.subheader("Estimated Interventional Effects vs True Oracle SCM")
        probe_cases = [
            ("Baseline (no do)", {}),
            ("coolant_flow +20%", {"coolant_flow": float(np.clip(history_df["coolant_flow"].iloc[-1] * 1.20, 20.0, 85.0))}),
            ("load -25%", {"load": float(np.clip(history_df["load"].iloc[-1] * 0.75, 20.0, 100.0))}),
            ("fan_noise -30% (spurious)", {"fan_noise": float(np.clip(history_df["fan_noise"].iloc[-1] * 0.70, 30.0, 95.0))}),
        ]
        oracle_rows = []
        for label, do_map in probe_cases:
            est = (
                simulator.simulate_multi(history_df, do_map, horizon=horizon, n_mc=250, seed=42).intervened_failure_prob
                if do_map
                else simulator.simulate(history_df, "fan_noise", 0.0, horizon=horizon, n_mc=250, seed=42).baseline_failure_prob
            )
            ora = gt.oracle_do(history_df, do_map or None, horizon=horizon, regime=active_regime, n_mc=300, seed=42)["failure_prob"]
            oracle_rows.append(
                {
                    "Intervention": label,
                    "Estimated Prob": round(est, 4),
                    "True Oracle Prob": round(ora, 4),
                    "Absolute Error": round(abs(est - ora), 4),
                }
            )
        st.dataframe(pd.DataFrame(oracle_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()

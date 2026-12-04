"""Synthetic dataset generator for CausalTwin (continuous time series + discrete events)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sim.metadata import VARIABLE_SPECS
from sim.scm import GroundTruthSCM


DEFAULT_EPISODES: Dict[str, Dict[str, object]] = {
    "failure_episode_pre_shift": {
        "regime": "pre_shift",
        "start_step": 490,
        "end_step": 514,
        "demo_step": 498,
        "ambient_offset": 3.4,
        "load_offset": 15.0,
        "wear_offset": 0.25,
        "description": "Pre-shift thermal overload episode where increasing coolant_flow mitigates failure.",
    },
    "failure_episode_post_shift": {
        "regime": "post_shift",
        "start_step": 1290,
        "end_step": 1314,
        "demo_step": 1302,
        "ambient_offset": 2.2,
        "load_offset": 20.0,
        "wear_offset": 0.25,
        "description": "Post-shift mechanical/thermal overload after coolant fouling; reducing load mitigates failure.",
    },
}


def generate_dataset(
    n_steps: int = 1500,
    shift_step: int = 750,
    seed: int = 42,
    missing_rate: float = 0.015,
    start_timestamp: str = "2026-01-01 00:00:00",
    freq: str = "5min",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Generate reproducible continuous sensor data, discrete event logs, and ground-truth metadata."""
    rng = np.random.default_rng(seed)
    scm = GroundTruthSCM(shift_step=shift_step)

    history: Dict[str, np.ndarray] = {
        var: np.full(n_steps, VARIABLE_SPECS[var].baseline, dtype=float)
        for var in scm.variables
    }
    true_failure_prob = np.zeros(n_steps, dtype=float)
    regimes = ["pre_shift" if t < shift_step else "post_shift" for t in range(n_steps)]
    episode_labels = ["normal"] * n_steps

    events: List[Dict[str, object]] = []
    timestamps = pd.date_range(start=start_timestamp, periods=n_steps, freq=freq)

    # Track scheduled maintenance resets a couple steps after failure
    maintenance_countdown = -1
    for t in range(1, n_steps):
        regime = regimes[t]
        exo_offsets: Dict[str, float] = {}

        for ep_name, ep_cfg in DEFAULT_EPISODES.items():
            s_step = int(ep_cfg["start_step"])
            e_step = int(ep_cfg["end_step"])
            if s_step <= t <= e_step:
                episode_labels[t] = ep_name
                ramp = min(1.0, (t - s_step + 1) / max(1, (e_step - s_step) * 0.65))
                exo_offsets["ambient_temp"] = ramp * float(ep_cfg["ambient_offset"])
                exo_offsets["load"] = ramp * float(ep_cfg["load_offset"])
                exo_offsets["bearing_wear"] = ramp * float(ep_cfg["wear_offset"])
                break

        # Condition-based maintenance: lubricate/reset when bearing_wear crosses threshold (outside active ramp)
        in_episode = episode_labels[t] != "normal"
        if not in_episode and history["bearing_wear"][t - 1] > 27.0 and maintenance_countdown < 0:
            maintenance_countdown = 2

        if maintenance_countdown == 0:
            history["bearing_wear"][t - 1] = min(history["bearing_wear"][t - 1], 20.5)
            events.append(
                {
                    "timestamp": timestamps[t].isoformat(),
                    "step": t,
                    "event_type": "maintenance",
                    "severity": "info",
                    "detail": "Condition-based bearing lubrication and wear reset",
                }
            )
            maintenance_countdown = -1
        elif maintenance_countdown > 0:
            maintenance_countdown -= 1

        vals, p_fail = scm.step_state(
            history,
            t=t,
            rng=rng,
            regime=regime,
            exogenous_offsets=exo_offsets,
            deterministic=False,
        )
        for var, val in vals.items():
            history[var][t] = val
        true_failure_prob[t] = p_fail

        # Emit alarm events for threshold breaches or failure
        if vals["failure"] == 1.0:
            events.append(
                {
                    "timestamp": timestamps[t].isoformat(),
                    "step": t,
                    "event_type": "alarm",
                    "severity": "critical",
                    "detail": f"Failure event triggered (motor_temp={vals['motor_temp']:.1f}C, vibration={vals['vibration']:.2f}mm/s)",
                }
            )
        elif vals["motor_temp"] > 84.0 or vals["vibration"] > 4.6:
            events.append(
                {
                    "timestamp": timestamps[t].isoformat(),
                    "step": t,
                    "event_type": "alarm",
                    "severity": "warning",
                    "detail": f"Threshold breach (motor_temp={vals['motor_temp']:.1f}C, vibration={vals['vibration']:.2f}mm/s)",
                }
            )

        # Periodic preventive maintenance every 400 steps outside failure episodes
        if t in (350, 1100):
            history["bearing_wear"][t] = max(18.0, history["bearing_wear"][t] - 3.0)
            events.append(
                {
                    "timestamp": timestamps[t].isoformat(),
                    "step": t,
                    "event_type": "maintenance",
                    "severity": "info",
                    "detail": "Routine preventive inspection",
                }
            )

    df = pd.DataFrame({"timestamp": timestamps, "step": np.arange(n_steps)})
    for var in scm.variables:
        df[var] = history[var]
    df["failure"] = df["failure"].astype(int)
    df["true_failure_prob"] = true_failure_prob
    df["regime"] = regimes
    df["episode"] = episode_labels

    # Inject small controlled missingness into non-target continuous sensors (not during demo steps)
    if missing_rate > 0:
        demo_protected = set()
        for ep_cfg in DEFAULT_EPISODES.values():
            demo_protected.update(
                range(int(ep_cfg["start_step"]) - 6, int(ep_cfg["end_step"]) + 3)
            )
        sensor_cols = ["pressure", "power_draw", "vibration", "fan_noise"]
        for col in sensor_cols:
            mask = rng.random(n_steps) < missing_rate
            for idx in demo_protected:
                if 0 <= idx < n_steps:
                    mask[idx] = False
            mask[:10] = False
            df.loc[mask, col] = np.nan

    events_df = pd.DataFrame(
        events, columns=["timestamp", "step", "event_type", "severity", "detail"]
    )

    metadata = {
        "n_steps": n_steps,
        "shift_step": shift_step,
        "seed": seed,
        "missing_rate": missing_rate,
        "variables": scm.variables,
        "episodes": DEFAULT_EPISODES,
    }
    return df, events_df, metadata


def save_dataset(
    output_dir: Path | str = "data",
    n_steps: int = 1500,
    shift_step: int = 750,
    seed: int = 42,
) -> Tuple[Path, Path, Path]:
    """Generate and persist timeseries CSV, events CSV, and metadata JSON to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts_df, events_df, metadata = generate_dataset(
        n_steps=n_steps,
        shift_step=shift_step,
        seed=seed,
    )
    ts_path = out / "timeseries.csv"
    events_path = out / "events.csv"
    meta_path = out / "metadata.json"

    ts_df.to_csv(ts_path, index=False)
    events_df.to_csv(events_path, index=False)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ts_path, events_path, meta_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate CausalTwin synthetic dataset.")
    parser.add_argument("--output-dir", default="data", help="Output directory for CSV/JSON files.")
    parser.add_argument("--n-steps", type=int, default=1500, help="Total time steps.")
    parser.add_argument("--shift-step", type=int, default=750, help="Regime change step index.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    ts_path, events_path, meta_path = save_dataset(
        output_dir=args.output_dir,
        n_steps=args.n_steps,
        shift_step=args.shift_step,
        seed=args.seed,
    )
    print(f"Generated {ts_path}, {events_path}, {meta_path}")


if __name__ == "__main__":
    main()

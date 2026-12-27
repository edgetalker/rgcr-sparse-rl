"""Aggregate multi-seed raw Experiment 1 logs into Mean +- Std processed CSV tables."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

GROUP_COLS = ["env_id", "topology", "hidden_dim", "target_density", "topology_scope", "allocation"]


def _load_runs(raw_dir: Path) -> Tuple[List[Dict[str, Any]], List[pd.DataFrame]]:
    summaries: List[Dict[str, Any]] = []
    curve_frames: List[pd.DataFrame] = []

    for summary_file in sorted(raw_dir.rglob("summary.json")):
        with summary_file.open("r", encoding="utf-8") as f:
            s = json.load(f)

        actor_topo = s.get("actor_topology", {}) or {}
        critic_topo = s.get("critic_topology", {}) or {}
        flat: Dict[str, Any] = {
            "run_dir": str(summary_file.parent),
            "env_id": s.get("env_id", s.get("resolved_env_id", "unknown")),
            "topology": s.get("topology", "unknown"),
            "hidden_dim": int(s.get("hidden_dim", 0)),
            "target_density": float(s.get("target_density", 1.0)),
            "topology_scope": s.get("topology_scope", "both"),
            "allocation": s.get("allocation", "keep_io_dense"),
            "seed": int(s.get("seed", 0)),
            "actor_total_params": int(actor_topo.get("total_params", 0)),
            "actor_active_connections": int(actor_topo.get("active_connections", 0)),
            "actor_effective_density": float(actor_topo.get("effective_density", 0.0)),
            "actor_dead_in_neurons": int(actor_topo.get("dead_in_neurons", 0)),
            "actor_dead_out_neurons": int(actor_topo.get("dead_out_neurons", 0)),
            "actor_local_ring_frac": float(actor_topo.get("local_ring_frac", 0.0)),
            "actor_intra_module_frac": float(actor_topo.get("intra_module_frac", 0.0)),
            "total_params": int(s.get("total_params", 0)),
            "total_active_connections": int(s.get("total_active_connections", 0)),
            "total_theoretical_flops_per_sample": int(s.get("total_theoretical_flops_per_sample", 0)),
            "final_eval_return_mean": s.get("final_eval_return_mean"),
            "best_eval_return_mean": s.get("best_eval_return_mean"),
            "last_3_eval_return_mean": s.get("last_3_eval_return_mean"),
            "steps_to_threshold": s.get("steps_to_threshold"),
            "total_wall_time_sec": s.get("total_wall_time_sec"),
            "avg_sps": s.get("avg_sps"),
        }
        # Merge final dormant ratios from metrics.csv if present
        metrics_file = summary_file.parent / "metrics.csv"
        if metrics_file.exists():
            mdf = pd.read_csv(metrics_file)
            if not mdf.empty:
                flat["final_actor_dormant_ratio"] = float(mdf["actor_dormant_ratio"].iloc[-1])
                flat["final_critic_dormant_ratio"] = float(mdf["critic_dormant_ratio"].iloc[-1])
        summaries.append(flat)

        eval_file = summary_file.parent / "eval_metrics.csv"
        if eval_file.exists():
            edf = pd.read_csv(eval_file)
            if not edf.empty:
                for col in GROUP_COLS:
                    edf[col] = flat[col]
                edf["seed"] = flat["seed"]
                edf["actor_total_params"] = flat["actor_total_params"]
                edf["actor_active_connections"] = flat["actor_active_connections"]
                curve_frames.append(edf)

    return summaries, curve_frames


def aggregate_exp1(raw_dir: Path, processed_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Scan raw_dir recursively, aggregate across seeds, and write processed CSVs."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    summaries, curve_frames = _load_runs(raw_dir)
    if not summaries:
        raise FileNotFoundError(f"No summary.json files found under {raw_dir}.")

    runs_df = pd.DataFrame(summaries)
    runs_df.to_csv(processed_dir / "exp1_runs.csv", index=False)

    agg_rows: List[Dict[str, Any]] = []
    for key, grp in runs_df.groupby(GROUP_COLS, dropna=False):
        n_seeds = int(grp["seed"].nunique())
        if n_seeds < 5:
            warnings.warn(
                f"Group {dict(zip(GROUP_COLS, key))} has only {n_seeds} seed(s) (< 5 recommended).",
                stacklevel=2,
            )
        row = dict(zip(GROUP_COLS, key))
        row["n_seeds"] = n_seeds
        for col in [
            "actor_total_params",
            "actor_active_connections",
            "actor_effective_density",
            "total_params",
            "total_active_connections",
            "total_theoretical_flops_per_sample",
            "final_eval_return_mean",
            "best_eval_return_mean",
            "last_3_eval_return_mean",
            "total_wall_time_sec",
            "avg_sps",
            "actor_dead_in_neurons",
            "actor_dead_out_neurons",
            "actor_local_ring_frac",
            "actor_intra_module_frac",
            "final_actor_dormant_ratio",
            "final_critic_dormant_ratio",
        ]:
            if col not in grp.columns:
                continue
            vals = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(vals.mean()) if vals.size else np.nan
            row[f"{col}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0

        # Sample efficiency: threshold reach rate & mean/std steps among reached runs
        st_vals = pd.to_numeric(grp["steps_to_threshold"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        row["threshold_reach_rate"] = float(st_vals.size / max(n_seeds, 1))
        row["steps_to_threshold_mean"] = float(st_vals.mean()) if st_vals.size else np.nan
        row["steps_to_threshold_std"] = float(st_vals.std(ddof=1)) if st_vals.size > 1 else 0.0
        agg_rows.append(row)

    summary_df = pd.DataFrame(agg_rows)
    summary_df.to_csv(processed_dir / "exp1_summary.csv", index=False)

    if curve_frames:
        all_curves = pd.concat(curve_frames, ignore_index=True)
        # Round global_step to nearest 1000 so minor rollout rounding aligns across seeds
        all_curves["step_aligned"] = (all_curves["global_step"] / 1000.0).round() * 1000
        curve_agg = (
            all_curves.groupby(GROUP_COLS + ["step_aligned"], as_index=False)
            .agg(
                eval_return_mean=("eval_return_mean", "mean"),
                eval_return_std=("eval_return_mean", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
                eval_len_mean=("eval_len_mean", "mean"),
                n_seeds=("seed", "nunique"),
            )
            .rename(columns={"step_aligned": "global_step"})
        )
        curve_agg.to_csv(processed_dir / "exp1_curves.csv", index=False)
    else:
        curve_agg = pd.DataFrame()

    return summary_df, curve_agg

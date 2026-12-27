"""Aggregation and publication-style plotting for Experiments 2, 3, and 4 (strictly real data)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _derive_label(s: Dict[str, Any]) -> str:
    if s.get("label"):
        return str(s["label"])
    evo = str(s.get("evolution_method", "none"))
    topo = str(s.get("topology", "dense"))
    dens = int(round(float(s.get("target_density", 1.0)) * 100))
    if evo in ("none", "", "static"):
        if float(s.get("gravity_scale", 1.0)) != 1.0:
            return f"g{s['gravity_scale']:.1f}_{topo}_{dens}%"
        return f"static_{topo}_{dens}%"
    return f"{evo}_{s.get('density_mode', 'fixed')}_{s.get('evolution_schedule', 'periodic')}_{dens}%"


def load_experiment_runs(raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load summary.json, eval_metrics.csv, and metrics.csv from raw_dir recursively."""
    raw_dir = Path(raw_dir)
    rows: List[Dict[str, Any]] = []
    eval_frames: List[pd.DataFrame] = []
    metric_frames: List[pd.DataFrame] = []

    if not raw_dir.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    for sf in sorted(raw_dir.rglob("summary.json")):
        with sf.open("r", encoding="utf-8") as f:
            s = json.load(f)
        lbl = _derive_label(s)
        actor = s.get("actor_topology", {}) or {}
        row = {
            "run_dir": str(sf.parent),
            "exp_name": s.get("exp_name", raw_dir.name),
            "label": lbl,
            "env_id": s.get("env_id", s.get("resolved_env_id", "unknown")),
            "topology": s.get("topology", "dense"),
            "hidden_dim": int(s.get("hidden_dim", 0)),
            "target_density": float(s.get("target_density", 1.0)),
            "evolution_method": str(s.get("evolution_method", "none")),
            "evolution_schedule": str(s.get("evolution_schedule", "none")),
            "density_mode": str(s.get("density_mode", "static")),
            "evolve_scope": str(s.get("evolve_scope", "none")),
            "gravity_scale": float(s.get("gravity_scale", 1.0)),
            "init_mask_from": str(s.get("init_mask_from") or ""),
            "total_pruned": int(s.get("total_pruned", 0)),
            "total_grown": int(s.get("total_grown", 0)),
            "seed": int(s.get("seed", 0)),
            "actor_active_connections": int(actor.get("active_connections", 0)),
            "actor_effective_density": float(actor.get("effective_density", 0.0)),
            "actor_intra_module_frac": float(actor.get("intra_module_frac", 0.0)),
            "final_eval_return_mean": s.get("final_eval_return_mean"),
            "best_eval_return_mean": s.get("best_eval_return_mean"),
            "last_3_eval_return_mean": s.get("last_3_eval_return_mean"),
            "steps_to_threshold": s.get("steps_to_threshold"),
            "total_wall_time_sec": s.get("total_wall_time_sec"),
        }
        rows.append(row)

        ef = sf.parent / "eval_metrics.csv"
        if ef.exists():
            edf = pd.read_csv(ef)
            if not edf.empty:
                edf["env_id"] = row["env_id"]
                edf["label"] = lbl
                edf["hidden_dim"] = row["hidden_dim"]
                edf["seed"] = row["seed"]
                edf["step_aligned"] = (edf["global_step"] / 2000.0).round() * 2000
                eval_frames.append(edf)

        mf = sf.parent / "metrics.csv"
        if mf.exists():
            mdf = pd.read_csv(mf)
            if not mdf.empty:
                keep_cols = [
                    c for c in (
                        "global_step",
                        "actor_density",
                        "critic_density",
                        "actor_mean_coherence",
                        "critic_mean_coherence",
                        "reward_gate_w",
                        "actor_churn_rate",
                    )
                    if c in mdf.columns
                ]
                sub_m = mdf[keep_cols].copy()
                sub_m["env_id"] = row["env_id"]
                sub_m["label"] = lbl
                sub_m["seed"] = row["seed"]
                # Align to 10K-step bins for clean multi-seed averaging
                sub_m["step_aligned"] = (sub_m["global_step"] / 10000.0).round() * 10000
                metric_frames.append(sub_m)

    runs_df = pd.DataFrame(rows)
    eval_df = pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()
    metric_df = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    return runs_df, eval_df, metric_df


def summarize_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    if runs_df.empty:
        return pd.DataFrame()
    agg_rows: List[Dict[str, Any]] = []
    for (env_id, label), grp in runs_df.groupby(["env_id", "label"], dropna=False):
        n_seeds = int(grp["seed"].nunique())
        if n_seeds < 5:
            warnings.warn(f"Group ({env_id}, {label}) has only {n_seeds} seed(s) (< 5).", stacklevel=2)
        row: Dict[str, Any] = {
            "env_id": env_id,
            "label": label,
            "n_seeds": n_seeds,
            "evolution_method": grp["evolution_method"].iloc[0],
            "density_mode": grp["density_mode"].iloc[0],
            "actor_active_connections_mean": float(grp["actor_active_connections"].mean()),
            "actor_effective_density_mean": float(grp["actor_effective_density"].mean()),
            "actor_intra_module_frac_mean": float(grp["actor_intra_module_frac"].mean()),
            "total_pruned_mean": float(grp["total_pruned"].mean()),
            "total_grown_mean": float(grp["total_grown"].mean()),
        }
        for col in ("final_eval_return_mean", "best_eval_return_mean", "last_3_eval_return_mean", "total_wall_time_sec"):
            vals = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(vals.mean()) if vals.size else np.nan
            row[f"{col}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        st = pd.to_numeric(grp["steps_to_threshold"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        row["threshold_reach_rate"] = float(st.size / max(n_seeds, 1))
        row["steps_to_threshold_mean"] = float(st.mean()) if st.size else np.nan
        # Peak -> final drop quantifies late policy collapse
        row["collapse_drop_mean"] = float(row["best_eval_return_mean_mean"] - row["final_eval_return_mean_mean"])
        agg_rows.append(row)
    return pd.DataFrame(agg_rows)


def _plot_bar_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
    ylabel: str = "Final Eval Return (Mean ± Std)",
    highlight_substr: str = "rgcr",
) -> None:
    if df.empty:
        ax.set_title(title)
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return
    df = df.sort_values("final_eval_return_mean_mean", ascending=True).reset_index(drop=True)
    xs = np.arange(len(df))
    means = df["final_eval_return_mean_mean"].to_numpy()
    stds = df["final_eval_return_mean_std"].fillna(0.0).to_numpy()
    colors = []
    for lbl in df["label"]:
        s = str(lbl).lower()
        if "static_dense" in s or "dense" in s:
            colors.append("#374151")
        elif "random" in s:
            colors.append("#dc2626")
        elif "modular" in s:
            colors.append("#059669")
        elif "mag_" in s:
            colors.append("#d97706")
        elif highlight_substr in s:
            colors.append("#2563eb")
        else:
            colors.append("#7c3aed")
    ax.barh(xs, means, xerr=stds, color=colors, alpha=0.88, capsize=3, edgecolor="black", linewidth=0.5)
    ax.set_yticks(xs)
    ax.set_yticklabels(df["label"], fontsize=8.5)
    ax.set_xlabel(ylabel)
    ax.set_title(title)


def _block_avg(mat: np.ndarray, grid: int = 48) -> np.ndarray:
    h, w = mat.shape
    gh, gw = min(grid, h), min(grid, w)
    out = np.zeros((gh, gw), dtype=np.float32)
    re = np.linspace(0, h, gh + 1, dtype=int)
    ce = np.linspace(0, w, gw + 1, dtype=int)
    for i in range(gh):
        r0, r1 = re[i], max(re[i + 1], re[i] + 1)
        for j in range(gw):
            c0, c1 = ce[j], max(ce[j + 1], ce[j] + 1)
            out[i, j] = float(mat[r0:r1, c0:c1].mean())
    return out


def generate_exp234_outputs(
    exp1_raw: Path,
    exp2_raw: Path,
    exp3_raw: Path,
    exp4_raw: Path,
    processed_dir: Path,
    fig_dir: Path,
) -> List[Path]:
    """Generate processed CSV tables and all figures for Experiments 2, 3, and 4."""
    _style()
    processed_dir = Path(processed_dir)
    fig_dir = Path(fig_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    e1_runs, e1_eval, _ = load_experiment_runs(exp1_raw)
    e2_runs, e2_eval, e2_met = load_experiment_runs(exp2_raw)
    e3_runs, _, _ = load_experiment_runs(exp3_raw)
    e4_runs, e4_eval, _ = load_experiment_runs(exp4_raw)

    # Filter relevant H=768 static baselines from Exp 1
    e1_h768 = pd.DataFrame()
    if not e1_runs.empty:
        e1_h768 = e1_runs[
            (e1_runs["hidden_dim"] == 768)
            & (
                ((e1_runs["topology"] == "dense") & (np.isclose(e1_runs["target_density"], 1.0)))
                | ((e1_runs["topology"] == "random_sparse") & (np.isclose(e1_runs["target_density"], 0.2)))
                | ((e1_runs["topology"] == "modular") & (np.isclose(e1_runs["target_density"], 0.2)))
                | ((e1_runs["topology"] == "random_sparse") & (np.isclose(e1_runs["target_density"], 0.05)))
            )
        ].copy()

    # ----- Experiment 2 -----
    if not e2_runs.empty:
        e2_comb = pd.concat([e1_h768, e2_runs], ignore_index=True) if not e1_h768.empty else e2_runs
        e2_sum = summarize_runs(e2_comb)
        e2_sum.to_csv(processed_dir / "exp2_summary.csv", index=False)

        # Reward curves per env (compare Exp 2 dynamic + Exp 1 dense/random 20% at H=768 only)
        e1_eval_h768 = (
            e1_eval[
                (e1_eval["hidden_dim"] == 768)
                & (e1_eval["label"].isin(e1_h768["label"].unique()))
            ]
            if (not e1_eval.empty and not e1_h768.empty)
            else pd.DataFrame()
        )
        eval_comb = pd.concat([e1_eval_h768, e2_eval], ignore_index=True) if not e1_eval_h768.empty else e2_eval
        if not eval_comb.empty:
            e2_curves = (
                eval_comb.groupby(["env_id", "label", "step_aligned"], as_index=False)
                .agg(
                    eval_return_mean=("eval_return_mean", "mean"),
                    eval_return_std=("eval_return_mean", "std"),
                    n_seeds=("seed", "nunique"),
                )
                .sort_values(["env_id", "label", "step_aligned"])
            )
            e2_curves.to_csv(processed_dir / "exp2_curves.csv", index=False)
        for env_id, edf in eval_comb.groupby("env_id"):
            if env_id not in set(e2_runs["env_id"].unique()):
                continue
            fig, ax = plt.subplots(figsize=(7.6, 4.6))
            for lbl, gdf in edf.groupby("label"):
                agg = (
                    gdf.groupby("step_aligned", as_index=False)["eval_return_mean"]
                    .agg(["mean", "std"])
                    .reset_index()
                    .sort_values("step_aligned")
                )
                x = agg["step_aligned"].to_numpy() / 1e6
                y = agg["mean"].to_numpy()
                s = agg["std"].fillna(0.0).to_numpy()
                lw = 2.3 if "rgcr" in str(lbl) else 1.4
                ls = "-" if ("rgcr" in str(lbl) or "static_dense" in str(lbl)) else "--"
                ax.plot(x, y, label=lbl, linewidth=lw, linestyle=ls)
                ax.fill_between(x, y - s, y + s, alpha=0.12)
            ax.set_title(f"Experiment 2: Dynamic vs Static Topology — {env_id} (H=768)")
            ax.set_xlabel("Environment Steps (Millions)")
            ax.set_ylabel("Deterministic Eval Return (Mean ± Std)")
            ax.legend(fontsize=7.2, ncol=2, frameon=True)
            fig.tight_layout()
            out_p = fig_dir / f"exp2_reward_curves_{env_id}.png"
            fig.savefig(out_p, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_p)

        # Final comparison bar chart
        envs = sorted(e2_runs["env_id"].unique())
        fig, axes = plt.subplots(1, len(envs), figsize=(max(6.0 * len(envs), 7.5), 4.8), squeeze=False)
        for ax, env_id in zip(axes[0], envs):
            _plot_bar_panel(ax, e2_sum[e2_sum["env_id"] == env_id], f"Exp 2: {env_id} (H=768)")
        fig.tight_layout()
        out_p = fig_dir / "exp2_final_comparison.png"
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_p)

        # Required Chart 3: Density evolution & RGCR gradient coherence trajectory
        if not e2_met.empty:
            fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
            ax_d, ax_c = axes
            hc_met = e2_met[e2_met["env_id"] == "HalfCheetah-v5"]
            if hc_met.empty:
                hc_met = e2_met
            for lbl, gdf in hc_met.groupby("label"):
                agg_d = gdf.groupby("step_aligned", as_index=False)["actor_density"].agg(["mean", "std"]).reset_index()
                ax_d.plot(agg_d["step_aligned"] / 1e6, agg_d["mean"] * 100.0, label=lbl, linewidth=1.9)
                ax_d.fill_between(
                    agg_d["step_aligned"] / 1e6,
                    (agg_d["mean"] - agg_d["std"].fillna(0.0)) * 100.0,
                    (agg_d["mean"] + agg_d["std"].fillna(0.0)) * 100.0,
                    alpha=0.12,
                )
                if "actor_mean_coherence" in gdf.columns:
                    c_vals = pd.to_numeric(gdf["actor_mean_coherence"], errors="coerce")
                    tmp = gdf.assign(coh=c_vals).dropna(subset=["coh"])
                    if not tmp.empty:
                        agg_c = tmp.groupby("step_aligned", as_index=False)["coh"].agg(["mean", "std"]).reset_index()
                        ax_c.plot(agg_c["step_aligned"] / 1e6, agg_c["mean"], label=lbl, linewidth=1.9)
                        ax_c.fill_between(
                            agg_c["step_aligned"] / 1e6,
                            agg_c["mean"] - agg_c["std"].fillna(0.0),
                            agg_c["mean"] + agg_c["std"].fillna(0.0),
                            alpha=0.12,
                        )
            ax_d.set_title("Actor Connection Density Over Training")
            ax_d.set_xlabel("Environment Steps (Millions)")
            ax_d.set_ylabel("Effective Density (%)")
            ax_d.legend(fontsize=7.2)

            ax_c.set_title("Mean Active-Edge Gradient Coherence")
            ax_c.set_xlabel("Environment Steps (Millions)")
            ax_c.set_ylabel("Coherence $c_{ij} \\in [0, 1]$")
            ax_c.legend(fontsize=7.2)
            fig.tight_layout()
            out_p = fig_dir / "exp2_density_and_coherence.png"
            fig.savefig(out_p, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_p)

        # Evolution topology snapshot: Init vs Final vs Diff (for one RGCR run)
        rgcr_rows = e2_runs[e2_runs["evolution_method"] == "rgcr"].sort_values("label")
        for _, r in rgcr_rows.iterrows():
            rd = Path(r["run_dir"])
            init_p = rd / "topology_snapshot_init.npz"
            fin_p = rd / "topology_snapshot.npz"
            if init_p.exists() and fin_p.exists():
                m0 = np.load(str(init_p))["actor_mask_1"].astype(np.float32)
                m1 = np.load(str(fin_p))["actor_mask_1"].astype(np.float32)
                diff = m1 - m0
                fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
                im0 = axes[0].imshow(_block_avg(m0), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
                axes[0].set_title(f"Initial ({m0.mean()*100:.1f}%)")
                im1 = axes[1].imshow(_block_avg(m1), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
                axes[1].set_title(f"Evolved ({m1.mean()*100:.1f}%)")
                im2 = axes[2].imshow(_block_avg(diff), cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
                axes[2].set_title("Net Change (Grown − Pruned)")
                fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
                fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
                fig.suptitle(f"RGCR Hidden-Layer Topology Evolution — {r['label']} (seed={r['seed']})", y=1.02)
                fig.tight_layout()
                out_p = fig_dir / "exp2_topology_evolution_viz.png"
                fig.savefig(out_p, bbox_inches="tight")
                plt.close(fig)
                saved.append(out_p)
                break

    # ----- Experiment 3: Ablation -----
    if not e3_runs.empty:
        ref_labels = set(["rgcr_fixed_20", "rgcr_gradual_100to20"])
        e2_ref = e2_runs[e2_runs["label"].isin(ref_labels)] if not e2_runs.empty else pd.DataFrame()
        e3_comb = pd.concat([e2_ref, e3_runs], ignore_index=True) if not e2_ref.empty else e3_runs
        e3_sum = summarize_runs(e3_comb)
        e3_sum.to_csv(processed_dir / "exp3_summary.csv", index=False)

        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        _plot_bar_panel(ax, e3_sum[e3_sum["env_id"] == "HalfCheetah-v5"], "Experiment 3: RGCR Ablation (HalfCheetah-v5, H=768)")
        fig.tight_layout()
        out_p = fig_dir / "exp3_ablation.png"
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_p)

    # ----- Experiment 4: Direction C & Direction D -----
    if not e4_runs.empty:
        e4_sum = summarize_runs(e4_runs)
        e4_sum.to_csv(processed_dir / "exp4_summary.csv", index=False)

        # Direction C: schedule comparison on HalfCheetah-v5
        c_runs = e4_runs[e4_runs["label"].str.startswith("exp4c_")]
        if not c_runs.empty:
            ref_p = (
                e2_runs[(e2_runs["label"] == "rgcr_fixed_20") & (e2_runs["env_id"] == "HalfCheetah-v5")].copy()
                if not e2_runs.empty
                else pd.DataFrame()
            )
            if not ref_p.empty:
                ref_p["label"] = "periodic (Exp2 ref)"
            c_comb = summarize_runs(pd.concat([ref_p, c_runs], ignore_index=True))
            fig, ax = plt.subplots(figsize=(7.2, 3.8))
            _plot_bar_panel(ax, c_comb, "Experiment 4C: Evolution Trigger Schedules (HalfCheetah-v5, 20%)")
            fig.tight_layout()
            out_p = fig_dir / "exp4c_schedules.png"
            fig.savefig(out_p, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_p)

        # Direction D: cross-task & gravity transfer
        d_runs = e4_runs[e4_runs["label"].str.startswith("exp4d_")]
        if not d_runs.empty:
            fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
            # Left: HalfCheetah -> Walker2d transfer vs Walker2d scratch (Exp 1)
            w_ref = e1_h768[e1_h768["env_id"] == "Walker2d-v5"] if not e1_h768.empty else pd.DataFrame()
            w_d = d_runs[d_runs["env_id"] == "Walker2d-v5"]
            _plot_bar_panel(axes[0], summarize_runs(pd.concat([w_ref, w_d], ignore_index=True)), "Exp 4D: Cross-Task (Cheetah → Walker2d)")
            # Right: Gravity 1.5x transfer on HalfCheetah
            g_d = d_runs[d_runs["gravity_scale"] > 1.01]
            _plot_bar_panel(axes[1], summarize_runs(g_d), "Exp 4D: Physics Shift (HalfCheetah 1.5× Gravity)")
            fig.tight_layout()
            out_p = fig_dir / "exp4d_transfer.png"
            fig.savefig(out_p, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_p)

    return saved

"""Publication-style plots for Experiment 1 built strictly from real experimental data."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOPO_COLORS: Dict[str, str] = {
    "dense": "#1f2937",
    "random_sparse": "#dc2626",
    "small_world": "#2563eb",
    "modular": "#059669",
}
TOPO_LABELS: Dict[str, str] = {
    "dense": "Dense",
    "random_sparse": "Random Sparse",
    "small_world": "Small-World",
    "modular": "Modular",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_reward_curves(curves_df: pd.DataFrame, fig_dir: Path, target_hidden_dim: int = 768) -> List[Path]:
    """Plot eval return curves (Mean +- Std shaded bands) per environment for H=target_hidden_dim."""
    _configure_style()
    saved: List[Path] = []
    if curves_df.empty:
        return saved

    sub = curves_df[curves_df["hidden_dim"] == target_hidden_dim]
    if sub.empty:
        sub = curves_df

    for env_id, edf in sub.groupby("env_id"):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for (topo, dens), gdf in edf.groupby(["topology", "target_density"]):
            gdf = gdf.sort_values("global_step")
            x = gdf["global_step"].to_numpy() / 1e6
            y = gdf["eval_return_mean"].to_numpy()
            std = gdf["eval_return_std"].fillna(0.0).to_numpy()
            color = TOPO_COLORS.get(topo, "#6b7280")
            label = f"{TOPO_LABELS.get(topo, topo)} ({int(round(dens * 100))}%)"
            ls = "-" if dens >= 0.99 or abs(dens - 0.2) < 0.02 else ("--" if abs(dens - 0.1) < 0.02 else ":")
            ax.plot(x, y, label=label, color=color, linestyle=ls, linewidth=1.8)
            ax.fill_between(x, y - std, y + std, color=color, alpha=0.14)

        ax.set_title(f"Eval Return Curves — {env_id} (H={target_hidden_dim})")
        ax.set_xlabel("Environment Steps (Millions)")
        ax.set_ylabel("Deterministic Eval Return (Mean ± Std)")
        ax.legend(ncol=2, frameon=True, framealpha=0.9)
        fig.tight_layout()
        out_path = fig_dir / f"exp1_reward_curves_{env_id}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)
    return saved


def plot_final_performance(summary_df: pd.DataFrame, fig_dir: Path, target_hidden_dim: int = 768) -> Optional[Path]:
    """Grouped bar chart comparing final evaluation performance across envs and topologies."""
    _configure_style()
    if summary_df.empty:
        return None

    sub = summary_df[summary_df["hidden_dim"] == target_hidden_dim].copy()
    if sub.empty:
        sub = summary_df.copy()

    sub["cond"] = sub.apply(
        lambda r: f"{TOPO_LABELS.get(r['topology'], r['topology'])}\n({int(round(r['target_density']*100))}%)",
        axis=1,
    )
    envs = sorted(sub["env_id"].unique())
    n_envs = len(envs)
    if n_envs == 0:
        return None

    width_ratios = [max(int(sub[sub["env_id"] == e]["cond"].nunique()), 3) for e in envs]
    fig_w = max(0.75 * sum(width_ratios) + 1.8, 7.5)
    fig, axes = plt.subplots(
        1,
        n_envs,
        figsize=(fig_w, 4.6),
        squeeze=False,
        gridspec_kw={"width_ratios": width_ratios},
    )
    for ax, env_id in zip(axes[0], envs):
        esub = sub[sub["env_id"] == env_id]
        env_cond_order = (
            esub[["topology", "target_density", "cond"]]
            .drop_duplicates()
            .sort_values(["topology", "target_density"], ascending=[True, False])["cond"]
            .tolist()
        )
        edf = esub.set_index("cond")
        means = [float(edf.loc[c, "final_eval_return_mean_mean"]) for c in env_cond_order]
        stds = [float(edf.loc[c, "final_eval_return_mean_std"]) for c in env_cond_order]
        colors = [TOPO_COLORS.get(edf.loc[c, "topology"], "#6b7280") for c in env_cond_order]
        xs = np.arange(len(env_cond_order))
        ax.bar(xs, means, yerr=stds, width=0.68, color=colors, alpha=0.88, capsize=3, edgecolor="black", linewidth=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(env_cond_order, rotation=35, ha="right", fontsize=7.5)
        ax.set_title(f"{env_id} (H={target_hidden_dim})")
        ax.set_ylabel("Final Eval Return (Mean ± Std)")

    fig.suptitle("Experiment 1: Final Performance Across Topologies and Densities", y=1.02)
    fig.tight_layout()
    out_path = fig_dir / "exp1_final_performance.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scale_and_isoparam(summary_df: pd.DataFrame, fig_dir: Path) -> Optional[Path]:
    """Plot parameter scaling (1K->1.2M) and Iso-parameter comparison (wide-sparse vs narrow-dense)."""
    _configure_style()
    if summary_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: scaling curve on HalfCheetah (or first env with >=2 hidden dims)
    env_dims = summary_df.groupby("env_id")["hidden_dim"].nunique()
    scale_env = "HalfCheetah-v5" if "HalfCheetah-v5" in env_dims.index else env_dims.sort_values(ascending=False).index[0]
    sdf = summary_df[summary_df["env_id"] == scale_env].copy()

    ax_l = axes[0]
    for topo in ("dense", "random_sparse", "small_world", "modular"):
        tdf = sdf[sdf["topology"] == topo]
        if topo != "dense":
            tdf = tdf[np.isclose(tdf["target_density"], 0.2, atol=0.005)]
        if tdf.empty:
            continue
        tdf = tdf.sort_values("actor_active_connections_mean")
        x = tdf["actor_active_connections_mean"].to_numpy()
        y = tdf["final_eval_return_mean_mean"].to_numpy()
        s = tdf["final_eval_return_mean_std"].fillna(0.0).to_numpy()
        color = TOPO_COLORS.get(topo, "#6b7280")
        lbl = "Dense (100%)" if topo == "dense" else f"{TOPO_LABELS.get(topo, topo)} (20%)"
        ax_l.errorbar(x, y, yerr=s, marker="o", capsize=3, linewidth=1.8, color=color, label=lbl)

    ax_l.set_xscale("log")
    ax_l.set_xlabel("Active Actor Connections (log scale)")
    ax_l.set_ylabel("Final Eval Return (Mean ± Std)")
    ax_l.set_title(f"Parameter Scaling ({scale_env})")
    ax_l.legend()

    # Right: Iso-parameter scatter (all runs colored by topology, marker by hidden_dim)
    ax_r = axes[1]
    markers = {24: "v", 96: "s", 320: "^", 768: "o"}
    for (topo, hdim), gdf in sdf.groupby(["topology", "hidden_dim"]):
        color = TOPO_COLORS.get(topo, "#6b7280")
        mk = markers.get(int(hdim), "o")
        ax_r.errorbar(
            gdf["actor_active_connections_mean"],
            gdf["final_eval_return_mean_mean"],
            yerr=gdf["final_eval_return_mean_std"].fillna(0.0),
            fmt=mk,
            color=color,
            capsize=2.5,
            markersize=6.5,
            alpha=0.9,
            label=f"{TOPO_LABELS.get(topo, topo)} H={int(hdim)}",
        )

    ax_r.set_xscale("log")
    ax_r.set_xlabel("Active Actor Connections (log scale)")
    ax_r.set_ylabel("Final Eval Return (Mean ± Std)")
    ax_r.set_title(f"Iso-Parameter View ({scale_env})")
    ax_r.legend(fontsize=6.5, ncol=2, frameon=True, framealpha=0.85)

    fig.tight_layout()
    out_path = fig_dir / "exp1_scale_vs_perf.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _block_average(mat: np.ndarray, grid: int = 48) -> np.ndarray:
    """Downsample a large binary mask matrix to (grid, grid) density heatmap."""
    h, w = mat.shape
    if h <= grid and w <= grid:
        return mat.astype(np.float32)
    gh = min(grid, h)
    gw = min(grid, w)
    out = np.zeros((gh, gw), dtype=np.float32)
    row_edges = np.linspace(0, h, gh + 1, dtype=int)
    col_edges = np.linspace(0, w, gw + 1, dtype=int)
    for i in range(gh):
        r0, r1 = row_edges[i], max(row_edges[i + 1], row_edges[i] + 1)
        for j in range(gw):
            c0, c1 = col_edges[j], max(col_edges[j + 1], col_edges[j] + 1)
            out[i, j] = float(mat[r0:r1, c0:c1].mean())
    return out


def _draw_ring_graph(ax: plt.Axes, mask: np.ndarray, max_nodes: int = 36) -> None:
    """Draw a node-level circular connectivity graph for a slice of a square hidden layer."""
    n = min(max_nodes, mask.shape[0], mask.shape[1])
    sub = mask[:n, :n]
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xs = np.cos(angles)
    ys = np.sin(angles)

    src, dst = np.nonzero(sub > 0.5)
    # Limit drawn edges if extremely dense for visual clarity
    if len(src) > 300:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(src), size=300, replace=False)
        src, dst = src[keep], dst[keep]

    for i, j in zip(src, dst):
        ax.plot([xs[j], xs[i]], [ys[j], ys[i]], color="#2563eb", alpha=0.18, linewidth=0.6)
    ax.scatter(xs, ys, s=22, color="#111827", zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Ring Slice ({n} nodes)", fontsize=9)


def _find_representative_snapshots(raw_dir: Path) -> List[Tuple[str, Path]]:
    """Find one real topology_snapshot.npz per topology type (preferring H=768, density~0.2)."""
    candidates: Dict[str, Tuple[int, float, Path]] = {}
    import json

    for snap in sorted(raw_dir.rglob("topology_snapshot.npz")):
        summary_file = snap.parent / "summary.json"
        if not summary_file.exists():
            continue
        with summary_file.open("r", encoding="utf-8") as f:
            s = json.load(f)
        topo = str(s.get("topology", "unknown"))
        hdim = int(s.get("hidden_dim", 0))
        dens = float(s.get("target_density", 1.0))
        target_d = 1.0 if topo == "dense" else 0.2
        score = (0 if hdim == 768 else 1, abs(dens - target_d))
        if topo not in candidates or score < (candidates[topo][0], candidates[topo][1]):
            candidates[topo] = (score[0], score[1], snap)

    ordered: List[Tuple[str, Path]] = []
    for topo in ("dense", "random_sparse", "small_world", "modular"):
        if topo in candidates:
            ordered.append((topo, candidates[topo][2]))
    return ordered


def plot_topology_visualization(raw_dir: Path, fig_dir: Path) -> Optional[Path]:
    """Visualize real hidden-layer masks: block heatmaps, node-level rings, and degree histograms."""
    _configure_style()
    snaps = _find_representative_snapshots(raw_dir)
    if not snaps:
        return None

    n_topos = len(snaps)
    fig, axes = plt.subplots(3, n_topos, figsize=(3.6 * n_topos, 9.2), squeeze=False)

    for col, (topo, snap_path) in enumerate(snaps):
        data = np.load(str(snap_path))
        # Prefer first internal hidden-to-hidden layer (actor_mask_1)
        key = "actor_mask_1" if "actor_mask_1" in data else sorted(data.files)[0]
        mask = data[key].astype(np.float32)
        density_pct = 100.0 * float(mask.mean())

        # Row 0: Block-averaged adjacency heatmap
        ax0 = axes[0, col]
        heat = _block_average(mask, grid=48)
        im = ax0.imshow(heat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax0.set_title(f"{TOPO_LABELS.get(topo, topo)}\n({mask.shape[0]}×{mask.shape[1]}, {density_pct:.1f}%)")
        ax0.set_xlabel("Input Neurons (binned)")
        ax0.set_ylabel("Output Neurons (binned)" if col == 0 else "")
        if col == n_topos - 1:
            fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04, label="Local Density")

        # Row 1: Node-level circular ring slice
        _draw_ring_graph(axes[1, col], mask, max_nodes=36)

        # Row 2: In-degree distribution histogram
        ax2 = axes[2, col]
        in_deg = mask.sum(axis=1)
        color = TOPO_COLORS.get(topo, "#4b5563")
        ax2.hist(in_deg, bins=20, color=color, alpha=0.82, edgecolor="white", linewidth=0.5)
        ax2.axvline(float(in_deg.mean()), color="black", linestyle="--", linewidth=1.1, label=f"Mean={in_deg.mean():.1f}")
        ax2.set_xlabel("In-Degree per Neuron")
        ax2.set_ylabel("Count" if col == 0 else "")
        ax2.legend(fontsize=7.5)

    fig.suptitle("Hidden-Layer Topology Visualization (Real Run Snapshots)", y=1.01, fontsize=13)
    fig.tight_layout()
    out_path = fig_dir / "exp1_topology_viz.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

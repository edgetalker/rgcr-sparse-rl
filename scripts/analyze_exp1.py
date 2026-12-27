#!/usr/bin/env python3
"""Aggregate raw Experiment 1 logs and generate all real-data Experiment 1 figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.aggregator import aggregate_exp1
from src.analysis.plots import (
    plot_final_performance,
    plot_reward_curves,
    plot_scale_and_isoparam,
    plot_topology_visualization,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Experiment 1 outputs and plot figures.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/exp1")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--fig-dir", type=str, default="report/figures")
    parser.add_argument("--target-hidden-dim", type=int, default=768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df, curves_df = aggregate_exp1(raw_dir=raw_dir, processed_dir=processed_dir)
    print(f"[analyze_exp1] Aggregated {len(summary_df)} groups -> {processed_dir / 'exp1_summary.csv'}")

    saved = []
    saved.extend(plot_reward_curves(curves_df, fig_dir=fig_dir, target_hidden_dim=args.target_hidden_dim))
    p_final = plot_final_performance(summary_df, fig_dir=fig_dir, target_hidden_dim=args.target_hidden_dim)
    if p_final:
        saved.append(p_final)
    p_scale = plot_scale_and_isoparam(summary_df, fig_dir=fig_dir)
    if p_scale:
        saved.append(p_scale)
    p_topo = plot_topology_visualization(raw_dir=raw_dir, fig_dir=fig_dir)
    if p_topo:
        saved.append(p_topo)

    print("[analyze_exp1] Saved figures:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()

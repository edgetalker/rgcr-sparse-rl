#!/usr/bin/env python3
"""Aggregate and generate all figures for Experiments 2, 3, and 4."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.exp234_analysis import generate_exp234_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Experiments 2, 3, and 4.")
    parser.add_argument("--raw-root", type=str, default="data/raw")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--fig-dir", type=str, default="report/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.raw_root)
    saved = generate_exp234_outputs(
        exp1_raw=root / "exp1",
        exp2_raw=root / "exp2",
        exp3_raw=root / "exp3",
        exp4_raw=root / "exp4",
        processed_dir=Path(args.processed_dir),
        fig_dir=Path(args.fig_dir),
    )
    print(f"[analyze_exp234] Saved {len(saved)} figure(s):")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()

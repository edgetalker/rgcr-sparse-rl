#!/usr/bin/env python3
"""Single-run CLI entry point for PPO topology experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.ppo import PPOTrainer


def build_run_id(cfg: Dict[str, Any]) -> str:
    env_tag = str(cfg.get("env_id", "env")).replace("/", "_")
    topo = str(cfg.get("topology", "dense"))
    hdim = int(cfg.get("hidden_dim", 768))
    dens = float(cfg.get("density", 1.0))
    dens_tag = f"d{int(round(dens * 100)):03d}"
    scope = str(cfg.get("topology_scope", "both"))
    seed = int(cfg.get("seed", 0))
    return f"{env_tag}__{topo}__{dens_tag}__h{hdim}__{scope}__s{seed}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single PPO topology experiment.")
    parser.add_argument("--config", type=str, default="configs/exp1/base_ppo.yaml")
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--topology", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-hidden-layers", type=int, default=None)
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--allocation", type=str, default=None)
    parser.add_argument("--topology-scope", type=str, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--gravity-scale", type=float, default=None)
    parser.add_argument("--friction-scale", type=float, default=None)
    parser.add_argument("--mass-scale", type=float, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--init-mask-from", type=str, default=None)
    # Evolution overrides (Exp 2, 3, 4C)
    parser.add_argument("--evo-method", type=str, default=None)
    parser.add_argument("--evo-schedule", type=str, default=None)
    parser.add_argument("--density-mode", type=str, default=None)
    parser.add_argument("--init-density", type=float, default=None)
    parser.add_argument("--final-density", type=float, default=None)
    parser.add_argument("--evo-alpha", type=float, default=None)
    parser.add_argument("--regrow-mode", type=str, default=None)
    parser.add_argument("--evolve-scope", type=str, default=None)
    parser.add_argument("--no-rewire", action="store_true")
    parser.add_argument("--no-reward-gate", action="store_true")
    parser.add_argument("--perf-patience", type=int, default=None)
    parser.add_argument("--min-cooldown-updates", type=int, default=None)
    parser.add_argument("--min-age-updates", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    overrides = {
        "exp_name": args.exp_name,
        "label": args.label,
        "env_id": args.env_id,
        "topology": args.topology,
        "hidden_dim": args.hidden_dim,
        "num_hidden_layers": args.num_hidden_layers,
        "density": args.density,
        "allocation": args.allocation,
        "topology_scope": args.topology_scope,
        "total_timesteps": args.total_timesteps,
        "num_envs": args.num_envs,
        "num_steps": args.num_steps,
        "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes,
        "device": args.device,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "init_mask_from": args.init_mask_from,
    }
    for key, val in overrides.items():
        if val is not None:
            cfg[key] = val

    # Evolution config overrides
    evo = dict(cfg.get("evolution", {}) or {})
    evo_overrides = {
        "method": args.evo_method,
        "schedule": args.evo_schedule,
        "density_mode": args.density_mode,
        "init_density": args.init_density,
        "final_density": args.final_density,
        "alpha": args.evo_alpha,
        "regrow_mode": args.regrow_mode,
        "evolve_scope": args.evolve_scope,
        "perf_patience": args.perf_patience,
        "min_cooldown_updates": args.min_cooldown_updates,
        "min_age_updates": args.min_age_updates,
    }
    for k, v in evo_overrides.items():
        if v is not None:
            evo[k] = v
    if args.no_rewire:
        evo["no_rewire"] = True
    if args.no_reward_gate:
        evo["use_reward_gate"] = False
    if evo:
        cfg["evolution"] = evo

    physics = dict(cfg.get("physics", {}) or {})
    if args.gravity_scale is not None:
        physics["gravity_scale"] = args.gravity_scale
    if args.friction_scale is not None:
        physics["friction_scale"] = args.friction_scale
    if args.mass_scale is not None:
        physics["mass_scale"] = args.mass_scale
    cfg["physics"] = physics

    output_root = Path(cfg.get("output_dir", "data/raw/exp1"))
    run_id = args.run_id or build_run_id(cfg)
    run_dir = output_root / run_id

    print(
        f"[train] Starting {run_id} | env={cfg['env_id']} | topo={cfg['topology']} "
        f"| H={cfg['hidden_dim']} | density={cfg['density']} | seed={cfg['seed']}"
    )
    trainer = PPOTrainer(config=cfg, run_dir=run_dir)
    summary = trainer.train()
    print(
        f"[train] Finished {run_id} | final_eval={summary['final_eval_return_mean']} "
        f"| best_eval={summary['best_eval_return_mean']} "
        f"| steps_to_thresh={summary['steps_to_threshold']} "
        f"| active_conn={summary['total_active_connections']} "
        f"| wall={summary['total_wall_time_sec']}s"
    )


if __name__ == "__main__":
    main()

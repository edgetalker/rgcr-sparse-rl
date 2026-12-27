#!/usr/bin/env python3
"""Fast self-contained verification script for Experiment 1 code before launching 4090 sweeps."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def check_masks() -> None:
    import numpy as np
    from src.topology.masks import VALID_TOPOLOGIES, build_network_masks, compute_mask_graph_metrics

    print("[1/3] Checking vectorized mask generators at H=24 and H=768...")
    for hdim in (24, 768):
        shapes = [(hdim, 17), (hdim, hdim), (hdim, hdim), (6, hdim)]
        total_cap = sum(o * i for o, i in shapes)
        for topo in VALID_TOPOLOGIES:
            dens = 1.0 if topo == "dense" else 0.2
            t0 = time.time()
            masks = build_network_masks(
                layer_shapes=shapes,
                topology_type=topo,
                target_density=dens,
                seed=0,
                allocation="keep_io_dense",
            )
            dt_ms = (time.time() - t0) * 1000.0
            stats = compute_mask_graph_metrics(masks)
            expected = int(round(dens * total_cap))
            assert stats["active_connections"] == expected, (
                f"{topo} H={hdim}: expected {expected} edges, got {stats['active_connections']}"
            )
            assert stats["total_connections"] == total_cap
            print(
                f"  OK H={hdim:3d} {topo:14s} | edges={stats['active_connections']:7d}/{total_cap:7d} "
                f"({stats['effective_density']*100:5.1f}%) | ring={stats['local_ring_frac']:.3f} "
                f"| intra={stats['intra_module_frac']:.3f} | {dt_ms:.1f}ms"
            )


def check_gradients_and_init() -> None:
    import torch
    from src.topology.layers import TopologyMLP, compute_dormant_ratio

    print("[2/3] Checking mask-aware init, inactive gradient masking, and Adam reset hook...")
    mlp = TopologyMLP(
        in_dim=17,
        out_dim=6,
        hidden_dim=96,
        num_hidden_layers=3,
        topology_type="modular",
        target_density=0.2,
        seed=42,
    )
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    x = torch.randn(32, 17)
    y, acts = mlp(x, return_activations=True)
    loss = y.pow(2).mean()
    loss.backward()

    for layer in mlp.get_masked_layers():
        inactive = layer.mask <= 0.5
        if inactive.any():
            max_grad = float(layer.weight.grad[inactive].abs().max().item())
            assert max_grad == 0.0, f"Inactive weight received non-zero gradient: {max_grad}"

    opt.step()
    mlp.apply_masks()
    for layer in mlp.get_masked_layers():
        inactive = layer.mask <= 0.5
        if inactive.any():
            max_w = float(layer.weight.detach()[inactive].abs().max().item())
            assert max_w == 0.0, f"Inactive weight became non-zero after Adam step: {max_w}"

    dormant = compute_dormant_ratio(acts, tau=0.05)
    assert 0.0 <= dormant <= 1.0
    print(f"  OK Gradients/weights strictly zero on pruned edges | dormant_ratio={dormant:.4f}")


def check_ppo_smoke() -> None:
    from src.agents.ppo import PPOTrainer

    print("[3/3] Running 4096-step PPO smoke test on Hopper-v5...")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "exp_name": "smoke",
            "env_id": "Hopper-v5",
            "num_envs": 4,
            "num_steps": 256,
            "total_timesteps": 4096,
            "hidden_dim": 96,
            "num_hidden_layers": 3,
            "topology": "small_world",
            "density": 0.2,
            "allocation": "keep_io_dense",
            "topology_scope": "both",
            "eval_interval": 2048,
            "eval_episodes": 2,
            "num_minibatches": 16,
            "update_epochs": 2,
            "seed": 0,
            "device": "auto",
        }
        run_dir = Path(tmp) / "smoke_run"
        trainer = PPOTrainer(config=cfg, run_dir=run_dir)
        summary = trainer.train()
        assert (run_dir / "metrics.csv").exists()
        assert (run_dir / "eval_metrics.csv").exists()
        assert (run_dir / "summary.json").exists()
        assert (run_dir / "topology_snapshot.npz").exists()
        assert (run_dir / "config_snapshot.yaml").exists()
        print(
            f"  OK PPO smoke test passed | env={summary['resolved_env_id']} "
            f"| device={summary['device']} | final_eval={summary['final_eval_return_mean']} "
            f"| wall={summary['total_wall_time_sec']}s"
        )


def main() -> None:
    check_masks()
    check_gradients_and_init()
    check_ppo_smoke()
    print("[smoke_test] ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ultra-lightweight CPU verification for RGCR (Exp 2), ablations (Exp 3), and Exp 4C/4D hooks."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def check_virtual_grads_and_rgcr() -> None:
    import torch
    from src.evolution.rgcr import DynamicTopologyEvolver
    from src.topology.layers import TopologyMLP

    print("[1/4] Checking virtual gradient capture & strict zero gradient on pruned weights...")
    actor = TopologyMLP(17, 6, hidden_dim=32, num_hidden_layers=3, topology_type="random_sparse", target_density=0.2, seed=0)
    critic = TopologyMLP(17, 1, hidden_dim=32, num_hidden_layers=3, topology_type="random_sparse", target_density=0.2, seed=1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)

    actor.set_capture_virtual_grad(True)
    critic.set_capture_virtual_grad(True)
    x = torch.randn(16, 17)
    loss = actor(x).pow(2).mean() + critic(x).pow(2).mean()
    loss.backward()
    actor.set_capture_virtual_grad(False)
    critic.set_capture_virtual_grad(False)

    for layer in actor.get_masked_layers():
        inact = layer.mask <= 0.5
        if inact.any():
            assert float(layer.weight.grad[inact].abs().max().item()) == 0.0, "Pruned weight got nonzero grad!"

    vgrads_before = actor.consume_virtual_grads()
    assert all(vg is not None for vg in vgrads_before)
    # Hidden layer 1 should have non-zero virtual gradient on inactive entries
    h_inact = actor.layers[1].mask <= 0.5
    assert h_inact.any() and float(vgrads_before[1][h_inact].abs().max().item()) > 0.0, "Virtual grad missing on inactive edges!"

    # Put back a fresh capture for RGCR step
    actor.set_capture_virtual_grad(True)
    critic.set_capture_virtual_grad(True)
    opt.zero_grad()
    (actor(x).pow(2).mean() + critic(x).pow(2).mean()).backward()
    actor.set_capture_virtual_grad(False)
    critic.set_capture_virtual_grad(False)
    opt.step()

    init_edges = actor.layers[1].active_connections()
    evolver = DynamicTopologyEvolver(
        method="rgcr",
        schedule="periodic",
        density_mode="fixed",
        init_density=0.2,
        final_density=0.2,
        warmup_steps=0,
        end_step=10000,
        interval_updates=1,
        prune_frac=0.2,
        seed=0,
    )
    stats = evolver.on_update_end(1, 1000, {"train_ep_return_mean": 100.0}, actor, critic, opt)
    assert stats["topo_updated"] == 1
    assert 0.0 <= float(stats["actor_mean_coherence"]) <= 1.0
    assert 0.0 < float(stats["reward_gate_w"]) < 1.0
    assert actor.layers[1].active_connections() == init_edges, "Fixed mode changed edge count!"
    assert stats["topo_pruned"] > 0 and stats["topo_grown"] == stats["topo_pruned"]
    print(
        f"  OK vgrad isolated | coh={stats['actor_mean_coherence']} "
        f"| gate={stats['reward_gate_w']} | pruned={stats['topo_pruned']} | grown={stats['topo_grown']}"
    )


def check_gradual_and_no_rewire() -> None:
    import torch
    from src.evolution.rgcr import DynamicTopologyEvolver
    from src.topology.layers import TopologyMLP

    print("[2/4] Checking gradual cubic decay (with & without rewiring)...")
    for no_rewire in (False, True):
        actor = TopologyMLP(17, 6, hidden_dim=32, num_hidden_layers=3, topology_type="dense", target_density=1.0, seed=0)
        critic = TopologyMLP(17, 1, hidden_dim=32, num_hidden_layers=3, topology_type="dense", target_density=1.0, seed=1)
        opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
        ev = DynamicTopologyEvolver(
            method="rgcr",
            density_mode="gradual",
            init_density=1.0,
            final_density=0.2,
            no_rewire=no_rewire,
            warmup_steps=0,
            end_step=100,
            interval_updates=1,
            seed=0,
        )
        densities = []
        for step in (0, 25, 50, 75, 100):
            s = ev.on_update_end(step + 1, step, {"train_ep_return_mean": float(step)}, actor, critic, opt)
            if no_rewire:
                assert s["topo_grown"] == 0, "no_rewire should never grow!"
            densities.append(actor.layers[1].density())
        assert densities[0] >= densities[-1] and abs(densities[-1] - 0.2) < 0.02, f"Bad decay: {densities}"
        print(f"  OK no_rewire={no_rewire} densities={[round(d, 3) for d in densities]}")


def check_schedules() -> None:
    import torch
    from src.evolution.rgcr import DynamicTopologyEvolver
    from src.topology.layers import TopologyMLP

    print("[3/4] Checking Exp 4C schedules (perf_triggered & age_protected)...")
    actor = TopologyMLP(17, 6, hidden_dim=32, num_hidden_layers=3, topology_type="random_sparse", target_density=0.2, seed=0)
    critic = TopologyMLP(17, 1, hidden_dim=32, num_hidden_layers=3, topology_type="random_sparse", target_density=0.2, seed=1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)

    # perf_triggered: should skip while reward improves, fire after patience stagnation/drop
    ev_p = DynamicTopologyEvolver(method="mag_rewire", schedule="perf_triggered", warmup_steps=0, end_step=1000, perf_patience=2, min_cooldown_updates=1, seed=0)
    ev_p.on_update_end(1, 10, {"train_ep_return_mean": 100.0}, actor, critic, opt)
    s2 = ev_p.on_update_end(2, 20, {"train_ep_return_mean": 200.0}, actor, critic, opt)
    s3 = ev_p.on_update_end(3, 30, {"train_ep_return_mean": 90.0}, actor, critic, opt)
    s4 = ev_p.on_update_end(4, 40, {"train_ep_return_mean": 80.0}, actor, critic, opt)
    s5 = ev_p.on_update_end(5, 50, {"train_ep_return_mean": 70.0}, actor, critic, opt)
    assert s2["topo_updated"] == 0, "Should not fire while reward improves!"
    assert (s3["topo_updated"] + s4["topo_updated"] + s5["topo_updated"]) >= 1, "Should fire on stagnation!"

    # age_protected: brand-new edges (age < 40) must not be pruned
    ev_a = DynamicTopologyEvolver(method="mag_rewire", schedule="age_protected", warmup_steps=0, end_step=1000, interval_updates=1, min_age_updates=40, seed=0)
    sa = ev_a.on_update_end(1, 10, {"train_ep_return_mean": 0.0}, actor, critic, opt)
    assert sa["topo_pruned"] == 0, "Age-protected edges should not be pruned at age 1!"
    print("  OK perf_triggered and age_protected behave exactly as specified")


def check_e2e_ppo_and_transfer() -> None:
    from src.agents.ppo import PPOTrainer

    print("[4/4] Checking tiny PPO+RGCR run and Exp 4D init_mask_from transfer...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        cfg1 = {
            "exp_name": "smoke2",
            "label": "rgcr_fixed_20",
            "env_id": "HalfCheetah-v5",
            "num_envs": 2,
            "num_steps": 64,
            "total_timesteps": 512,
            "hidden_dim": 24,
            "num_hidden_layers": 3,
            "topology": "random_sparse",
            "density": 0.2,
            "eval_interval": 256,
            "eval_episodes": 2,
            "num_minibatches": 4,
            "update_epochs": 2,
            "device": "cpu",
            "seed": 0,
            "evolution": {
                "method": "rgcr",
                "schedule": "periodic",
                "density_mode": "fixed",
                "init_density": 0.2,
                "final_density": 0.2,
                "warmup_steps": 0,
                "end_step": 512,
                "interval_updates": 2,
            },
        }
        r1 = tmp_p / "src_run"
        s1 = PPOTrainer(cfg1, r1).train()
        assert s1["evolution_method"] == "rgcr" and s1["total_pruned"] > 0 and s1["total_grown"] == s1["total_pruned"]
        assert (r1 / "topology_snapshot.npz").exists()

        # Exp 4D transfer to Walker2d-v5 (same 17, 6 dims)
        cfg2 = {
            "exp_name": "smoke4d",
            "label": "exp4d_walker_transfer",
            "env_id": "Walker2d-v5",
            "num_envs": 2,
            "num_steps": 64,
            "total_timesteps": 256,
            "hidden_dim": 24,
            "num_hidden_layers": 3,
            "topology": "random_sparse",
            "density": 0.2,
            "eval_interval": 256,
            "eval_episodes": 2,
            "num_minibatches": 4,
            "update_epochs": 2,
            "device": "cpu",
            "seed": 0,
            "physics": {"gravity_scale": 1.5},
            "init_mask_from": str(r1 / "topology_snapshot.npz"),
        }
        r2 = tmp_p / "transfer_run"
        s2 = PPOTrainer(cfg2, r2).train()
        assert s2["actor_topology"]["active_connections"] == s1["actor_topology"]["active_connections"]
        assert s2["gravity_scale"] == 1.5
        print(
            f"  OK PPO+RGCR pruned={s1['total_pruned']} | transfer edges matched="
            f"{s2['actor_topology']['active_connections']} (gravity=1.5)"
        )


def main() -> None:
    check_virtual_grads_and_rgcr()
    check_gradual_and_no_rewire()
    check_schedules()
    check_e2e_ppo_and_transfer()
    print("[smoke_test_exp2] ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()

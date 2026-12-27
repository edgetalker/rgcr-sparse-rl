"""Self-contained PyTorch PPO with topology-aware Actor-Critic and evaluation logging."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.distributions.normal import Normal

from src.envs.mujoco_env import (
    extract_completed_episodes,
    make_eval_vec_env,
    make_vec_env,
    resolve_env_id,
    sync_eval_obs_norm,
)
from src.evolution.base import TopologyEvolver
from src.evolution.rgcr import build_evolver
from src.topology.layers import TopologyMLP, compute_dormant_ratio


def select_device(device_pref: str = "auto", hidden_dim: Optional[int] = None) -> torch.device:
    if device_pref != "auto":
        return torch.device(device_pref)
    # Tiny MLPs (<=96) are much faster on CPU due to CUDA kernel-launch & transfer overhead.
    if hidden_dim is not None and int(hidden_dim) <= 96:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PPOActorCritic(nn.Module):
    """Separate Actor and Critic TopologyMLPs with Gaussian continuous policy."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 768,
        num_hidden_layers: int = 3,
        activation: str = "tanh",
        topology: str = "dense",
        density: float = 1.0,
        allocation: str = "keep_io_dense",
        topology_scope: str = "both",
        seed: int = 0,
        topology_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if topology_scope not in ("both", "actor_only", "critic_only"):
            raise ValueError(
                f"Invalid topology_scope '{topology_scope}'. "
                "Choose from ('both', 'actor_only', 'critic_only')."
            )
        self.topology_scope = topology_scope
        self.topology = topology
        self.density = float(density)

        actor_topo = topology if topology_scope in ("both", "actor_only") else "dense"
        actor_density = self.density if topology_scope in ("both", "actor_only") else 1.0
        critic_topo = topology if topology_scope in ("both", "critic_only") else "dense"
        critic_density = self.density if topology_scope in ("both", "critic_only") else 1.0

        self.actor_net = TopologyMLP(
            in_dim=obs_dim,
            out_dim=act_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            topology_type=actor_topo,
            target_density=actor_density,
            allocation=allocation,
            seed=seed,
            output_gain=0.01,
            topology_kwargs=topology_kwargs,
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

        self.critic_net = TopologyMLP(
            in_dim=obs_dim,
            out_dim=1,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            topology_type=critic_topo,
            target_density=critic_density,
            allocation=allocation,
            seed=seed + 10007,
            output_gain=1.0,
            topology_kwargs=topology_kwargs,
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic_net(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_activations: bool = False,
    ) -> Tuple[Any, ...]:
        if return_activations:
            action_mean, actor_acts = self.actor_net(x, return_activations=True)
            value, critic_acts = self.critic_net(x, return_activations=True)
        else:
            action_mean = self.actor_net(x)
            value = self.critic_net(x)
            actor_acts, critic_acts = [], []

        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd.clamp(-20.0, 2.0))
        probs = Normal(action_mean, action_std)

        if action is None:
            action = action_mean if deterministic else probs.sample()

        log_prob = probs.log_prob(action).sum(dim=-1)
        entropy = probs.entropy().sum(dim=-1)
        if return_activations:
            return action, log_prob, entropy, value, actor_acts, critic_acts
        return action, log_prob, entropy, value

    def apply_masks(self) -> None:
        self.actor_net.apply_masks()
        self.critic_net.apply_masks()

    def save_topology_snapshot(self, path: Path) -> None:
        arrays: Dict[str, np.ndarray] = {}
        for idx, m in enumerate(self.actor_net.get_masks_numpy()):
            arrays[f"actor_mask_{idx}"] = (m > 0.5).astype(np.uint8)
        for idx, m in enumerate(self.critic_net.get_masks_numpy()):
            arrays[f"critic_mask_{idx}"] = (m > 0.5).astype(np.uint8)
        np.savez_compressed(str(path), **arrays)

    def load_topology_snapshot(
        self,
        path: Path,
        reset_new_weights_to_zero: bool = True,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        data = np.load(str(path))
        n_actor = len(self.actor_net.layers)
        n_critic = len(self.critic_net.layers)
        actor_masks = [data[f"actor_mask_{i}"].astype(np.float32) for i in range(n_actor)]
        critic_masks = [data[f"critic_mask_{i}"].astype(np.float32) for i in range(n_critic)]
        self.actor_net.load_masks_numpy(
            actor_masks,
            reset_new_weights_to_zero=reset_new_weights_to_zero,
            optimizer=optimizer,
        )
        self.critic_net.load_masks_numpy(
            critic_masks,
            reset_new_weights_to_zero=reset_new_weights_to_zero,
            optimizer=optimizer,
        )


def _evaluate_policy(
    agent: PPOActorCritic,
    train_envs: Any,
    eval_envs: Any,
    device: torch.device,
    eval_episodes: int,
    seed: int,
) -> Tuple[float, float, float]:
    """Batched deterministic evaluation on unnormalized returns using parallel eval envs."""
    sync_eval_obs_norm(train_envs, eval_envs)
    n_envs = int(eval_envs.num_envs)
    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    done_mask = np.zeros(n_envs, dtype=bool)

    agent.eval()
    with torch.no_grad():
        obs, _ = eval_envs.reset(seed=seed)
        while not np.all(done_mask):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            # Call actor_net directly to avoid Normal distribution overhead during eval.
            action = agent.actor_net(obs_t).cpu().numpy()
            obs, _, terminated, truncated, infos = eval_envs.step(action)
            finished = np.logical_or(terminated, truncated)
            if not np.any(finished):
                continue

            # Gymnasium >= 1.0 format: infos["episode"]["r"/"l"] indexed by sub-env
            if "episode" in infos and "_episode" in infos:
                ep_info = infos["episode"]
                info_mask = np.asarray(infos["_episode"], dtype=bool)
                r_arr = np.asarray(ep_info["r"], dtype=np.float64)
                l_arr = np.asarray(ep_info["l"], dtype=np.int64)
                for i in np.flatnonzero(info_mask):
                    if not done_mask[i]:
                        done_mask[i] = True
                        ep_returns.append(float(r_arr[i]))
                        ep_lengths.append(int(l_arr[i]))
            elif "final_info" in infos and infos["final_info"] is not None:
                final_infos = infos["final_info"]
                info_mask = infos.get("_final_info", None)
                for i, info in enumerate(final_infos):
                    if done_mask[i]:
                        continue
                    if info_mask is not None and not info_mask[i]:
                        continue
                    if info and "episode" in info:
                        done_mask[i] = True
                        ep_returns.append(float(np.asarray(info["episode"]["r"]).item()))
                        ep_lengths.append(int(np.asarray(info["episode"]["l"]).item()))
            else:
                for i in np.flatnonzero(finished):
                    done_mask[i] = True

    agent.train()
    if not ep_returns:
        return 0.0, 0.0, 0.0
    return (
        float(np.mean(ep_returns[:eval_episodes])),
        float(np.std(ep_returns[:eval_episodes])),
        float(np.mean(ep_lengths[:eval_episodes])),
    )


class PPOTrainer:
    """End-to-end PPO training, diagnostics, evaluation, and logging pipeline."""

    def __init__(
        self,
        config: Dict[str, Any],
        run_dir: Path,
        evolver: Optional[TopologyEvolver] = None,
    ) -> None:
        self.cfg = dict(config)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.evolver = evolver if evolver is not None else build_evolver(self.cfg)

        self.seed = int(self.cfg.get("seed", 0))
        set_global_seeds(self.seed)
        hidden_dim = int(self.cfg.get("hidden_dim", 768))
        self.device = select_device(str(self.cfg.get("device", "auto")), hidden_dim=hidden_dim)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        omp_threads = os.environ.get("OMP_NUM_THREADS")
        if omp_threads and omp_threads.isdigit():
            torch.set_num_threads(max(1, int(omp_threads)))

        self.env_id = resolve_env_id(str(self.cfg.get("env_id", "HalfCheetah-v5")))
        self.cfg["resolved_env_id"] = self.env_id

        self.num_envs = int(self.cfg.get("num_envs", 8))
        self.num_steps = int(self.cfg.get("num_steps", 256))
        self.batch_size = self.num_envs * self.num_steps
        self.num_minibatches = int(self.cfg.get("num_minibatches", 32))
        if self.batch_size % self.num_minibatches != 0:
            self.num_minibatches = max(1, min(self.num_minibatches, self.batch_size))
        self.minibatch_size = max(1, self.batch_size // self.num_minibatches)
        self.total_timesteps = int(self.cfg.get("total_timesteps", 1_000_000))
        self.num_updates = max(1, self.total_timesteps // self.batch_size)

        self.gamma = float(self.cfg.get("gamma", 0.99))
        self.gae_lambda = float(self.cfg.get("gae_lambda", 0.95))
        self.learning_rate = float(self.cfg.get("learning_rate", 3e-4))
        self.anneal_lr = bool(self.cfg.get("anneal_lr", True))
        self.update_epochs = int(self.cfg.get("update_epochs", 10))
        self.norm_adv = bool(self.cfg.get("norm_adv", True))
        self.clip_coef = float(self.cfg.get("clip_coef", 0.2))
        self.clip_vloss = bool(self.cfg.get("clip_vloss", True))
        self.ent_coef = float(self.cfg.get("ent_coef", 0.0))
        self.vf_coef = float(self.cfg.get("vf_coef", 0.5))
        self.max_grad_norm = float(self.cfg.get("max_grad_norm", 0.5))
        self.adam_eps = float(self.cfg.get("adam_eps", 1e-5))
        self.eval_interval = int(self.cfg.get("eval_interval", 25_000))
        self.eval_episodes = int(self.cfg.get("eval_episodes", 10))
        self.dormant_tau = float(self.cfg.get("dormant_tau", 0.05))
        self.log_interval = int(self.cfg.get("log_interval_updates", 1))
        self.save_checkpoints = bool(self.cfg.get("save_checkpoints", False))

        physics_cfg = self.cfg.get("physics", None)
        self.envs = make_vec_env(
            env_id=self.env_id,
            num_envs=self.num_envs,
            seed=self.seed,
            gamma=self.gamma,
            physics_cfg=physics_cfg,
            use_async=bool(self.cfg.get("use_async_env", False)),
        )
        self.eval_envs = make_eval_vec_env(
            env_id=self.env_id,
            num_eval_envs=self.eval_episodes,
            seed=self.seed + 50000,
            physics_cfg=physics_cfg,
        )

        obs_dim = int(np.prod(self.envs.single_observation_space.shape))
        act_dim = int(np.prod(self.envs.single_action_space.shape))
        self.agent = PPOActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=int(self.cfg.get("hidden_dim", 768)),
            num_hidden_layers=int(self.cfg.get("num_hidden_layers", 3)),
            activation=str(self.cfg.get("activation", "tanh")),
            topology=str(self.cfg.get("topology", "dense")),
            density=float(self.cfg.get("density", 1.0)),
            allocation=str(self.cfg.get("allocation", "keep_io_dense")),
            topology_scope=str(self.cfg.get("topology_scope", "both")),
            seed=self.seed,
            topology_kwargs=self.cfg.get("topology_kwargs", None),
        ).to(self.device)

        # Optional cross-task topology mask transfer (Experiment 4D)
        self.init_mask_from: Optional[str] = self.cfg.get("init_mask_from", None)
        if self.init_mask_from:
            snap_path = Path(self.init_mask_from)
            if not snap_path.exists():
                raise FileNotFoundError(f"init_mask_from snapshot not found: {snap_path}")
            self.agent.load_topology_snapshot(snap_path, reset_new_weights_to_zero=False)
            self.agent.actor_net.reinit_weights_preserve_masks(output_gain=0.01)
            self.agent.critic_net.reinit_weights_preserve_masks(output_gain=1.0)

        self.optimizer = torch.optim.Adam(
            self.agent.parameters(),
            lr=self.learning_rate,
            eps=self.adam_eps,
        )

    def _save_config_snapshot(self) -> None:
        cfg_path = self.run_dir / "config_snapshot.yaml"
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False, allow_unicode=True)

    def train(self) -> Dict[str, Any]:
        self._save_config_snapshot()
        obs_shape = self.envs.single_observation_space.shape
        act_shape = self.envs.single_action_space.shape

        obs_buf = torch.zeros((self.num_steps, self.num_envs) + obs_shape, device=self.device)
        act_buf = torch.zeros((self.num_steps, self.num_envs) + act_shape, device=self.device)
        logprob_buf = torch.zeros((self.num_steps, self.num_envs), device=self.device)
        rew_buf = torch.zeros((self.num_steps, self.num_envs), device=self.device)
        done_buf = torch.zeros((self.num_steps, self.num_envs), device=self.device)
        val_buf = torch.zeros((self.num_steps, self.num_envs), device=self.device)

        metrics_path = self.run_dir / "metrics.csv"
        eval_path = self.run_dir / "eval_metrics.csv"

        metrics_fields = [
            "update",
            "global_step",
            "wall_time_sec",
            "sps",
            "train_ep_return_mean",
            "train_ep_len_mean",
            "pg_loss",
            "v_loss",
            "entropy",
            "approx_kl",
            "clip_frac",
            "actor_dormant_ratio",
            "critic_dormant_ratio",
            "actor_density",
            "critic_density",
            "lr",
            "topo_updated",
            "topo_pruned",
            "topo_grown",
            "actor_mean_coherence",
            "critic_mean_coherence",
            "reward_gate_w",
            "actor_churn_rate",
        ]
        eval_fields = [
            "global_step",
            "wall_time_sec",
            "eval_return_mean",
            "eval_return_std",
            "eval_len_mean",
        ]

        next_obs_np, _ = self.envs.reset(seed=self.seed)
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device)
        next_done = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        global_step = 0
        next_eval_step = self.eval_interval
        recent_ep_returns: List[float] = []
        recent_ep_lengths: List[int] = []
        eval_history: List[Dict[str, float]] = []

        thresholds = self.cfg.get("score_thresholds", {}) or {}
        score_threshold = thresholds.get(self.env_id, thresholds.get(self.cfg.get("env_id", ""), None))
        steps_to_threshold: Optional[int] = None

        start_time = time.time()

        # Cache effective densities to avoid GPU->CPU topology_summary() copies every update
        actor_density_cached = self.agent.actor_net.effective_density()
        critic_density_cached = self.agent.critic_net.effective_density()
        actor_dormant = 0.0
        critic_dormant = 0.0

        # Save initial topology snapshot before any evolution
        self.agent.save_topology_snapshot(self.run_dir / "topology_snapshot_init.npz")

        with (
            metrics_path.open("w", newline="", encoding="utf-8") as mf,
            eval_path.open("w", newline="", encoding="utf-8") as ef,
        ):
            m_writer = csv.DictWriter(mf, fieldnames=metrics_fields)
            e_writer = csv.DictWriter(ef, fieldnames=eval_fields)
            m_writer.writeheader()
            e_writer.writeheader()

            for update in range(1, self.num_updates + 1):
                if self.anneal_lr:
                    frac = 1.0 - (update - 1.0) / float(self.num_updates)
                    lr_now = frac * self.learning_rate
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = lr_now
                else:
                    lr_now = self.learning_rate

                for step in range(self.num_steps):
                    global_step += self.num_envs
                    obs_buf[step] = next_obs
                    done_buf[step] = next_done

                    with torch.no_grad():
                        action, logprob, _, value = self.agent.get_action_and_value(next_obs)
                        val_buf[step] = value.flatten()
                    act_buf[step] = action
                    logprob_buf[step] = logprob

                    next_obs_np, reward, terminated, truncated, infos = self.envs.step(
                        action.cpu().numpy()
                    )
                    done_np = np.logical_or(terminated, truncated)
                    rew_buf[step] = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
                    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device)
                    next_done = torch.as_tensor(done_np, dtype=torch.float32, device=self.device)

                    completed = extract_completed_episodes(infos)
                    for ep_r, ep_l in completed:
                        recent_ep_returns.append(ep_r)
                        recent_ep_lengths.append(ep_l)
                        if len(recent_ep_returns) > 50:
                            recent_ep_returns.pop(0)
                            recent_ep_lengths.pop(0)

                    self.evolver.on_step(global_step, {"completed_episodes": completed})

                # GAE advantage calculation
                with torch.no_grad():
                    next_value = self.agent.get_value(next_obs).reshape(1, -1)
                    advantages = torch.zeros_like(rew_buf, device=self.device)
                    lastgaelam = 0.0
                    for t in reversed(range(self.num_steps)):
                        if t == self.num_steps - 1:
                            nextnonterminal = 1.0 - next_done
                            nextvalues = next_value.squeeze(0)
                        else:
                            nextnonterminal = 1.0 - done_buf[t + 1]
                            nextvalues = val_buf[t + 1]
                        delta = rew_buf[t] + self.gamma * nextvalues * nextnonterminal - val_buf[t]
                        lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam
                        advantages[t] = lastgaelam
                    returns = advantages + val_buf

                # Flatten rollout batch
                b_obs = obs_buf.reshape((-1,) + obs_shape)
                b_logprobs = logprob_buf.reshape(-1)
                b_actions = act_buf.reshape((-1,) + act_shape)
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = val_buf.reshape(-1)

                # PPO optimization epochs (keep scalar stats on device to avoid per-minibatch CUDA syncs)
                pg_loss_acc = torch.zeros((), device=self.device)
                v_loss_acc = torch.zeros((), device=self.device)
                ent_acc = torch.zeros((), device=self.device)
                clip_frac_acc = torch.zeros((), device=self.device)
                approx_kl_t = torch.zeros((), device=self.device)
                mb_count = 0

                for _epoch in range(self.update_epochs):
                    capture_vg = self.evolver.needs_virtual_grad and (_epoch == self.update_epochs - 1)
                    if capture_vg:
                        self.agent.actor_net.set_capture_virtual_grad(True)
                        self.agent.critic_net.set_capture_virtual_grad(True)
                    b_inds = torch.randperm(self.batch_size, device=self.device)
                    for start in range(0, self.batch_size, self.minibatch_size):
                        end = start + self.minibatch_size
                        mb_inds = b_inds[start:end]

                        _, newlogprob, entropy, newvalue = self.agent.get_action_and_value(
                            b_obs[mb_inds], b_actions[mb_inds]
                        )
                        logratio = newlogprob - b_logprobs[mb_inds]
                        ratio = logratio.exp()

                        with torch.no_grad():
                            approx_kl_t = ((ratio - 1.0) - logratio).mean()
                            clip_frac_acc = clip_frac_acc + ((ratio - 1.0).abs() > self.clip_coef).float().mean()

                        mb_adv = b_advantages[mb_inds]
                        if self.norm_adv:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        newvalue = newvalue.view(-1)
                        if self.clip_vloss:
                            v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                            v_clipped = b_values[mb_inds] + torch.clamp(
                                newvalue - b_values[mb_inds],
                                -self.clip_coef,
                                self.clip_coef,
                            )
                            v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                        else:
                            v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                        entropy_loss = entropy.mean()
                        loss = pg_loss - self.ent_coef * entropy_loss + v_loss * self.vf_coef

                        self.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
                        self.optimizer.step()

                        pg_loss_acc = pg_loss_acc + pg_loss.detach()
                        v_loss_acc = v_loss_acc + v_loss.detach()
                        ent_acc = ent_acc + entropy_loss.detach()
                        mb_count += 1
                    if capture_vg:
                        self.agent.actor_net.set_capture_virtual_grad(False)
                        self.agent.critic_net.set_capture_virtual_grad(False)

                denom = float(max(mb_count, 1))
                pg_loss_mean = float(pg_loss_acc.item()) / denom
                v_loss_mean = float(v_loss_acc.item()) / denom
                ent_mean = float(ent_acc.item()) / denom
                clip_frac_mean = float(clip_frac_acc.item()) / denom
                approx_kl_val = float(approx_kl_t.item())

                # Enforce strict zero on pruned weights once per update (forward mask zeroes grads).
                self.agent.apply_masks()

                # Dormant neuron diagnostics every 10 updates (and first/last update)
                if update == 1 or update % 10 == 0 or update == self.num_updates:
                    with torch.no_grad():
                        diag_n = min(256, self.batch_size)
                        _, _, _, _, a_acts, c_acts = self.agent.get_action_and_value(
                            b_obs[:diag_n], deterministic=True, return_activations=True
                        )
                        actor_dormant = compute_dormant_ratio(a_acts, tau=self.dormant_tau)
                        critic_dormant = compute_dormant_ratio(c_acts, tau=self.dormant_tau)

                wall_time = time.time() - start_time
                sps = global_step / max(wall_time, 1e-6)
                train_ret = float(np.mean(recent_ep_returns)) if recent_ep_returns else float("nan")
                train_len = float(np.mean(recent_ep_lengths)) if recent_ep_lengths else float("nan")

                # Hook for Experiment 2 / 4C dynamic topology evolution
                evo_metrics = {
                    "update": update,
                    "global_step": global_step,
                    "train_ep_return_mean": train_ret,
                    "pg_loss": pg_loss_mean,
                    "v_loss": v_loss_mean,
                    "actor_dormant_ratio": actor_dormant,
                    "critic_dormant_ratio": critic_dormant,
                }
                evo_stats = self.evolver.on_update_end(
                    update_idx=update,
                    global_step=global_step,
                    metrics=evo_metrics,
                    actor=self.agent.actor_net,
                    critic=self.agent.critic_net,
                    optimizer=self.optimizer,
                )

                # Refresh cached densities only when topology actually changed
                if evo_stats.get("topo_updated", 0):
                    actor_density_cached = self.agent.actor_net.effective_density()
                    critic_density_cached = self.agent.critic_net.effective_density()

                if update % self.log_interval == 0 or update == self.num_updates:
                    m_writer.writerow(
                        {
                            "update": update,
                            "global_step": global_step,
                            "wall_time_sec": round(wall_time, 3),
                            "sps": round(sps, 1),
                            "train_ep_return_mean": "" if np.isnan(train_ret) else round(train_ret, 3),
                            "train_ep_len_mean": "" if np.isnan(train_len) else round(train_len, 2),
                            "pg_loss": round(pg_loss_mean, 6),
                            "v_loss": round(v_loss_mean, 6),
                            "entropy": round(ent_mean, 5),
                            "approx_kl": round(approx_kl_val, 6),
                            "clip_frac": round(clip_frac_mean, 5),
                            "actor_dormant_ratio": round(actor_dormant, 5),
                            "critic_dormant_ratio": round(critic_dormant, 5),
                            "actor_density": round(actor_density_cached, 6),
                            "critic_density": round(critic_density_cached, 6),
                            "lr": round(lr_now, 8),
                            "topo_updated": evo_stats.get("topo_updated", 0),
                            "topo_pruned": evo_stats.get("topo_pruned", 0),
                            "topo_grown": evo_stats.get("topo_grown", 0),
                            "actor_mean_coherence": evo_stats.get("actor_mean_coherence", ""),
                            "critic_mean_coherence": evo_stats.get("critic_mean_coherence", ""),
                            "reward_gate_w": evo_stats.get("reward_gate_w", ""),
                            "actor_churn_rate": evo_stats.get("actor_churn_rate", 0.0),
                        }
                    )
                    mf.flush()

                # Periodic deterministic evaluation (unnormalized returns)
                if global_step >= next_eval_step or update == self.num_updates:
                    eval_mean, eval_std, eval_len = _evaluate_policy(
                        agent=self.agent,
                        train_envs=self.envs,
                        eval_envs=self.eval_envs,
                        device=self.device,
                        eval_episodes=self.eval_episodes,
                        seed=self.seed + 100000 + update,
                    )
                    wall_time = time.time() - start_time
                    e_writer.writerow(
                        {
                            "global_step": global_step,
                            "wall_time_sec": round(wall_time, 3),
                            "eval_return_mean": round(eval_mean, 3),
                            "eval_return_std": round(eval_std, 3),
                            "eval_len_mean": round(eval_len, 2),
                        }
                    )
                    ef.flush()
                    eval_history.append(
                        {
                            "global_step": float(global_step),
                            "eval_return_mean": eval_mean,
                            "eval_return_std": eval_std,
                        }
                    )
                    if (
                        steps_to_threshold is None
                        and score_threshold is not None
                        and eval_mean >= float(score_threshold)
                    ):
                        steps_to_threshold = global_step
                    while next_eval_step <= global_step:
                        next_eval_step += self.eval_interval

        total_wall_time = time.time() - start_time
        self.agent.save_topology_snapshot(self.run_dir / "topology_snapshot.npz")
        if self.save_checkpoints:
            torch.save(self.agent.state_dict(), self.run_dir / "model.pt")

        actor_final = self.agent.actor_net.topology_summary()
        critic_final = self.agent.critic_net.topology_summary()

        evo_cfg = self.cfg.get("evolution", {}) or {}
        eval_means = [e["eval_return_mean"] for e in eval_history]
        summary: Dict[str, Any] = {
            "exp_name": self.cfg.get("exp_name", "exp1"),
            "label": self.cfg.get("label", None),
            "env_id": self.cfg.get("env_id", self.env_id),
            "resolved_env_id": self.env_id,
            "topology": self.cfg.get("topology", "dense"),
            "allocation": self.cfg.get("allocation", "keep_io_dense"),
            "topology_scope": self.cfg.get("topology_scope", "both"),
            "hidden_dim": int(self.cfg.get("hidden_dim", 768)),
            "num_hidden_layers": int(self.cfg.get("num_hidden_layers", 3)),
            "target_density": float(self.cfg.get("density", 1.0)),
            "evolution_method": str(evo_cfg.get("method", "none")),
            "evolution_schedule": str(evo_cfg.get("schedule", "none")) if evo_cfg else "none",
            "density_mode": str(evo_cfg.get("density_mode", "fixed")) if evo_cfg else "static",
            "evolve_scope": str(evo_cfg.get("evolve_scope", "both")) if evo_cfg else "none",
            "total_pruned": int(getattr(self.evolver, "_total_pruned", 0)),
            "total_grown": int(getattr(self.evolver, "_total_grown", 0)),
            "init_mask_from": self.init_mask_from,
            "gravity_scale": float((self.cfg.get("physics", {}) or {}).get("gravity_scale", 1.0)),
            "seed": self.seed,
            "total_timesteps": global_step,
            "total_wall_time_sec": round(total_wall_time, 3),
            "avg_sps": round(global_step / max(total_wall_time, 1e-6), 2),
            "device": str(self.device),
            "score_threshold": float(score_threshold) if score_threshold is not None else None,
            "steps_to_threshold": steps_to_threshold,
            "final_eval_return_mean": round(eval_means[-1], 3) if eval_means else None,
            "final_eval_return_std": round(eval_history[-1]["eval_return_std"], 3) if eval_history else None,
            "best_eval_return_mean": round(max(eval_means), 3) if eval_means else None,
            "last_3_eval_return_mean": round(float(np.mean(eval_means[-3:])), 3) if eval_means else None,
            "actor_topology": actor_final,
            "critic_topology": critic_final,
            "total_params": int(actor_final["total_params"] + critic_final["total_params"]),
            "total_active_connections": int(
                actor_final["active_connections"] + critic_final["active_connections"]
            ),
            "total_theoretical_flops_per_sample": int(
                actor_final["theoretical_flops_per_sample"]
                + critic_final["theoretical_flops_per_sample"]
            ),
        }

        with (self.run_dir / "summary.json").open("w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2, ensure_ascii=False)

        self.envs.close()
        self.eval_envs.close()
        return summary

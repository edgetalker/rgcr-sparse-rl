"""Original RGCR (Reward-Gated Gradient Coherence Rewiring) and dynamic topology baselines."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.evolution.base import NoOpEvolver, TopologyEvolver
from src.topology.layers import MaskedLinear, TopologyMLP

VALID_METHODS = ("none", "rgcr", "random_rewire", "mag_rewire")
VALID_SCHEDULES = ("periodic", "perf_triggered", "age_protected")
VALID_DENSITY_MODES = ("fixed", "gradual")
VALID_REGROW_MODES = ("coherence", "random")
VALID_EVOLVE_SCOPES = ("both", "actor_only", "critic_only")


class _NetTracker:
    """Lazily tracks per-edge reward-gated gradient momentum, energy, and age for one MLP."""

    def __init__(
        self,
        mlp: TopologyMLP,
        beta: float = 0.9,
        eps: float = 1e-8,
        track_grad: bool = True,
        track_age: bool = False,
    ) -> None:
        self.beta = float(beta)
        self.eps = float(eps)
        self.track_grad = bool(track_grad)
        self.track_age = bool(track_age)
        self.mom: List[Optional[torch.Tensor]] = []
        self.energy: List[Optional[torch.Tensor]] = []
        self.age: List[Optional[torch.Tensor]] = []
        self.has_grad: List[bool] = []
        for layer in mlp.get_masked_layers():
            shape = layer.mask.shape
            dev = layer.mask.device
            self.mom.append(torch.zeros(shape, dtype=torch.float32, device=dev) if self.track_grad else None)
            self.energy.append(torch.zeros(shape, dtype=torch.float32, device=dev) if self.track_grad else None)
            self.age.append(torch.zeros(shape, dtype=torch.int32, device=dev) if self.track_age else None)
            self.has_grad.append(False)

    @torch.no_grad()
    def update_ages(self, mlp: TopologyMLP) -> None:
        if not self.track_age:
            return
        for idx, layer in enumerate(mlp.get_masked_layers()):
            age_t = self.age[idx]
            if age_t is None:
                continue
            active = layer.mask > 0.5
            age_t[active] += 1
            age_t[~active] = 0

    @torch.no_grad()
    def update_stats(self, vgrads: List[Optional[torch.Tensor]], gate_w: float) -> None:
        if not self.track_grad:
            return
        b = self.beta
        one_minus_b = 1.0 - b
        for idx, g in enumerate(vgrads):
            if g is None:
                continue
            mom_t = self.mom[idx]
            eng_t = self.energy[idx]
            if mom_t is None or eng_t is None:
                continue
            gf = g.detach().float()
            mom_t.mul_(b).add_(gf, alpha=one_minus_b * gate_w)
            eng_t.mul_(b).add_(gf.abs(), alpha=one_minus_b * gate_w)
            self.has_grad[idx] = True

    @torch.no_grad()
    def coherence(self, layer_idx: int) -> torch.Tensor:
        mom_t = self.mom[layer_idx]
        eng_t = self.energy[layer_idx]
        assert mom_t is not None and eng_t is not None
        return mom_t.abs() / (eng_t + self.eps)

    @torch.no_grad()
    def mean_active_coherence(self, mlp: TopologyMLP, layer_indices: List[int]) -> float:
        if not self.track_grad:
            return 0.0
        vals: List[float] = []
        layers = mlp.get_masked_layers()
        for idx in layer_indices:
            if not self.has_grad[idx]:
                continue
            active = layers[idx].mask > 0.5
            if active.any():
                c = self.coherence(idx)[active]
                vals.append(float(c.mean().item()))
        return float(np.mean(vals)) if vals else 0.0

    @torch.no_grad()
    def reset_grown_state(self, layer_idx: int, grown_mask: torch.Tensor) -> None:
        if not grown_mask.any():
            return
        if self.track_age and self.age[layer_idx] is not None:
            self.age[layer_idx].masked_fill_(grown_mask, 0)
        if self.track_grad and self.mom[layer_idx] is not None and self.energy[layer_idx] is not None:
            self.mom[layer_idx].masked_fill_(grown_mask, 0.0)
            self.energy[layer_idx].masked_fill_(grown_mask, 0.0)


class DynamicTopologyEvolver(TopologyEvolver):
    """Unified dynamic topology optimizer implementing RGCR and clean baseline/ablation modes."""

    def __init__(
        self,
        method: str = "rgcr",
        schedule: str = "periodic",
        density_mode: str = "fixed",
        init_density: float = 0.2,
        final_density: float = 0.2,
        evolve_scope: str = "both",
        warmup_steps: int = 100_000,
        end_step: int = 850_000,
        interval_updates: int = 20,
        prune_frac: float = 0.20,
        alpha: float = 0.5,
        beta: float = 0.9,
        gate_kappa: float = 1.5,
        coherence_eps: float = 0.05,
        use_reward_gate: bool = True,
        no_rewire: bool = False,
        regrow_mode: str = "coherence",
        keep_io_dense: bool = True,
        perf_patience: int = 2,
        min_cooldown_updates: int = 15,
        min_age_updates: int = 40,
        seed: int = 0,
    ) -> None:
        if method not in VALID_METHODS or method == "none":
            raise ValueError(f"Invalid method '{method}'. Choose from {VALID_METHODS}.")
        if schedule not in VALID_SCHEDULES:
            raise ValueError(f"Invalid schedule '{schedule}'. Choose from {VALID_SCHEDULES}.")
        if density_mode not in VALID_DENSITY_MODES:
            raise ValueError(f"Invalid density_mode '{density_mode}'. Choose from {VALID_DENSITY_MODES}.")
        if regrow_mode not in VALID_REGROW_MODES:
            raise ValueError(f"Invalid regrow_mode '{regrow_mode}'. Choose from {VALID_REGROW_MODES}.")
        if evolve_scope not in VALID_EVOLVE_SCOPES:
            raise ValueError(f"Invalid evolve_scope '{evolve_scope}'. Choose from {VALID_EVOLVE_SCOPES}.")

        self.method = method
        self.schedule = schedule
        self.density_mode = density_mode
        self.init_density = float(init_density)
        self.final_density = float(final_density)
        self.evolve_scope = evolve_scope
        self.warmup_steps = int(warmup_steps)
        self.end_step = int(end_step)
        self.interval_updates = max(1, int(interval_updates))
        self.prune_frac = float(np.clip(prune_frac, 0.0, 0.9))
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.beta = float(np.clip(beta, 0.0, 0.999))
        self.gate_kappa = float(gate_kappa)
        self.coherence_eps = float(coherence_eps)
        self.use_reward_gate = bool(use_reward_gate)
        self.no_rewire = bool(no_rewire)
        self.regrow_mode = regrow_mode
        self.keep_io_dense = bool(keep_io_dense)
        self.perf_patience = max(1, int(perf_patience))
        self.min_cooldown_updates = max(1, int(min_cooldown_updates))
        self.min_age_updates = max(0, int(min_age_updates))

        # Baseline overrides keep comparisons strictly controlled
        if self.method == "random_rewire":
            self.regrow_mode = "random"
            self.use_reward_gate = False
        elif self.method == "mag_rewire":
            self.regrow_mode = "random"
            self.use_reward_gate = False
            self.alpha = 1.0

        self.seed = int(seed)
        self._torch_gen: Optional[torch.Generator] = None
        self._torch_gen_device: Optional[torch.device] = None
        self._actor_tracker: Optional[_NetTracker] = None
        self._critic_tracker: Optional[_NetTracker] = None

        # Reward-gate running baseline (EMA mean & variance of rolling episode returns)
        self._rew_ema_mean: Optional[float] = None
        self._rew_ema_var: float = 1.0
        self._rew_ema_beta: float = 0.85

        # Schedule state
        self._last_evolve_update: int = -10**9
        self._best_rew_ema: float = -1e18
        self._stagnation_count: int = 0
        self._total_pruned: int = 0
        self._total_grown: int = 0

    @property
    def needs_virtual_grad(self) -> bool:
        return self.method == "rgcr"

    def on_step(self, global_step: int, info: Dict[str, Any]) -> None:
        return None

    def _rand_on_device(self, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        if self._torch_gen is None or self._torch_gen_device != device:
            try:
                gen = torch.Generator(device=device)
                gen.manual_seed(self.seed + 777)
                self._torch_gen = gen
                self._torch_gen_device = device
            except RuntimeError:
                self._torch_gen = None
                self._torch_gen_device = device
        if self._torch_gen is not None:
            return torch.rand(shape, device=device, generator=self._torch_gen)
        return torch.rand(shape, device=device)

    def _ensure_trackers(self, actor: TopologyMLP, critic: TopologyMLP) -> None:
        track_grad = self.needs_virtual_grad
        track_age = self.schedule == "age_protected" and self.min_age_updates > 0
        if self._actor_tracker is None:
            self._actor_tracker = _NetTracker(actor, beta=self.beta, track_grad=track_grad, track_age=track_age)
        if self._critic_tracker is None:
            self._critic_tracker = _NetTracker(critic, beta=self.beta, track_grad=track_grad, track_age=track_age)

    def _update_reward_gate(self, train_ret: float) -> float:
        if np.isnan(train_ret):
            return 0.5
        if self._rew_ema_mean is None:
            self._rew_ema_mean = float(train_ret)
            self._rew_ema_var = max(abs(float(train_ret)) * 0.25, 1.0) ** 2
            return 0.5
        diff = float(train_ret) - self._rew_ema_mean
        std = math.sqrt(max(self._rew_ema_var, 1e-6))
        z = float(np.clip(diff / (std + 1e-6), -6.0, 6.0))
        self._rew_ema_mean = self._rew_ema_beta * self._rew_ema_mean + (1.0 - self._rew_ema_beta) * float(train_ret)
        self._rew_ema_var = self._rew_ema_beta * self._rew_ema_var + (1.0 - self._rew_ema_beta) * (diff * diff)
        if not self.use_reward_gate:
            return 1.0
        return float(1.0 / (1.0 + math.exp(-self.gate_kappa * z)))

    def _cosine_rewire_frac(self, global_step: int) -> float:
        if global_step <= self.warmup_steps:
            return self.prune_frac
        if global_step >= self.end_step:
            return 0.0
        progress = (global_step - self.warmup_steps) / float(max(self.end_step - self.warmup_steps, 1))
        return float(self.prune_frac * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def _target_hidden_density(self, global_step: int) -> float:
        if self.density_mode == "fixed":
            return self.final_density
        if global_step <= self.warmup_steps:
            return self.init_density
        if global_step >= self.end_step:
            return self.final_density
        progress = (global_step - self.warmup_steps) / float(max(self.end_step - self.warmup_steps, 1))
        # Zhu & Gupta cubic gradual sparsity schedule
        return float(self.final_density + (self.init_density - self.final_density) * ((1.0 - progress) ** 3))

    def _should_trigger(self, update_idx: int, global_step: int, train_ret: float) -> bool:
        if global_step < self.warmup_steps or global_step > self.end_step:
            return False

        # In gradual mode we always track cubic decay on periodic cadence.
        if self.density_mode == "gradual" and self.schedule != "perf_triggered":
            return (update_idx - self._last_evolve_update) >= self.interval_updates

        if self.schedule in ("periodic", "age_protected"):
            return (update_idx - self._last_evolve_update) >= self.interval_updates

        # schedule == "perf_triggered"
        if (update_idx - self._last_evolve_update) < self.min_cooldown_updates:
            return False
        if np.isnan(train_ret) or self._rew_ema_mean is None:
            return False
        if self._rew_ema_mean > self._best_rew_ema + 1e-3:
            self._best_rew_ema = self._rew_ema_mean
            self._stagnation_count = 0
            return False
        self._stagnation_count += 1
        if self._stagnation_count >= self.perf_patience:
            self._stagnation_count = 0
            return True
        return False

    def _evolve_layer_indices(self, mlp: TopologyMLP) -> List[int]:
        n = len(mlp.get_masked_layers())
        if self.keep_io_dense and n > 2:
            return list(range(1, n - 1))
        return list(range(n))

    @torch.no_grad()
    def _evolve_mlp(
        self,
        mlp: TopologyMLP,
        tracker: _NetTracker,
        global_step: int,
        optimizer: torch.optim.Optimizer,
    ) -> Tuple[int, int, float]:
        layers = mlp.get_masked_layers()
        indices = self._evolve_layer_indices(mlp)
        rewire_frac = self._cosine_rewire_frac(global_step)
        total_pruned = 0
        total_grown = 0
        total_active_before = 0

        for idx in indices:
            layer: MaskedLinear = layers[idx]
            old_mask = layer.mask > 0.5
            out_d, in_d = old_mask.shape
            cap = out_d * in_d
            n_active = int(old_mask.sum().item())
            total_active_before += n_active
            if n_active <= out_d:
                continue

            # Determine desired edge count after this step
            if self.density_mode == "gradual":
                target_d = self._target_hidden_density(global_step)
                target_k = int(np.clip(round(target_d * cap), out_d, cap))
                # Always prune down at least to target_k; allow extra churn when rewiring is enabled
                if self.no_rewire:
                    n_prune = max(0, n_active - target_k)
                    n_grow = 0
                else:
                    n_churn = min(int(round(rewire_frac * target_k)), max(0, cap - target_k))
                    net_drop = max(0, n_active - target_k)
                    n_prune = min(n_active - out_d, net_drop + n_churn)
                    n_grow = max(0, target_k - (n_active - n_prune))
            else:
                if self.no_rewire:
                    n_prune = 0
                    n_grow = 0
                else:
                    n_prune = int(round(rewire_frac * n_active))
                    n_prune = min(n_prune, n_active - out_d, cap - n_active)
                    n_grow = n_prune

            if n_prune <= 0 and n_grow <= 0:
                continue

            # Compute pruning scores on active edges (higher = keep, lower = prune)
            w_abs = layer.weight.detach().abs()
            active_w_mean = float(w_abs[old_mask].mean().item()) + 1e-8
            w_norm = w_abs / active_w_mean

            if self.method == "random_rewire":
                prune_score = self._rand_on_device((out_d, in_d), old_mask.device)
            elif self.method == "mag_rewire":
                prune_score = w_norm
            else:
                # RGCR dimensionless pruning score: (|w|/mean|w|)^alpha * (c + eps)^(1-alpha)
                coh = tracker.coherence(idx).clamp(0.0, 1.0)
                if self.alpha >= 0.999:
                    prune_score = w_norm
                elif self.alpha <= 0.001:
                    prune_score = coh + self.coherence_eps
                else:
                    prune_score = (w_norm + 1e-8).pow(self.alpha) * (coh + self.coherence_eps).pow(1.0 - self.alpha)

            # Protect the strongest active edge in each output row to guarantee zero dead rows
            row_masked = torch.where(old_mask, prune_score, torch.full_like(prune_score, -1e9))
            keep_col = row_masked.argmax(dim=1)
            protected = torch.zeros_like(old_mask)
            protected.scatter_(1, keep_col.unsqueeze(1), True)

            # Age protection (Exp 4C)
            if self.schedule == "age_protected" and self.min_age_updates > 0 and tracker.age[idx] is not None:
                too_young = tracker.age[idx] < self.min_age_updates
                protected = protected | (old_mask & too_young)

            eligible_prune = old_mask & (~protected)
            n_elig_prune = int(eligible_prune.sum().item())
            actual_prune = min(n_prune, n_elig_prune)

            new_mask = old_mask.clone()
            pruned_mask = torch.zeros_like(old_mask)
            if actual_prune > 0:
                elig_idx = torch.nonzero(eligible_prune.view(-1), as_tuple=False).squeeze(1)
                elig_scores = prune_score.view(-1)[elig_idx]
                _, low_pos = torch.topk(elig_scores, k=actual_prune, largest=False)
                drop_flat = elig_idx[low_pos]
                new_mask.view(-1)[drop_flat] = False
                pruned_mask.view(-1)[drop_flat] = True

            # Adjust regrowth so exact target edge count is maintained
            if self.no_rewire:
                actual_grow = 0
            elif self.density_mode == "fixed":
                actual_grow = actual_prune
            else:
                target_d = self._target_hidden_density(global_step)
                target_k = int(np.clip(round(target_d * cap), out_d, cap))
                actual_grow = max(0, target_k - int(new_mask.sum().item()))

            # Do not immediately re-add edges dropped in this exact step
            eligible_grow = (~old_mask)
            elig_grow_idx = torch.nonzero(eligible_grow.view(-1), as_tuple=False).squeeze(1)
            actual_grow = min(actual_grow, int(elig_grow_idx.numel()))

            grown_mask = torch.zeros_like(old_mask)
            if actual_grow > 0:
                if self.regrow_mode == "coherence" and self.method == "rgcr" and tracker.has_grad[idx]:
                    # I_grow = |m| * c = m^2 / (v + eps)
                    m_abs = tracker.mom[idx].abs()
                    coh = tracker.coherence(idx).clamp(0.0, 1.0)
                    grow_score = (m_abs * coh).view(-1)[elig_grow_idx]
                    _, top_pos = torch.topk(grow_score, k=actual_grow, largest=True)
                    add_flat = elig_grow_idx[top_pos]
                else:
                    # On-device uniform random sampling without replacement via random scores + topk
                    rand_vals = self._rand_on_device((int(elig_grow_idx.numel()),), old_mask.device)
                    _, add_pos = torch.topk(rand_vals, k=actual_grow, largest=True)
                    add_flat = elig_grow_idx[add_pos]
                new_mask.view(-1)[add_flat] = True
                grown_mask.view(-1)[add_flat] = True

            p_cnt, g_cnt = layer.set_mask(
                new_mask.float(),
                reset_new_weights_to_zero=True,
                optimizer=optimizer,
            )
            tracker.reset_grown_state(idx, grown_mask)
            total_pruned += p_cnt
            total_grown += g_cnt

        churn = float(total_pruned / max(total_active_before, 1))
        return total_pruned, total_grown, churn

    def on_update_end(
        self,
        update_idx: int,
        global_step: int,
        metrics: Dict[str, Any],
        actor: nn.Module,
        critic: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, Any]:
        assert isinstance(actor, TopologyMLP) and isinstance(critic, TopologyMLP)
        self._ensure_trackers(actor, critic)
        assert self._actor_tracker is not None and self._critic_tracker is not None

        self._actor_tracker.update_ages(actor)
        self._critic_tracker.update_ages(critic)

        train_ret = float(metrics.get("train_ep_return_mean", float("nan")))
        gate_w = self._update_reward_gate(train_ret)

        if self.needs_virtual_grad:
            actor_vgrads = actor.consume_virtual_grads()
            critic_vgrads = critic.consume_virtual_grads()
            self._actor_tracker.update_stats(actor_vgrads, gate_w=gate_w)
            self._critic_tracker.update_stats(critic_vgrads, gate_w=gate_w)

        a_idx = self._evolve_layer_indices(actor)
        c_idx = self._evolve_layer_indices(critic)
        a_coh = self._actor_tracker.mean_active_coherence(actor, a_idx) if self.needs_virtual_grad else 0.0
        c_coh = self._critic_tracker.mean_active_coherence(critic, c_idx) if self.needs_virtual_grad else 0.0

        updated = 0
        pruned_total = 0
        grown_total = 0
        a_churn = 0.0

        if self._should_trigger(update_idx, global_step, train_ret):
            updated = 1
            self._last_evolve_update = update_idx
            if self.evolve_scope in ("both", "actor_only"):
                ap, ag, a_churn = self._evolve_mlp(actor, self._actor_tracker, global_step, optimizer)
                pruned_total += ap
                grown_total += ag
            if self.evolve_scope in ("both", "critic_only"):
                cp, cg, _ = self._evolve_mlp(critic, self._critic_tracker, global_step, optimizer)
                pruned_total += cp
                grown_total += cg
            self._total_pruned += pruned_total
            self._total_grown += grown_total

        return {
            "topo_updated": updated,
            "topo_pruned": pruned_total,
            "topo_grown": grown_total,
            "actor_mean_coherence": round(a_coh, 5) if self.needs_virtual_grad else "",
            "critic_mean_coherence": round(c_coh, 5) if self.needs_virtual_grad else "",
            "reward_gate_w": round(gate_w, 5) if self.use_reward_gate else "",
            "actor_churn_rate": round(a_churn, 5),
        }


def build_evolver(cfg: Dict[str, Any]) -> TopologyEvolver:
    """Construct a TopologyEvolver from YAML config (defaults to NoOpEvolver)."""
    evo_cfg = cfg.get("evolution", None)
    if not evo_cfg:
        return NoOpEvolver()
    method = str(evo_cfg.get("method", "none")).lower()
    if method in ("none", "", "static"):
        return NoOpEvolver()

    default_density = float(cfg.get("density", 0.2))
    return DynamicTopologyEvolver(
        method=method,
        schedule=str(evo_cfg.get("schedule", "periodic")),
        density_mode=str(evo_cfg.get("density_mode", "fixed")),
        init_density=float(evo_cfg.get("init_density", default_density)),
        final_density=float(evo_cfg.get("final_density", default_density)),
        evolve_scope=str(evo_cfg.get("evolve_scope", "both")),
        warmup_steps=int(evo_cfg.get("warmup_steps", 100_000)),
        end_step=int(evo_cfg.get("end_step", 850_000)),
        interval_updates=int(evo_cfg.get("interval_updates", 20)),
        prune_frac=float(evo_cfg.get("prune_frac", 0.20)),
        alpha=float(evo_cfg.get("alpha", 0.5)),
        beta=float(evo_cfg.get("beta", 0.9)),
        gate_kappa=float(evo_cfg.get("gate_kappa", 1.5)),
        coherence_eps=float(evo_cfg.get("coherence_eps", 0.05)),
        use_reward_gate=bool(evo_cfg.get("use_reward_gate", True)),
        no_rewire=bool(evo_cfg.get("no_rewire", False)),
        regrow_mode=str(evo_cfg.get("regrow_mode", "coherence")),
        keep_io_dense=str(cfg.get("allocation", "keep_io_dense")) == "keep_io_dense",
        perf_patience=int(evo_cfg.get("perf_patience", 2)),
        min_cooldown_updates=int(evo_cfg.get("min_cooldown_updates", 15)),
        min_age_updates=int(evo_cfg.get("min_age_updates", 40)),
        seed=int(cfg.get("seed", 0)),
    )

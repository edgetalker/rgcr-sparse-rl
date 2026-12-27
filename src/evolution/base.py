"""Abstract interface for dynamic topology evolution algorithms (Experiment 2 & 4C)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import torch
import torch.nn as nn


class TopologyEvolver(ABC):
    """Lifecycle hooks connecting RL training feedback to dynamic topology updates."""

    @property
    def needs_virtual_grad(self) -> bool:
        """Whether the evolver needs dense virtual gradients dL/d(W*M) captured during training."""
        return False

    @abstractmethod
    def on_step(self, global_step: int, info: Dict[str, Any]) -> None:
        """Called during rollout collection if step-level statistics are tracked."""

    @abstractmethod
    def on_update_end(
        self,
        update_idx: int,
        global_step: int,
        metrics: Dict[str, Any],
        actor: nn.Module,
        critic: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, Any]:
        """Called after each PPO update; may prune/rewire masks and return log stats."""


class NoOpEvolver(TopologyEvolver):
    """Static-topology placeholder used in Experiment 1 baselines."""

    def on_step(self, global_step: int, info: Dict[str, Any]) -> None:
        return None

    def on_update_end(
        self,
        update_idx: int,
        global_step: int,
        metrics: Dict[str, Any],
        actor: nn.Module,
        critic: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, Any]:
        return {
            "topo_updated": 0,
            "topo_pruned": 0,
            "topo_grown": 0,
            "actor_mean_coherence": "",
            "critic_mean_coherence": "",
            "reward_gate_w": "",
            "actor_churn_rate": 0.0,
        }

"""Masked linear layers and topology-aware MLP architectures."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.topology.masks import build_network_masks, compute_mask_graph_metrics


class MaskedLinear(nn.Module):
    """Linear layer with a binary connectivity mask and Experiment 2 rewiring hooks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        if mask is None:
            init_mask = torch.ones(out_features, in_features, dtype=torch.float32)
        else:
            init_mask = torch.as_tensor(mask, dtype=torch.float32)
            if tuple(init_mask.shape) != (out_features, in_features):
                raise ValueError(
                    f"Mask shape {tuple(init_mask.shape)} does not match "
                    f"expected ({out_features}, {in_features})."
                )
        self.register_buffer("mask", init_mask.clone())
        self._capture_vgrad: bool = False
        self._vgrad_sum: Optional[torch.Tensor] = None
        self._vgrad_count: int = 0
        self.mask_aware_init(gain=float(np.sqrt(2.0)))

    def _accumulate_vgrad(self, grad: torch.Tensor) -> None:
        g = grad.detach()
        if self._vgrad_sum is None:
            self._vgrad_sum = g.clone()
        else:
            self._vgrad_sum.add_(g)
        self._vgrad_count += 1

    def set_capture_virtual_grad(self, enabled: bool) -> None:
        self._capture_vgrad = bool(enabled)

    def consume_virtual_grad(self) -> Optional[torch.Tensor]:
        if self._vgrad_sum is None or self._vgrad_count == 0:
            return None
        avg = self._vgrad_sum / float(self._vgrad_count)
        self._vgrad_sum = None
        self._vgrad_count = 0
        return avg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.weight * self.mask
        if self._capture_vgrad and self.training and w_eff.requires_grad:
            w_eff.register_hook(self._accumulate_vgrad)
        return F.linear(x, w_eff, self.bias)

    @torch.no_grad()
    def apply_mask(self) -> None:
        """Zero out inactive weights in-place after optimizer steps."""
        self.weight.mul_(self.mask)

    @torch.no_grad()
    def mask_aware_init(self, gain: float = float(np.sqrt(2.0))) -> None:
        """Orthogonal init rescaled per output row by sqrt(fan_in / active_fan_in)."""
        nn.init.orthogonal_(self.weight, gain=gain)
        active_fan_in = self.mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        scale = torch.sqrt(float(self.in_features) / active_fan_in)
        self.weight.mul_(scale).mul_(self.mask)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @torch.no_grad()
    def set_mask(
        self,
        new_mask: Union[np.ndarray, torch.Tensor],
        reset_new_weights_to_zero: bool = True,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[int, int]:
        """Update binary mask, handle weight init, and reset Adam states for grown edges."""
        new_m = torch.as_tensor(new_mask, dtype=self.mask.dtype, device=self.mask.device)
        if tuple(new_m.shape) != tuple(self.mask.shape):
            raise ValueError(
                f"New mask shape {tuple(new_m.shape)} does not match {tuple(self.mask.shape)}."
            )

        old_m = self.mask
        pruned = (old_m > 0.5) & (new_m <= 0.5)
        grown = (old_m <= 0.5) & (new_m > 0.5)

        n_pruned = int(pruned.sum().item())
        n_grown = int(grown.sum().item())

        self.mask.copy_(new_m)
        self.weight.masked_fill_(pruned, 0.0)
        if reset_new_weights_to_zero and n_grown > 0:
            self.weight.masked_fill_(grown, 0.0)

        if optimizer is not None and self.weight in optimizer.state:
            state = optimizer.state[self.weight]
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state and isinstance(state[key], torch.Tensor):
                    state[key].masked_fill_(pruned | grown, 0.0)

        return n_pruned, n_grown

    def active_connections(self) -> int:
        return int((self.mask > 0.5).sum().item())

    def total_connections(self) -> int:
        return int(self.mask.numel())

    def density(self) -> float:
        return self.active_connections() / float(max(self.total_connections(), 1))


def compute_dormant_ratio(
    activations: Sequence[torch.Tensor],
    tau: float = 0.05,
    eps: float = 1e-8,
) -> float:
    """Compute normalized mean-absolute-activation dormant neuron ratio (Sokar et al.)."""
    if not activations:
        return 0.0
    ratios: List[float] = []
    for act in activations:
        # act shape: (batch, hidden_dim)
        mean_abs = act.detach().abs().mean(dim=0)
        denom = mean_abs.mean() + eps
        scores = mean_abs / denom
        ratios.append(float((scores <= tau).float().mean().item()))
    return float(np.mean(ratios))


class TopologyMLP(nn.Module):
    """Multi-layer perceptron constructed entirely from MaskedLinear layers."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 768,
        num_hidden_layers: int = 3,
        activation: str = "tanh",
        topology_type: str = "dense",
        target_density: float = 1.0,
        allocation: str = "keep_io_dense",
        seed: int = 0,
        output_gain: float = 1.0,
        topology_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.activation_name = activation.lower()
        self.topology_type = topology_type
        self.target_density = float(target_density)
        self.allocation = allocation
        self.topology_kwargs = dict(topology_kwargs or {})

        dims = [self.in_dim] + [self.hidden_dim] * self.num_hidden_layers + [self.out_dim]
        self.layer_shapes: List[Tuple[int, int]] = [
            (dims[i + 1], dims[i]) for i in range(len(dims) - 1)
        ]

        masks = build_network_masks(
            layer_shapes=self.layer_shapes,
            topology_type=topology_type,
            target_density=target_density,
            seed=seed,
            allocation=allocation,
            topology_kwargs=self.topology_kwargs,
        )

        self.layers = nn.ModuleList()
        hidden_gain = float(np.sqrt(2.0))
        for idx, ((out_d, in_d), m) in enumerate(zip(self.layer_shapes, masks)):
            layer = MaskedLinear(in_d, out_d, mask=m, bias=True)
            gain = output_gain if idx == len(self.layer_shapes) - 1 else hidden_gain
            layer.mask_aware_init(gain=gain)
            self.layers.append(layer)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "tanh":
            return torch.tanh(x)
        if self.activation_name == "relu":
            return F.relu(x)
        if self.activation_name == "silu":
            return F.silu(x)
        raise ValueError(f"Unsupported activation '{self.activation_name}'.")

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        activations: List[torch.Tensor] = []
        h = x
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < n_layers - 1:
                h = self._activate(h)
                if return_activations:
                    activations.append(h)
        if return_activations:
            return h, activations
        return h

    def get_masked_layers(self) -> List[MaskedLinear]:
        return list(self.layers)

    def apply_masks(self) -> None:
        for layer in self.layers:
            layer.apply_mask()

    @torch.no_grad()
    def effective_density(self) -> float:
        """Fast global effective density without GPU->CPU mask copies or graph metrics."""
        active = 0
        total = 0
        for layer in self.layers:
            active += layer.active_connections()
            total += layer.total_connections()
        return active / float(max(total, 1))

    def set_capture_virtual_grad(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.set_capture_virtual_grad(enabled)

    def consume_virtual_grads(self) -> List[Optional[torch.Tensor]]:
        return [layer.consume_virtual_grad() for layer in self.layers]

    def reinit_weights_preserve_masks(self, output_gain: float = 1.0) -> None:
        """Re-initialize all weights using mask-aware init while keeping loaded masks intact."""
        hidden_gain = float(np.sqrt(2.0))
        n = len(self.layers)
        for idx, layer in enumerate(self.layers):
            gain = output_gain if idx == n - 1 else hidden_gain
            layer.mask_aware_init(gain=gain)

    def get_masks_numpy(self) -> List[np.ndarray]:
        return [layer.mask.detach().cpu().numpy().copy() for layer in self.layers]

    def load_masks_numpy(
        self,
        masks: Sequence[np.ndarray],
        reset_new_weights_to_zero: bool = True,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[int, int]:
        if len(masks) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} masks, got {len(masks)}.")
        total_pruned = 0
        total_grown = 0
        for layer, m in zip(self.layers, masks):
            p, g = layer.set_mask(
                m,
                reset_new_weights_to_zero=reset_new_weights_to_zero,
                optimizer=optimizer,
            )
            total_pruned += p
            total_grown += g
        return total_pruned, total_grown

    def topology_summary(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        masks_np = self.get_masks_numpy()
        metrics = compute_mask_graph_metrics(
            masks_np,
            num_modules=int(self.topology_kwargs.get("num_modules", 8)),
        )
        # Forward FLOPs proxy for a single sample: 2 MACs per active connection + bias adds.
        bias_adds = sum(layer.out_features for layer in self.layers)
        theoretical_flops = 2 * metrics["active_connections"] + bias_adds
        metrics["total_params"] = int(total_params)
        metrics["active_params_with_bias"] = int(metrics["active_connections"] + bias_adds)
        metrics["theoretical_flops_per_sample"] = int(theoretical_flops)
        metrics["layer_shapes"] = [list(s) for s in self.layer_shapes]
        return metrics

"""Vectorized static topology mask generators, edge-budget allocators, and graph metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VALID_TOPOLOGIES = ("dense", "random_sparse", "small_world", "modular")
VALID_ALLOCATIONS = ("keep_io_dense", "erk", "uniform")


def build_dense_mask(out_dim: int, in_dim: int) -> np.ndarray:
    """All-ones binary mask of shape (out_dim, in_dim)."""
    return np.ones((out_dim, in_dim), dtype=np.float32)


def build_random_sparse_mask(
    out_dim: int,
    in_dim: int,
    target_edges: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniform random sparse binary mask with exact target_edges active entries."""
    total = out_dim * in_dim
    k = int(np.clip(target_edges, 0, total))
    if k >= total:
        return build_dense_mask(out_dim, in_dim)
    mask_flat = np.zeros(total, dtype=np.float32)
    if k > 0:
        chosen = rng.choice(total, size=k, replace=False)
        mask_flat[chosen] = 1.0
    return mask_flat.reshape(out_dim, in_dim)


def build_small_world_mask(
    out_dim: int,
    in_dim: int,
    target_edges: int,
    rng: np.random.Generator,
    p_rewire: float = 0.15,
) -> np.ndarray:
    """Watts-Strogatz-inspired bipartite ring-lattice + random rewiring with exact edge count."""
    total = out_dim * in_dim
    k = int(np.clip(target_edges, 0, total))
    if k >= total:
        return build_dense_mask(out_dim, in_dim)
    if k == 0:
        return np.zeros((out_dim, in_dim), dtype=np.float32)

    u = np.arange(out_dim, dtype=np.float32) / float(max(out_dim, 1))
    v = np.arange(in_dim, dtype=np.float32) / float(max(in_dim, 1))
    raw_dist = np.abs(u[:, None] - v[None, :])
    ring_dist = np.minimum(raw_dist, 1.0 - raw_dist)

    # Small random jitter breaks ties symmetrically across neurons.
    jitter = rng.uniform(0.0, 1e-5, size=(out_dim, in_dim)).astype(np.float32)
    scores = (ring_dist + jitter).ravel()

    local_idx = np.argpartition(scores, k - 1)[:k]
    mask_flat = np.zeros(total, dtype=np.float32)
    mask_flat[local_idx] = 1.0

    p = float(np.clip(p_rewire, 0.0, 1.0))
    n_swap = int(round(p * k))
    n_inactive = total - k
    n_swap = min(n_swap, k, n_inactive)
    if n_swap > 0:
        active_idx = np.flatnonzero(mask_flat)
        inactive_idx = np.flatnonzero(mask_flat == 0.0)
        drop_sel = rng.choice(active_idx, size=n_swap, replace=False)
        add_sel = rng.choice(inactive_idx, size=n_swap, replace=False)
        mask_flat[drop_sel] = 0.0
        mask_flat[add_sel] = 1.0

    return mask_flat.reshape(out_dim, in_dim)


def _assign_modules(dim: int, num_modules: int) -> np.ndarray:
    """Assign neuron indices [0..dim-1] contiguously into num_modules balanced groups."""
    return (np.arange(dim) * num_modules) // dim


def build_modular_mask(
    out_dim: int,
    in_dim: int,
    target_edges: int,
    rng: np.random.Generator,
    num_modules: int = 8,
    inter_module_ratio: float = 0.15,
) -> np.ndarray:
    """Block-modular sparse mask with controlled inter-module ratio and exact edge count."""
    total = out_dim * in_dim
    k = int(np.clip(target_edges, 0, total))
    if k >= total:
        return build_dense_mask(out_dim, in_dim)
    if k == 0:
        return np.zeros((out_dim, in_dim), dtype=np.float32)

    m = int(min(num_modules, out_dim, in_dim))
    if m < 2:
        return build_random_sparse_mask(out_dim, in_dim, k, rng)

    out_mod = _assign_modules(out_dim, m)
    in_mod = _assign_modules(in_dim, m)
    same_mod = (out_mod[:, None] == in_mod[None, :]).ravel()

    intra_idx = np.flatnonzero(same_mod)
    inter_idx = np.flatnonzero(~same_mod)
    cap_intra = intra_idx.size
    cap_inter = inter_idx.size

    r_inter = float(np.clip(inter_module_ratio, 0.0, 1.0))
    desired_inter = int(round(k * r_inter))
    desired_intra = k - desired_inter

    # Spill overflow gracefully if either pool hits capacity so total == k exactly.
    n_intra = min(desired_intra, cap_intra)
    n_inter = min(desired_inter + (desired_intra - n_intra), cap_inter)
    rem = k - (n_intra + n_inter)
    if rem > 0 and n_intra < cap_intra:
        add = min(rem, cap_intra - n_intra)
        n_intra += add
        rem -= add
    if rem > 0 and n_inter < cap_inter:
        n_inter += min(rem, cap_inter - n_inter)

    mask_flat = np.zeros(total, dtype=np.float32)
    if n_intra > 0:
        mask_flat[rng.choice(intra_idx, size=n_intra, replace=False)] = 1.0
    if n_inter > 0:
        mask_flat[rng.choice(inter_idx, size=n_inter, replace=False)] = 1.0
    return mask_flat.reshape(out_dim, in_dim)


def _distribute_exact(capacities: List[int], weights: np.ndarray, budget: int, mins: List[int]) -> List[int]:
    """Iteratively allocate integer edge counts within [mins[i], capacities[i]] summing to budget."""
    n = len(capacities)
    budget = int(np.clip(budget, sum(mins), sum(capacities)))
    alloc = list(mins)
    remaining = budget - sum(alloc)
    if remaining <= 0:
        return alloc

    w = np.array(weights, dtype=np.float64, copy=True)
    active = np.array([alloc[i] < capacities[i] for i in range(n)], dtype=bool)

    while remaining > 0 and np.any(active):
        w_act = np.where(active, w, 0.0)
        w_sum = float(w_act.sum())
        if w_sum <= 0.0:
            w_act = np.where(active, 1.0, 0.0)
            w_sum = float(w_act.sum())

        raw = remaining * (w_act / w_sum)
        floored = np.floor(raw).astype(int)
        capped = np.zeros(n, dtype=int)
        for i in range(n):
            if not active[i]:
                continue
            headroom = capacities[i] - alloc[i]
            give = min(int(floored[i]), headroom)
            alloc[i] += give
            capped[i] = give
            if alloc[i] >= capacities[i]:
                active[i] = False
        given = int(capped.sum())
        remaining -= given

        if given == 0:
            # Distribute leftover 1-by-1 by largest fractional remainder.
            frac = np.where(active, raw - floored, -1.0)
            order = np.argsort(-frac)
            for idx in order:
                if remaining <= 0:
                    break
                if not active[idx]:
                    continue
                alloc[idx] += 1
                remaining -= 1
                if alloc[idx] >= capacities[idx]:
                    active[idx] = False
    return alloc


def allocate_layer_edges(
    layer_shapes: Sequence[Tuple[int, int]],
    target_density: float,
    allocation: str = "keep_io_dense",
    min_edges_per_layer: int = 1,
) -> List[int]:
    """Compute exact per-layer active edge counts matching the global target density."""
    if allocation not in VALID_ALLOCATIONS:
        raise ValueError(f"Unknown allocation '{allocation}'. Choose from {VALID_ALLOCATIONS}.")
    if not (0.0 < target_density <= 1.0):
        raise ValueError(f"target_density must be in (0, 1], got {target_density}.")

    capacities = [out_d * in_d for out_d, in_d in layer_shapes]
    total_cap = sum(capacities)
    total_budget = int(round(target_density * total_cap))
    mins = [min(min_edges_per_layer, c) for c in capacities]
    total_budget = int(np.clip(total_budget, sum(mins), total_cap))

    if target_density >= 1.0 or total_budget >= total_cap:
        return list(capacities)

    n = len(layer_shapes)
    if allocation == "uniform":
        weights = np.array(capacities, dtype=np.float64)
        return _distribute_exact(capacities, weights, total_budget, mins)

    if allocation == "erk":
        # Erdos-Renyi-Kernel density weight per edge: (in + out) / (in * out)
        # Total expected edges per layer is proportional to (in + out).
        weights = np.array([out_d + in_d for out_d, in_d in layer_shapes], dtype=np.float64)
        return _distribute_exact(capacities, weights, total_budget, mins)

    # allocation == "keep_io_dense"
    if n <= 2:
        weights = np.array([out_d + in_d for out_d, in_d in layer_shapes], dtype=np.float64)
        return _distribute_exact(capacities, weights, total_budget, mins)

    io_cap = capacities[0] + capacities[-1]
    hidden_indices = list(range(1, n - 1))
    hidden_mins = sum(mins[i] for i in hidden_indices)
    if total_budget < io_cap + hidden_mins:
        # Budget too small to keep full I/O dense; fall back gracefully to ERK.
        weights = np.array([out_d + in_d for out_d, in_d in layer_shapes], dtype=np.float64)
        return _distribute_exact(capacities, weights, total_budget, mins)

    alloc = [0] * n
    alloc[0] = capacities[0]
    alloc[-1] = capacities[-1]
    hidden_caps = [capacities[i] for i in hidden_indices]
    hidden_m = [mins[i] for i in hidden_indices]
    hidden_weights = np.array(hidden_caps, dtype=np.float64)
    hidden_alloc = _distribute_exact(hidden_caps, hidden_weights, total_budget - io_cap, hidden_m)
    for idx, val in zip(hidden_indices, hidden_alloc):
        alloc[idx] = val
    return alloc


def build_network_masks(
    layer_shapes: Sequence[Tuple[int, int]],
    topology_type: str,
    target_density: float = 1.0,
    seed: int = 0,
    allocation: str = "keep_io_dense",
    topology_kwargs: Optional[Dict[str, Any]] = None,
) -> List[np.ndarray]:
    """Generate per-layer binary masks for a full MLP architecture."""
    if topology_type not in VALID_TOPOLOGIES:
        raise ValueError(f"Unknown topology_type '{topology_type}'. Choose from {VALID_TOPOLOGIES}.")

    kwargs = topology_kwargs or {}
    if topology_type == "dense":
        return [build_dense_mask(out_d, in_d) for out_d, in_d in layer_shapes]

    rng = np.random.default_rng(seed)
    edge_budgets = allocate_layer_edges(layer_shapes, target_density=target_density, allocation=allocation)
    masks: List[np.ndarray] = []

    for (out_d, in_d), target_k in zip(layer_shapes, edge_budgets):
        if target_k >= out_d * in_d:
            masks.append(build_dense_mask(out_d, in_d))
        elif topology_type == "random_sparse":
            masks.append(build_random_sparse_mask(out_d, in_d, target_k, rng))
        elif topology_type == "small_world":
            masks.append(
                build_small_world_mask(
                    out_d,
                    in_d,
                    target_k,
                    rng,
                    p_rewire=float(kwargs.get("p_rewire", 0.15)),
                )
            )
        elif topology_type == "modular":
            masks.append(
                build_modular_mask(
                    out_d,
                    in_d,
                    target_k,
                    rng,
                    num_modules=int(kwargs.get("num_modules", 8)),
                    inter_module_ratio=float(kwargs.get("inter_module_ratio", 0.15)),
                )
            )
    return masks


def compute_mask_graph_metrics(
    masks: Sequence[np.ndarray],
    num_modules: int = 8,
) -> Dict[str, Any]:
    """Compute structural graph statistics for a sequence of layer binary masks."""
    total_connections = 0
    active_connections = 0
    layer_densities: List[float] = []
    dead_in_neurons = 0
    dead_out_neurons = 0
    in_degree_means: List[float] = []
    in_degree_stds: List[float] = []
    out_degree_means: List[float] = []
    out_degree_stds: List[float] = []
    local_ring_fracs: List[float] = []
    intra_module_fracs: List[float] = []

    for m in masks:
        out_d, in_d = m.shape
        cap = out_d * in_d
        act = int(np.count_nonzero(m > 0.5))
        total_connections += cap
        active_connections += act
        layer_densities.append(act / float(max(cap, 1)))

        in_deg = m.sum(axis=1)   # active inputs per output neuron
        out_deg = m.sum(axis=0)  # active outputs per input neuron
        dead_in_neurons += int(np.sum(in_deg == 0))
        dead_out_neurons += int(np.sum(out_deg == 0))
        in_degree_means.append(float(in_deg.mean()))
        in_degree_stds.append(float(in_deg.std()))
        out_degree_means.append(float(out_deg.mean()))
        out_degree_stds.append(float(out_deg.std()))

        if out_d == in_d and out_d >= 4 and act > 0:
            # Local ring fraction: fraction of active edges within circular distance <= 0.125
            idx = np.arange(out_d, dtype=np.float32) / float(out_d)
            dist = np.abs(idx[:, None] - idx[None, :])
            ring_dist = np.minimum(dist, 1.0 - dist)
            local_edges = float(np.sum((m > 0.5) & (ring_dist <= 0.125)))
            local_ring_fracs.append(local_edges / float(act))

            # Modularity proxy: fraction of active edges inside the same contiguous block
            k_mod = int(min(num_modules, out_d))
            if k_mod >= 2:
                grp = _assign_modules(out_d, k_mod)
                same = grp[:, None] == grp[None, :]
                intra_edges = float(np.sum((m > 0.5) & same))
                intra_module_fracs.append(intra_edges / float(act))

    return {
        "total_connections": int(total_connections),
        "active_connections": int(active_connections),
        "effective_density": float(active_connections / max(total_connections, 1)),
        "layer_densities": layer_densities,
        "dead_in_neurons": int(dead_in_neurons),
        "dead_out_neurons": int(dead_out_neurons),
        "in_degree_mean": float(np.mean(in_degree_means)) if in_degree_means else 0.0,
        "in_degree_std": float(np.mean(in_degree_stds)) if in_degree_stds else 0.0,
        "out_degree_mean": float(np.mean(out_degree_means)) if out_degree_means else 0.0,
        "out_degree_std": float(np.mean(out_degree_stds)) if out_degree_stds else 0.0,
        "local_ring_frac": float(np.mean(local_ring_fracs)) if local_ring_fracs else 0.0,
        "intra_module_frac": float(np.mean(intra_module_fracs)) if intra_module_fracs else 0.0,
    }

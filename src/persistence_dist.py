"""
Single-parameter persistence coherence (the ``persistence_dist`` mode).

For each scalar field the order-1, L2-ground-metric Wasserstein distance between
the sublevel (and, on the negated fields, superlevel) lower-star persistence
diagrams measures how faithfully the per-field topology is reconstructed. The
distance is computed with the autograd-differentiable "detach the combinatorics,
keep the geometry" construction (:func:`differentiable_persistence_distance`), so
the very same function serves both as an evaluation diagnostic (with detached
inputs it reproduces the former GUDHI ``wasserstein_distance`` values to machine
precision) and as a training objective (with autograd-tracked inputs it
backpropagates to the field values).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from coherence_common import (
    _base_simplices,
    _diagram_wasserstein_diff,
    _lower_star_diagram_tensor,
    _lower_star_generators,
    compute_adjacency_matrix,
)


def differentiable_persistence_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dim: int = 0,
    order: float = 1.0,
) -> torch.Tensor:
    """Autograd-differentiable per-field single-parameter persistence distance.

    For each scalar field the degree-``dim`` lower-star persistence diagram of the
    generated and reference values is built on the shared Alpha complex of
    ``coords`` and their order-``order`` Wasserstein distance (L2 ground metric,
    finite bars only) is returned. With detached inputs it reproduces the detached
    GUDHI Wasserstein values; with autograd-tracked inputs it backpropagates to the
    field values.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        dim: Homological degree (0 = connected components).
        order: Wasserstein order.

    Returns:
        Tensor of shape (C,) with one differentiable distance per field.
    """
    return differentiable_persistence_distances(x_gen, x_ref, coords, (int(dim),), order=order)[int(dim)]


def differentiable_persistence_distances(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dims: Sequence[int],
    order: float = 1.0,
) -> Dict[int, torch.Tensor]:
    """Per-field single-parameter persistence distances for several degrees in one pass.

    This is the multi-degree core of :func:`differentiable_persistence_distance`.
    For each field the lower-star persistence is reduced *once* (see
    :func:`_lower_star_generators`), and the generators for every requested degree
    in ``dims`` are read off that single reduction. Requesting ``dims=(0, 1)``
    therefore yields the H0 and H1 per-field distances for roughly the price of one
    reduction, halving the work relative to two separate single-degree calls.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        dims: Homological degrees to evaluate (e.g. ``(0, 1)``).
        order: Wasserstein order.

    Returns:
        Dict ``{degree: (C,) tensor}``; each tensor is differentiable, with one
        distance per field.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)
    if x_gen.shape != x_ref.shape:
        raise ValueError(f"Shape mismatch: {tuple(x_gen.shape)} vs {tuple(x_ref.shape)}")

    dims = tuple(int(d) for d in dims)
    base = _base_simplices(coords)
    C = x_gen.shape[1]
    per_dim: Dict[int, List[torch.Tensor]] = {d: [] for d in dims}
    for c in range(C):
        vg = x_gen[:, c]
        vr = x_ref[:, c]
        gens_g = _lower_star_generators(vg.detach().cpu().numpy(), base, dims)
        gens_r = _lower_star_generators(vr.detach().cpu().numpy(), base, dims)
        for d, (fin_g, _), (fin_r, _) in zip(dims, gens_g, gens_r):
            dgm_g = _lower_star_diagram_tensor(vg, fin_g, np.zeros((0,), np.int64), cap=None)
            dgm_r = _lower_star_diagram_tensor(vr, fin_r, np.zeros((0,), np.int64), cap=None)
            per_dim[d].append(_diagram_wasserstein_diff(dgm_g, dgm_r, order=float(order), metric="l2"))
    return {d: torch.stack(per_dim[d]) for d in dims}


def compute_persistence_distance(x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """
    Per-field single-parameter persistence distance (degree 0, order 1).

    Thin wrapper around :func:`differentiable_persistence_distance` fixing the
    degree-0 / order-1 convention used by the persistence coherence diagnostics.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).
    Returns:
        torch.Tensor: The per-field persistence distance, shape (C,).
    """
    return differentiable_persistence_distance(x_gen, x_ref, coords, dim=0, order=1.0)


def compute_persistence_coherence(x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Single-parameter persistence coherence between generated and reference fields.

    For each scalar field, the order-1 Wasserstein distance between the sublevel
    (and, on the negated fields, superlevel) persistence diagrams measures how
    faithfully the per-field topology is reconstructed. The point-cloud adjacency
    matrix is also returned so callers can visualize the sublevel/superlevel
    connected-component "blobs".

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        Dict[str, torch.Tensor]: per-channel sublevel/superlevel persistence
        distances, their means, and the adjacency matrix.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    # Adjacency matrix for the point cloud (used for blob visualizations).
    adjacency_matrix = compute_adjacency_matrix(coords)  # Shape: (N, N)

    persistence_distance_sublevel = compute_persistence_distance(x_gen, x_ref, coords)  # Shape: (C,)
    persistence_distance_superlevel = compute_persistence_distance(-x_gen, -x_ref, coords)  # Shape: (C,)

    return {
        "persistence_distance_sublevel": persistence_distance_sublevel,
        "persistence_distance_superlevel": persistence_distance_superlevel,
        "marginal_persistence_sublevel": persistence_distance_sublevel.mean(),
        "marginal_persistence_superlevel": persistence_distance_superlevel.mean(),
        "adjacency_matrix": adjacency_matrix,
    }

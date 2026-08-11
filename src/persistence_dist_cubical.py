"""
Single-parameter persistence coherence on a **cubical** complex
(the ``persistence_dist_cubical`` mode).

The grid-native twin of :mod:`persistence_dist`, and the "self" (per-field)
counterpart of :mod:`fibered_dist_cubical`'s "mutual" (per-pair) term. The
distance is unchanged: for each scalar field the order-1, L2-ground-metric
Wasserstein distance between the sublevel (and, on the negated fields,
superlevel) lower-star persistence diagrams, finite bars only. Only the complex
the filtration is built on changes -- the cubical complex of the regular grid
instead of the Alpha complex of the point cloud.

Why a separate complex. On a perfectly regular grid the Delaunay triangulation
underlying the Alpha complex is degenerate: every grid square has four cocircular
corners, so the diagonal that splits it is an arbitrary tie-break, and the H0/H1
barcodes inherit that arbitrary connectivity. The cubical complex is the
canonical structure for gridded scalar fields (vertices are grid points, edges
join axis-neighbors, squares fill the cells, nothing is tie-broken) and is also
cheaper -- no Delaunay construction, and roughly a 3x faster reduction at
128x128. See the extended note in :mod:`coherence_common`.

As in :mod:`persistence_dist`, the distance uses the autograd-differentiable
"detach the combinatorics, keep the geometry" construction, so the same function
serves as an evaluation diagnostic (with detached inputs it reproduces the GUDHI
Wasserstein values to machine precision) and as a training objective (with
autograd-tracked inputs it backpropagates to the field values).

:func:`differentiable_persistence_cubical_distances` keeps the signature of its
Alpha-complex namesake ``persistence_dist.differentiable_persistence_distances``,
so it is a drop-in swap for callers such as
``direct_coherence_loss.TopologicalLoss``.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
from scipy.sparse import csr_matrix

from coherence_common import (
    _base_cubical,
    _cubical_generators,
    _diagram_wasserstein_diff,
    _lower_star_diagram_tensor,
    compute_cubical_adjacency_matrix,
)


def differentiable_persistence_cubical_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dim: int = 0,
    order: float = 1.0,
) -> torch.Tensor:
    """Autograd-differentiable per-field persistence distance on the cubical complex.

    For each scalar field the degree-``dim`` lower-star persistence diagram of the
    generated and reference values is built on the cubical complex of the grid
    recovered from ``coords``, and their order-``order`` Wasserstein distance (L2
    ground metric, finite bars only) is returned. With detached inputs it
    reproduces the detached GUDHI Wasserstein values; with autograd-tracked inputs
    it backpropagates to the field values.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D); must form a complete regular grid.
        dim: Homological degree (0 = connected components).
        order: Wasserstein order.

    Returns:
        Tensor of shape (C,) with one differentiable distance per field.
    """
    return differentiable_persistence_cubical_distances(
        x_gen, x_ref, coords, (int(dim),), order=order
    )[int(dim)]


def differentiable_persistence_cubical_distances(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dims: Sequence[int],
    order: float = 1.0,
) -> Dict[int, torch.Tensor]:
    """Per-field cubical persistence distances for several degrees in one pass.

    Signature-compatible with
    :func:`persistence_dist.differentiable_persistence_distances`, of which this is
    the cubical-complex backend; only the complex differs. For each field the
    cubical lower-star persistence is reduced *once* (see
    :func:`coherence_common._cubical_generators`) and the generators for every
    requested degree in ``dims`` are read off that single reduction, so
    ``dims=(0, 1)`` yields the H0 and H1 per-field distances for roughly the price
    of one reduction.

    Essential bars are dropped (``cap=None``), matching the finite-only diagrams
    the Alpha-complex mode compares -- so the two backends differ only in the
    complex, not in the diagram convention.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D); must form a complete regular grid.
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
    grid = _base_cubical(coords)
    C = x_gen.shape[1]
    no_essential = np.zeros((0,), np.int64)
    per_dim: Dict[int, List[torch.Tensor]] = {d: [] for d in dims}
    for c in range(C):
        vg = x_gen[:, c]
        vr = x_ref[:, c]
        gens_g = _cubical_generators(vg.detach().cpu().numpy(), grid, dims)
        gens_r = _cubical_generators(vr.detach().cpu().numpy(), grid, dims)
        for d, (fin_g, _), (fin_r, _) in zip(dims, gens_g, gens_r):
            dgm_g = _lower_star_diagram_tensor(vg, fin_g, no_essential, cap=None)
            dgm_r = _lower_star_diagram_tensor(vr, fin_r, no_essential, cap=None)
            per_dim[d].append(_diagram_wasserstein_diff(dgm_g, dgm_r, order=float(order), metric="l2"))
    return {d: torch.stack(per_dim[d]) for d in dims}


def compute_persistence_cubical_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
) -> torch.Tensor:
    """
    Per-field cubical persistence distance (degree 0, order 1).

    Thin wrapper around :func:`differentiable_persistence_cubical_distance` fixing
    the degree-0 / order-1 convention used by the persistence coherence
    diagnostics.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values,
            shape (N, D); must form a complete regular grid.
    Returns:
        torch.Tensor: The per-field persistence distance, shape (C,).
    """
    return differentiable_persistence_cubical_distance(x_gen, x_ref, coords, dim=0, order=1.0)


def compute_persistence_cubical_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Single-parameter persistence coherence on a cubical complex.

    For each scalar field, the order-1 Wasserstein distance between the sublevel
    (and, on the negated fields, superlevel) cubical persistence diagrams measures
    how faithfully the per-field topology is reconstructed. The grid adjacency
    matrix is also returned so callers can visualize the sublevel/superlevel
    connected-component "blobs" -- here the cubical 1-skeleton (axis-neighbors,
    i.e. 4-connectivity in 2D) rather than the Alpha-complex edges, so the blobs
    match the H0 bars this mode actually measures.

    The key layout is identical to the Alpha-complex mode
    (``persistence_dist.compute_persistence_coherence``), so both drive the same
    evaluation plots and can be compared directly.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values,
            shape (N, D); must form a complete regular grid (e.g. the 128x128
            active-emulsion dataset).

    Returns:
        Dict[str, torch.Tensor]: per-channel sublevel/superlevel persistence
        distances, their means, and the grid adjacency matrix.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    # Cubical 1-skeleton of the grid (used for blob visualizations).
    adjacency_matrix: csr_matrix = compute_cubical_adjacency_matrix(coords)  # Shape: (N, N)

    persistence_distance_sublevel = compute_persistence_cubical_distance(x_gen, x_ref, coords)  # Shape: (C,)
    persistence_distance_superlevel = compute_persistence_cubical_distance(-x_gen, -x_ref, coords)  # Shape: (C,)

    return {
        "persistence_distance_sublevel": persistence_distance_sublevel,
        "persistence_distance_superlevel": persistence_distance_superlevel,
        "marginal_persistence_sublevel": persistence_distance_sublevel.mean(),
        "marginal_persistence_superlevel": persistence_distance_superlevel.mean(),
        "adjacency_matrix": adjacency_matrix,
    }

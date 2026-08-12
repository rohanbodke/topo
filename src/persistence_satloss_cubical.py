"""
Spatially-aware single-parameter persistence distance on a **cubical** complex
(the ``persistence_satloss_cubical`` mode).

The grid-native twin of :mod:`persistence_satloss`, and the "self" (per-field)
counterpart of :mod:`fibered_satloss_cubical`'s "mutual" (per-pair) term. It
completes the square over the two independent choices -- which complex the
filtration is built on, and whether the diagram matching is spatially aware:

===================  ==========================  ==================================
                     Alpha complex               cubical complex
===================  ==========================  ==================================
plain matching       ``persistence_dist``        ``persistence_dist_cubical``
spatial matching     ``persistence_satloss``     ``persistence_satloss_cubical``
===================  ==========================  ==================================

The distance is unchanged from :mod:`persistence_satloss`: per scalar field,
min-max normalized against its reference, the order-1, L1-ground-metric
Wasserstein distance between the sublevel (and, on the negated fields, superlevel)
lower-star persistence diagrams, essential bars included under a shared cap, with
each bar-to-bar cost modified by the domain separation of the two bars'
**creators** (their birth vertices) via
:func:`coherence_common._plan_spatial_matching`. Only the complex the filtration
is built on changes -- the cubical complex of the regular grid instead of the
Alpha complex of the point cloud.

Why a separate complex. On a perfectly regular grid the Delaunay triangulation
underlying the Alpha complex is degenerate: every grid square has four cocircular
corners, so the diagonal that splits it is an arbitrary tie-break, and the H0/H1
barcodes inherit that arbitrary connectivity. The cubical complex is the canonical
structure for gridded scalar fields (vertices are grid points, edges join
axis-neighbors, squares fill the cells, nothing is tie-broken) and is also cheaper
-- no Delaunay construction, and roughly a 3x faster reduction at 128x128. See the
extended note in :mod:`coherence_common`.

Why the spatial machinery transfers unchanged. The creator-separation term needs
one thing from the filtration backend: the *point index* of each bar's birth
vertex, so its domain position can be looked up. :func:`_cubical_generators`
already reports its generators in the caller's point index space (it maps them
back through ``grid.grid_to_point``), exactly as
:func:`_lower_star_generators` does, so
:func:`coherence_common._creator_coords` and the spatially-aware matching are
reused verbatim -- this module differs from :mod:`persistence_satloss` only in
which two ``coherence_common`` helpers build the generators.

The switch is arguably a small improvement to what the spatial term *means* here,
not just to its cost. A creator is only as well-defined as the neighborhood that
declares it a local minimum: on the Alpha complex of a grid that neighborhood
depends on the arbitrary square-splitting diagonal, so which vertex of a flat-ish
basin is named the creator (and hence the position the spatial term anchors to)
is partly a tie-break artifact. On the cubical complex it is the 4-neighborhood,
which carries no such arbitrariness.

``lambda_spatial=0.0`` under ``spatial_mode="multiplicative"`` switches the
spatial term off exactly (the weight becomes the constant 1), reproducing
:mod:`obsolete.persistence_dist_cubical` bitwise -- that module shares this one's
L1 ground metric and reference min-max normalization, so the spatial term is the
only difference between them. The same holds for :mod:`persistence_satloss` and
:mod:`obsolete.persistence_dist`, and for the same reason: the self term is
measured on the same ground metric and the same value scale as the fibered mutual
term. See the ``persistence_satloss`` module docstring for both choices and for
the discussion of ``spatial_mode``; all of it carries over unchanged, since none
of it depends on the complex.

:func:`differentiable_persistence_satloss_cubical_distances` keeps the signature
of its Alpha-complex namesake
``persistence_satloss.differentiable_persistence_satloss_distances``, so it is a
drop-in swap.
"""

from __future__ import annotations

from typing import Dict, Sequence

# NumPy must be imported before torch: in the `tda` environment importing torch
# first makes a later `import multipers` fail to resolve GLIBCXX against the
# system libstdc++. Every module here keeps that order.
import numpy as np  # noqa: F401
import torch
from scipy.sparse import csr_matrix

from coherence_common import (
    _base_cubical,
    _cubical_generators,
    _persistence_satloss_engine,
    compute_cubical_adjacency_matrix,
)


def differentiable_persistence_satloss_cubical_distances(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dims: Sequence[int],
    order: float = 1.0,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> Dict[int, torch.Tensor]:
    """Spatially-aware per-field persistence distances for several degrees in one pass.

    The distance -- the reference min-max normalization, the L1 ground metric, the
    creator-separation term, and the single reduction per field that serves every
    requested degree -- is :func:`coherence_common._persistence_satloss_engine`;
    this function only pins the filtration to the cubical complex of the regular
    grid, which is the sole difference from :mod:`persistence_satloss`.

    Essential bars are included under a shared cap, so the creator positions are
    requested for them too and stay row-aligned with the diagram tensor. An
    essential bar's creator is the vertex it was born at -- the field's global
    minimum in H0 -- so the spatial term also penalizes putting that extremum in
    the wrong place.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D); must form a complete regular grid.
        dims: Homological degrees to evaluate (e.g. ``(0, 1)``).
        order: Wasserstein order.
        lambda_spatial: Strength of the creator-separation term. 0.0 switches the
            spatial term off exactly, reproducing ``persistence_dist_cubical``
            bitwise (see the module docstring).
        spatial_mode: ``"multiplicative"`` (SATLoss-style) or ``"additive"``
            (geometric lifting).

    Returns:
        Dict ``{degree: (C,) tensor}``; each tensor is differentiable, with one
        distance per field.
    """
    grid = _base_cubical(torch.squeeze(coords))
    return _persistence_satloss_engine(
        x_gen, x_ref, coords, dims, float(order), lambda_spatial, spatial_mode,
        reduce_fn=lambda values, d: _cubical_generators(values, grid, d),
    )


def differentiable_persistence_satloss_cubical_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dim: int = 0,
    order: float = 1.0,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """Single-degree wrapper around :func:`differentiable_persistence_satloss_cubical_distances`.

    When several degrees are needed at once (e.g. H0 and H1) call that helper
    directly to share the cubical reduction instead of invoking this per degree.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D); must form a complete regular grid.
        dim: Homological degree (0 = connected components).
        order: Wasserstein order.
        lambda_spatial: Strength of the creator-separation term. 0.0 switches the
            spatial term off exactly, reproducing ``persistence_dist_cubical``
            bitwise (see the module docstring).
        spatial_mode: ``"multiplicative"`` (SATLoss-style) or ``"additive"``
            (geometric lifting).

    Returns:
        Tensor of shape (C,) with one differentiable distance per field.
    """
    return differentiable_persistence_satloss_cubical_distances(
        x_gen, x_ref, coords, (int(dim),), order=order,
        lambda_spatial=lambda_spatial, spatial_mode=spatial_mode,
    )[int(dim)]


def compute_persistence_satloss_cubical_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """
    Spatially-aware per-field cubical persistence distance (degree 0, order 1).

    Thin wrapper around
    :func:`differentiable_persistence_satloss_cubical_distance` fixing the
    degree-0 / order-1 convention used by the persistence coherence diagnostics,
    mirroring :func:`persistence_dist_cubical.compute_persistence_cubical_distance`.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values,
            shape (N, D); must form a complete regular grid.
        lambda_spatial (float): Strength of the creator-separation term.
        spatial_mode (str): ``"multiplicative"`` or ``"additive"``.
    Returns:
        torch.Tensor: The per-field persistence distance, shape (C,).
    """
    return differentiable_persistence_satloss_cubical_distance(
        x_gen, x_ref, coords, dim=0, order=1.0,
        lambda_spatial=lambda_spatial, spatial_mode=spatial_mode,
    )


def compute_persistence_satloss_cubical_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> Dict[str, torch.Tensor]:
    """
    Spatially-aware single-parameter persistence coherence on a cubical complex.

    Key layout deliberately matches
    :func:`persistence_satloss.compute_persistence_satloss_coherence` (and hence
    :func:`persistence_dist.compute_persistence_coherence`) so all of them drive
    the same evaluation plots and can be compared directly. As in
    :mod:`persistence_dist_cubical` the adjacency matrix returned for the
    connected-component "blob" visualizations is the cubical 1-skeleton
    (axis-neighbors, i.e. 4-connectivity in 2D) rather than the Alpha-complex
    edges, so the blobs match the H0 bars this mode actually measures.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values,
            shape (N, D); must form a complete regular grid (e.g. the 128x128
            active-emulsion dataset).
        lambda_spatial (float): Strength of the creator-separation term. 0.0
            switches the spatial term off exactly, reproducing
            ``persistence_dist_cubical`` bitwise (see the module docstring).
        spatial_mode (str): ``"multiplicative"`` (SATLoss-style) or ``"additive"``
            (geometric lifting).

    Returns:
        Dict[str, torch.Tensor]: per-channel sublevel/superlevel persistence
        distances, their means, the grid adjacency matrix, and the spatial strength.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    # Cubical 1-skeleton of the grid (used for blob visualizations).
    adjacency_matrix: csr_matrix = compute_cubical_adjacency_matrix(coords)  # Shape: (N, N)

    persistence_distance_sublevel = compute_persistence_satloss_cubical_distance(
        x_gen, x_ref, coords, lambda_spatial, spatial_mode
    )  # Shape: (C,)
    persistence_distance_superlevel = compute_persistence_satloss_cubical_distance(
        -x_gen, -x_ref, coords, lambda_spatial, spatial_mode
    )  # Shape: (C,)

    return {
        "persistence_distance_sublevel": persistence_distance_sublevel,
        "persistence_distance_superlevel": persistence_distance_superlevel,
        "marginal_persistence_sublevel": persistence_distance_sublevel.mean(),
        "marginal_persistence_superlevel": persistence_distance_superlevel.mean(),
        "adjacency_matrix": adjacency_matrix,
        "persistence_lambda_spatial": torch.tensor(float(lambda_spatial)),
    }

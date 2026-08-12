"""
Pairwise fibered-barcode matching-distance coherence on a **cubical** complex --
differentiable version (the ``fibered_dist_cubical`` mode).

This is the grid-native twin of :mod:`fibered_dist`. The distance computed is the
same one: the 2-parameter lower-star bifiltration of a field pair (field_i,
field_j) is fibered along a deterministic fan of monotone lines, the restriction
to each line is an ordinary 1-parameter module whose fibered barcode is compared
with an order-1 Wasserstein distance (L1 ground metric, diagonal cost = bar
length), and the per-line distances are averaged -- the 1-sliced-Wasserstein
matching distance. Only the underlying complex changes.

Why a separate complex. :mod:`fibered_dist` builds the filtration on the Alpha
complex of the point cloud, which is the right choice for scattered points but a
poor one for data that already lives on a regular grid (the active-emulsion
``run_*.npz`` dataset is 128x128, see
:class:`helpers.ActiveEmulsionNPZDataset`). On a perfectly regular grid the
Delaunay triangulation underlying the Alpha complex is degenerate -- every grid
square has four cocircular corners, so the diagonal chosen to split it is an
arbitrary tie-break -- and the resulting H0/H1 barcodes inherit that arbitrary
8-ish connectivity. The cubical complex is the canonical structure for gridded
scalar fields: vertices are grid points, edges join 4-neighbors, squares fill the
cells, and nothing is tie-broken. It is also markedly cheaper -- for 128x128 one
lower-star reduction costs roughly 17 ms against roughly 49 ms for the Alpha
complex (which additionally has to push ~10^5 per-simplex filtration values back
into a GUDHI simplex tree from Python on every call), and the fibered inner loop
runs that reduction hundreds of times per snapshot. On a real ``data_half_885``
snapshot the full wrapper below runs in ~12 s against ~38 s for :mod:`fibered_dist`.

Differentiability works exactly as in :mod:`fibered_dist`: "detach the
combinatorics, keep the geometry". The grid recovery and the cubical lower-star
generators live in :mod:`coherence_common` next to their Alpha-complex
counterparts (:func:`coherence_common._base_cubical` /
:func:`coherence_common._cubical_generators`, shared with
:mod:`persistence_dist_cubical`); because they report generators as *point*
indices, the very same
:func:`coherence_common._lower_star_diagram_tensor` /
:func:`coherence_common._diagram_wasserstein_diff` machinery turns them into
differentiable birth/death coordinates and a differentiable matching cost.

The module deliberately mirrors :mod:`fibered_dist` line for line (as
:mod:`fibered_dist_multipers` does for the multipers reference) so the three
implementations stay independent and can be verified against each other.
:func:`_fibered_distance_matrices` keeps the signature of its Alpha-complex
namesake, so it is a drop-in swap for callers such as
``direct_coherence_loss.TopologicalLoss``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

# NumPy must be imported before torch: in the `tda` environment importing torch
# first makes a later `import multipers` fail to resolve GLIBCXX against the
# system libstdc++, which breaks the hilbert/rank/fibered_dist_multipers modes for
# any entry point that reaches this module first. Every module here keeps that
# order, so the import below stays even though the array work is all torch-side.
import numpy as np  # noqa: F401
import torch

from coherence_common import (
    _base_cubical,
    _cubical_generators,
    _fibered_line_fan,
    _lower_star_diagram_tensor,
    _offdiag_mean,
)
from obsolete.coherence_common_obsolete import _diagram_wasserstein_diff


def _fibered_distance_matrices(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int,
    degrees: Sequence[int],
    superlevel: bool,
    rng: Optional[np.random.Generator] = None,
) -> Dict[int, torch.Tensor]:
    """Cubical fibered matching-distance matrices for several homological degrees.

    Signature-compatible with :func:`fibered_dist._fibered_distance_matrices`, of
    which this is the cubical-complex backend; only the complex differs. The line
    reduction is performed once per (pair, slice line) and the fibered barcodes
    for *every* degree in ``degrees`` are read off a single cubical persistence
    computation (see :func:`_cubical_generators`), so ``degrees=(0, 1)`` yields
    the H0 and H1 matching distances for the price of one reduction.

    ``rng`` chooses the slice lines exactly as in the Alpha-complex backend:
    ``None`` gives the fixed evenly-spaced fan, a
    :class:`numpy.random.Generator` draws ``num_directions`` fibers uniformly at
    random per field pair, re-drawn on every call.

    Returns a dict ``{degree: [C, C] tensor}``; each matrix is symmetric,
    differentiable, and has a zero diagonal.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)
    if x_gen.shape != x_ref.shape:
        raise ValueError(f"Shape mismatch: {tuple(x_gen.shape)} vs {tuple(x_ref.shape)}")

    degrees = tuple(int(d) for d in degrees)
    sign = -1.0 if superlevel else 1.0
    xg = sign * x_gen
    xr = sign * x_ref
    C = x_gen.shape[1]

    grid = _base_cubical(coords)
    eps = torch.finfo(x_gen.dtype).eps

    def _norm(field_g: torch.Tensor, field_r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ref = field_r.detach()
        lo = ref.min()
        span = (ref.max() - lo).clamp_min(eps)
        return (field_g - lo) / span, (field_r - lo) / span

    # pair_vals[degree][(i, j)] -> scalar matching distance for that field pair.
    pair_vals: Dict[int, Dict[Tuple[int, int], torch.Tensor]] = {d: {} for d in degrees}
    for i in range(C):
        for j in range(i + 1, C):
            vi_g, vi_r = _norm(xg[:, i], xr[:, i])
            vj_g, vj_r = _norm(xg[:, j], xr[:, j])
            basepoints, directions = _fibered_line_fan(
                torch.cat([vi_g.detach(), vi_r.detach()]).cpu().numpy(),
                torch.cat([vj_g.detach(), vj_r.detach()]).cpu().numpy(),
                int(num_directions),
                rng=rng,
            )
            line_dists: Dict[int, List[torch.Tensor]] = {d: [] for d in degrees}
            for line in range(directions.shape[0]):
                d0 = float(directions[line, 0])
                d1 = float(directions[line, 1])
                b0 = float(basepoints[line, 0])
                b1 = float(basepoints[line, 1])
                g_gen = torch.maximum((vi_g - b0) / d0, (vj_g - b1) / d1)
                g_ref = torch.maximum((vi_r - b0) / d0, (vj_r - b1) / d1)
                # One cubical reduction per side yields the generators for every
                # requested degree (H0, H1, ...) at once.
                gens_g = _cubical_generators(g_gen.detach().cpu().numpy(), grid, degrees)
                gens_r = _cubical_generators(g_ref.detach().cpu().numpy(), grid, degrees)
                cap = float(max(g_gen.detach().max().item(), g_ref.detach().max().item()))
                for deg, (fin_g, ess_g), (fin_r, ess_r) in zip(degrees, gens_g, gens_r):
                    dgm_g = _lower_star_diagram_tensor(g_gen, fin_g, ess_g, cap=cap)
                    dgm_r = _lower_star_diagram_tensor(g_ref, fin_r, ess_r, cap=cap)
                    line_dists[deg].append(_diagram_wasserstein_diff(dgm_g, dgm_r, order=1.0, metric="l1"))
            for deg in degrees:
                pair_vals[deg][(i, j)] = (
                    torch.stack(line_dists[deg]).mean() if line_dists[deg] else x_gen.new_zeros(())
                )

    out: Dict[int, torch.Tensor] = {}
    for deg in degrees:
        rows: List[torch.Tensor] = []
        for a in range(C):
            row: List[torch.Tensor] = []
            for b in range(C):
                if a == b:
                    row.append(x_gen.new_zeros(()))
                else:
                    row.append(pair_vals[deg][(min(a, b), max(a, b))])
            rows.append(torch.stack(row))
        out[deg] = torch.stack(rows)
    return out


def differentiable_fibered_cubical_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 16,
    degree: int = 0,
    superlevel: bool = False,
) -> torch.Tensor:
    """Autograd-differentiable pairwise fibered matching distance on the cubical complex.

    The cubical counterpart of
    :func:`fibered_dist.differentiable_fibered_distance`: for every field pair
    (i, j) the 2-parameter lower-star bifiltration of the *grid* is fibered along
    a deterministic fan of ``num_directions`` monotone lines, and the per-line
    order-1 barcode Wasserstein distances (L1 ground metric, diagonal cost = bar
    length) are averaged. Each field is min-max normalized so the two axes are
    balanced, using a range taken from the *reference* and applied unchanged to
    both modules; the reference lands in [0, 1] and the generated field is left
    unclipped, so an amplitude mismatch shows up rather than being normalized away.

    It uses the line reduction ``g(u) = max_k (field_k(u) - p_k) / v_k`` and the
    shared differentiable generator/matching construction, so it backpropagates to
    the field values. Only the off-diagonal (genuine pairs) is populated; the
    diagonal is 0.

    This is a thin single-degree wrapper around :func:`_fibered_distance_matrices`;
    when several degrees are needed at once (e.g. H0 and H1) call that helper
    directly to share the cubical reduction instead of invoking this per degree.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D); must form a complete regular grid.
        num_directions: Number of sampled monotone slice lines per pair.
        degree: Homological degree of the fibered barcode (0 = connected components).
        superlevel: If True, negate the fields (superlevel bifiltration).

    Returns:
        Symmetric tensor of shape (C, C), differentiable, with zero diagonal.
    """
    return _fibered_distance_matrices(
        x_gen, x_ref, coords, num_directions, (int(degree),), superlevel
    )[int(degree)]


def compute_fibered_cubical_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 32,
) -> Dict[str, torch.Tensor]:
    """
    Pairwise fibered-barcode matching-distance coherence on a cubical complex.

    Runs :func:`_fibered_distance_matrices` twice -- once for the sublevel
    bifiltration and once for the superlevel (negated fields) -- each time
    extracting both degree 0 and degree 1 from a single cubical reduction per
    slice line. This computes the four symmetric [C, C] matching-distance matrices
    (and their off-diagonal means) in two reduction passes instead of four, since
    H0 and H1 share the same reduction. The key layout is identical to the
    Alpha-complex mode (``fibered_dist.compute_fibered_coherence``) and to the
    ``multipers`` reference wrapper, so all of them drive the same evaluation
    heatmaps and can be compared directly.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values,
            shape (N, D); must form a complete regular grid (e.g. the 128x128
            active-emulsion dataset).
        num_directions: Number of sampled monotone slice lines per pair (kept equal
            to the other fibered modes' default so the implementations are comparable).

    Returns:
        Dict[str, torch.Tensor]: sublevel/superlevel [C, C] fibered matching-distance
        matrices (degrees 0 and 1), their off-diagonal means, and the direction count.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    sub = _fibered_distance_matrices(x_gen, x_ref, coords, num_directions, (0, 1), superlevel=False)
    sup = _fibered_distance_matrices(x_gen, x_ref, coords, num_directions, (0, 1), superlevel=True)
    sublevel,   sublevel_h1   = sub[0], sub[1]
    superlevel, superlevel_h1 = sup[0], sup[1]

    return {
        "fibered_distance_sublevel":       sublevel,
        "fibered_distance_superlevel":     superlevel,
        "marginal_fibered_sublevel":       _offdiag_mean(sublevel),
        "marginal_fibered_superlevel":     _offdiag_mean(superlevel),
        "fibered_distance_sublevel_h1":    sublevel_h1,
        "fibered_distance_superlevel_h1":  superlevel_h1,
        "marginal_fibered_sublevel_h1":    _offdiag_mean(sublevel_h1),
        "marginal_fibered_superlevel_h1":  _offdiag_mean(superlevel_h1),
        "fibered_num_directions":          torch.tensor(int(num_directions)),
    }

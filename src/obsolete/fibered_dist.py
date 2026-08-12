"""
Pairwise fibered-barcode matching-distance coherence -- differentiable version
(the ``fibered_dist`` mode).

The matching distance takes the *fibered* view of a 2-parameter persistence
module: it scans a family of monotone lines through the (field_i, field_j) plane;
the restriction of the module to each line is an ordinary 1-parameter module whose
fibered barcode is compared with a classical order-1 Wasserstein distance (L1
ground metric, diagonal cost = bar length). Averaging those per-line distances
over the sampled directions gives the 1-sliced-Wasserstein matching distance.

This module implements the distance with the autograd-differentiable "detach the
combinatorics, keep the geometry" construction shared with the single-parameter
persistence distance: restricting a lower-star bifiltration (parameter 0 = field
i, parameter 1 = field j) to a monotone line through basepoint ``p`` with strictly
positive direction ``v`` gives a 1-parameter lower-star filtration with the
per-vertex scalar ``g(u) = max_k (field_k(u) - p_k) / v_k``, so the very same
generator/matching machinery applies to each fibered line and the distance
backpropagates to the field values.

The ``multipers``-based reference implementation of the same distance (plus the
per-pair fibered-barcode visualizations) lives in ``fibered_dist_multipers.py``;
the two are kept separate so they can be verified to agree.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from coherence_common import (
    _base_simplices,
    _fibered_line_fan,
    _lower_star_diagram_tensor,
    _lower_star_generators,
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
    """Fibered matching-distance matrices for several homological degrees in one pass.

    This is the shared core of the differentiable fibered distance. It performs the
    line reduction once per (pair, slice line) and reads off the fibered barcodes
    for *every* degree in ``degrees`` from a single GUDHI persistence computation
    (see :func:`coherence_common._lower_star_generators`): the expensive lower-star
    reduction is identical across degrees, only the barcode extracted from it
    differs. Requesting ``degrees=(0, 1)`` therefore yields the H0 and H1 matching
    distances for the price of one reduction, halving the work relative to two
    separate single-degree calls.

    ``rng`` chooses the slice lines (see :func:`coherence_common._fibered_line_fan`):
    ``None`` gives the fixed evenly-spaced fan, while a
    :class:`numpy.random.Generator` draws ``num_directions`` fibers uniformly at
    random, independently for each field pair and re-drawn on every call. Both
    estimate the same sliced matching distance; the random draw trades a fixed
    quadrature for an unbiased stochastic one, which is why it is a training-time
    option and the fan stays the default for evaluation.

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

    base = _base_simplices(coords)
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
                # One lower-star reduction per side yields the generators for every
                # requested degree (H0, H1, ...) at once.
                gens_g = _lower_star_generators(g_gen.detach().cpu().numpy(), base, degrees)
                gens_r = _lower_star_generators(g_ref.detach().cpu().numpy(), base, degrees)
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


def differentiable_fibered_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 16,
    degree: int = 0,
    superlevel: bool = False,
) -> torch.Tensor:
    """Autograd-differentiable pairwise fibered-barcode matching distance.

    For every field pair (i, j) the 2-parameter lower-star bifiltration is fibered
    along a deterministic fan of ``num_directions`` monotone lines; on each line the
    order-1 barcode Wasserstein distance (L1 ground metric, diagonal cost = bar
    length) between the generated and reference fibered barcodes is computed and the
    distances are averaged over the lines -- the 1-sliced-Wasserstein matching
    distance. Each field is min-max normalized so the two axes are balanced, using
    a range taken from the *reference* and applied unchanged to both modules; the
    reference lands in [0, 1] and the generated field is left unclipped, so an
    amplitude mismatch shows up rather than being normalized away.

    It uses the line reduction ``g(u) = max_k (field_k(u) - p_k) / v_k`` and the
    same generator/matching construction as the single-parameter persistence
    distance, so it backpropagates to the field values. Only the off-diagonal
    (genuine pairs) is populated; the diagonal is 0.

    This is a thin single-degree wrapper around :func:`_fibered_distance_matrices`;
    when several degrees are needed at once (e.g. H0 and H1) call that helper
    directly to share the lower-star reduction instead of invoking this per degree.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        num_directions: Number of sampled monotone slice lines per pair.
        degree: Homological degree of the fibered barcode (0 = connected components).
        superlevel: If True, negate the fields (superlevel bifiltration).

    Returns:
        Symmetric tensor of shape (C, C), differentiable, with zero diagonal.
    """
    return _fibered_distance_matrices(
        x_gen, x_ref, coords, num_directions, (int(degree),), superlevel
    )[int(degree)]


def compute_fibered_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 32,
) -> Dict[str, torch.Tensor]:
    """
    Pairwise fibered-barcode matching-distance coherence (differentiable).

    Runs :func:`_fibered_distance_matrices` twice -- once for the sublevel
    bifiltration and once for the superlevel (negated fields) -- each time
    extracting both degree 0 and degree 1 from a single lower-star reduction per
    slice line. This computes the four symmetric [C, C] matching-distance matrices
    (and their off-diagonal means) in two reduction passes instead of four, since
    H0 and H1 share the same reduction. The key layout matches the ``multipers``
    reference wrapper (``fibered_dist_multipers.compute_fibered_multipers_coherence``)
    so both drive the same evaluation heatmaps and can be compared directly.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).
        num_directions: Number of sampled monotone slice lines per pair (kept equal
            to the ``multipers`` default so the two implementations are comparable).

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

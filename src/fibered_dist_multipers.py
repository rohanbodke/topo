"""
Pairwise fibered-barcode matching-distance coherence -- ``multipers`` reference
version (the ``fibered_dist_multipers`` mode).

This is the ``multipers``-backed counterpart of the differentiable
``fibered_dist`` implementation in ``fibered_dist.py``. Each field pair (i, j) is
turned into a lower-star bifiltration and an ``mp.Slicer`` (which fibers the module
along an arbitrary line). For every sampled line the slicer yields the generated
barcode ``G`` and the reference barcode ``R``; their per-line distance is the exact
order-1 Wasserstein distance under the L1 ground metric with diagonal matching,
computed with the Hungarian algorithm. Averaging over the sampled directions gives
the 1-sliced-Wasserstein matching distance.

Keeping this reference alongside the differentiable version lets the two be
verified to compute the same distance, and it additionally exposes the per-pair
fibered *barcodes* (:func:`compute_fibered_barcode_pair`) that the differentiable
autograd construction does not materialize, which the evaluation script uses for
the barcode-comparison visualizations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import gudhi
import multipers as mp
from scipy.optimize import linear_sum_assignment

from coherence_common import _fibered_line_fan, _offdiag_mean, compute_simplex_tree


def _barcode_wasserstein_l1(
    bars_g: np.ndarray,
    bars_r: np.ndarray,
    min_persistence: float = 0.0,
) -> float:
    """Exact order-1 Wasserstein distance between two barcodes (L1 ground metric).

    ``bars_g`` and ``bars_r`` are (*, 2) arrays of [birth, death] intervals for a
    single slice. The distance is the minimum total cost of turning ``bars_g``
    into ``bars_r`` where an interval may be deleted or created at a cost equal to
    its length, or shifted [a, b] -> [c, d] at a cost |c - a| + |d - b|. This is
    the persistence-diagram W1 with diagonal matching, solved exactly by the
    Hungarian algorithm on an (m + n) x (m + n) assignment matrix:

        [ shift(G_i, R_j) | delete(G_i) ]
        [ create(R_j)     |     0       ]

    Off-diagonal deletion/creation slots are interchangeable, so the top-right
    block is the per-row deletion cost and the bottom-left block is the per-column
    creation cost; diagonal-to-diagonal matches cost 0.

    Essential (infinite-death) bars are handled by capping every +inf death at the
    largest finite birth/death seen across both barcodes on this slice, so an
    essential-to-essential match costs only the birth difference. Bars with birth
    or death not finite after capping, and bars with persistence <=
    ``min_persistence``, are dropped (they sit on the diagonal and never lower the
    optimal cost).
    """
    G = np.asarray(bars_g, dtype=np.float64).reshape(-1, 2)
    R = np.asarray(bars_r, dtype=np.float64).reshape(-1, 2)

    # Cap +inf deaths at the largest finite value across both barcodes so
    # essential classes become long finite bars (essential-to-essential then
    # costs only |Δbirth|).
    finite_vals = np.concatenate([G[np.isfinite(G)], R[np.isfinite(R)]])
    cap = float(finite_vals.max()) if finite_vals.size else 1.0

    def _clean(bars: np.ndarray) -> np.ndarray:
        if bars.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        births = bars[:, 0]
        deaths = np.where(np.isfinite(bars[:, 1]), bars[:, 1], cap)
        bars = np.stack([births, deaths], axis=1)
        bars = bars[np.isfinite(bars).all(axis=1)]
        keep = (bars[:, 1] - bars[:, 0]) > float(min_persistence)
        return bars[keep]

    G = _clean(G)
    R = _clean(R)
    m, n = G.shape[0], R.shape[0]
    size = m + n
    if size == 0:
        return 0.0

    cost = np.zeros((size, size), dtype=np.float64)
    if m and n:
        # Shift cost: |Δbirth| + |Δdeath| (L1).
        cost[:m, :n] = (
            np.abs(G[:, 0][:, None] - R[None, :, 0])
            + np.abs(G[:, 1][:, None] - R[None, :, 1])
        )
    if m:
        # Delete each G_i (top-right block); its length, independent of slot.
        cost[:m, n:] = (G[:, 1] - G[:, 0])[:, None]
    if n:
        # Create each R_j (bottom-left block); its length, independent of slot.
        cost[m:, :n] = (R[:, 1] - R[:, 0])[None, :]
    # Bottom-right diagonal-to-diagonal block stays zero.

    row_idx, col_idx = linear_sum_assignment(cost)
    return float(cost[row_idx, col_idx].sum())


def _fibered_matching_distance(
    sl_g: "mp.Slicer",
    sl_r: "mp.Slicer",
    degree: int,
    basepoints: np.ndarray,
    directions: np.ndarray,
) -> float:
    """Mean per-line barcode Wasserstein distance over a family of slice lines.

    Restricts the generated and reference modules to every sampled line, extracts
    the degree-``degree`` fibered barcode of each, computes their exact L1
    Wasserstein distance with :func:`_barcode_wasserstein_l1`, and averages over
    the lines -- the 1-sliced-Wasserstein matching distance.
    """
    lines_g = sl_g.persistence_on_lines(basepoints, directions)
    lines_r = sl_r.persistence_on_lines(basepoints, directions)

    def _deg(per_degree) -> np.ndarray:
        if degree < len(per_degree):
            return np.asarray(per_degree[degree], dtype=np.float64).reshape(-1, 2)
        return np.zeros((0, 2), dtype=np.float64)

    dists = [
        _barcode_wasserstein_l1(_deg(pg), _deg(pr))
        for pg, pr in zip(lines_g, lines_r)
    ]
    return float(np.mean(dists)) if dists else 0.0


def _fibered_axis_bounds(vals_ref: np.ndarray) -> Tuple[float, float]:
    """(lo, hi) min-max range for one field, taken from the reference alone.

    The same range is then applied to both modules so they share one coordinate
    frame (see :func:`_fibered_slicer`). Deriving it from the reference rather than
    pooling gen and ref keeps the generated field from setting part of its own
    divisor; this matches ``fibered_dist._norm``, which the two implementations are
    verified against each other on. Degenerate/constant fields fall back to a unit
    span.
    """
    ref = np.asarray(vals_ref)
    lo = float(np.min(ref))
    hi = float(np.max(ref))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def _minmax_scale(vals: np.ndarray, bounds: Tuple[float, float]) -> np.ndarray:
    """Apply the reference-derived ``(lo, hi)`` affine map.

    The reference lands in [0, 1]; generated values outside the reference range map
    outside it, deliberately unclipped so an amplitude mismatch stays visible.
    """
    lo, hi = bounds
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        span = 1.0
    return (np.asarray(vals, dtype=np.float64) - lo) / span


def _fibered_slicer(
    st_base: "gudhi.SimplexTree",
    vi: np.ndarray,
    vj: np.ndarray,
    bounds_i: Optional[Tuple[float, float]] = None,
    bounds_j: Optional[Tuple[float, float]] = None,
) -> "mp.Slicer":
    """Build the ``mp.Slicer`` of the (vi, vj) lower-star bifiltration.

    Uses the same 2-parameter lower-star expansion as the Hilbert / rank code
    (every simplex inherits the coordinatewise max of its vertices). Unlike those
    rasterized invariants no ``grid_squeeze`` is applied: the matching distance
    fibers the module along sampled lines directly in the shared (field_i,
    field_j) value plane, so the continuous filtration values are kept.

    When ``bounds_i``/``bounds_j`` are given, each field is min-max normalized
    first. The two fields generally live on very different raw scales, so without
    this the sampled monotone lines would be dominated by whichever field has the
    larger magnitude; normalizing balances the two axes. The bounds must be the
    *same* for the generated and reference slicers of a pair (take them from the
    reference with :func:`_fibered_axis_bounds`) so both modules land in the same
    coordinate frame and their matching distance remains a fair comparison.
    """
    if bounds_i is not None:
        vi = _minmax_scale(vi, bounds_i)
    if bounds_j is not None:
        vj = _minmax_scale(vj, bounds_j)
    st = mp.SimplexTreeMulti(st_base, num_parameters=2, dtype=np.float64)
    st.fill_lowerstar(np.ascontiguousarray(vi, dtype=np.float64), parameter=0)
    st.fill_lowerstar(np.ascontiguousarray(vj, dtype=np.float64), parameter=1)
    return mp.Slicer(st)


def _fibered_pair_matrix(
    st_base: "gudhi.SimplexTree",
    x_gen_np: np.ndarray,
    x_ref_np: np.ndarray,
    degree: int,
    num_directions: int,
) -> np.ndarray:
    """Symmetric [C, C] matrix of fibered-barcode matching distances.

    Mirrors ``_rank_pair_matrix``: for every field pair (i, j) the generated and
    reference 2-parameter modules are fibered along a deterministic fan of
    ``num_directions`` monotone lines and their per-line barcodes are compared
    with the exact L1 Wasserstein distance (:func:`_barcode_wasserstein_l1`),
    averaged over the lines. Each field is min-max normalized to [0, 1] with a
    shared gen/ref range, so both modules live in the same normalized (field_i,
    field_j) plane (balancing the two axes and keeping the distances comparable
    across field pairs). The matching distance is invariant under the diagonal
    reflection (swapping both axes maps monotone lines to monotone lines), so it
    is symmetric under (i, j) -> (j, i) up to the discrete direction sampling;
    only the upper triangle is computed and mirrored.
    """
    C = x_gen_np.shape[1]
    out = np.zeros((C, C), dtype=np.float32)
    for i in range(C):
        for j in range(i + 1, C):
            # Per-axis min-max ranges taken from the reference, applied to both
            # fields so they share one coordinate frame.
            bounds_i = _fibered_axis_bounds(x_ref_np[:, i])
            bounds_j = _fibered_axis_bounds(x_ref_np[:, j])
            vi_gen = _minmax_scale(x_gen_np[:, i], bounds_i)
            vj_gen = _minmax_scale(x_gen_np[:, j], bounds_j)
            vi_ref = _minmax_scale(x_ref_np[:, i], bounds_i)
            vj_ref = _minmax_scale(x_ref_np[:, j], bounds_j)
            sl_g = _fibered_slicer(st_base, vi_gen, vj_gen)
            sl_r = _fibered_slicer(st_base, vi_ref, vj_ref)
            basepoints, directions = _fibered_line_fan(
                np.concatenate([vi_gen, vi_ref]),
                np.concatenate([vj_gen, vj_ref]),
                num_directions,
            )
            out[i, j] = out[j, i] = _fibered_matching_distance(
                sl_g, sl_r, int(degree), basepoints, directions
            )
    return out


def compute_fibered_barcode_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 32,
) -> Dict[str, torch.Tensor]:
    """Pairwise topological coherence via fibered-barcode matching distances.

    For every pair of scalar fields (i, j) a 2-parameter lower-star bifiltration
    is built on the shared Alpha complex of ``coords`` (parameter 0 from field i,
    parameter 1 from field j) and turned into an ``mp.Slicer``. The generated and
    reference persistence modules are fibered along a deterministic fan of
    ``num_directions`` monotone lines; on each line the exact order-1 Wasserstein
    distance between the two fibered barcodes is computed with the Hungarian
    algorithm (delete/create an interval at its length, shift [a, b] -> [c, d] at
    |c - a| + |d - b|), and the distances are averaged across the lines. Both the
    sublevel bifiltration and the superlevel bifiltration (negated fields) are
    returned as symmetric [C, C] matrices for degrees 0 and 1, mirroring
    ``compute_rank_invariant_distance``.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        num_directions: Number of sampled monotone slice lines per pair.

    Returns:
        Dict with sublevel/superlevel [C, C] matching-distance matrices for
        degrees 0 and 1, plus their off-diagonal means and the direction count.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    st_base = compute_simplex_tree(coords)

    x_gen_np = x_gen.detach().cpu().numpy().astype(np.float64)
    x_ref_np = x_ref.detach().cpu().numpy().astype(np.float64)

    sub_h0 = _fibered_pair_matrix(st_base, x_gen_np, x_ref_np, 0, num_directions)
    sup_h0 = _fibered_pair_matrix(st_base, -x_gen_np, -x_ref_np, 0, num_directions)
    sub_h1 = _fibered_pair_matrix(st_base, x_gen_np, x_ref_np, 1, num_directions)
    sup_h1 = _fibered_pair_matrix(st_base, -x_gen_np, -x_ref_np, 1, num_directions)

    sublevel      = torch.from_numpy(sub_h0)
    superlevel    = torch.from_numpy(sup_h0)
    sublevel_h1   = torch.from_numpy(sub_h1)
    superlevel_h1 = torch.from_numpy(sup_h1)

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


def compute_fibered_barcode_pair(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    field_i: int,
    field_j: int,
    degree: int = 0,
    num_lines: int = 16,
    superlevel: bool = False,
) -> Dict[str, Any]:
    """Return the fibered barcodes of one field pair for the generated and reference modules.

    Exposes the per-line restricted barcodes that the matching distance consumes
    internally (:func:`_fibered_matching_distance`), so callers can *visualize*
    the fibered-barcode view of the two 2-parameter persistence modules. The same
    deterministic fan of monotone lines used by the distance is drawn through the
    shared (field_i, field_j) value box (see :func:`_fibered_line_fan`); the
    generated and reference modules are each restricted to every line, and the
    degree-``degree`` barcode along each line is returned. For ``superlevel=True``
    the fields are negated (and the returned value arrays likewise), matching the
    superlevel bifiltration convention used elsewhere.

    Both fields are min-max normalized to [0, 1] with a shared gen/ref range
    (matching :func:`_fibered_slicer`), so the returned value arrays, the fan, and
    the barcode filtration parameters are all in the same normalized coordinate
    frame that the distance matrices are computed in.

    The reported matching distance in the distance matrices averages the per-line
    L1 barcode Wasserstein distances over ``num_directions`` lines; the fan drawn
    here uses the same construction with ``num_lines`` lines, so it is an exact
    illustration of the distance (identical when ``num_lines == num_directions``).

    Returns:
        Dict with ``barcodes_gen``/``barcodes_ref`` (each a list of (n, 2) arrays
        of birth/death pairs, one per sampled line, possibly containing +inf
        deaths), the ``basepoints``/``directions`` of the fan, the normalized
        per-field value arrays used to build the box, and the ``degree``.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    st_base = compute_simplex_tree(coords)

    sign = -1.0 if superlevel else 1.0
    xg = (sign * x_gen).detach().cpu().numpy().astype(np.float64)
    xr = (sign * x_ref).detach().cpu().numpy().astype(np.float64)

    # Per-axis min-max ranges taken from the reference, then applied to both fields
    # so the slicer, the fan, and the returned value arrays share one coordinate
    # frame consistent with the distance matrices.
    bounds_i = _fibered_axis_bounds(xr[:, field_i])
    bounds_j = _fibered_axis_bounds(xr[:, field_j])
    vi_gen, vi_ref = _minmax_scale(xg[:, field_i], bounds_i), _minmax_scale(xr[:, field_i], bounds_i)
    vj_gen, vj_ref = _minmax_scale(xg[:, field_j], bounds_j), _minmax_scale(xr[:, field_j], bounds_j)

    sl_g = _fibered_slicer(st_base, vi_gen, vj_gen)
    sl_r = _fibered_slicer(st_base, vi_ref, vj_ref)

    basepoints, directions = _fibered_line_fan(
        np.concatenate([vi_gen, vi_ref]),
        np.concatenate([vj_gen, vj_ref]),
        num_lines,
    )

    lines_g = sl_g.persistence_on_lines(basepoints, directions)
    lines_r = sl_r.persistence_on_lines(basepoints, directions)

    def _barcode(per_degree, deg: int) -> np.ndarray:
        if deg < len(per_degree):
            return np.asarray(per_degree[deg], dtype=np.float64).reshape(-1, 2)
        return np.zeros((0, 2), dtype=np.float64)

    barcodes_gen = [_barcode(per_deg, int(degree)) for per_deg in lines_g]
    barcodes_ref = [_barcode(per_deg, int(degree)) for per_deg in lines_r]

    return {
        "barcodes_gen": barcodes_gen,
        "barcodes_ref": barcodes_ref,
        "basepoints": basepoints,
        "directions": directions,
        "vi_gen": vi_gen,
        "vi_ref": vi_ref,
        "vj_gen": vj_gen,
        "vj_ref": vj_ref,
        "degree": int(degree),
        "num_lines": int(basepoints.shape[0]),
    }


def compute_fibered_multipers_coherence(x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Pairwise fibered-barcode matching-distance coherence (``multipers`` reference).

    Thin wrapper around :func:`compute_fibered_barcode_distance` returning the
    sublevel/superlevel matching-distance matrices for degrees 0 and 1, estimated
    over 32 fibered lines. This is the reference counterpart of the differentiable
    ``fibered_dist.compute_fibered_coherence``; both return the same key layout so
    their heatmaps can be compared directly. Degrades to NaN matrices when the
    optional ``multipers`` dependency is not installed so the rest of the
    evaluation pipeline stays runnable.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        Dict[str, torch.Tensor]: sublevel/superlevel [C, C] fibered matching-distance
        matrices (degrees 0 and 1), their off-diagonal means, and the direction count.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    try:
        return compute_fibered_barcode_distance(x_gen, x_ref, coords)
    except ImportError as exc:
        import warnings
        warnings.warn(str(exc))
        C = int(x_gen.shape[1])
        nan_mat = torch.full((C, C), float("nan"))
        return {
            "fibered_distance_sublevel":       nan_mat,
            "fibered_distance_superlevel":     nan_mat.clone(),
            "marginal_fibered_sublevel":       torch.tensor(float("nan")),
            "marginal_fibered_superlevel":     torch.tensor(float("nan")),
            "fibered_distance_sublevel_h1":    nan_mat.clone(),
            "fibered_distance_superlevel_h1":  nan_mat.clone(),
            "marginal_fibered_sublevel_h1":    torch.tensor(float("nan")),
            "marginal_fibered_superlevel_h1":  torch.tensor(float("nan")),
            "fibered_num_directions":          torch.tensor(0),
        }

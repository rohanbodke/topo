"""
Pairwise multiparameter (bifiltration) Hilbert-function coherence (the
``hilbert_dist`` mode).

The per-field single-parameter persistence distances treat each scalar field in
isolation. To capture *coherence between pairs of fields* we build, for every
pair (i, j), a 2-parameter lower-star bifiltration on the shared simplicial
complex: parameter 0 is driven by field i and parameter 1 by field j. The
Hilbert function ``H_k(a, b) = rank H_k`` of the sublevel complex
``{field_i <= a, field_j <= b}`` is a 2D summary of the joint topology, and the
distance between the generated and reference Hilbert functions measures joint
topological fidelity. This is computed with the ``multipers`` library.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import gudhi
import multipers as mp
import ot

from coherence_common import _offdiag_mean, compute_simplex_tree
from obsolete.coherence_common_obsolete import _regular_grid


def _hilbert_signed_measure(
    st_base: "gudhi.SimplexTree",
    vi: np.ndarray,
    vj: np.ndarray,
    grid: List[np.ndarray],
    degree: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the degree-``degree`` Hilbert-function signed measure of the (vi, vj) bifiltration.

    A 2-parameter simplex tree is filled by independent lower-star expansion on
    each field (every simplex inherits the coordinatewise max of its vertices,
    matching the sublevel convention used for the GUDHI barcodes above).
    ``multipers.signed_measure(..., invariant="hilbert")`` returns the Mobius
    inversion (signed Betti measure) of the Hilbert function.

    Returns a tuple of:
        - image: the Hilbert function itself, recovered as the 2D cumulative sum
          of the signed measure over the shared grid, shape (res0, res1).
        - coords_xy: the signed-measure Dirac locations in filtration-value space
          (mapped from grid indices through ``grid``), shape (n, 2).
        - weights: the signed (integer) Dirac weights, shape (n,).
    """
    st = mp.SimplexTreeMulti(st_base, num_parameters=2, dtype=np.float64)
    st.fill_lowerstar(np.ascontiguousarray(vi, dtype=np.float64), parameter=0)
    st.fill_lowerstar(np.ascontiguousarray(vj, dtype=np.float64), parameter=1)

    # coordinate_measure=True returns Dirac locations as integer indices into the
    # supplied grid, so the measure can be scattered into a dense array directly.
    sms = mp.signed_measure(
        st,
        degree=int(degree),
        invariant="hilbert",
        grid=grid,
        grid_strategy="precomputed",
        coordinate_measure=True,
    )

    res0, res1 = len(grid[0]), len(grid[1])
    image = np.zeros((res0, res1), dtype=np.float64)
    coords_xy = np.zeros((0, 2), dtype=np.float64)
    weights = np.zeros((0,), dtype=np.float64)
    if sms:
        pts, w = sms[0]
        pts = np.asarray(pts)
        w = np.asarray(w, dtype=np.float64)
        if pts.size:
            ii = np.clip(pts[:, 0].astype(np.int64), 0, res0 - 1)
            jj = np.clip(pts[:, 1].astype(np.int64), 0, res1 - 1)
            np.add.at(image, (ii, jj), w)
            # Map integer grid indices to actual filtration values so the EMD
            # ground metric is in field units rather than resolution-dependent.
            coords_xy = np.stack([grid[0][ii], grid[1][jj]], axis=1)
            weights = w

    # Signed (Mobius-inverted) measure -> Hilbert function via 2D cumulative sum.
    image = np.cumsum(np.cumsum(image, axis=0), axis=1)
    return image, coords_xy, weights


def _signed_measure_emd(
    coords_g: np.ndarray,
    w_g: np.ndarray,
    coords_r: np.ndarray,
    w_r: np.ndarray,
) -> float:
    """Order-1 Wasserstein (Earth Mover's) distance between two signed measures.

    A signed measure splits into a positive and a negative part. The W1 distance
    between signed measures ``mu`` and ``nu`` is the optimal-transport cost
    between ``mu+ + nu-`` and ``mu- + nu+`` under an L2 ground metric, matching
    the per-field GUDHI Wasserstein distances. Both Hilbert signed measures are
    built on the same simplex tree and evaluated on a shared grid, so they share
    the same total mass (the Betti number of the full complex) and the combined
    source/target measures are guaranteed to be balanced (ma == mb exactly).
    """
    # Handle empty or all-zero weight arrays gracefully.
    if w_g.size == 0 and w_r.size == 0:
        return 0.0

    w_g = np.asarray(w_g, dtype=np.float64)
    w_r = np.asarray(w_r, dtype=np.float64)

    gp, gn = w_g > 0, w_g < 0
    rp, rn = w_r > 0, w_r < 0

    # Source: positive mass from gen  +  absolute negative mass from ref.
    # Target: absolute negative mass from gen  +  positive mass from ref.
    # When sum(w_g) == sum(w_r) (same Betti number), source total == target total.
    a_pts = np.concatenate([coords_g[gp], coords_r[rn]], axis=0) if (gp.any() or rn.any()) else np.empty((0, coords_g.shape[1] if coords_g.ndim == 2 else 2), dtype=np.float64)
    a_w   = np.concatenate([w_g[gp],       -w_r[rn]])             if (gp.any() or rn.any()) else np.empty((0,), dtype=np.float64)
    b_pts = np.concatenate([coords_g[gn], coords_r[rp]], axis=0) if (gn.any() or rp.any()) else np.empty((0, coords_g.shape[1] if coords_g.ndim == 2 else 2), dtype=np.float64)
    b_w   = np.concatenate([-w_g[gn],      w_r[rp]])              if (gn.any() or rp.any()) else np.empty((0,), dtype=np.float64)

    ma, mb = float(a_w.sum()), float(b_w.sum())
    if a_pts.shape[0] == 0 or b_pts.shape[0] == 0 or ma <= 0.0 or mb <= 0.0:
        # One or both combined measures are empty — zero transport cost.
        return 0.0

    ground = ot.dist(a_pts, b_pts, metric="euclidean")  # L2 ground metric
    # Normalize to probability vectors; rescale by mass (ma ≈ mb for balanced
    # measures; 0.5*(ma+mb) is a robust average when tiny numerical drift occurs).
    cost = float(ot.emd2(a_w / ma, b_w / mb, ground))
    return cost * 0.5 * (ma + mb)


def _hilbert_pair_matrices(
    st_base: "gudhi.SimplexTree",
    x_gen_np: np.ndarray,
    x_ref_np: np.ndarray,
    resolution: int,
    degree: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric [C, C] matrices of (normalized-L1 image distance, signed-measure EMD).

    Each signed measure is computed once and feeds both metrics. Both matrices
    are symmetric because swapping (i, j) -> (j, i) only transposes the images
    and signed-measure coordinates, leaving the L1 difference and the (isometry-
    invariant) EMD unchanged; only the upper triangle is computed and mirrored.
    """
    C = x_gen_np.shape[1]
    l1 = np.zeros((C, C), dtype=np.float32)
    emd = np.zeros((C, C), dtype=np.float32)
    for i in range(C):
        for j in range(i, C):
            grid = _regular_grid(
                np.concatenate([x_gen_np[:, i], x_ref_np[:, i]]),
                np.concatenate([x_gen_np[:, j], x_ref_np[:, j]]),
                resolution,
            )
            img_g, cxy_g, w_g = _hilbert_signed_measure(st_base, x_gen_np[:, i], x_gen_np[:, j], grid, degree)
            img_r, cxy_r, w_r = _hilbert_signed_measure(st_base, x_ref_np[:, i], x_ref_np[:, j], grid, degree)
            d_l1 = float(np.mean(np.abs(img_g - img_r)))  # normalized (mean) L1
            d_emd = _signed_measure_emd(cxy_g, w_g, cxy_r, w_r)
            l1[i, j] = l1[j, i] = d_l1
            emd[i, j] = emd[j, i] = d_emd
    return l1, emd


def compute_hilbert_function_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    resolution: int = 50,
    degree: int = 0,
) -> Dict[str, torch.Tensor]:
    """Pairwise topological coherence via multiparameter (bifiltration) Hilbert functions.

    For every pair of scalar fields (i, j) a 2-parameter lower-star bifiltration
    is built on the shared Alpha complex of ``coords`` (parameter 0 from field i,
    parameter 1 from field j). The degree-``degree`` Hilbert function is evaluated
    on a common grid for the generated and reference fields, and their normalized
    L1 difference measures how coherently that pair of fields is *jointly*
    reconstructed. Both the sublevel bifiltration and the superlevel bifiltration
    (negated fields) are returned as symmetric [C, C] matrices, mirroring the
    per-field GUDHI Wasserstein distances.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        resolution: Number of grid points per filtration axis.
        degree: Homological degree of the Hilbert function (0 = connected components).

    Returns:
        Dict with sublevel/superlevel [C, C] matrices for both the mean-L1 distance
        (between rasterized Hilbert images) and the Earth Mover's Distance (W1
        between Hilbert signed measures), plus their off-diagonal means.
    """

    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    st_base = compute_simplex_tree(coords)

    x_gen_np = x_gen.detach().cpu().numpy().astype(np.float64)
    x_ref_np = x_ref.detach().cpu().numpy().astype(np.float64)

    sub_l1, sub_emd = _hilbert_pair_matrices(st_base, x_gen_np, x_ref_np, resolution, degree)
    sup_l1, sup_emd = _hilbert_pair_matrices(st_base, -x_gen_np, -x_ref_np, resolution, degree)

    sub_l1_h1, sub_emd_h1 = _hilbert_pair_matrices(st_base, x_gen_np, x_ref_np, resolution, 1)
    sup_l1_h1, sup_emd_h1 = _hilbert_pair_matrices(st_base, -x_gen_np, -x_ref_np, resolution, 1)

    sublevel     = torch.from_numpy(sub_l1)
    superlevel   = torch.from_numpy(sup_l1)
    sublevel_emd   = torch.from_numpy(sub_emd)
    superlevel_emd = torch.from_numpy(sup_emd)

    sublevel_h1     = torch.from_numpy(sub_l1_h1)
    superlevel_h1   = torch.from_numpy(sup_l1_h1)
    sublevel_emd_h1   = torch.from_numpy(sub_emd_h1)
    superlevel_emd_h1 = torch.from_numpy(sup_emd_h1)

    return {
        "hilbert_distance_sublevel":           sublevel,
        "hilbert_distance_superlevel":         superlevel,
        "marginal_hilbert_sublevel":           _offdiag_mean(sublevel),
        "marginal_hilbert_superlevel":         _offdiag_mean(superlevel),
        "hilbert_emd_sublevel":                sublevel_emd,
        "hilbert_emd_superlevel":              superlevel_emd,
        "marginal_hilbert_emd_sublevel":       _offdiag_mean(sublevel_emd),
        "marginal_hilbert_emd_superlevel":     _offdiag_mean(superlevel_emd),
        "hilbert_distance_sublevel_h1":        sublevel_h1,
        "hilbert_distance_superlevel_h1":      superlevel_h1,
        "marginal_hilbert_sublevel_h1":        _offdiag_mean(sublevel_h1),
        "marginal_hilbert_superlevel_h1":      _offdiag_mean(superlevel_h1),
        "hilbert_emd_sublevel_h1":             sublevel_emd_h1,
        "hilbert_emd_superlevel_h1":           superlevel_emd_h1,
        "marginal_hilbert_emd_sublevel_h1":    _offdiag_mean(sublevel_emd_h1),
        "marginal_hilbert_emd_superlevel_h1":  _offdiag_mean(superlevel_emd_h1),
    }


def compute_hilbert_image_pair(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    field_i: int,
    field_j: int,
    resolution: int = 50,
    degree: int = 0,
    superlevel: bool = False,
) -> Dict[str, np.ndarray]:
    """Return the rasterized degree-``degree`` Hilbert-function images for one field pair.

    This exposes the per-pair images that ``compute_hilbert_function_distance``
    consumes internally, so callers can visualize the generated and reference
    Hilbert functions (and their difference) for a chosen pair of fields. For
    ``superlevel=True`` the fields are negated, matching the superlevel
    bifiltration convention; the returned value arrays are likewise negated so
    they label the same grid the images are evaluated on.

    Returns:
        Dict with ``h_gen``/``h_ref`` images of shape (resolution, resolution)
        and the per-field value arrays (``vi_gen``, ``vi_ref``, ``vj_gen``,
        ``vj_ref``) used to build the shared grid.
    """

    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    st_base = compute_simplex_tree(coords)

    sign = -1.0 if superlevel else 1.0
    xg = (sign * x_gen).detach().cpu().numpy().astype(np.float64)
    xr = (sign * x_ref).detach().cpu().numpy().astype(np.float64)

    vi_gen, vi_ref = xg[:, field_i], xr[:, field_i]
    vj_gen, vj_ref = xg[:, field_j], xr[:, field_j]

    grid = _regular_grid(
        np.concatenate([vi_gen, vi_ref]),
        np.concatenate([vj_gen, vj_ref]),
        resolution,
    )
    h_gen, sm_coords_gen, sm_weights_gen = _hilbert_signed_measure(st_base, vi_gen, vj_gen, grid, degree)
    h_ref, sm_coords_ref, sm_weights_ref = _hilbert_signed_measure(st_base, vi_ref, vj_ref, grid, degree)

    return {
        "h_gen": h_gen,
        "h_ref": h_ref,
        # Signed-measure Dirac locations (in filtration-value units) and weights,
        # needed to visualize or numerically compute the signed-measure EMD.
        "sm_coords_gen":  sm_coords_gen,
        "sm_weights_gen": sm_weights_gen,
        "sm_coords_ref":  sm_coords_ref,
        "sm_weights_ref": sm_weights_ref,
        "vi_gen": vi_gen,
        "vi_ref": vi_ref,
        "vj_gen": vj_gen,
        "vj_ref": vj_ref,
        "grid": grid,
    }


def compute_hilbert_coherence(x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Pairwise multiparameter (bifiltration) Hilbert-function coherence between fields.

    Thin wrapper around :func:`compute_hilbert_function_distance` returning both the
    Hilbert-image L1 distances and the signed-measure Earth Mover's Distances for
    degrees 0 and 1, at both sublevel and superlevel. Degrades to NaN matrices when
    the optional ``multipers`` dependency is not installed so the rest of the
    evaluation pipeline stays runnable.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        Dict[str, torch.Tensor]: sublevel/superlevel [C, C] Hilbert distance and
        EMD matrices (degrees 0 and 1) plus their off-diagonal means.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    try:
        return compute_hilbert_function_distance(x_gen, x_ref, coords)
    except ImportError as exc:
        import warnings
        warnings.warn(str(exc))
        C = int(x_gen.shape[1])
        nan_mat = torch.full((C, C), float("nan"))
        return {
            "hilbert_distance_sublevel":          nan_mat,
            "hilbert_distance_superlevel":        nan_mat.clone(),
            "marginal_hilbert_sublevel":          torch.tensor(float("nan")),
            "marginal_hilbert_superlevel":        torch.tensor(float("nan")),
            "hilbert_emd_sublevel":               nan_mat.clone(),
            "hilbert_emd_superlevel":             nan_mat.clone(),
            "marginal_hilbert_emd_sublevel":      torch.tensor(float("nan")),
            "marginal_hilbert_emd_superlevel":    torch.tensor(float("nan")),
            "hilbert_distance_sublevel_h1":       nan_mat.clone(),
            "hilbert_distance_superlevel_h1":     nan_mat.clone(),
            "marginal_hilbert_sublevel_h1":       torch.tensor(float("nan")),
            "marginal_hilbert_superlevel_h1":     torch.tensor(float("nan")),
            "hilbert_emd_sublevel_h1":            nan_mat.clone(),
            "hilbert_emd_superlevel_h1":          nan_mat.clone(),
            "marginal_hilbert_emd_sublevel_h1":   torch.tensor(float("nan")),
            "marginal_hilbert_emd_superlevel_h1": torch.tensor(float("nan")),
        }

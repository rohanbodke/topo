"""
Pairwise multiparameter (bifiltration) delta-offset rank-invariant coherence (the
``rank_dist`` mode).

The Hilbert function summarizes how *much* homology is present at each
bifiltration value (a, b). The rank invariant carries strictly more information:
for two comparable bifiltration values it records the rank of the linear map
``H_k(X_{a,b}) -> H_k(X_{c,d})`` induced by inclusion, i.e. how much homology
*persists* from (a, b) to (c, d). Following the diagonal "delta offset"
convention we fix ``(c, d) = (a + delta, b + delta)`` and obtain a 2D summary

    rho_delta(a, b) = rank[ H_k(X_{a,b}) -> H_k(X_{a+delta, b+delta}) ],

the number of degree-k homological features born by (a, b) that survive the
joint delta increase in both fields. As with the Hilbert function this is
evaluated on a shared grid for the generated and reference fields, and their
mean (normalized-L1) difference measures joint topological fidelity.

multipers exposes the rank invariant as a *rank decomposition by rectangles*
signed measure: each Dirac sits at a 4D point (birth_i, birth_j, death_i,
death_j) with integer weight w. We scatter that measure onto the grid and recover
the full 4D rank invariant by a cumulative sum (increasing along the two birth
axes, decreasing along the two death axes), then read off the delta-offset
diagonal slice.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import gudhi
import multipers as mp
from multipers import Slicer
from multipers.slicer import _rank_from_slicer

from coherence_common import _offdiag_mean, compute_simplex_tree
from obsolete.coherence_common_obsolete import _regular_grid


def _delta_steps_from_fraction(delta: float, resolution: int) -> int:
    """Convert a fractional diagonal offset into an integer number of grid steps.

    ``delta`` is interpreted as a fraction of each filtration axis span (the two
    fields generally live on different scales, so a single offset in raw field
    units is not meaningful; a shared *fractional* offset on the common grid is).
    The result is clamped to at least one step and strictly below the resolution
    so that ``a + delta`` always lands inside the grid.
    """
    steps = int(round(float(delta) * (int(resolution) - 1)))
    return int(np.clip(steps, 1, max(int(resolution) - 1, 1)))


def _delta_offset_rank_image(
    st_base: "gudhi.SimplexTree",
    vi: np.ndarray,
    vj: np.ndarray,
    grid: list,
    degree: int,
    delta_steps: int,
) -> np.ndarray:
    """Compute the degree-``degree`` delta-offset rank-invariant image of the (vi, vj) bifiltration.

    Builds the same 2-parameter lower-star bifiltration as the Hilbert function
    (each simplex inherits the coordinatewise max of its vertices), asks
    ``multipers`` for the rank-invariant signed measure (rank decomposition by
    rectangles), and reconstructs the full 4D rank invariant on the grid before
    slicing the ``(a, b) -> (a + delta, b + delta)`` diagonal.

    Returns the image ``rho_delta`` of shape (res0, res1).
    """
    st = mp.SimplexTreeMulti(st_base, num_parameters=2, dtype=np.float64)
    st.fill_lowerstar(np.ascontiguousarray(vi, dtype=np.float64), parameter=0)
    st.fill_lowerstar(np.ascontiguousarray(vj, dtype=np.float64), parameter=1)

    # Squeeze the bifiltration onto the shared grid and take the dense rank
    # *decomposition by rectangles* tensor M of shape (res0, res1, res0, res1).
    # multipers indexes it as M[birth_i, birth_j, death_i, death_j].
    st = st.grid_squeeze(grid)
    slicer = Slicer(st, dtype=st.dtype)
    decomp = _rank_from_slicer(slicer, degrees=np.array([int(degree)], dtype=int), return_raw=True)

    res0, res1 = len(grid[0]), len(grid[1])
    m = np.asarray(decomp[0], dtype=np.float64)

    # Invert the rectangle (Mobius) decomposition to recover the rank invariant
    # rho(x, y) = rank[H(X_x) -> H(X_y)]. The decomposition is
    #   M = flip_death(signed_betti(flip_death(rho))),
    # so rho = flip_death(cumsum_over_all_axes(flip_death(M))); the death axes
    # (2, 3) are the only ones that need flipping (deaths are upper-set / "y <=
    # death", hence a decreasing cumulative sum). The resulting tensor is indexed
    # ri[x_i, x_j, y_i, y_j] and satisfies ri[x, x] = H(x) and 0 <= ri <= H(x).
    ri = np.flip(m, (2, 3))
    for ax in range(4):
        ri = np.cumsum(ri, axis=ax)
    ri = np.flip(ri, (2, 3))

    a_idx = np.arange(res0)
    b_idx = np.arange(res1)
    ka = np.clip(a_idx + int(delta_steps), 0, res0 - 1)
    kb = np.clip(b_idx + int(delta_steps), 0, res1 - 1)
    a_grid, b_grid = np.meshgrid(a_idx, b_idx, indexing="ij")
    rho = ri[a_grid, b_grid, ka[a_grid], kb[b_grid]]
    return np.ascontiguousarray(rho, dtype=np.float64)


def _rank_pair_matrix(
    st_base: "gudhi.SimplexTree",
    x_gen_np: np.ndarray,
    x_ref_np: np.ndarray,
    resolution: int,
    degree: int,
    delta_steps: int,
) -> np.ndarray:
    """Symmetric [C, C] matrix of normalized-L1 distances between delta-offset rank images.

    Mirrors ``_hilbert_pair_matrices``: for every field pair (i, j) the generated
    and reference rank-invariant images are evaluated on a shared grid and their
    mean absolute difference is recorded. Swapping (i, j) -> (j, i) transposes the
    images, leaving the mean-L1 difference unchanged, so only the upper triangle
    is computed and mirrored.
    """
    C = x_gen_np.shape[1]
    out = np.zeros((C, C), dtype=np.float32)
    for i in range(C):
        for j in range(i, C):
            grid = _regular_grid(
                np.concatenate([x_gen_np[:, i], x_ref_np[:, i]]),
                np.concatenate([x_gen_np[:, j], x_ref_np[:, j]]),
                resolution,
            )
            rho_g = _delta_offset_rank_image(st_base, x_gen_np[:, i], x_gen_np[:, j], grid, degree, delta_steps)
            rho_r = _delta_offset_rank_image(st_base, x_ref_np[:, i], x_ref_np[:, j], grid, degree, delta_steps)
            d_l1 = float(np.mean(np.abs(rho_g - rho_r)))  # normalized (mean) L1
            out[i, j] = out[j, i] = d_l1
    return out


def compute_rank_invariant_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    resolution: int = 10,
    degree: int = 0,
    delta: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """Pairwise topological coherence via the delta-offset rank invariant.

    For every pair of scalar fields (i, j) a 2-parameter lower-star bifiltration
    is built on the shared Alpha complex of ``coords`` (parameter 0 from field i,
    parameter 1 from field j). The degree-``degree`` delta-offset rank-invariant
    image ``rho_delta(a, b) = rank[H(X_{a,b}) -> H(X_{a+delta,b+delta})]`` is
    evaluated on a common grid for the generated and reference fields, and their
    normalized L1 difference measures how coherently that pair of fields *jointly
    persists*. Both the sublevel bifiltration and the superlevel bifiltration
    (negated fields) are returned as symmetric [C, C] matrices, mirroring
    ``compute_hilbert_function_distance``.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        resolution: Number of grid points per filtration axis (the rank invariant
            is 4D in the grid, so this defaults below the Hilbert resolution).
        degree: Homological degree of the rank invariant (0 = connected components).
        delta: Diagonal offset as a fraction of each filtration axis span.

    Returns:
        Dict with sublevel/superlevel [C, C] mean-L1 matrices for degrees 0 and 1,
        plus their off-diagonal means.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    st_base = compute_simplex_tree(coords)

    x_gen_np = x_gen.detach().cpu().numpy().astype(np.float64)
    x_ref_np = x_ref.detach().cpu().numpy().astype(np.float64)

    delta_steps = _delta_steps_from_fraction(delta, resolution)

    sub_h0 = _rank_pair_matrix(st_base, x_gen_np, x_ref_np, resolution, int(degree), delta_steps)
    sup_h0 = _rank_pair_matrix(st_base, -x_gen_np, -x_ref_np, resolution, int(degree), delta_steps)
    sub_h1 = _rank_pair_matrix(st_base, x_gen_np, x_ref_np, resolution, 1, delta_steps)
    sup_h1 = _rank_pair_matrix(st_base, -x_gen_np, -x_ref_np, resolution, 1, delta_steps)

    sublevel     = torch.from_numpy(sub_h0)
    superlevel   = torch.from_numpy(sup_h0)
    sublevel_h1  = torch.from_numpy(sub_h1)
    superlevel_h1 = torch.from_numpy(sup_h1)

    return {
        "rank_distance_sublevel":          sublevel,
        "rank_distance_superlevel":        superlevel,
        "marginal_rank_sublevel":          _offdiag_mean(sublevel),
        "marginal_rank_superlevel":        _offdiag_mean(superlevel),
        "rank_distance_sublevel_h1":       sublevel_h1,
        "rank_distance_superlevel_h1":     superlevel_h1,
        "marginal_rank_sublevel_h1":       _offdiag_mean(sublevel_h1),
        "marginal_rank_superlevel_h1":     _offdiag_mean(superlevel_h1),
        "rank_delta_steps":                torch.tensor(int(delta_steps)),
    }


def compute_rank_image_pair(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    field_i: int,
    field_j: int,
    resolution: int = 10,
    degree: int = 0,
    delta: float = 0.2,
    superlevel: bool = False,
) -> Dict[str, np.ndarray]:
    """Return the delta-offset rank-invariant images for one field pair.

    Exposes the per-pair images that ``compute_rank_invariant_distance`` consumes
    internally, so callers can visualize the generated and reference rank
    invariants (and their difference). For ``superlevel=True`` the fields are
    negated (and the returned value arrays likewise), matching the superlevel
    bifiltration convention used elsewhere.

    Returns:
        Dict with ``rho_gen``/``rho_ref`` images of shape (resolution, resolution),
        the per-field value arrays used to build the shared grid, the grid itself,
        and the integer ``delta_steps`` actually used.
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
    delta_steps = _delta_steps_from_fraction(delta, resolution)
    rho_gen = _delta_offset_rank_image(st_base, vi_gen, vj_gen, grid, int(degree), delta_steps)
    rho_ref = _delta_offset_rank_image(st_base, vi_ref, vj_ref, grid, int(degree), delta_steps)

    return {
        "rho_gen": rho_gen,
        "rho_ref": rho_ref,
        "vi_gen": vi_gen,
        "vi_ref": vi_ref,
        "vj_gen": vj_gen,
        "vj_ref": vj_ref,
        "grid": grid,
        "delta_steps": int(delta_steps),
    }


def compute_rank_coherence(x_gen: torch.Tensor, x_ref: torch.Tensor, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Pairwise multiparameter (bifiltration) delta-offset rank-invariant coherence.

    Thin wrapper around :func:`compute_rank_invariant_distance` returning the
    sublevel/superlevel rank-distance matrices for degrees 0 and 1. Degrades to NaN
    matrices when the optional ``multipers`` dependency is not installed so the rest
    of the evaluation pipeline stays runnable.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).

    Returns:
        Dict[str, torch.Tensor]: sublevel/superlevel [C, C] rank distance matrices
        (degrees 0 and 1), their off-diagonal means, and the delta step count.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    try:
        return compute_rank_invariant_distance(x_gen, x_ref, coords)
    except ImportError as exc:
        import warnings
        warnings.warn(str(exc))
        C = int(x_gen.shape[1])
        nan_mat = torch.full((C, C), float("nan"))
        return {
            "rank_distance_sublevel":          nan_mat,
            "rank_distance_superlevel":        nan_mat.clone(),
            "marginal_rank_sublevel":          torch.tensor(float("nan")),
            "marginal_rank_superlevel":        torch.tensor(float("nan")),
            "rank_distance_sublevel_h1":       nan_mat.clone(),
            "rank_distance_superlevel_h1":     nan_mat.clone(),
            "marginal_rank_sublevel_h1":       torch.tensor(float("nan")),
            "marginal_rank_superlevel_h1":     torch.tensor(float("nan")),
            "rank_delta_steps":                torch.tensor(0),
        }

"""
Spatially-aware fibered-barcode matching distance (the ``fibered_satloss`` mode).

Motivation
----------
``fibered_dist`` compares two 2-parameter modules by fibering them along a fan of
monotone lines and taking, on each line, the order-1 Wasserstein distance between
the resulting barcodes. That per-line matching pairs bars **only** by their
(birth, death) coordinates: :func:`coherence_common._lower_star_diagram_tensor`
gathers the field values at the birth/death vertices and then discards the vertex
indices, so nothing in the objective knows *where* a feature lives. Two features
at opposite corners of the domain with similar persistence match at zero spatial
cost.

As a *metric* that is correct and desirable -- invariance to realization is the
point of a persistence invariant. As a *training objective* it is badly
underdetermined: the loss is minimized by any field whose fibered barcodes match,
so gradient descent reaches the nearest such field rather than the reference one.
Empirically this shows up as manufactured cross-field structure -- annuli in the
weakly-constrained field placed to line up with the well-constrained one, because
the sublevel sets of the fibered line reduction ``g = max(...)`` are
*intersections* of the two fields' sublevel sets, and a spurious ring is a free
way to produce an intersection cycle.

This module keeps the fibered construction exactly as-is and changes only the
per-line comparison, adding the spatial position of each bar's **creator** (its
birth vertex) to the matching cost. A bar can then only be matched cheaply to a
bar that is both similar in persistence *and* nearby in the domain; producing a
correct-looking feature in the wrong place stops being free.

Relation to the literature
--------------------------
The single-parameter version of this idea is established:

* Wen et al., "Topology-Preserving Image Segmentation with Spatial-Aware
  Persistent Feature Matching" (arXiv:2412.02076) -- the SATLoss, which weights
  the diagram distance by a normalized spatial distance between creators. It
  names the underlying problem the *ambiguous matching problem*.
* Soler et al., "Lifted Wasserstein Matcher for Fast and Robust Topology
  Tracking" (arXiv:1808.05870) -- "geometrical lifting" of the Wasserstein
  metric for domain-embedded persistence pairs.

Applying either per fiber is legitimate because the restriction of a 2-parameter
module to a monotone line *is* an ordinary 1-parameter module, so any
single-parameter matching applies unchanged on each line. Note the caveat: the
aggregate over fibers is what makes ``fibered_dist`` a matching distance between
2-parameter modules, and replacing the per-line comparison gives a well-defined
loss whose stability theory does not automatically follow from the multiparameter
matching-distance theory.

The exact SATLoss weighting formula was not available when this was written, so
:func:`_spatial_weight` implements the described mechanism under an explicit,
configurable parameterization rather than claiming to reproduce their equation.
``spatial_mode="multiplicative"`` follows SATLoss (spatial distance as a weight on the
diagram distance); ``spatial_mode="additive"`` with ``metric="l1"`` is exactly Soler's
geometric lifting (spatial coordinates appended as extra L1 metric dimensions).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from coherence_common import (
    _base_simplices,
    _fibered_line_fan,
    _lower_star_diagram_tensor,
    _lower_star_generators,
    _offdiag_mean,
)


# -----------------------------------------------------------------------------
# Creator positions
# -----------------------------------------------------------------------------

def _creator_coords(
    coords: torch.Tensor,
    finite_idx: np.ndarray,
    essential_idx: np.ndarray,
    include_essential: bool,
) -> torch.Tensor:
    """Domain position of each bar's creator, row-aligned with the diagram tensor.

    The row order **must** match :func:`coherence_common._lower_star_diagram_tensor`,
    which emits finite bars first and then (when a cap is supplied) essential bars.
    ``finite_idx`` is ``(n, 2)`` holding [birth_vertex, death_vertex]; the creator
    is column 0. ``essential_idx`` is ``(n,)`` of birth vertices.

    Returns an ``(n, D)`` tensor. These are fixed point coordinates, so the result
    carries no gradient -- it only reweights the matching cost.
    """
    parts: List[torch.Tensor] = []
    if finite_idx.shape[0]:
        idx = torch.as_tensor(finite_idx[:, 0], device=coords.device, dtype=torch.long)
        parts.append(coords.index_select(0, idx))
    if include_essential and essential_idx.shape[0]:
        idx = torch.as_tensor(essential_idx, device=coords.device, dtype=torch.long)
        parts.append(coords.index_select(0, idx))
    if parts:
        return torch.cat(parts, dim=0)
    return coords.new_zeros((0, coords.shape[-1]))


def _domain_scale(coords: torch.Tensor) -> float:
    """Bounding-box diagonal, used to make spatial distances dimensionless.

    Normalizing by this keeps ``lambda_spatial`` dataset-independent: a spatial
    separation of 1.0 means "opposite corners of the domain" regardless of how the
    coordinates happen to be scaled. The bounding-box diagonal is used rather than
    the true diameter because it is O(N) instead of O(N^2) and is an adequate proxy.
    """
    if coords.numel() == 0:
        return 1.0
    extent = coords.max(dim=0).values - coords.min(dim=0).values
    scale = float(torch.linalg.vector_norm(extent).detach().cpu())
    return scale if scale > 0.0 else 1.0


def _spatial_weight(
    pos_gen: torch.Tensor,
    pos_ref: torch.Tensor,
    scale: float,
    lambda_spatial: float,
    spatial_mode: str,
    metric: str,
) -> torch.Tensor:
    """Pairwise spatial term between creators, as an (m, n) tensor.

    ``multiplicative`` returns the factor ``1 + lambda * s`` to multiply the
    diagram distance by, so identical positions leave the cost unchanged and
    maximally separated creators inflate it by ``1 + lambda``.

    ``additive`` returns the summand ``lambda * s``; with ``metric="l1"`` this makes
    the total cost ``|db| + |dd| + lambda*(|dx| + |dy| + ...)``, i.e. the ground
    metric of the diagram lifted by scaled domain coordinates.

    ``s`` is the creator separation divided by the domain scale, so it is ~[0, 1].
    """
    if pos_gen.shape[0] == 0 or pos_ref.shape[0] == 0:
        return pos_gen.new_zeros((pos_gen.shape[0], pos_ref.shape[0]))

    delta = pos_gen[:, None, :] - pos_ref[None, :, :]
    if metric == "l1":
        sep = delta.abs().sum(dim=-1)
    else:
        sep = torch.linalg.vector_norm(delta, ord=2, dim=-1)
    sep = sep / scale

    if spatial_mode == "multiplicative":
        return 1.0 + float(lambda_spatial) * sep
    if spatial_mode == "additive":
        return float(lambda_spatial) * sep
    raise ValueError(f"Unknown spatial_mode={spatial_mode!r}; expected 'multiplicative' or 'additive'.")


# -----------------------------------------------------------------------------
# Spatially-aware per-line matching
# -----------------------------------------------------------------------------

def _diagram_wasserstein_spatial(
    dgm_gen: torch.Tensor,
    dgm_ref: torch.Tensor,
    pos_gen: torch.Tensor,
    pos_ref: torch.Tensor,
    scale: float,
    order: float = 1.0,
    metric: str = "l1",
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """Spatially-aware order-``order`` Wasserstein distance between two diagrams.

    Mirrors :func:`coherence_common._diagram_wasserstein_diff` -- Hungarian
    assignment on detached coordinates, cost recomputed from the live tensors so
    the result carries the correct (sub)gradient -- with one change: the
    **bar-to-bar** block of the cost matrix is modified by the creator separation.

    The **diagonal** costs are deliberately left unweighted. There is no
    counterpart creator for a bar matched to the diagonal, so no spatial distance
    is defined. A consequence worth understanding: since the spatial term only ever
    raises off-diagonal costs, a spatially implausible match becomes *more*
    expensive than destroying the feature and creating a new one. That is the
    intended behaviour -- it stops the loss from asserting a correspondence between
    features that are nowhere near each other -- but it does shift the balance
    toward diagonal transport, so ``lambda_spatial`` should be tuned rather than
    assumed.

    Since ``pos_*`` are fixed point coordinates, the spatial term is a constant with
    respect to the model parameters; it reshapes the assignment and scales the live
    cost, but introduces no gradient of its own.
    """
    m, n = dgm_gen.shape[0], dgm_ref.shape[0]
    if m == 0 and n == 0:
        return dgm_gen.new_zeros(())

    if metric == "l2":
        def _diag(d: torch.Tensor) -> torch.Tensor:
            return torch.abs(d[:, 1] - d[:, 0]) / float(np.sqrt(2.0))

        def _pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.linalg.vector_norm(a - b, ord=2, dim=-1)
    elif metric == "l1":
        def _diag(d: torch.Tensor) -> torch.Tensor:
            return torch.abs(d[:, 1] - d[:, 0])

        def _pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.abs(a - b).sum(dim=-1)
    else:
        raise ValueError(f"Unknown metric={metric!r}; expected 'l2' or 'l1'.")

    def _apply_spatial(base: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return base * weight if spatial_mode == "multiplicative" else base + weight

    gen_d = dgm_gen.detach()
    ref_d = dgm_ref.detach()

    weight = _spatial_weight(pos_gen, pos_ref, scale, lambda_spatial, spatial_mode, metric)

    size = m + n
    cost = np.zeros((size, size), dtype=np.float64)
    if m and n:
        pair_cost = _apply_spatial(_pair(gen_d[:, None, :], ref_d[None, :, :]), weight)
        cost[:m, :n] = (pair_cost ** order).cpu().numpy()
    if m:
        gen_diag = (_diag(gen_d) ** order).cpu().numpy()
        cost[:m, n:] = np.broadcast_to(gen_diag[:, None], (m, m))
    if n:
        ref_diag = (_diag(ref_d) ** order).cpu().numpy()
        cost[m:, :n] = np.broadcast_to(ref_diag[None, :], (n, n))

    row_idx, col_idx = linear_sum_assignment(cost)

    is_gen = row_idx < m
    is_ref = col_idx < n
    pair_sel = is_gen & is_ref
    gen_diag_sel = is_gen & ~is_ref
    ref_diag_sel = ~is_gen & is_ref

    device = dgm_gen.device

    def _long(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, device=device, dtype=torch.long)

    terms: List[torch.Tensor] = []
    if pair_sel.any():
        gi = _long(row_idx[pair_sel])
        ri = _long(col_idx[pair_sel])
        # Same spatial factor the assignment was solved with, gathered per matched pair.
        w = weight[gi, ri] if weight.numel() else torch.ones_like(gi, dtype=dgm_gen.dtype)
        terms.append(_apply_spatial(_pair(dgm_gen[gi], dgm_ref[ri]), w) ** order)
    if gen_diag_sel.any():
        gi = _long(row_idx[gen_diag_sel])
        terms.append(_diag(dgm_gen[gi]) ** order)
    if ref_diag_sel.any():
        ri = _long(col_idx[ref_diag_sel])
        terms.append(_diag(dgm_ref[ri]) ** order)

    if not terms:
        return dgm_gen.new_zeros(())
    total = torch.cat(terms).sum()
    return total ** (1.0 / order)


# -----------------------------------------------------------------------------
# Fibered driver (mirrors fibered_dist._fibered_distance_matrices)
# -----------------------------------------------------------------------------

def _fibered_satloss_matrices(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int,
    degrees: Sequence[int],
    superlevel: bool,
    lambda_spatial: float,
    spatial_mode: str,
) -> Dict[int, torch.Tensor]:
    """Spatially-aware fibered matching-distance matrices, one per homological degree.

    Identical in structure to :func:`fibered_dist._fibered_distance_matrices` -- the
    same line fan, the same reference-derived min-max normalization, the same single lower-star
    reduction reused across degrees -- except that each per-line barcode comparison
    also receives the creator positions and goes through
    :func:`_diagram_wasserstein_spatial`.

    Returns ``{degree: [C, C] tensor}``; symmetric, differentiable, zero diagonal.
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
    scale = _domain_scale(coords)
    eps = torch.finfo(x_gen.dtype).eps

    def _norm(field_g: torch.Tensor, field_r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ref = field_r.detach()
        lo = ref.min()
        span = (ref.max() - lo).clamp_min(eps)
        return (field_g - lo) / span, (field_r - lo) / span

    pair_vals: Dict[int, Dict[Tuple[int, int], torch.Tensor]] = {d: {} for d in degrees}
    for i in range(C):
        for j in range(i + 1, C):
            vi_g, vi_r = _norm(xg[:, i], xr[:, i])
            vj_g, vj_r = _norm(xg[:, j], xr[:, j])
            basepoints, directions = _fibered_line_fan(
                torch.cat([vi_g.detach(), vi_r.detach()]).cpu().numpy(),
                torch.cat([vj_g.detach(), vj_r.detach()]).cpu().numpy(),
                int(num_directions),
            )
            line_dists: Dict[int, List[torch.Tensor]] = {d: [] for d in degrees}
            for line in range(directions.shape[0]):
                d0 = float(directions[line, 0])
                d1 = float(directions[line, 1])
                b0 = float(basepoints[line, 0])
                b1 = float(basepoints[line, 1])
                g_gen = torch.maximum((vi_g - b0) / d0, (vj_g - b1) / d1)
                g_ref = torch.maximum((vi_r - b0) / d0, (vj_r - b1) / d1)
                gens_g = _lower_star_generators(g_gen.detach().cpu().numpy(), base, degrees)
                gens_r = _lower_star_generators(g_ref.detach().cpu().numpy(), base, degrees)
                cap = float(max(g_gen.detach().max().item(), g_ref.detach().max().item()))
                for deg, (fin_g, ess_g), (fin_r, ess_r) in zip(degrees, gens_g, gens_r):
                    dgm_g = _lower_star_diagram_tensor(g_gen, fin_g, ess_g, cap=cap)
                    dgm_r = _lower_star_diagram_tensor(g_ref, fin_r, ess_r, cap=cap)
                    # cap is not None here, so essential bars are present in both
                    # the diagram and the creator-position rows.
                    pos_g = _creator_coords(coords, fin_g, ess_g, include_essential=True)
                    pos_r = _creator_coords(coords, fin_r, ess_r, include_essential=True)
                    line_dists[deg].append(
                        _diagram_wasserstein_spatial(
                            dgm_g, dgm_r, pos_g, pos_r, scale,
                            order=1.0, metric="l1",
                            lambda_spatial=lambda_spatial, spatial_mode=spatial_mode,
                        )
                    )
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


def differentiable_fibered_satloss_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 16,
    degree: int = 0,
    superlevel: bool = False,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """Single-degree wrapper around :func:`_fibered_satloss_matrices`.

    ``lambda_spatial=0.0`` reduces exactly to
    :func:`fibered_dist.differentiable_fibered_distance` under
    ``spatial_mode="multiplicative"`` (the weight becomes the constant 1), which makes it a
    convenient control: the same code path with the spatial term switched off.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        num_directions: Number of sampled monotone slice lines per pair.
        degree: Homological degree of the fibered barcode.
        superlevel: If True, negate the fields (superlevel bifiltration).
        lambda_spatial: Strength of the creator-separation term.
        spatial_mode: ``"multiplicative"`` (SATLoss-style) or ``"additive"`` (geometric lifting).

    Returns:
        Symmetric (C, C) tensor, differentiable, with zero diagonal.
    """
    return _fibered_satloss_matrices(
        x_gen, x_ref, coords, num_directions, (int(degree),), superlevel,
        lambda_spatial, spatial_mode,
    )[int(degree)]


def compute_fibered_satloss_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 32,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> Dict[str, torch.Tensor]:
    """Spatially-aware pairwise fibered matching-distance coherence (differentiable).

    Key layout deliberately matches
    :func:`fibered_dist.compute_fibered_coherence` so the two drive the same
    evaluation heatmaps and can be compared directly, with two extra entries
    recording the spatial parameterization.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Coordinates for the field values, shape (N, D).
        num_directions: Slice lines per field pair.
        lambda_spatial: Strength of the creator-separation term. 0.0 recovers
            plain ``fibered_dist`` under ``spatial_mode="multiplicative"``.
        spatial_mode: ``"multiplicative"`` (SATLoss-style) or ``"additive"`` (geometric lifting).

    Returns:
        Sublevel/superlevel (C, C) matching-distance matrices for degrees 0 and 1,
        their off-diagonal means, the direction count, and the spatial settings.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    sub = _fibered_satloss_matrices(
        x_gen, x_ref, coords, num_directions, (0, 1), False, lambda_spatial, spatial_mode
    )
    sup = _fibered_satloss_matrices(
        x_gen, x_ref, coords, num_directions, (0, 1), True, lambda_spatial, spatial_mode
    )
    sublevel, sublevel_h1 = sub[0], sub[1]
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
        "fibered_lambda_spatial":          torch.tensor(float(lambda_spatial)),
    }

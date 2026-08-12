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
:func:`coherence_common._spatial_weight` implements the described mechanism under
an explicit, configurable parameterization rather than claiming to reproduce their
equation. ``spatial_mode="multiplicative"`` follows SATLoss (spatial distance as a
weight on the diagram distance); ``spatial_mode="additive"`` with ``metric="l1"`` is
exactly Soler's geometric lifting (spatial coordinates appended as extra L1 metric
dimensions).

The spatial machinery itself is filtration-agnostic and lives in
:mod:`coherence_common`; this module is the *fibered* application of it (one
spatially-aware matching per slice line). The single-parameter application --
the same weighting on the per-field persistence diagrams -- is
:mod:`persistence_satloss`.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch

from coherence_common import (
    _base_simplices,
    _fibered_satloss_engine,
    _lower_star_generators,
    _offdiag_mean,
)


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
    rng: Optional[np.random.Generator] = None,
) -> Dict[int, torch.Tensor]:
    """Spatially-aware fibered matching-distance matrices, one per homological degree.

    The distance, the slice lines, the reference-derived min-max normalization and
    the single reduction shared across degrees are all
    :func:`coherence_common._fibered_satloss_engine`; this function only pins the
    filtration to the Alpha complex of the point cloud, which is the sole
    difference from :mod:`fibered_satloss_cubical`.

    ``rng`` selects the slice lines exactly as in every other fibered backend (see
    :func:`coherence_common._fibered_line_fan`): ``None`` gives the fixed
    evenly-spaced fan, while a :class:`numpy.random.Generator` draws
    ``num_directions`` fibers uniformly at random, independently for each field
    pair and re-drawn on every call. The choice of lines is orthogonal to the
    spatial term -- it fixes *which* 1-parameter modules get compared, while
    ``lambda_spatial`` changes *how* their barcodes are matched -- so the fan stays
    the default for evaluation and the random draw is the training-time option.

    Returns ``{degree: [C, C] tensor}``; symmetric, differentiable, zero diagonal.
    """
    base = _base_simplices(torch.squeeze(coords))
    return _fibered_satloss_engine(
        x_gen, x_ref, coords, num_directions, degrees, superlevel,
        lambda_spatial, spatial_mode, rng,
        reduce_fn=lambda values, dims: _lower_star_generators(values, base, dims),
    )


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

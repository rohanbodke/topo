"""
Spatially-aware fibered-barcode matching distance on a **cubical** complex
(the ``fibered_satloss_cubical`` mode).

The grid-native twin of :mod:`fibered_satloss`, and the "mutual" (per-pair)
counterpart of :mod:`persistence_satloss_cubical`'s "self" (per-field) term. It
completes the square over the two independent choices -- which complex the
bifiltration is built on, and whether the per-line barcode matching is spatially
aware:

===================  ======================  ==============================
                     Alpha complex           cubical complex
===================  ======================  ==============================
plain matching       ``fibered_dist``        ``fibered_dist_cubical``
spatial matching     ``fibered_satloss``     ``fibered_satloss_cubical``
===================  ======================  ==============================

The distance is unchanged from :mod:`fibered_satloss`: the 2-parameter lower-star
bifiltration of a field pair (field_i, field_j) is fibered along a fan of monotone
lines, the restriction to each line is an ordinary 1-parameter module whose
fibered barcode is compared with an order-1 Wasserstein distance (L1 ground
metric, diagonal cost = bar length) whose bar-to-bar costs are modified by the
domain separation of the two bars' **creators**, and the per-line distances are
averaged. Only the underlying complex changes -- the cubical complex of the
regular grid instead of the Alpha complex of the point cloud.

Why a separate complex. :mod:`fibered_satloss` builds the bifiltration on the
Alpha complex of the point cloud, which is the right choice for scattered points
but a poor one for data that already lives on a regular grid (the active-emulsion
``run_*.npz`` dataset is 128x128). On a regular grid the Delaunay triangulation
underlying the Alpha complex is degenerate -- every grid square has four cocircular
corners, so the diagonal chosen to split it is an arbitrary tie-break -- and the
resulting barcodes inherit that arbitrary connectivity. The cubical complex is the
canonical structure for gridded scalar fields and is also markedly cheaper, which
matters more here than anywhere else in the codebase: the spatially-aware fibered
distance runs one reduction *and* one Hungarian solve per (field pair, slice line,
degree), and the reduction is where the Alpha complex loses roughly 3x. See the
extended note in :mod:`coherence_common` and the timings in
:mod:`fibered_dist_cubical`.

Why the spatial machinery transfers unchanged. The creator-separation term needs
one thing from the filtration backend: the *point index* of each bar's birth
vertex, so its domain position can be looked up. :func:`_cubical_generators`
already reports its generators in the caller's point index space, exactly as
:func:`_lower_star_generators` does, so
:func:`coherence_common._creator_coords` and the spatially-aware matching are
reused verbatim -- this module differs from :mod:`fibered_satloss` only in which
two ``coherence_common`` helpers build the generators.

The switch also sharpens what the spatial term measures. A creator is only as
well-defined as the neighborhood that declares it a local extremum of the line
reduction ``g = max(...)``; on the Alpha complex of a grid that neighborhood
depends on the arbitrary square-splitting diagonal, so the position the spatial
term anchors to is partly a tie-break artifact. On the cubical complex it is the
4-neighborhood, which carries no such arbitrariness.

``lambda_spatial=0.0`` under ``spatial_mode="multiplicative"`` reduces to
:mod:`fibered_dist_cubical` exactly (the weight becomes the constant 1), which
makes it the natural ablation control -- the same relation :mod:`fibered_satloss`
has to :mod:`fibered_dist`. See the ``fibered_satloss`` module docstring for the
motivation (the ambiguous matching problem), the literature, and the caveat that
replacing the per-line comparison gives a well-defined loss whose stability theory
does not automatically follow from the multiparameter matching-distance theory;
none of it depends on the complex.

:func:`_fibered_satloss_matrices` keeps the signature of its Alpha-complex
namesake, so it is a drop-in swap.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

# NumPy must be imported before torch: in the `tda` environment importing torch
# first makes a later `import multipers` fail to resolve GLIBCXX against the
# system libstdc++, which breaks the hilbert/rank/fibered_dist_multipers modes for
# any entry point that reaches this module first. Every module here keeps that
# order, so the import below stays even though the array work is all torch-side.
import numpy as np
import torch

from coherence_common import (
    _base_cubical,
    _cubical_generators,
    _fibered_satloss_engine,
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
    filtration to the cubical complex of the regular grid, which is the sole
    difference from :mod:`fibered_satloss`.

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
    grid = _base_cubical(torch.squeeze(coords))
    return _fibered_satloss_engine(
        x_gen, x_ref, coords, num_directions, degrees, superlevel,
        lambda_spatial, spatial_mode, rng,
        reduce_fn=lambda values, dims: _cubical_generators(values, grid, dims),
    )


def differentiable_fibered_satloss_cubical_distance(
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
    :func:`fibered_dist_cubical.differentiable_fibered_cubical_distance` under
    ``spatial_mode="multiplicative"`` (the weight becomes the constant 1), which
    makes it a convenient control: the same code path with the spatial term
    switched off.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D); must form a complete regular grid.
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


def compute_fibered_satloss_cubical_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int = 32,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> Dict[str, torch.Tensor]:
    """Spatially-aware pairwise fibered matching-distance coherence on a cubical complex.

    Runs :func:`_fibered_satloss_matrices` twice -- once for the sublevel
    bifiltration and once for the superlevel (negated fields) -- each time
    extracting both degree 0 and degree 1 from a single cubical reduction per slice
    line, so the four symmetric [C, C] matrices cost two reduction passes rather
    than four. Key layout deliberately matches
    :func:`fibered_satloss.compute_fibered_satloss_coherence` (and hence
    :func:`fibered_dist.compute_fibered_coherence`) so all of them drive the same
    evaluation heatmaps and can be compared directly.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Coordinates for the field values, shape (N, D); must form a
            complete regular grid (e.g. the 128x128 active-emulsion dataset).
        num_directions: Slice lines per field pair (kept equal to the other fibered
            modes' default so the implementations are comparable).
        lambda_spatial: Strength of the creator-separation term. 0.0 recovers
            plain ``fibered_dist_cubical`` under ``spatial_mode="multiplicative"``.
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

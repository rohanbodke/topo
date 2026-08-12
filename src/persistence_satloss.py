"""
Spatially-aware single-parameter persistence distance (the ``persistence_satloss`` mode).

Motivation
----------
``persistence_dist`` compares two scalar fields by taking the order-1 Wasserstein
distance between their lower-star persistence diagrams. That matching pairs bars
**only** by their (birth, death) coordinates:
:func:`coherence_common._lower_star_diagram_tensor` gathers the field values at
the birth/death vertices and then discards the vertex indices, so nothing in the
objective knows *where* a feature lives. A basin reproduced at the wrong end of
the domain, with the right depth, costs nothing.

As a *metric* that is correct and desirable -- invariance to realization is the
point of a persistence invariant. As a *training objective* it is badly
underdetermined: the loss is minimized by any field whose diagrams match, so
gradient descent reaches the nearest such field rather than the reference one.
This is the *ambiguous matching problem*, and it is the same pathology that
:mod:`fibered_satloss` addresses for the pairwise fibered distance -- here in its
original, single-parameter setting.

This module keeps the persistence construction exactly as-is and changes only the
diagram comparison, adding the spatial position of each bar's **creator** (its
birth vertex) to the matching cost, via the shared machinery in
:mod:`coherence_common`. A bar can then only be matched cheaply to a bar that is
both similar in persistence *and* nearby in the domain.

Relation to the literature
--------------------------
Unlike the fibered variant, this one needs no extension argument: it is the
single-parameter setting the spatial-aware matching literature was written for.

* Wen et al., "Topology-Preserving Image Segmentation with Spatial-Aware
  Persistent Feature Matching" (arXiv:2412.02076) -- the SATLoss, which weights
  the diagram distance by a normalized spatial distance between creators.
* Soler et al., "Lifted Wasserstein Matcher for Fast and Robust Topology
  Tracking" (arXiv:1808.05870) -- "geometrical lifting" of the Wasserstein
  metric for domain-embedded persistence pairs.

Relation to ``persistence_dist``
--------------------------------
The Alpha complex, the single lower-star reduction reused across degrees, the
essential-bars-capped diagram convention, the reference min-max normalization,
the L1 ground metric and the "detach the combinatorics, keep the geometry"
differentiability are all shared with :mod:`obsolete.persistence_dist`. The
spatial term in the matching cost is the *only* difference, which is what makes
``lambda_spatial=0.0`` an exact ablation control (see below).

The L1 ground metric -- ``|db| + |dd|`` with diagonal cost equal to the bar
length, rather than L2's ``sqrt(db^2 + dd^2)`` with diagonal ``|d - b|/sqrt(2)``
-- aligns the self term with the fibered mutual term, which has always been L1, so
the two halves of the topological objective weigh a birth difference against a
death difference the same way. As noted under "Choosing ``spatial_mode``" below,
it is also what makes ``additive`` *exactly* Soler's geometric lifting rather than
an approximation of it. ``persistence_dist`` used L2 until it was aligned with
this module; numbers from runs predating that change are on a different scale.

Value normalization
-------------------
Each field is min-max normalized against its **reference** before the filtration
-- ``(x - min(x_ref)) / (max(x_ref) - min(x_ref))``, the same affine map applied to
both sides -- which is exactly what the fibered backends do before fibering, and
what ``persistence_dist`` was aligned to do as well.

The point is what the spatial term is weighed *against*. The creator separation is
already normalized to ~[0, 1] by the domain diagonal, so without this the diagram
costs it competes with carried the data's units: rescale the inputs and a fixed
``lambda_spatial`` silently changed meaning, and the channel mean was dominated by
whichever channel happened to have the widest range. Normalizing removes both
defects -- the term now depends on the *shape* of the fields, not their units.

What it does **not** do is equalize the two terms' response to a given lambda, and
they should still be tuned separately. Measured on the 128x128 data with the
default fan settings, the mean matched bar cost is ~0.007 here against ~0.016 for
the fibered term, so the same additive lambda perturbs this term roughly 2-3x more
strongly (before normalizing it was ~2x less strongly -- the imbalance moved, it
did not vanish). The residue is intrinsic to the fibered construction rather than
to normalization: its line reduction divides by direction cosines that run down to
~0.19 over the monotone fan, inflating its barcode scale above unit range by a
line-dependent factor. Treat ``satloss_lambda_self`` and ``satloss_lambda_mutual``
as related but not interchangeable; the summary statistics are also skew-sensitive
(the medians differ by considerably more than the means), so calibrate by sweeping
rather than by transferring a number.

Two consequences worth knowing:

    - Because the map is monotone and affine with a positive scale, it leaves the
      persistence *generators* untouched: only the birth/death coordinates move.
      Under ``spatial_mode="multiplicative"`` (and at ``lambda_spatial=0.0``)
      every cost in the matching scales by the same ``1/span``, so the optimal
      assignment is unchanged and the distance is exactly the un-normalized one
      divided by that field's reference range. Under ``"additive"`` the diagram
      costs rescale while the spatial term does not -- which is the whole point.
    - It makes the distance invariant to any positive per-channel affine rescaling
      of the data, so ``use_denorm`` no longer changes this term (nor the fibered
      one, which has always normalized). Channels are also placed on a common
      scale before the channel mean, so a wide-range channel no longer dominates
      the reduction by virtue of its units.

The consequence to keep in mind: at ``lambda_spatial=0.0`` under
``spatial_mode="multiplicative"`` the spatial term switches off exactly and this
reduces to ``persistence_dist`` bitwise, which is therefore the ablation control.
That holds only because ``persistence_dist`` shares this module's L1 ground metric
and reference normalization; it used to use L2 on un-normalized values, so a loss
weight tuned against that older self term will need retuning.

Choosing ``spatial_mode``
-------------------------
The single-parameter setting makes the difference between the two modes sharp, so
it is worth stating here rather than only in
:func:`coherence_common._plan_spatial_matching`. Reflecting a field across a
mirror-symmetric point cloud leaves its persistence diagram *exactly* unchanged
while moving every creator across the domain -- the ambiguous matching problem in
its purest form. On that input:

    - ``spatial_mode="multiplicative"`` returns 0 for every ``lambda_spatial``.
      It scales the bar-to-bar cost, and that cost is already 0. It still helps in
      the ordinary regime, where it reshapes which bars are matched and therefore
      which reference bar each generated bar is pulled toward, but it cannot
      penalize a perfectly reproduced feature in the wrong place.
    - ``spatial_mode="additive"`` grows with ``lambda_spatial`` as intended.

So ``multiplicative`` is the faithful SATLoss reading and the right default for
comparability with ``fibered_satloss``; ``additive`` is the mode to use when the
ambiguity being targeted is positional rather than metric.

Under the L1 ground metric ``additive`` is exactly Soler's geometric lifting: the
creator separation is measured in L1 too, so the total cost is
``|db| + |dd| + lambda*(|dx| + |dy| + ...)`` -- the ground metric of the diagram
lifted by scaled domain coordinates. (Under the L2 metric this module used to
carry, it was only the partial lift ``sqrt(db^2 + dd^2) + lambda*||dx||_2`` rather
than ``sqrt(db^2 + dd^2 + lambda^2*||dx||^2)``.)
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch

from coherence_common import (
    _base_simplices,
    _lower_star_generators,
    _persistence_satloss_engine,
    compute_adjacency_matrix,
)


def differentiable_persistence_satloss_distances(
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
    this function only pins the filtration to the Alpha complex of the point
    cloud, which is the sole difference from :mod:`persistence_satloss_cubical`.

    Essential bars are included under a shared cap, so the creator positions are
    requested for them too and stay row-aligned with the diagram tensor. An
    essential bar's creator is the vertex it was born at -- the field's global
    minimum in H0 -- so the spatial term also penalizes putting that extremum in
    the wrong place.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        dims: Homological degrees to evaluate (e.g. ``(0, 1)``).
        order: Wasserstein order.
        lambda_spatial: Strength of the creator-separation term. 0.0 switches the
            spatial term off exactly, reproducing ``persistence_dist`` bitwise
            (see the module docstring).
        spatial_mode: ``"multiplicative"`` (SATLoss-style) or ``"additive"``
            (geometric lifting).

    Returns:
        Dict ``{degree: (C,) tensor}``; each tensor is differentiable, with one
        distance per field.
    """
    base = _base_simplices(torch.squeeze(coords))
    return _persistence_satloss_engine(
        x_gen, x_ref, coords, dims, float(order), lambda_spatial, spatial_mode,
        reduce_fn=lambda values, d: _lower_star_generators(values, base, d),
    )


def differentiable_persistence_satloss_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dim: int = 0,
    order: float = 1.0,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """Single-degree wrapper around :func:`differentiable_persistence_satloss_distances`.

    When several degrees are needed at once (e.g. H0 and H1) call that helper
    directly to share the lower-star reduction instead of invoking this per degree.

    Args:
        x_gen: Generated field values, shape (N, C).
        x_ref: Reference field values, shape (N, C).
        coords: Point coordinates, shape (N, D).
        dim: Homological degree (0 = connected components).
        order: Wasserstein order.
        lambda_spatial: Strength of the creator-separation term. 0.0 switches the
            spatial term off exactly, reproducing ``persistence_dist`` bitwise
            (see the module docstring).
        spatial_mode: ``"multiplicative"`` (SATLoss-style) or ``"additive"``
            (geometric lifting).

    Returns:
        Tensor of shape (C,) with one differentiable distance per field.
    """
    return differentiable_persistence_satloss_distances(
        x_gen, x_ref, coords, (int(dim),), order=order,
        lambda_spatial=lambda_spatial, spatial_mode=spatial_mode,
    )[int(dim)]


def compute_persistence_satloss_distance(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """
    Spatially-aware per-field persistence distance (degree 0, order 1).

    Thin wrapper around :func:`differentiable_persistence_satloss_distance` fixing
    the degree-0 / order-1 convention used by the persistence coherence
    diagnostics, mirroring :func:`persistence_dist.compute_persistence_distance`.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).
        lambda_spatial (float): Strength of the creator-separation term.
        spatial_mode (str): ``"multiplicative"`` or ``"additive"``.
    Returns:
        torch.Tensor: The per-field persistence distance, shape (C,).
    """
    return differentiable_persistence_satloss_distance(
        x_gen, x_ref, coords, dim=0, order=1.0,
        lambda_spatial=lambda_spatial, spatial_mode=spatial_mode,
    )


def compute_persistence_satloss_coherence(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> Dict[str, torch.Tensor]:
    """
    Spatially-aware single-parameter persistence coherence between generated and reference fields.

    Key layout deliberately matches
    :func:`persistence_dist.compute_persistence_coherence` so the two drive the
    same evaluation plots and can be compared directly, with one extra entry
    recording the spatial strength.

    Args:
        x_gen (torch.Tensor): The generated field values, shape (N, C).
        x_ref (torch.Tensor): The reference field values, shape (N, C).
        coords (torch.Tensor): The coordinates corresponding to the field values, shape (N, D).
        lambda_spatial (float): Strength of the creator-separation term. 0.0
            switches the spatial term off exactly, reproducing
            ``persistence_dist`` bitwise (see the module docstring).
        spatial_mode (str): ``"multiplicative"`` (SATLoss-style) or ``"additive"``
            (geometric lifting).

    Returns:
        Dict[str, torch.Tensor]: per-channel sublevel/superlevel persistence
        distances, their means, the adjacency matrix, and the spatial strength.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)

    # Adjacency matrix for the point cloud (used for blob visualizations).
    adjacency_matrix = compute_adjacency_matrix(coords)  # Shape: (N, N)

    persistence_distance_sublevel = compute_persistence_satloss_distance(
        x_gen, x_ref, coords, lambda_spatial, spatial_mode
    )  # Shape: (C,)
    persistence_distance_superlevel = compute_persistence_satloss_distance(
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

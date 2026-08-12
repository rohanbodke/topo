"""Differentiable direct coherence losses for PointCloudFFM post-training.

The three terms mirror the global distributional diagnostics in
``coherence_dist.py`` but keep tensors attached to autograd:

``self``
    Per-channel marginal empirical 1-D W2^2.
``mutual``
    Pairwise two-field 2-D sliced-Wasserstein, averaged over channel pairs.
``cross``
    Joint all-field fixed-bank top-k sliced-Wasserstein.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from coherence_dist import (
    fixed_bank_topk_swd,
    pairwise_2d_swd_matrix,
    per_channel_w2,
)
from fibered_satloss import _fibered_satloss_matrices
from fibered_satloss_cubical import _fibered_satloss_matrices as _fibered_satloss_matrices_cubical
from persistence_satloss import differentiable_persistence_satloss_distances
from persistence_satloss_cubical import differentiable_persistence_satloss_cubical_distances
from obs_consistency import (
    apply_endpoint_observation_consistency,
    build_pointwise_observation_maps,
    build_smooth_observation_maps,
    normalize_obs_consistency_mode,
    scatter_observed_values,
)


@dataclass
class DirectCoherenceConfig:
    """Configuration for differentiable direct global coherence.

    ``self_weight`` multiplies the per-channel marginal 1-D W2^2 term.
    ``mutual_weight`` multiplies the pairwise two-field 2-D sliced-Wasserstein
    term, averaged over all upper-triangular channel pairs.
    ``cross_weight`` multiplies the joint all-field fixed-bank top-k
    sliced-Wasserstein term.

    ``channel_weights`` optionally reweights the self/marginal term by channel.
    ``use_denorm`` evaluates coherence in physical units using supplied
    ``mean`` and ``std``; otherwise normalized model space is used.
    """

    enabled: bool = False

    self_weight: float = 1.0
    mutual_weight: float = 0.0
    cross_weight: float = 1.0

    channel_weights: Optional[Sequence[float]] = None

    cross_num_directions: int = 32
    cross_top_frac: float = 0.10
    cross_seed: int = 1234
    cross_include_axes: bool = True
    cross_qmc: bool = True

    mutual_num_directions: int = 16
    mutual_seed: int = 1234

    use_denorm: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _zero_like_scalar(x: torch.Tensor) -> torch.Tensor:
    return x.sum() * 0.0


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains NaN or Inf values.")


class DirectGlobalCoherenceLoss(nn.Module):
    """Differentiable direct coherence objective for generated clean fields."""

    def __init__(self, cfg: DirectCoherenceConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def _maybe_denormalize(
        self,
        x_gen: torch.Tensor,
        x_ref: torch.Tensor,
        mean: Optional[torch.Tensor],
        std: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.use_denorm:
            return x_gen, x_ref
        if mean is None or std is None:
            raise ValueError("mean and std are required when DirectCoherenceConfig.use_denorm=True.")
        mean = mean.to(device=x_gen.device, dtype=x_gen.dtype).view(1, 1, -1)
        std = std.to(device=x_gen.device, dtype=x_gen.dtype).view(1, 1, -1)
        _require_finite("mean", mean)
        _require_finite("std", std)
        return x_gen * std + mean, x_ref * std + mean

    def forward(
        self,
        x_gen: torch.Tensor,
        x_ref: torch.Tensor,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x_gen.ndim != 3 or x_ref.ndim != 3:
            raise ValueError(
                f"DirectGlobalCoherenceLoss expects [B, N, C], got {tuple(x_gen.shape)} and {tuple(x_ref.shape)}"
            )
        if x_gen.shape != x_ref.shape:
            raise ValueError(f"Shape mismatch: {tuple(x_gen.shape)} vs {tuple(x_ref.shape)}")
        _require_finite("x_gen", x_gen)
        _require_finite("x_ref", x_ref)

        x_gen, x_ref = self._maybe_denormalize(x_gen, x_ref, mean, std)
        cfg = self.cfg
        bsz, _, n_channels = x_gen.shape
        base_zero = _zero_like_scalar(x_gen)

        self_loss = base_zero
        if float(cfg.self_weight) != 0.0:
            values = []
            for b in range(bsz):
                per_ch = per_channel_w2(x_gen[b], x_ref[b])
                if cfg.channel_weights is not None:
                    weights = torch.as_tensor(cfg.channel_weights, device=x_gen.device, dtype=x_gen.dtype)
                    if weights.numel() != n_channels:
                        raise ValueError(
                            f"channel_weights length {weights.numel()} does not match channel count {n_channels}."
                        )
                    if torch.any(weights < 0):
                        raise ValueError("channel_weights must be non-negative.")
                    denom = weights.sum().clamp_min(torch.finfo(x_gen.dtype).eps)
                    values.append((per_ch * weights).sum() / denom)
                else:
                    values.append(per_ch.mean())
            self_loss = torch.stack(values).mean()
            _require_finite("self_loss", self_loss)

        mutual_loss = base_zero
        if float(cfg.mutual_weight) != 0.0:
            if n_channels < 2:
                mutual_loss = base_zero
            else:
                values = []
                tri_i, tri_j = torch.triu_indices(n_channels, n_channels, offset=1, device=x_gen.device)
                for b in range(bsz):
                    mat = pairwise_2d_swd_matrix(
                        x_gen=x_gen[b],
                        x_ref=x_ref[b],
                        n_proj=int(cfg.mutual_num_directions),
                        seed=int(cfg.mutual_seed),
                    )
                    values.append(mat[tri_i, tri_j].mean())
                mutual_loss = torch.stack(values).mean()
            _require_finite("mutual_loss", mutual_loss)

        cross_loss = base_zero
        if float(cfg.cross_weight) != 0.0:
            values = []
            for b in range(bsz):
                result = fixed_bank_topk_swd(
                    x_gen=x_gen[b],
                    x_ref=x_ref[b],
                    num_directions=int(cfg.cross_num_directions),
                    top_frac=float(cfg.cross_top_frac),
                    seed=int(cfg.cross_seed),
                    include_axes=bool(cfg.cross_include_axes),
                    exclude_axes_from_score=False,
                    qmc=bool(cfg.cross_qmc),
                )
                values.append(result["score"])
            cross_loss = torch.stack(values).mean()
            _require_finite("cross_loss", cross_loss)

        total = (
            float(cfg.self_weight) * self_loss
            + float(cfg.mutual_weight) * mutual_loss
            + float(cfg.cross_weight) * cross_loss
        )
        _require_finite("total_loss", total)
        components = {
            "self_loss": self_loss,
            "mutual_loss": mutual_loss,
            "cross_loss": cross_loss,
            "total_loss": total,
        }
        return total, components


@dataclass
class TopologicalLossConfig:
    """Configuration for the differentiable topological coherence objective.

    Mirrors :class:`DirectCoherenceConfig` but for the topological terms. Both the
    ``self`` (persistence) and ``mutual`` (fibered) terms are evaluated for
    homological degree 0 (connected components) and degree 1 (loops), each with its
    own weight:

    ``self_weight_deg0`` / ``self_weight_deg1`` multiply the per-field
    single-parameter persistence-diagram Wasserstein distance (the
    ``persistence_satloss`` term) in degrees 0 and 1.
    ``mutual_weight_deg0`` / ``mutual_weight_deg1`` multiply the pairwise
    fibered-barcode matching distance, averaged over all field pairs (the
    ``fibered_satloss`` term) in degrees 0 and 1.

    ``channel_weights`` optionally reweights the per-field ``self`` term.
    ``include_superlevel`` averages the sublevel and superlevel (negated-field)
    filtrations for every term, matching the evaluation diagnostics.
    ``use_denorm`` evaluates topology in physical units using supplied ``mean`` and
    ``std``; otherwise normalized model space is used.

    ``filtration_complex`` selects the complex both terms are built on:

    - ``"alpha"`` (default): the Alpha complex of the point cloud
      (``persistence_satloss`` / ``fibered_satloss``), which works for any geometry.
    - ``"cubical"``: the cubical complex of the regular grid
      (``persistence_satloss_cubical`` / ``fibered_satloss_cubical``). Requires
      gridded ``coords``; it is the canonical choice there -- on a regular grid the
      Delaunay triangulation behind the Alpha complex splits every square along an
      arbitrarily tie-broken diagonal -- and is roughly 3x faster for the mutual
      term and ~9x for the self term at 128x128.

    The setting deliberately covers both terms at once: a run that measured its
    ``self`` topology on one complex and its ``mutual`` topology on another would
    not be interpretable.

    ``fibered_line_sampling`` selects which slice lines the mutual term is fibered
    along, with ``fibered_num_directions`` setting how many either way:

    - ``"fan"`` (default): the fixed, evenly-spaced fan. Every step matches
      barcodes along the *same* lines, so the mutual term is a deterministic
      function of the fields -- directly comparable to the evaluation diagnostics,
      which always use the fan.
    - ``"random"``: ``fibered_num_directions`` fibers drawn uniformly at random
      from the monotone family, independently per field pair and re-drawn on every
      call. This is an unbiased stochastic estimate of the same sliced matching
      distance: over training the model sees the whole family of slice directions
      instead of a fixed grid of it, at the cost of a noisier per-step gradient.
      ``fibered_line_seed`` seeds the draw so a run stays reproducible.

    ``satloss_lambda_self`` / ``satloss_lambda_mutual`` set the strength of the
    spatially-aware ("SATLoss") term in each objective, and ``satloss_mode`` how it
    enters the matching cost. Both terms are computed by the ``*_satloss``
    backends, which weight each bar-to-bar matching cost by the domain separation
    of the two bars' **creators** (their birth vertices), so reproducing a feature
    with the right persistence in the wrong place stops being free. See
    :mod:`persistence_satloss` and :mod:`fibered_satloss` for the motivation (the
    *ambiguous matching problem*) and the literature.

    The two lambdas are separate because the terms are on different scales and
    catch different failures: the self term is per field (a basin in the wrong
    place), the mutual term is per field pair (manufactured cross-field structure,
    e.g. an annulus in the weakly-constrained field placed to line up with the
    well-constrained one). Both default to ``0.0``, which under the default
    ``satloss_mode="multiplicative"`` makes the spatial weight the constant 1, so
    the spatial term switches off *exactly* -- bitwise, in both value and gradient
    -- and 0.0 is both the safe default and the ablation control for a lambda
    sweep.

    That ablation baseline is the plain **L1-ground-metric** objective, and each
    half of it is one of the plain coherence modes exactly: ``fibered_dist`` for
    the mutual term, ``persistence_dist`` for the self term. Both halves are
    measured on the same ground metric and the same value scale -- the self term
    was aligned to L1 on reference-normalized values for that reason. See the
    :mod:`persistence_satloss` module docstring.

    ``satloss_mode`` is shared by the two terms:

    - ``"multiplicative"`` (default): scales the bar-to-bar cost by
      ``1 + lambda * s``, the SATLoss reading. It reshapes *which* bars get
      matched, but vanishes wherever the diagram cost already does, so it cannot by
      itself penalize a perfectly reproduced feature in the wrong place.
    - ``"additive"``: adds ``lambda * s`` instead, so it stays nonzero there. Both
      terms use the L1 ground metric, under which this is exactly Soler's
      geometric lifting (see the ``persistence_satloss`` module docstring).

    ``s`` is the creator separation divided by the domain's bounding-box diagonal,
    so it is ~[0, 1] and the lambdas are dataset-independent.
    """

    enabled: bool = False

    self_weight_deg0: float = 1.0
    self_weight_deg1: float = 1.0
    mutual_weight_deg0: float = 1.0
    mutual_weight_deg1: float = 1.0

    channel_weights: Optional[Sequence[float]] = None

    include_superlevel: bool = True

    persistence_order: float = 1.0

    fibered_num_directions: int = 16
    fibered_line_sampling: str = "fan"
    fibered_line_seed: Optional[int] = None

    satloss_lambda_self: float = 0.0
    satloss_lambda_mutual: float = 0.0
    satloss_mode: str = "multiplicative"

    use_denorm: bool = False

    filtration_complex: str = "alpha"

    def to_dict(self) -> dict:
        return asdict(self)


# Backends for the two topological terms, keyed by TopologicalLossConfig.filtration_complex.
# The two entries are signature-compatible, so selecting one is a pure swap: the
# ``*_cubical`` distances build the same filtration on the cubical complex of a
# regular grid instead of the Alpha complex of the point cloud.
#
# Both entries are the spatially-aware ``*_satloss`` backends. At
# ``lambda_spatial=0.0`` under ``spatial_mode="multiplicative"`` the spatial weight
# is the constant 1, so the spatial term drops out of the cost matrices, the
# Hungarian assignments, the distances and the gradients bitwise; there is
# therefore no separate non-spatial code path to select.
#
# What 0.0 leaves is the plain **L1** objective: ``fibered_dist`` exactly for the
# mutual term, ``persistence_dist`` exactly for the self term. Both are L1 on
# reference-normalized values, so the two halves of the objective share a ground
# metric and a value scale (see the :mod:`persistence_satloss` module docstring).
# Those plain modules stay in the tree under ``src/obsolete/``, registered as the
# evaluation-side ``persistence_dist`` / ``fibered_dist`` coherence modes.
_TOPOLOGICAL_BACKENDS = {
    "alpha": (differentiable_persistence_satloss_distances, _fibered_satloss_matrices),
    "cubical": (
        differentiable_persistence_satloss_cubical_distances,
        _fibered_satloss_matrices_cubical,
    ),
}

# How the spatial term enters the matching cost, keyed by
# TopologicalLossConfig.satloss_mode. Validated at construction so a typo fails at
# startup rather than deep inside the first Hungarian solve.
_SATLOSS_MODES = ("multiplicative", "additive")

# How the mutual term picks its slice lines, keyed by
# TopologicalLossConfig.fibered_line_sampling: the fixed evenly-spaced fan, or
# fibered_num_directions fibers drawn uniformly at random on every call.
_FIBERED_LINE_SAMPLINGS = ("fan", "random")


def _offdiag_mean_scalar(mat: torch.Tensor) -> torch.Tensor:
    """Mean over the off-diagonal entries of a square [C, C] matrix.

    The diagonal holds degenerate self-pairs (always zero for the fibered
    matching matrix), so only the ``C * (C - 1)`` genuine pairs are averaged.
    """
    c = int(mat.shape[0])
    denom = max(c * (c - 1), 1)
    return (mat.sum() - torch.diagonal(mat).sum()) / denom


class TopologicalLoss(nn.Module):
    """Differentiable topological coherence objective for generated clean fields.

    Structurally parallel to :class:`DirectGlobalCoherenceLoss` but built from the
    autograd-differentiable spatially-aware topological distances in
    ``persistence_satloss`` and ``fibered_satloss``:

    ``self``
        Per-field single-parameter persistence-diagram Wasserstein distance
        (:func:`differentiable_persistence_satloss_distances`), in degrees 0 and 1.
    ``mutual``
        Pairwise fibered-barcode matching distance, averaged over field pairs
        (:func:`_fibered_satloss_matrices`), in degrees 0 and 1.

    Both terms depend on the point cloud, so ``forward`` additionally takes the
    ``coords`` of the evaluated points. A flow-matching model can be trained on the
    returned ``total_loss`` (e.g. via :func:`apply_two_objective_update`) exactly as
    with the global distributional coherence loss.

    ``cfg.filtration_complex`` selects which complex both terms are built on
    (Alpha complex of the point cloud, or cubical complex of a regular grid); the
    backends are resolved once at construction so the training loop pays no
    dispatch cost per step.

    ``cfg.fibered_line_sampling`` selects the slice lines of the mutual term:
    the fixed evenly-spaced fan, or ``cfg.fibered_num_directions`` fibers drawn
    at random on every call from the generator seeded here.

    ``cfg.satloss_lambda_self`` / ``cfg.satloss_lambda_mutual`` set how strongly
    each term penalizes matching bars whose creators are far apart in the domain.
    Leaving both at their ``0.0`` default drops the spatial term bitwise, leaving
    the plain non-spatial L1 objective (``fibered_dist`` for the mutual term,
    ``persistence_dist`` for the self term).
    """

    def __init__(self, cfg: TopologicalLossConfig) -> None:
        super().__init__()
        complex_kind = str(getattr(cfg, "filtration_complex", "alpha")).lower()
        if complex_kind not in _TOPOLOGICAL_BACKENDS:
            raise ValueError(
                f"Unknown filtration_complex '{cfg.filtration_complex}'. "
                f"Available: {sorted(_TOPOLOGICAL_BACKENDS)}."
            )
        line_sampling = str(getattr(cfg, "fibered_line_sampling", "fan")).lower()
        if line_sampling not in _FIBERED_LINE_SAMPLINGS:
            raise ValueError(
                f"Unknown fibered_line_sampling '{cfg.fibered_line_sampling}'. "
                f"Available: {sorted(_FIBERED_LINE_SAMPLINGS)}."
            )
        satloss_mode = str(getattr(cfg, "satloss_mode", "multiplicative")).lower()
        if satloss_mode not in _SATLOSS_MODES:
            raise ValueError(
                f"Unknown satloss_mode '{cfg.satloss_mode}'. "
                f"Available: {sorted(_SATLOSS_MODES)}."
            )
        # A negative lambda would let the multiplicative weight turn the matching
        # cost negative, which makes the assignment meaningless rather than merely
        # badly tuned; reject it here instead of returning a nonsense distance.
        for name in ("satloss_lambda_self", "satloss_lambda_mutual"):
            if float(getattr(cfg, name, 0.0)) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(cfg, name)}.")
        self.cfg = cfg
        self._satloss_mode = satloss_mode
        self._persistence_distances, self._fibered_matrices = _TOPOLOGICAL_BACKENDS[complex_kind]
        # One generator for the whole run: the fibers are re-drawn from it on every
        # call, so the sequence of line sets is reproducible from the seed alone.
        # None keeps the fixed fan (see coherence_common._fibered_line_fan).
        seed = getattr(cfg, "fibered_line_seed", None)
        self._line_rng = (
            np.random.default_rng(None if seed is None else int(seed))
            if line_sampling == "random"
            else None
        )

    def _maybe_denormalize(
        self,
        x_gen: torch.Tensor,
        x_ref: torch.Tensor,
        mean: Optional[torch.Tensor],
        std: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.use_denorm:
            return x_gen, x_ref
        if mean is None or std is None:
            raise ValueError("mean and std are required when TopologicalLossConfig.use_denorm=True.")
        mean = mean.to(device=x_gen.device, dtype=x_gen.dtype).view(1, 1, -1)
        std = std.to(device=x_gen.device, dtype=x_gen.dtype).view(1, 1, -1)
        _require_finite("mean", mean)
        _require_finite("std", std)
        return x_gen * std + mean, x_ref * std + mean

    def _reduce_channels(self, per_ch: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        n_channels = per_ch.shape[0]
        if cfg.channel_weights is not None:
            weights = torch.as_tensor(cfg.channel_weights, device=per_ch.device, dtype=per_ch.dtype)
            if weights.numel() != n_channels:
                raise ValueError(
                    f"channel_weights length {weights.numel()} does not match channel count {n_channels}."
                )
            if torch.any(weights < 0):
                raise ValueError("channel_weights must be non-negative.")
            denom = weights.sum().clamp_min(torch.finfo(per_ch.dtype).eps)
            return (per_ch * weights).sum() / denom
        return per_ch.mean()

    def _self_terms(
        self, x_gen_b: torch.Tensor, x_ref_b: torch.Tensor, coords_b: torch.Tensor, dims: Sequence[int]
    ) -> dict[int, torch.Tensor]:
        """Channel-reduced persistence distance per requested degree.

        Both degrees share a single lower-star reduction per field (see
        :func:`differentiable_persistence_satloss_distances`), so requesting
        ``(0, 1)`` is roughly the cost of one degree rather than two.
        """
        cfg = self.cfg
        dims = tuple(int(d) for d in dims)
        spatial = dict(
            lambda_spatial=float(cfg.satloss_lambda_self),
            spatial_mode=self._satloss_mode,
        )
        per_ch = self._persistence_distances(
            x_gen_b, x_ref_b, coords_b, dims, order=float(cfg.persistence_order), **spatial
        )
        if cfg.include_superlevel:
            per_ch_sup = self._persistence_distances(
                -x_gen_b, -x_ref_b, coords_b, dims, order=float(cfg.persistence_order), **spatial
            )
            per_ch = {d: 0.5 * (per_ch[d] + per_ch_sup[d]) for d in dims}
        return {d: self._reduce_channels(per_ch[d]) for d in dims}

    def _mutual_terms(
        self, x_gen_b: torch.Tensor, x_ref_b: torch.Tensor, coords_b: torch.Tensor, degrees: Sequence[int]
    ) -> dict[int, torch.Tensor]:
        """Off-diagonal-mean fibered matching distance per requested degree.

        Both degrees share a single lower-star reduction per slice line (see
        :func:`_fibered_satloss_matrices`), so requesting ``(0, 1)`` is roughly the
        cost of one degree rather than two. With random line sampling the sublevel
        and superlevel passes draw their own fibers, exactly as separate batch items
        do -- both are unbiased for their own term, and the average over the batch
        and over training is what the objective actually sees.
        """
        cfg = self.cfg
        degrees = tuple(int(d) for d in degrees)
        spatial = dict(
            lambda_spatial=float(cfg.satloss_lambda_mutual),
            spatial_mode=self._satloss_mode,
        )
        sub = self._fibered_matrices(
            x_gen_b, x_ref_b, coords_b, int(cfg.fibered_num_directions), degrees,
            superlevel=False, rng=self._line_rng, **spatial,
        )
        values = {d: _offdiag_mean_scalar(sub[d]) for d in degrees}
        if cfg.include_superlevel:
            sup = self._fibered_matrices(
                x_gen_b, x_ref_b, coords_b, int(cfg.fibered_num_directions), degrees,
                superlevel=True, rng=self._line_rng, **spatial,
            )
            values = {d: 0.5 * (values[d] + _offdiag_mean_scalar(sup[d])) for d in degrees}
        return values

    def forward(
        self,
        x_gen: torch.Tensor,
        x_ref: torch.Tensor,
        coords: torch.Tensor,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x_gen.ndim != 3 or x_ref.ndim != 3:
            raise ValueError(
                f"TopologicalLoss expects [B, N, C], got {tuple(x_gen.shape)} and {tuple(x_ref.shape)}"
            )
        if x_gen.shape != x_ref.shape:
            raise ValueError(f"Shape mismatch: {tuple(x_gen.shape)} vs {tuple(x_ref.shape)}")
        if coords.ndim not in (2, 3):
            raise ValueError(f"coords must be [N, D] or [B, N, D], got {tuple(coords.shape)}")
        if coords.ndim == 3 and coords.shape[0] != x_gen.shape[0]:
            raise ValueError(
                f"coords batch {coords.shape[0]} does not match field batch {x_gen.shape[0]}."
            )
        if coords.shape[-2] != x_gen.shape[1]:
            raise ValueError(
                f"coords point count {coords.shape[-2]} does not match field point count {x_gen.shape[1]}."
            )
        _require_finite("x_gen", x_gen)
        _require_finite("x_ref", x_ref)

        x_gen, x_ref = self._maybe_denormalize(x_gen, x_ref, mean, std)
        cfg = self.cfg
        bsz, _, n_channels = x_gen.shape
        base_zero = _zero_like_scalar(x_gen)

        def _coords_b(b: int) -> torch.Tensor:
            return coords[b] if coords.ndim == 3 else coords

        self_loss_deg0 = base_zero
        self_loss_deg1 = base_zero
        self_degrees = [
            d for d, w in ((0, cfg.self_weight_deg0), (1, cfg.self_weight_deg1)) if float(w) != 0.0
        ]
        if self_degrees:
            per_batch = {d: [] for d in self_degrees}
            for b in range(bsz):
                terms = self._self_terms(x_gen[b], x_ref[b], _coords_b(b), self_degrees)
                for d in self_degrees:
                    per_batch[d].append(terms[d])
            if 0 in per_batch:
                self_loss_deg0 = torch.stack(per_batch[0]).mean()
                _require_finite("self_loss_deg0", self_loss_deg0)
            if 1 in per_batch:
                self_loss_deg1 = torch.stack(per_batch[1]).mean()
                _require_finite("self_loss_deg1", self_loss_deg1)

        mutual_loss_deg0 = base_zero
        mutual_loss_deg1 = base_zero
        mutual_degrees = [
            d for d, w in ((0, cfg.mutual_weight_deg0), (1, cfg.mutual_weight_deg1)) if float(w) != 0.0
        ]
        if mutual_degrees and n_channels >= 2:
            per_batch = {d: [] for d in mutual_degrees}
            for b in range(bsz):
                terms = self._mutual_terms(x_gen[b], x_ref[b], _coords_b(b), mutual_degrees)
                for d in mutual_degrees:
                    per_batch[d].append(terms[d])
            if 0 in per_batch:
                mutual_loss_deg0 = torch.stack(per_batch[0]).mean()
                _require_finite("mutual_loss_deg0", mutual_loss_deg0)
            if 1 in per_batch:
                mutual_loss_deg1 = torch.stack(per_batch[1]).mean()
                _require_finite("mutual_loss_deg1", mutual_loss_deg1)

        total = (
            float(cfg.self_weight_deg0) * self_loss_deg0
            + float(cfg.self_weight_deg1) * self_loss_deg1
            + float(cfg.mutual_weight_deg0) * mutual_loss_deg0
            + float(cfg.mutual_weight_deg1) * mutual_loss_deg1
        )
        _require_finite("total_loss", total)
        components = {
            "self_loss_deg0": self_loss_deg0,
            "self_loss_deg1": self_loss_deg1,
            "mutual_loss_deg0": mutual_loss_deg0,
            "mutual_loss_deg1": mutual_loss_deg1,
            "total_loss": total,
        }
        return total, components


def sample_coherence_points(
    coords: torch.Tensor,
    fields: torch.Tensor,
    n_points: Optional[int],
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Uniformly subsample empirical field points for coherence evaluation."""
    if coords.ndim != 3 or fields.ndim != 3:
        raise ValueError(f"coords and fields must be [B, N, *], got {tuple(coords.shape)} and {tuple(fields.shape)}")
    if coords.shape[:2] != fields.shape[:2]:
        raise ValueError(f"coords/fields point shape mismatch: {tuple(coords.shape)} vs {tuple(fields.shape)}")
    if n_points is None or int(n_points) >= coords.shape[1]:
        return coords, fields, None

    bsz, n_total, coord_dim = coords.shape
    n_select = max(1, int(n_points))
    indices = []
    for _ in range(bsz):
        indices.append(torch.randperm(n_total, device=coords.device, generator=generator)[:n_select].sort().values)
    idx = torch.stack(indices, dim=0)
    coord_idx = idx.unsqueeze(-1).expand(-1, -1, coord_dim)
    field_idx = idx.unsqueeze(-1).expand(-1, -1, fields.shape[-1])
    return torch.gather(coords, 1, coord_idx), torch.gather(fields, 1, field_idx), idx


def _call_velocity_model(
    ffm_model: nn.Module,
    t: torch.Tensor,
    x_t: torch.Tensor,
    coords: torch.Tensor,
    obs_coords: torch.Tensor,
    obs_values: torch.Tensor,
    obs_mask: torch.Tensor,
    obs_field_ids: torch.Tensor,
    obs_indices: Optional[torch.Tensor],
) -> torch.Tensor:
    kwargs = {
        "t": t,
        "x_t": x_t,
        "coords": coords,
        "obs_coords": obs_coords,
        "obs_values": obs_values,
        "obs_mask": obs_mask,
        "obs_field_ids": obs_field_ids,
    }
    if getattr(ffm_model, "requires_full_grid", False):
        if obs_indices is None:
            raise ValueError("This FFM model requires full-grid obs_indices for velocity calls.")
        kwargs["obs_indices"] = obs_indices
    return ffm_model.model(**kwargs)


def _validate_pointwise_indices(
    coords: torch.Tensor,
    obs_indices: Optional[torch.Tensor],
    mode: str,
) -> None:
    if mode not in ("default_hard", "endpoint"):
        return
    if obs_indices is None:
        raise ValueError(f"obs_consistency_mode={mode!r} requires obs_indices.")
    valid = obs_indices >= 0
    if torch.any(valid & (obs_indices >= coords.shape[1])):
        raise ValueError(
            f"obs_consistency_mode={mode!r} requires obs_indices valid for the rollout coordinate set. "
            "Use endpoint_smooth for point-subset coherence rollouts."
        )


def differentiable_rf_rollout(
    ffm_model: nn.Module,
    coords: torch.Tensor,
    obs_coords: torch.Tensor,
    obs_values: torch.Tensor,
    obs_mask: torch.Tensor,
    obs_field_ids: torch.Tensor,
    obs_indices: Optional[torch.Tensor],
    n_steps: int = 2,
    ode_solver: str = "euler",
    obs_consistency_mode: str = "endpoint_smooth",
    obs_consistency_strength: float = 1.0,
    obs_consistency_sigma: float = 0.05,
    obs_consistency_schedule_power: float = 2.0,
    obs_consistency_final_clamp: bool = True,
) -> torch.Tensor:
    """Differentiable terminal rollout for direct coherence training."""
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if ode_solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported ode_solver={ode_solver!r}; expected 'euler' or 'heun'.")
    if getattr(ffm_model, "requires_full_grid", False):
        if obs_indices is None:
            raise ValueError("Full-grid FFM rollouts require obs_indices.")
        if coords.shape[1] != int(getattr(ffm_model.model, "Num_x", 0)) * int(getattr(ffm_model.model, "Num_y", 0)):
            raise ValueError("Full-grid FFM rollouts require full-grid coordinates.")

    mode = normalize_obs_consistency_mode(obs_consistency_mode)
    _validate_pointwise_indices(coords, obs_indices, mode)

    bsz = coords.shape[0]
    x = ffm_model.sample_source(coords)
    value_map = None
    mask_map = None
    if mode == "endpoint":
        value_map, mask_map = build_pointwise_observation_maps(
            coords=coords,
            obs_values=obs_values,
            obs_mask=obs_mask,
            obs_indices=obs_indices,
            obs_field_ids=obs_field_ids,
            n_fields=ffm_model.model.n_fields,
        )
    elif mode == "endpoint_smooth":
        value_map, mask_map = build_smooth_observation_maps(
            coords=coords,
            obs_coords=obs_coords,
            obs_values=obs_values,
            obs_mask=obs_mask,
            obs_field_ids=obs_field_ids,
            n_fields=ffm_model.model.n_fields,
            sigma=float(obs_consistency_sigma),
        )

    ts = torch.linspace(0.0, 1.0, int(n_steps) + 1, device=coords.device, dtype=coords.dtype)
    for i in range(int(n_steps)):
        t0 = ts[i].expand(bsz)
        dt = ts[i + 1] - ts[i]
        v0 = _call_velocity_model(
            ffm_model, t0, x, coords, obs_coords, obs_values, obs_mask, obs_field_ids, obs_indices
        )
        if mode in ("endpoint", "endpoint_smooth"):
            v0 = apply_endpoint_observation_consistency(
                x_t=x,
                v=v0,
                t=t0,
                value_map=value_map,
                mask_map=mask_map,
                strength=obs_consistency_strength,
                schedule_power=obs_consistency_schedule_power,
            )

        if ode_solver == "heun":
            x_euler = x + dt * v0
            t1 = ts[i + 1].expand(bsz)
            v1 = _call_velocity_model(
                ffm_model, t1, x_euler, coords, obs_coords, obs_values, obs_mask, obs_field_ids, obs_indices
            )
            if mode in ("endpoint", "endpoint_smooth") and float(ts[i + 1].item()) < 1.0:
                v1 = apply_endpoint_observation_consistency(
                    x_t=x_euler,
                    v=v1,
                    t=t1,
                    value_map=value_map,
                    mask_map=mask_map,
                    strength=obs_consistency_strength,
                    schedule_power=obs_consistency_schedule_power,
                )
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x + dt * v0

        if mode == "default_hard":
            x = scatter_observed_values(x, obs_values, obs_mask, obs_indices, obs_field_ids, strength=1.0)

    if obs_consistency_final_clamp and mode != "none" and obs_indices is not None:
        valid = obs_indices >= 0
        indices_fit_current_coords = not torch.any(valid & (obs_indices >= coords.shape[1]))
        if indices_fit_current_coords:
            x = scatter_observed_values(x, obs_values, obs_mask, obs_indices, obs_field_ids, strength=1.0)
    return x


def _gradient_vector_from_model(model: nn.Module) -> torch.Tensor:
    pieces = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            pieces.append(torch.zeros_like(param).reshape(-1))
        else:
            pieces.append(param.grad.reshape(-1))
    if not pieces:
        raise RuntimeError("No trainable parameters found for gradient diagnostics.")
    return torch.cat(pieces)


def _weighted_sum_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loss: torch.Tensor,
    coherence_loss: torch.Tensor,
    data_weight: float,
    coherence_weight: float,
    grad_clip_norm: Optional[float],
) -> dict:
    # Two backward passes on the *disjoint* data and coherence graphs rather than
    # one on their sum. The data and coherence losses come from separate forward
    # passes (RF training loss vs. differentiable rollout), so each graph is
    # traversed exactly once either way -- the total backward compute is the same
    # as a single ``(w_d*L_d + w_c*L_c).backward()``. The split just lets us read
    # off the individual gradient norms (and their cosine) for the balance
    # diagnostics, at the cost of two extra flat-vector gathers.
    optimizer.zero_grad(set_to_none=True)
    (float(data_weight) * data_loss).backward()
    g_data = _gradient_vector_from_model(model)  # data_weight * dL_data (fresh tensor)
    data_norm = torch.linalg.vector_norm(g_data.detach())

    # Accumulate (no zero_grad): .grad becomes the exact weighted-sum gradient
    # w_d*dL_data + w_c*dL_coh, which is what we then apply.
    (float(coherence_weight) * coherence_loss).backward()
    g_total = _gradient_vector_from_model(model)
    if not torch.isfinite(g_total).all():
        raise FloatingPointError("Weighted-sum gradient contains NaN or Inf values.")
    g_coh = g_total - g_data
    coherence_norm = torch.linalg.vector_norm(g_coh.detach())

    denom = (data_norm * coherence_norm).clamp_min(1e-12)
    cosine = torch.dot(g_data.detach().reshape(-1), g_coh.detach().reshape(-1)) / denom
    combined_norm = torch.linalg.vector_norm(g_total.detach())

    if grad_clip_norm is not None and float(grad_clip_norm) > 0:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
    optimizer.step()

    data_n = float(data_norm.detach().cpu())
    coh_n = float(coherence_norm.detach().cpu())
    cos = float(cosine.detach().cpu())
    return {
        "data_grad_norm": data_n,
        "coherence_grad_norm": coh_n,
        "grad_norm_ratio": (coh_n / data_n) if data_n > 0.0 else float("nan"),
        "gradient_cosine": cos,
        "gradient_conflict": bool(cos < 0.0),
        "config_fallback_used": False,
        "combined_grad_norm": float(combined_norm.detach().cpu()),
    }


class _FixedConFIGWeights:
    """Weight model adapter for conflictfree.ConFIG_update."""

    def __init__(self, weights: torch.Tensor) -> None:
        self.weights = weights.detach().clone()

    def get_weights(
        self,
        gradients: Optional[torch.Tensor] = None,
        losses: Optional[Sequence] = None,
        device: Optional[torch.device | str] = None,
    ) -> torch.Tensor:
        if gradients is None:
            raise ValueError("ConFIG fixed weights require gradients.")
        out = self.weights.to(device=gradients.device if device is None else device, dtype=gradients.dtype)
        if out.numel() != gradients.shape[0]:
            raise ValueError(
                f"ConFIG fixed weights length {out.numel()} does not match gradient count {gradients.shape[0]}."
            )
        return out


def apply_two_objective_update(
    model,
    optimizer,
    data_loss,
    coherence_loss,
    mode,
    data_weight,
    coherence_weight,
    grad_clip_norm,
    config_missing_behavior="error",
) -> dict:
    """Apply weighted-sum or ConFIG two-objective update.

    In ``config`` mode, ``data_weight`` and ``coherence_weight`` are gradient
    pre-scales before the conflict-free update. Callers should pass the same
    scheduled loss weights used for logging/warmup, optionally multiplied by
    ConFIG-specific scale factors.

    For stability, ConFIG is applied only when the two weighted gradients are
    genuinely conflicting. If they are already aligned, the scheduled weighted
    sum is the least surprising descent direction. If ConFIG returns a direction
    that is not a descent direction for an active objective, we also fall back to
    the scheduled weighted sum.
    """
    mode = str(mode or "weighted_sum").strip().lower()
    if mode == "weighted_sum":
        return _weighted_sum_update(
            model, optimizer, data_loss, coherence_loss, data_weight, coherence_weight, grad_clip_norm
        )
    if mode != "config":
        raise ValueError("gradient_balance_mode must be 'weighted_sum' or 'config'.")

    try:
        from conflictfree.grad_operator import ConFIG_update
        from conflictfree.utils import apply_gradient_vector, get_gradient_vector
    except ImportError as exc:
        if str(config_missing_behavior) == "weighted_sum":
            warnings.warn(
                "conflictfree is not installed; falling back to weighted_sum. "
                "Install with: pip install conflictfree",
                RuntimeWarning,
                stacklevel=2,
            )
            return _weighted_sum_update(
                model, optimizer, data_loss, coherence_loss, data_weight, coherence_weight, grad_clip_norm
            )
        raise ImportError(
            "gradient_balance_mode='config' requires the optional conflictfree package. "
            "Install with: pip install conflictfree"
        ) from exc

    config_weights = torch.tensor(
        [float(data_weight), float(coherence_weight)],
        device=data_loss.device,
        dtype=data_loss.dtype,
    ).clamp_min(0.0)
    if not torch.isfinite(config_weights).all():
        raise FloatingPointError("ConFIG objective weights contain NaN or Inf values.")
    if float(config_weights.sum().detach().cpu()) <= 0.0:
        warnings.warn("Both ConFIG objective weights are zero; falling back to data gradient.", RuntimeWarning, stacklevel=2)
        config_weights = torch.tensor([1.0, 0.0], device=data_loss.device, dtype=data_loss.dtype)

    optimizer.zero_grad(set_to_none=True)
    (float(data_weight) * data_loss).backward()
    g_data = get_gradient_vector(model)
    optimizer.zero_grad(set_to_none=True)
    (float(coherence_weight) * coherence_loss).backward()
    g_coherence = get_gradient_vector(model)

    data_ok = torch.isfinite(g_data).all()
    coherence_ok = torch.isfinite(g_coherence).all()
    data_norm = torch.linalg.vector_norm(g_data.detach())
    coherence_norm = torch.linalg.vector_norm(g_coherence.detach())
    denom = (data_norm * coherence_norm).clamp_min(1e-12)
    cosine = torch.dot(g_data.detach().reshape(-1), g_coherence.detach().reshape(-1)) / denom
    weighted_sum_grad = g_data + g_coherence

    # Clear grads in place (NOT set_to_none): apply_gradient_vector (none_grad_mode
    # "skip") only writes into params whose .grad is already non-None, so nulling
    # grads here makes it a silent no-op and optimizer.step() never moves the model.
    optimizer.zero_grad(set_to_none=False)
    fallback = False
    update_mode = "config"
    if not data_ok:
        raise FloatingPointError("Data gradient contains NaN or Inf values.")
    if (not coherence_ok) or float(coherence_norm.detach().cpu()) == 0.0:
        warnings.warn("Invalid or zero coherence gradient; falling back to weighted data gradient.", RuntimeWarning, stacklevel=2)
        apply_gradient_vector(model, g_data)
        fallback = True
        applied_norm = torch.linalg.vector_norm(g_data.detach())
        update_mode = "data_fallback"
    elif float(cosine.detach().cpu()) >= 0.0:
        apply_gradient_vector(model, weighted_sum_grad)
        applied_norm = torch.linalg.vector_norm(weighted_sum_grad.detach())
        update_mode = "weighted_sum_aligned"
    else:
        g_config = ConFIG_update(
            [g_data, g_coherence],
            weight_model=_FixedConFIGWeights(config_weights),
        )
        if not torch.isfinite(g_config).all():
            warnings.warn("ConFIG gradient was invalid; falling back to scheduled weighted-sum gradient.", RuntimeWarning, stacklevel=2)
            apply_gradient_vector(model, weighted_sum_grad)
            fallback = True
            applied_norm = torch.linalg.vector_norm(weighted_sum_grad.detach())
            update_mode = "weighted_sum_invalid_config"
        else:
            descent_data = torch.dot(g_config.detach().reshape(-1), g_data.detach().reshape(-1))
            descent_coherence = torch.dot(g_config.detach().reshape(-1), g_coherence.detach().reshape(-1))
            active_data = float(data_norm.detach().cpu()) > 0.0 and float(config_weights[0].detach().cpu()) > 0.0
            active_coherence = float(coherence_norm.detach().cpu()) > 0.0 and float(config_weights[1].detach().cpu()) > 0.0
            if (active_data and float(descent_data.cpu()) <= 0.0) or (
                active_coherence and float(descent_coherence.cpu()) <= 0.0
            ):
                warnings.warn(
                    "ConFIG gradient was not a descent direction for an active objective; "
                    "falling back to scheduled weighted-sum gradient.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                apply_gradient_vector(model, weighted_sum_grad)
                fallback = True
                applied_norm = torch.linalg.vector_norm(weighted_sum_grad.detach())
                update_mode = "weighted_sum_nondescent_config"
            else:
                apply_gradient_vector(model, g_config)
                applied_norm = torch.linalg.vector_norm(g_config.detach())

    if grad_clip_norm is not None and float(grad_clip_norm) > 0:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
    optimizer.step()
    data_n = float(data_norm.detach().cpu())
    coh_n = float(coherence_norm.detach().cpu())
    return {
        "data_grad_norm": data_n,
        "coherence_grad_norm": coh_n,
        "grad_norm_ratio": (coh_n / data_n) if data_n > 0.0 else float("nan"),
        "gradient_cosine": float(cosine.detach().cpu()),
        "gradient_conflict": bool(float(cosine.detach().cpu()) < 0.0),
        "config_fallback_used": fallback,
        "combined_grad_norm": float(applied_norm.detach().cpu()),
        "config_data_weight": float(config_weights[0].detach().cpu()),
        "config_coherence_weight": float(config_weights[1].detach().cpu()),
        "config_update_mode": update_mode,
    }


def gradient_sanity_check(device: str | torch.device = "cpu") -> bool:
    """Small unit-style check that enabled coherence terms backpropagate."""
    x_gen = torch.randn(2, 32, 5, device=device, requires_grad=True)
    x_ref = torch.randn(2, 32, 5, device=device)
    cfg = DirectCoherenceConfig(enabled=True, self_weight=1.0, mutual_weight=0.25, cross_weight=1.0)
    loss, _ = DirectGlobalCoherenceLoss(cfg)(x_gen, x_ref)
    loss.backward()
    return bool(
        x_gen.grad is not None
        and torch.isfinite(x_gen.grad).all()
        and torch.linalg.vector_norm(x_gen.grad).item() > 0.0
    )


def topological_gradient_sanity_check(device: str | torch.device = "cpu") -> bool:
    """Small unit-style check that both topological terms backpropagate.

    Uses a tiny random point cloud so the GUDHI Alpha complex stays cheap; both the
    persistence ``self`` term and the fibered ``mutual`` term must produce a finite,
    non-zero gradient on the generated field.
    """
    torch.manual_seed(0)
    n_points, n_channels = 24, 3
    coords = torch.rand(1, n_points, 2, device=device, dtype=torch.float64)
    x_gen = torch.randn(1, n_points, n_channels, device=device, dtype=torch.float64, requires_grad=True)
    x_ref = torch.randn(1, n_points, n_channels, device=device, dtype=torch.float64)
    cfg = TopologicalLossConfig(
        enabled=True,
        self_weight_deg0=1.0,
        self_weight_deg1=1.0,
        mutual_weight_deg0=1.0,
        mutual_weight_deg1=1.0,
        fibered_num_directions=6,
    )
    loss, _ = TopologicalLoss(cfg)(x_gen, x_ref, coords)
    loss.backward()
    return bool(
        x_gen.grad is not None
        and torch.isfinite(x_gen.grad).all()
        and torch.linalg.vector_norm(x_gen.grad).item() > 0.0
    )

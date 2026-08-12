"""
Shared low-level utilities for the topological coherence distance modes.

Each coherence distance lives in its own module. This file collects the geometry
and persistence primitives they have in common so there is a single source of
truth for:

- the fixed simplicial complex of the point cloud (``compute_simplex_tree`` /
  ``compute_adjacency_matrix``),
- the off-diagonal reduction over a per-field-pair matrix (``_offdiag_mean``),
- the fan of monotone slice lines used by both fibered implementations, either
  evenly spaced or randomly drawn (``_fibered_line_fan``), and
- the "detach the combinatorics, keep the geometry" machinery that makes the
  single-parameter persistence and fibered-barcode distances autograd
  differentiable (``_base_simplices`` / ``_lower_star_generators`` /
  ``_lower_star_diagram_tensor``),
- the spatially-aware ("SATLoss") matching, which adds the domain separation of
  the bars' creators to the cost (``_creator_coords`` / ``_domain_scale`` /
  ``_spatial_weight`` / ``_plan_spatial_matching`` / ``_apply_matching_plan``),
  shared by the ``*_satloss`` modes, and
- the cubical counterpart of that machinery for datasets that live on a regular
  grid (``_base_cubical`` / ``_cubical_generators`` /
  ``compute_cubical_adjacency_matrix``), shared by the ``*_dist_cubical`` modes.

Everything here is reachable from the ``*_satloss`` modes. Three helpers that were
not have been moved out: the plain diagram Wasserstein distance
``_diagram_wasserstein_diff`` and the rasterization grid ``_regular_grid`` now live
in :mod:`obsolete.coherence_common_obsolete` (only the retired modes use them), and
the single-pair convenience wrapper ``_diagram_wasserstein_spatial`` now lives in
``exp/spatial_diagram_distance.py`` (only a sweep script uses it -- the engines here
call ``_plan_spatial_matching`` / ``_apply_matching_plan`` as separate halves so the
planning half can be dispatched concurrently).
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, TypeVar

import numpy as np
import torch
import gudhi
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix


# -----------------------------------------------------------------------------
# Shared worker pool for the detached combinatorial work
# -----------------------------------------------------------------------------
#
# The persistence reduction (GUDHI) and the optimal matching (SciPy's
# ``linear_sum_assignment``) are the two dominant costs of every distance here,
# they are pure functions of *detached* arrays, and -- measured on this box --
# both release the GIL for essentially their whole runtime (a 900x900 assignment
# scales 6.5x on 8 threads, a 128x128 cubical reduction 3.8x). The fibered modes
# in particular have a large batch of mutually independent units of that work
# (one per field pair x slice line), so running them on a small thread pool is
# close to free parallelism.
#
# Threads rather than processes: the payload is C extension code that drops the
# GIL, the inputs are already-materialized numpy arrays that would otherwise have
# to be pickled to a worker, and the results are small index arrays.
#
# The pool is deliberately small and honours the CPU affinity mask, so it stays a
# considerate citizen on a shared/cgroup-limited allocation. ``TOPO_NUM_WORKERS``
# overrides the size; 1 disables the pool entirely and everything runs inline.

_WORKER_POOL: Optional[ThreadPoolExecutor] = None
_WORKER_POOL_LOCK = threading.Lock()

_T = TypeVar("_T")
_R = TypeVar("_R")


_WORKER_COUNT: Optional[int] = None


def _worker_count() -> int:
    """Size of the shared pool: ``TOPO_NUM_WORKERS``, else min(8, usable CPUs).

    Resolved once -- it is consulted on every dispatch, and the affinity lookup is
    a syscall. Past 8 workers the batch sizes here stop scaling and start losing to
    contention, hence the cap.
    """
    global _WORKER_COUNT
    if _WORKER_COUNT is None:
        env = os.environ.get("TOPO_NUM_WORKERS")
        count = None
        if env:
            try:
                count = max(1, int(env))
            except ValueError:
                count = None
        if count is None:
            try:
                usable = len(os.sched_getaffinity(0))  # respects cgroup / SLURM pinning
            except (AttributeError, OSError):
                usable = os.cpu_count() or 1
            count = max(1, min(8, usable))
        _WORKER_COUNT = count
    return _WORKER_COUNT


def _parallel_map(fn: Callable[[_T], _R], items: Sequence[_T]) -> List[_R]:
    """``[fn(x) for x in items]``, evaluated on the shared pool, order preserved.

    Falls back to an inline list comprehension for a single worker or a trivial
    batch, so the pool never costs more than it saves. ``fn`` must touch only
    detached data: it runs off the main thread, where building autograd graph
    would be unsafe.
    """
    global _WORKER_POOL
    if len(items) < 2 or _worker_count() == 1:
        return [fn(x) for x in items]
    if _WORKER_POOL is None:
        with _WORKER_POOL_LOCK:
            if _WORKER_POOL is None:
                _WORKER_POOL = ThreadPoolExecutor(
                    max_workers=_worker_count(), thread_name_prefix="topo"
                )
    return list(_WORKER_POOL.map(fn, items))


# -----------------------------------------------------------------------------
# Content-keyed cache for the fixed base complexes
# -----------------------------------------------------------------------------
#
# The Alpha complex and the grid layout depend only on the point coordinates,
# which are fixed for the whole of a training run -- but every distance call
# rebuilds them, and the Delaunay triangulation behind the Alpha complex costs
# ~0.4 s at 128x128, twice per coherence step. Keying a tiny cache on the
# coordinate *contents* (not on tensor identity, which a fresh batch tensor would
# defeat) turns that into a hash of ~128 kB, and is safe because the cached value
# is a pure function of exactly those bytes.

_BASE_CACHE: "Dict[Tuple, object]" = {}
_BASE_CACHE_LOCK = threading.Lock()
_BASE_CACHE_MAX = 4


def _coords_key(coords: torch.Tensor, tag: str) -> Tuple:
    """Cache key: kind tag, shape, dtype, and a digest of the coordinate bytes."""
    flat = coords.detach().cpu().contiguous()
    digest = hashlib.blake2b(flat.numpy().tobytes(), digest_size=16).digest()
    return (tag, tuple(flat.shape), str(flat.dtype), digest)


def _cached_by_coords(tag: str, coords: torch.Tensor, build: Callable[[], _R]) -> _R:
    """Memoize ``build()`` against the contents of ``coords``."""
    key = _coords_key(coords, tag)
    with _BASE_CACHE_LOCK:
        hit = _BASE_CACHE.get(key)
    if hit is not None:
        return hit  # type: ignore[return-value]
    value = build()
    with _BASE_CACHE_LOCK:
        if len(_BASE_CACHE) >= _BASE_CACHE_MAX:
            _BASE_CACHE.pop(next(iter(_BASE_CACHE)))
        _BASE_CACHE[key] = value
    return value


# -----------------------------------------------------------------------------
# Point-cloud simplicial complex
# -----------------------------------------------------------------------------

def compute_simplex_tree(coords: torch.Tensor) -> gudhi.SimplexTree:
    """
    Computes a simplex tree from the given coordinates using Delaunay triangulation.

    Args:
        coords (torch.Tensor): The coordinates of the points, shape (N, D).
    Returns:
        gudhi.SimplexTree: The computed simplex tree.
    """
    coords_np = coords.cpu().numpy()
    alpha = gudhi.AlphaComplex(points=coords_np)
    st = alpha.create_simplex_tree()
    st.make_filtration_non_decreasing()
    return st


def compute_adjacency_matrix(coords: torch.Tensor) -> np.ndarray:
    """
    Computes an adjacency matrix from the given coordinates.

    Args:
        coords (torch.Tensor): The coordinates of the points, shape (N, D).

    Returns:
        np.ndarray: The computed adjacency matrix.
    """
    st = compute_simplex_tree(coords)

    rows, cols = [], []
    for simplex, _ in st.get_filtration():
        if len(simplex) == 2:  # edges only
            i, j = simplex
            rows += [i, j]
            cols += [j, i]

    N = len(coords)
    data = np.ones(len(rows), dtype=np.uint8)
    return csr_matrix((data, (rows, cols)), shape=(N, N))


# -----------------------------------------------------------------------------
# Shared grid + reductions for the rasterized multiparameter invariants
# -----------------------------------------------------------------------------

def _offdiag_mean(mat: torch.Tensor) -> torch.Tensor:
    """Mean over off-diagonal entries; the diagonal holds degenerate self-pairs."""
    C = int(mat.shape[0])
    denom = max(C * (C - 1), 1)
    return (mat.sum() - torch.diagonal(mat).sum()) / denom


# -----------------------------------------------------------------------------
# Fan of monotone slice lines (shared by both fibered variants)
# -----------------------------------------------------------------------------

def _fibered_line_fan(
    vi_all: np.ndarray,
    vj_all: np.ndarray,
    num_lines: int,
    angle_margin: float = 0.12,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fan of monotone slice lines covering the (field_i, field_j) box.

    Returns ``(basepoints, directions)`` each of shape (num_lines, 2). All lines
    share the lower-left corner of the combined value box as their basepoint (so
    every simplex enters at a non-negative line parameter and no feature is
    missed) and fan out over strictly-positive directions -- the family of
    monotone lines whose restricted 1-parameter barcodes are the *fibered
    barcodes*. Angles live in ``(angle_margin, 1 - angle_margin) * pi/2`` so both
    direction coordinates stay strictly positive (a multipers requirement).

    ``rng`` selects how those angles are placed inside that interval:

    - ``None`` (default): the deterministic fan, angles evenly spaced by
      ``linspace``. Every call returns the same lines, so the resulting distance
      is a fixed function of the fields -- what evaluation and diagnostics want.
    - a :class:`numpy.random.Generator`: ``num_lines`` angles drawn uniformly at
      random from the interval (returned sorted, so the line ordering still runs
      from the field_i axis to the field_j axis). The distance becomes a
      stochastic estimate of the same sliced matching distance, re-drawn on every
      call -- the training-time option, where fresh fibers each step sample the
      whole monotone family rather than a fixed grid of it.
    """
    lo_i = float(np.min(vi_all))
    lo_j = float(np.min(vj_all))
    n = max(int(num_lines), 1)
    margin = float(angle_margin)
    if rng is None:
        frac = np.linspace(margin, 1.0 - margin, n)
    else:
        frac = np.sort(rng.uniform(margin, 1.0 - margin, size=n))
    angles = frac * (np.pi / 2.0)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float64)
    basepoints = np.tile(np.array([lo_i, lo_j], dtype=np.float64), (n, 1))
    return np.ascontiguousarray(basepoints), np.ascontiguousarray(directions)


# -----------------------------------------------------------------------------
# Differentiable (autograd) lower-star persistence machinery
# -----------------------------------------------------------------------------
#
# The idea is the standard "detach the combinatorics, keep the geometry"
# construction for persistence-based losses. For a lower-star filtration every
# finite bar's birth and death equals the field value at a specific vertex (its
# *generator*); the assignment of generators and the optimal diagram matching are
# piecewise-constant in the field, so we read them off the frozen GUDHI output and
# then re-express the birth/death coordinates -- and the matched transport cost --
# as differentiable ``torch`` gathers from the live field tensor. This yields the
# exact value of the detached distance (verified against GUDHI to machine
# precision) together with a valid (sub)gradient, without the optional ``eagerpy``
# autodiff backend. It is shared by the single-parameter persistence distance and,
# via the line reduction, by the fibered-barcode matching distance.


class _BaseComplex(NamedTuple):
    """Reusable Alpha-complex topology, as the index layouts the reduction needs.

    ``vertex_idx`` is a dense ``(n_simplices, max_dim + 1)`` int array of every
    simplex's vertex indices, with each row right-padded by repeating its first
    vertex (a no-op for a max), so the lower-star value of *every* simplex can be
    read off the field values in a single vectorized ``values[vertex_idx].max(1)``
    instead of one ``numpy.max`` per simplex.

    ``by_dim`` holds the same simplices regrouped by dimension as
    ``(rows, vertex_array)`` pairs, where ``vertex_array`` is the ``(k + 1, n_k)``
    transposed layout :meth:`gudhi.SimplexTree.insert_batch` expects and ``rows``
    selects the matching entries of a ``vertex_idx``-derived filtration vector.
    That is what lets :func:`_lower_star_generators` hand GUDHI the whole
    filtration in a handful of C++ calls -- see there for why that matters.

    Deliberately *not* retained: the GUDHI :class:`~gudhi.SimplexTree` the layouts
    are derived from, and the Python list of per-simplex vertex lists. Nothing
    reads them any more -- the reduction builds its own tree per call -- and this
    object is memoized for the lifetime of the process, where at 128x128 they
    would pin tens of MB of dead weight. ``n_simplices`` is kept because it is the
    one thing callers asked those for.
    """

    n_simplices: int
    vertex_idx: np.ndarray
    by_dim: List[Tuple[np.ndarray, np.ndarray]]


def _base_simplices(coords: torch.Tensor) -> _BaseComplex:
    """Build the reusable lower-star base complex for the Alpha complex of ``coords``.

    The complex depends only on the (fixed) point coordinates, so the Delaunay
    triangulation and the derived index layouts are built **once** and reused
    across every field, slice line, and homological degree. The result is
    additionally memoized against the coordinate contents, because callers
    construct it per distance evaluation while the coordinates are fixed for a
    whole run -- at 128x128 the triangulation alone is ~0.4 s, which was being
    paid twice per coherence step.
    """

    def build() -> _BaseComplex:
        # Bind the tree to a local: get_filtration() iterates the underlying C++
        # structure without keeping the owning object alive, so consuming it off a
        # temporary frees the tree mid-iteration and segfaults.
        tree = compute_simplex_tree(coords)
        simplices = [list(simplex) for simplex, _ in tree.get_filtration()]
        width = max((len(s) for s in simplices), default=1)
        vertex_idx = np.empty((len(simplices), width), dtype=np.int64)
        for k, s in enumerate(simplices):
            vertex_idx[k, : len(s)] = s
            vertex_idx[k, len(s) :] = s[0]  # pad by repeating a vertex; max is unchanged

        # Regroup by dimension for insert_batch. Row k of vertex_idx holds a
        # dim-k simplex's k+1 distinct vertices in its first k+1 columns, so the
        # slice below never picks up the padding.
        sizes = np.fromiter((len(s) for s in simplices), dtype=np.int64, count=len(simplices))
        by_dim: List[Tuple[np.ndarray, np.ndarray]] = []
        for dim in range(int(sizes.max()) if sizes.size else 0):
            rows = np.flatnonzero(sizes == dim + 1)
            if rows.size:
                by_dim.append((rows, np.ascontiguousarray(vertex_idx[rows, : dim + 1].T)))
        return _BaseComplex(len(simplices), vertex_idx, by_dim)

    return _cached_by_coords("alpha", coords, build)


def _lower_star_generators(
    values_np: np.ndarray,
    base: _BaseComplex,
    dims: Sequence[int],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Vertex generators of the lower-star persistence of ``values_np`` for several dims.

    Gives every simplex of the prebuilt :class:`_BaseComplex` its
    coordinatewise-max filtration over its vertices' ``values_np`` (the lower-star
    convention), computes the persistence *once*, and reads off
    ``lower_star_persistence_generators`` for every requested homological degree in
    ``dims``. Computing all degrees from a single persistence pass is what lets
    callers obtain, e.g., the H0 and H1 fibered barcodes for the price of one
    reduction.

    The filtration is loaded with one :meth:`~gudhi.SimplexTree.insert_batch` per
    dimension rather than one ``assign_filtration`` per simplex. Both produce the
    same tree -- ``insert_batch`` keeps the *smallest* value offered for a simplex,
    and every simplex is inserted explicitly with its own lower-star value, which
    is <= the value any coface would auto-propagate to it -- but the batched form
    moves ~10^5 Python calls per reduction into C++. That is worth roughly nothing
    in wall-clock on its own; what it buys is that the reduction now spends all of
    its time in GIL-free C++ **and touches no shared mutable state**, so a batch of
    reductions can run concurrently on :func:`_parallel_map`. The previous form
    mutated one shared tree from Python and could do neither.

    Returns one ``(finite, essential)`` pair per entry of ``dims`` (in order):

        - ``finite``: integer array (n, 2) of the (birth vertex, death vertex)
          indices of the finite bars,
        - ``essential``: integer array (k,) of the birth-vertex indices of the
          essential (never-dying) bars.

    Everything here is purely combinatorial -- it is evaluated on the *detached*
    field values and carries no gradient; the caller turns the returned vertex
    indices back into differentiable coordinates by gathering from the live tensor.
    """
    filtration = values_np[base.vertex_idx].max(axis=1).astype(np.float64, copy=False)
    st = gudhi.SimplexTree()
    for rows, vertices in base.by_dim:
        st.insert_batch(vertices, filtration[rows])
    # No make_filtration_non_decreasing() needed: every simplex is assigned the
    # coordinatewise max over *its own* vertices, and any face's vertices are a
    # subset of its cofaces', so filt(face) <= filt(coface) holds by construction.
    # The lower-star filtration is therefore already non-decreasing and the call
    # would only be a full-complex no-op scan (~13% of the reduction time here).
    st.compute_persistence(homology_coeff_field=2, min_persistence=0)
    finite_by_dim, essential_by_dim = st.lower_star_persistence_generators()

    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for dim in dims:
        if dim < len(finite_by_dim):
            finite = np.asarray(finite_by_dim[dim], dtype=np.int64).reshape(-1, 2)
        else:
            finite = np.zeros((0, 2), dtype=np.int64)
        if dim < len(essential_by_dim):
            essential = np.asarray(essential_by_dim[dim], dtype=np.int64).reshape(-1)
        else:
            essential = np.zeros((0,), dtype=np.int64)
        out.append((finite, essential))
    return out


def _lower_star_diagram_tensor(
    values: torch.Tensor,
    finite_idx: np.ndarray,
    essential_idx: np.ndarray,
    cap: Optional[float],
) -> torch.Tensor:
    """Assemble a differentiable (n, 2) birth/death diagram from vertex generators.

    ``values`` is the live (autograd-tracked) per-vertex scalar; ``finite_idx`` and
    ``essential_idx`` are the detached generator indices from
    :func:`_lower_star_generators`. Finite bars gather (birth, death) directly.
    When ``cap`` is not ``None`` the essential bars are included as ``(birth, cap)``
    (mirroring the +inf capping used by the barcode Wasserstein distance); when it
    is ``None`` they are dropped. Every distance in this codebase caps: pass the
    largest value the field takes across *both* diagrams being compared, so the
    death coordinates cancel and an essential-to-essential match costs the birth
    difference alone -- GUDHI's ``keep_essential_parts=True`` convention.
    """
    parts: List[torch.Tensor] = []
    if finite_idx.shape[0]:
        idx = torch.as_tensor(finite_idx, device=values.device, dtype=torch.long)
        parts.append(torch.stack([values[idx[:, 0]], values[idx[:, 1]]], dim=1))
    if cap is not None and essential_idx.shape[0]:
        idx = torch.as_tensor(essential_idx, device=values.device, dtype=torch.long)
        births = values[idx]
        deaths = torch.full_like(births, float(cap))
        parts.append(torch.stack([births, deaths], dim=1))
    if parts:
        return torch.cat(parts, dim=0)
    return values.new_zeros((0, 2))


# -----------------------------------------------------------------------------
# Spatially-aware ("SATLoss") matching
# -----------------------------------------------------------------------------
#
# The plain diagram matching (``_diagram_wasserstein_diff``, now in
# :mod:`obsolete.coherence_common_obsolete`) pairs bars **only** by their (birth,
# death) coordinates: ``_lower_star_diagram_tensor`` gathers the field values at the
# birth/death vertices and then discards the vertex indices, so nothing in the
# resulting distance knows *where* a feature lives. Two features at opposite
# corners of the domain with similar persistence match at zero spatial cost.
#
# As a *metric* that is correct and desirable -- invariance to realization is the
# point of a persistence invariant. As a *training objective* it is badly
# underdetermined: the loss is minimized by any field whose diagrams match, so
# gradient descent reaches the nearest such field rather than the reference one.
# The fix (Wen et al., "Topology-Preserving Image Segmentation with Spatial-Aware
# Persistent Feature Matching", arXiv:2412.02076; Soler et al., "Lifted
# Wasserstein Matcher", arXiv:1808.05870) is to add the domain separation of each
# bar's *creator* to the matching cost, so producing a correct-looking feature in
# the wrong place stops being free.
#
# These four helpers implement that mechanism independently of which filtration
# produced the diagrams, and are shared by all four ``*_satloss`` modes: the
# fibered ones apply them per slice line (:mod:`fibered_satloss`,
# :mod:`fibered_satloss_cubical`), the single-parameter ones per field
# (:mod:`persistence_satloss`, :mod:`persistence_satloss_cubical`).
#
# Being filtration-agnostic is what makes the Alpha/cubical split free here: the
# only thing the spatial term needs from the backend is the *point index* of each
# bar's creator, which both ``_lower_star_generators`` and ``_cubical_generators``
# report, so the cubical modes reuse these helpers verbatim.


def _creator_coords(
    coords: torch.Tensor,
    finite_idx: np.ndarray,
    essential_idx: np.ndarray,
    include_essential: bool,
) -> torch.Tensor:
    """Domain position of each bar's creator, row-aligned with the diagram tensor.

    The row order **must** match :func:`_lower_star_diagram_tensor`, which emits
    finite bars first and then (when a cap is supplied) essential bars --
    ``include_essential`` therefore has to mirror the caller's ``cap is not None``.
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

    Memoized against the coordinate contents like the base complexes: it is a pure
    function of fixed coordinates, and on an accelerator the reduction below ends
    in a device-to-host sync that a training loop would otherwise pay every call.
    """
    if coords.numel() == 0:
        return 1.0

    def build() -> float:
        extent = coords.max(dim=0).values - coords.min(dim=0).values
        scale = float(torch.linalg.vector_norm(extent).detach().cpu())
        return scale if scale > 0.0 else 1.0

    return _cached_by_coords("scale", coords, build)


def _spatial_is_noop(lambda_spatial: float, spatial_mode: str) -> bool:
    """True when the spatial term leaves every matching cost exactly unchanged.

    ``lambda_spatial == 0.0`` makes the multiplicative weight the constant 1.0 and
    the additive weight the constant 0.0, and ``x * 1.0`` / ``x + 0.0`` are exact
    identities in IEEE arithmetic for the finite non-negative costs involved. That
    is the documented ablation control, and it is also the default -- so the whole
    (m, n, D) creator-separation tensor and the (m, n) reweighting it feeds are
    pure overhead in the most common configuration. Detecting it lets the caller
    skip both while returning bit-identical numbers.
    """
    _ = _validate_spatial_mode(spatial_mode)
    return float(lambda_spatial) == 0.0


def _validate_spatial_mode(spatial_mode: str) -> str:
    """Raise on an unknown ``spatial_mode``, else return it."""
    if spatial_mode not in ("multiplicative", "additive"):
        raise ValueError(
            f"Unknown spatial_mode={spatial_mode!r}; expected 'multiplicative' or 'additive'."
        )
    return spatial_mode


def _metric_fns(metric: str) -> Tuple[Callable[[torch.Tensor], torch.Tensor],
                                      Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """``(diagonal cost, bar-to-bar cost)`` for a ground metric.

    ``"l2"``: L2 ground metric with diagonal cost ``|d - b| / sqrt(2)``, matching
    ``gudhi.wasserstein.wasserstein_distance(..., internal_p=2)``. ``"l1"``: L1
    ground metric ``|Δb| + |Δd|`` with diagonal cost equal to the bar length.
    """
    if metric == "l2":
        def _diag(d: torch.Tensor) -> torch.Tensor:
            return torch.abs(d[:, 1] - d[:, 0]) / math.sqrt(2.0)

        def _pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.linalg.vector_norm(a - b, ord=2, dim=-1)
    elif metric == "l1":
        def _diag(d: torch.Tensor) -> torch.Tensor:
            return torch.abs(d[:, 1] - d[:, 0])

        def _pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.abs(a - b).sum(dim=-1)
    else:
        raise ValueError(f"Unknown metric={metric!r}; expected 'l2' or 'l1'.")
    return _diag, _pair


def _pow(values: torch.Tensor, order: float) -> torch.Tensor:
    """``values ** order``, skipping the kernel for the ubiquitous ``order == 1``."""
    return values if order == 1.0 else values ** order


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

    ``metric`` also selects the norm the creator separation itself is measured in,
    so the spatial term matches the ground metric of the diagram it modifies.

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

    if _validate_spatial_mode(spatial_mode) == "multiplicative":
        return 1.0 + float(lambda_spatial) * sep
    return float(lambda_spatial) * sep



class _MatchingPlan(NamedTuple):
    """The combinatorial half of a diagram matching: who pairs with whom.

    ``pair_gen`` / ``pair_ref`` are row-aligned index arrays of the bar-to-bar
    matches; ``gen_diag`` and ``ref_diag`` index the bars sent to the diagonal on
    each side. ``pair_weight`` is the spatial factor the assignment was solved
    with, already gathered per matched pair (``None`` when the spatial term is the
    identity), so the differentiable half never has to keep the full (m, n) weight
    matrix alive. ``empty`` marks a pair of diagrams with no bars at all.
    """

    pair_gen: np.ndarray
    pair_ref: np.ndarray
    gen_diag: np.ndarray
    ref_diag: np.ndarray
    pair_weight: Optional[torch.Tensor]
    empty: bool


def _plan_spatial_matching(
    gen_d: torch.Tensor,
    ref_d: torch.Tensor,
    pos_gen: torch.Tensor,
    pos_ref: torch.Tensor,
    scale: float,
    order: float = 1.0,
    metric: str = "l1",
    lambda_spatial: float = 1.0,
    spatial_mode: str = "multiplicative",
) -> _MatchingPlan:
    """Solve the optimal partial matching on **detached** diagrams.

    This is the expensive, non-differentiable half of the spatially-aware diagram
    distance: build the augmented cost matrix and run
    the Hungarian algorithm on it. It touches no autograd state and no shared
    mutable state, and both the cost assembly and ``linear_sum_assignment`` spend
    their time in GIL-free C, so a batch of these can be planned concurrently via
    :func:`_parallel_map` while the differentiable half stays on the main thread.

    ``gen_d`` / ``ref_d`` must already be detached. Passing them (and ``pos_*``) as
    CPU tensors keeps the whole solve host-side, which is what the fibered drivers
    do: the assignment has to reach the host regardless, and moving two small
    (n, 2) diagrams costs far less than moving the (m + n)^2 cost matrix -- while
    for the L1 ground metric the arithmetic is the same IEEE result either way.
    """
    _diag, _pair = _metric_fns(metric)
    _validate_spatial_mode(spatial_mode)
    m, n = gen_d.shape[0], ref_d.shape[0]
    if m == 0 and n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return _MatchingPlan(empty, empty, empty, empty, None, True)

    weight = (
        None if _spatial_is_noop(lambda_spatial, spatial_mode)
        else _spatial_weight(pos_gen, pos_ref, scale, lambda_spatial, spatial_mode, metric)
    )

    size = m + n
    cost = np.zeros((size, size), dtype=np.float64)
    if m and n:
        pair_cost = _pair(gen_d[:, None, :], ref_d[None, :, :])
        if weight is not None:
            pair_cost = pair_cost * weight if spatial_mode == "multiplicative" else pair_cost + weight
        cost[:m, :n] = _pow(pair_cost, order).cpu().numpy()
    if m:
        # Broadcast straight into the destination slice; the intermediate
        # np.broadcast_to view and its copy were pure overhead.
        cost[:m, n:] = _pow(_diag(gen_d), order).cpu().numpy()[:, None]
    if n:
        cost[m:, :n] = _pow(_diag(ref_d), order).cpu().numpy()[None, :]

    row_idx, col_idx = linear_sum_assignment(cost)

    is_gen = row_idx < m
    is_ref = col_idx < n
    pair_sel = is_gen & is_ref
    gen_diag_sel = is_gen & ~is_ref
    ref_diag_sel = ~is_gen & is_ref

    pair_gen = row_idx[pair_sel]
    pair_ref = col_idx[pair_sel]
    pair_weight = None
    if weight is not None and pair_gen.size and weight.numel():
        # Same spatial factor the assignment was solved with, gathered once here so
        # the (m, n) matrix can be released before the differentiable half runs.
        pair_weight = weight[
            torch.as_tensor(pair_gen, device=weight.device, dtype=torch.long),
            torch.as_tensor(pair_ref, device=weight.device, dtype=torch.long),
        ]
    return _MatchingPlan(
        pair_gen, pair_ref, row_idx[gen_diag_sel], col_idx[ref_diag_sel], pair_weight, False
    )


def _apply_matching_plan(
    dgm_gen: torch.Tensor,
    dgm_ref: torch.Tensor,
    plan: _MatchingPlan,
    order: float = 1.0,
    metric: str = "l1",
    spatial_mode: str = "multiplicative",
) -> torch.Tensor:
    """Differentiable half: re-cost a solved matching from the **live** diagrams.

    The matching in ``plan`` is piecewise-constant in the field, so recomputing its
    transport cost from the autograd-tracked tensors yields the exact value of the
    detached distance together with a valid (sub)gradient. Term order is
    (bar-to-bar, gen-to-diagonal, ref-to-diagonal), matching the order the costs
    are summed in, because floating-point addition is not associative.
    """
    if plan.empty:
        return dgm_gen.new_zeros(())
    _diag, _pair = _metric_fns(metric)
    device = dgm_gen.device

    def _long(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, device=device, dtype=torch.long)

    terms: List[torch.Tensor] = []
    if plan.pair_gen.size:
        gi, ri = _long(plan.pair_gen), _long(plan.pair_ref)
        cost = _pair(dgm_gen[gi], dgm_ref[ri])
        if plan.pair_weight is not None:
            w = plan.pair_weight.to(device=device, dtype=cost.dtype)
            cost = cost * w if spatial_mode == "multiplicative" else cost + w
        terms.append(_pow(cost, order))
    if plan.gen_diag.size:
        terms.append(_pow(_diag(dgm_gen[_long(plan.gen_diag)]), order))
    if plan.ref_diag.size:
        terms.append(_pow(_diag(dgm_ref[_long(plan.ref_diag)]), order))

    if not terms:
        return dgm_gen.new_zeros(())
    total = torch.cat(terms).sum()
    return _pow(total, 1.0 / order)


# -----------------------------------------------------------------------------
# Shared SATLoss drivers
# -----------------------------------------------------------------------------
#
# The four ``*_satloss`` modes differ in exactly two things: which complex the
# filtration is built on (Alpha vs cubical), and whether the barcode compared is
# the field's own or a slice line's through a field *pair*. Everything else -- the
# reference min-max normalization, the L1 ground metric, the creator-separation
# term, and the three-phase execution layout (batched host-bound setup, concurrent
# detached solve, differentiable recombination) -- is common, so it lives here
# once and the four modules are thin wrappers that supply a ``reduce_fn``.
#
# ``reduce_fn(values_np, dims) -> [(finite, essential), ...]`` is the only
# backend-specific input: the caller closes over its own prebuilt complex and
# calls either ``_lower_star_generators`` or ``_cubical_generators``. Keeping it a
# plain callable is what lets this module stay agnostic about the complex.


class _SatlossMatch(NamedTuple):
    """A solved matching for one degree, plus the generators to rebuild it live."""

    fin_gen: np.ndarray
    ess_gen: np.ndarray
    fin_ref: np.ndarray
    ess_ref: np.ndarray
    plan: _MatchingPlan


def _reference_minmax(x_ref: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-column ``(lo, span)`` of the reference, for min-max normalization.

    Both the generated and the reference field are mapped by ``(x - lo) / span``,
    i.e. the *same* affine map, derived from the reference alone. Every column's
    statistics depend only on that column, so all C are taken in one reduction.
    These are detached constants: they scale the distance and rescale the spatial
    term relative to it, but contribute no gradient of their own.
    """
    stats = x_ref.detach()
    lo = stats.min(dim=0).values
    return lo, (stats.max(dim=0).values - lo).clamp_min(eps)


def _plan_satloss_matchings(
    host_gen: torch.Tensor,
    host_ref: torch.Tensor,
    gens_gen: Sequence[Tuple[np.ndarray, np.ndarray]],
    gens_ref: Sequence[Tuple[np.ndarray, np.ndarray]],
    coords_host: torch.Tensor,
    cap: float,
    scale: float,
    order: float,
    lambda_spatial: float,
    spatial_mode: str,
) -> List[_SatlossMatch]:
    """Solve one spatially-aware matching per degree, entirely host-side.

    The detached half of a SATLoss distance, and the part worth running
    concurrently: ``host_*`` are CPU mirrors of the field values, so this touches
    no autograd state, no device, and no shared mutable state. ``cap`` is not
    ``None``, so essential bars are present in both the diagram and the
    creator-position rows and the two stay row-aligned.
    """
    matches: List[_SatlossMatch] = []
    for (fin_g, ess_g), (fin_r, ess_r) in zip(gens_gen, gens_ref):
        dgm_g = _lower_star_diagram_tensor(host_gen, fin_g, ess_g, cap=cap)
        dgm_r = _lower_star_diagram_tensor(host_ref, fin_r, ess_r, cap=cap)
        pos_g = _creator_coords(coords_host, fin_g, ess_g, include_essential=True)
        pos_r = _creator_coords(coords_host, fin_r, ess_r, include_essential=True)
        matches.append(_SatlossMatch(fin_g, ess_g, fin_r, ess_r, _plan_spatial_matching(
            dgm_g, dgm_r, pos_g, pos_r, scale, order=order, metric="l1",
            lambda_spatial=lambda_spatial, spatial_mode=spatial_mode,
        )))
    return matches


def _apply_satloss_match(
    live_gen: torch.Tensor,
    live_ref: torch.Tensor,
    match: _SatlossMatch,
    cap: float,
    order: float,
    spatial_mode: str,
) -> torch.Tensor:
    """Re-cost a solved matching from the live tensors -- the differentiable half."""
    dgm_g = _lower_star_diagram_tensor(live_gen, match.fin_gen, match.ess_gen, cap=cap)
    dgm_r = _lower_star_diagram_tensor(live_ref, match.fin_ref, match.ess_ref, cap=cap)
    return _apply_matching_plan(
        dgm_g, dgm_r, match.plan, order=order, metric="l1", spatial_mode=spatial_mode
    )


def _persistence_satloss_engine(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    dims: Sequence[int],
    order: float,
    lambda_spatial: float,
    spatial_mode: str,
    reduce_fn: Callable[[np.ndarray, Sequence[int]], List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[int, torch.Tensor]:
    """Per-field spatially-aware persistence distances -- the shared "self" driver.

    Backs :mod:`persistence_satloss` and :mod:`persistence_satloss_cubical`; see
    either module's docstring for what the distance means. Per call the work graph
    is 2C independent reductions and ``C * len(dims)`` independent matchings, both
    pure functions of host-side data, dispatched as two :func:`_parallel_map`
    stages -- reductions first, since a matching needs both sides' generators.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)
    if x_gen.shape != x_ref.shape:
        raise ValueError(f"Shape mismatch: {tuple(x_gen.shape)} vs {tuple(x_ref.shape)}")

    dims = tuple(int(d) for d in dims)
    scale = _domain_scale(coords)
    C = x_gen.shape[1]
    coords_host = coords.detach().cpu()
    lo, span = _reference_minmax(x_ref, torch.finfo(x_gen.dtype).eps)

    # One host copy per side rather than one per (field, side), with the shared
    # +inf caps read off it -- the same maximum over the same values, without the
    # 2C `.item()` stalls the per-field form paid.
    with torch.no_grad():
        gen_np = ((x_gen.detach() - lo) / span).cpu().numpy()
        ref_np = ((x_ref.detach() - lo) / span).cpu().numpy()
    caps = np.maximum(gen_np.max(axis=0), ref_np.max(axis=0))
    host_gen, host_ref = torch.from_numpy(gen_np), torch.from_numpy(ref_np)
    # One live column per field, reused across degrees so every degree's gradient
    # contribution accumulates through a single graph node per field.
    live_gen = [(x_gen[:, c] - lo[c]) / span[c] for c in range(C)]
    live_ref = [(x_ref[:, c] - lo[c]) / span[c] for c in range(C)]

    # Stage 1: one reduction per (field, side); each yields every requested degree.
    reductions = _parallel_map(
        lambda t: reduce_fn(t[0][:, t[1]], dims),
        [(values, c) for c in range(C) for values in (gen_np, ref_np)],
    )
    # Stage 2: one matching per (field, degree).
    matches = _parallel_map(
        lambda c: _plan_satloss_matchings(
            host_gen[:, c], host_ref[:, c], reductions[2 * c], reductions[2 * c + 1],
            coords_host, float(caps[c]), scale, order, lambda_spatial, spatial_mode,
        ),
        list(range(C)),
    )
    # Stage 3: differentiable recombination.
    return {
        d: torch.stack([
            _apply_satloss_match(live_gen[c], live_ref[c], matches[c][k],
                                 float(caps[c]), order, spatial_mode)
            for c in range(C)
        ])
        for k, d in enumerate(dims)
    }


def _fibered_satloss_engine(
    x_gen: torch.Tensor,
    x_ref: torch.Tensor,
    coords: torch.Tensor,
    num_directions: int,
    degrees: Sequence[int],
    superlevel: bool,
    lambda_spatial: float,
    spatial_mode: str,
    rng: Optional[np.random.Generator],
    reduce_fn: Callable[[np.ndarray, Sequence[int]], List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[int, torch.Tensor]:
    """Pairwise spatially-aware fibered matching distances -- the shared "mutual" driver.

    Backs :mod:`fibered_satloss` and :mod:`fibered_satloss_cubical`; see either
    module's docstring for what the distance means and how ``rng`` selects the
    slice lines. Per call the work graph is one independent unit per (field pair,
    slice line), each a reduction per side plus a matching per degree, dispatched
    through :func:`_parallel_map`.

    Returns ``{degree: [C, C] tensor}``; symmetric, differentiable, zero diagonal.
    """
    x_gen = torch.squeeze(x_gen)
    x_ref = torch.squeeze(x_ref)
    coords = torch.squeeze(coords)
    if x_gen.shape != x_ref.shape:
        raise ValueError(f"Shape mismatch: {tuple(x_gen.shape)} vs {tuple(x_ref.shape)}")

    degrees = tuple(int(d) for d in degrees)
    sign = -1.0 if superlevel else 1.0
    xg, xr = sign * x_gen, sign * x_ref
    C = x_gen.shape[1]
    scale = _domain_scale(coords)
    coords_host = coords.detach().cpu()
    lo, span = _reference_minmax(xr, torch.finfo(x_gen.dtype).eps)

    with torch.no_grad():
        vg_det = (xg.detach() - lo) / span
        vr_det = (xr.detach() - lo) / span
        # Lower-left corner of each field's combined (generated, reference) value
        # box, which is all _fibered_line_fan reads off the value arrays. Reducing
        # on device and transferring C scalars replaces two full [2N] host copies
        # per field pair.
        field_lo = torch.minimum(
            vg_det.min(dim=0).values, vr_det.min(dim=0).values
        ).cpu().numpy()

    pairs = [(i, j) for i in range(C) for j in range(i + 1, C)]
    units: List[Tuple[Tuple[int, int], int, np.ndarray, np.ndarray, float]] = []
    live: Dict[Tuple[int, int], List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    # ---- Phase 1: setup, with the host-bound work batched -------------------
    for i, j in pairs:
        vi_g, vi_r = (xg[:, i] - lo[i]) / span[i], (xr[:, i] - lo[i]) / span[i]
        vj_g, vj_r = (xg[:, j] - lo[j]) / span[j], (xr[:, j] - lo[j]) / span[j]
        basepoints, directions = _fibered_line_fan(
            field_lo[i : i + 1], field_lo[j : j + 1], int(num_directions), rng=rng
        )

        # Detached copy of every slice line's reduction as one [L, N] block, via
        # [L, 1] broadcast columns: one kernel and one host transfer per side,
        # replacing the two transfers and two `.item()` synchronizations each
        # slice line used to cost. The caps then come off the host copy, which is
        # the same maximum over the same values.
        opts = dict(dtype=x_gen.dtype, device=x_gen.device)
        b0, b1 = (torch.as_tensor(basepoints[:, k : k + 1], **opts) for k in (0, 1))
        d0, d1 = (torch.as_tensor(directions[:, k : k + 1], **opts) for k in (0, 1))
        with torch.no_grad():
            gen_np = torch.maximum((vg_det[:, i] - b0) / d0, (vg_det[:, j] - b1) / d1).cpu().numpy()
            ref_np = torch.maximum((vr_det[:, i] - b0) / d0, (vr_det[:, j] - b1) / d1).cpu().numpy()
        cap_np = np.maximum(gen_np.max(axis=1), ref_np.max(axis=1))

        lines: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for line in range(directions.shape[0]):
            ld0, ld1 = float(directions[line, 0]), float(directions[line, 1])
            lb0, lb1 = float(basepoints[line, 0]), float(basepoints[line, 1])
            lines.append((
                torch.maximum((vi_g - lb0) / ld0, (vj_g - lb1) / ld1),
                torch.maximum((vi_r - lb0) / ld0, (vj_r - lb1) / ld1),
            ))
            units.append(((i, j), line, gen_np[line], ref_np[line], float(cap_np[line])))
        live[(i, j)] = lines

    # ---- Phase 2: detached reduction + matching, run concurrently ------------
    def _solve(unit) -> List[_SatlossMatch]:
        _, _, gen_values, ref_values, cap = unit
        return _plan_satloss_matchings(
            torch.from_numpy(gen_values), torch.from_numpy(ref_values),
            reduce_fn(gen_values, degrees), reduce_fn(ref_values, degrees),
            coords_host, cap, scale, 1.0, lambda_spatial, spatial_mode,
        )

    solutions = _parallel_map(_solve, units)
    # Phase 3 needs only the addressing, so release the host field copies here.
    meta = [(pair, line, cap) for pair, line, _, _, cap in units]
    del units

    # ---- Phase 3: differentiable recombination ------------------------------
    line_dists: Dict[Tuple[int, int], Dict[int, List[torch.Tensor]]] = {
        p: {d: [] for d in degrees} for p in pairs
    }
    for (pair, line, cap), matches in zip(meta, solutions):
        gen_line, ref_line = live[pair][line]
        for d, match in zip(degrees, matches):
            line_dists[pair][d].append(
                _apply_satloss_match(gen_line, ref_line, match, cap, 1.0, spatial_mode)
            )

    out: Dict[int, torch.Tensor] = {}
    for d in degrees:
        # Symmetric with a zero diagonal, assembled from the i < j entries.
        cell = {p: (torch.stack(v).mean() if v else x_gen.new_zeros(()))
                for p, v in ((p, line_dists[p][d]) for p in pairs)}
        zero = x_gen.new_zeros(())
        out[d] = torch.stack([
            torch.stack([zero if a == b else cell[(min(a, b), max(a, b))] for b in range(C)])
            for a in range(C)
        ])
    return out


# -----------------------------------------------------------------------------
# Cubical (regular-grid) counterpart of the lower-star machinery
# -----------------------------------------------------------------------------
#
# The Alpha complex above is the right structure for scattered points, but a poor
# one for data that already lives on a regular grid (the active-emulsion
# ``run_*.npz`` dataset is 128x128). On a perfectly regular grid the Delaunay
# triangulation underlying the Alpha complex is degenerate -- every grid square
# has four cocircular corners, so the diagonal chosen to split it is an arbitrary
# tie-break -- and the resulting barcodes inherit that arbitrary connectivity. The
# cubical complex is the canonical structure for gridded scalar fields: vertices
# are grid points, edges join axis-neighbors, squares fill the cells, and nothing
# is tie-broken. It is also markedly cheaper: no Delaunay construction, and one
# reduction at 128x128 costs roughly 17 ms against roughly 49 ms for the Alpha
# complex (which additionally has to push ~10^5 per-simplex filtration values back
# into a GUDHI simplex tree from Python on every call).
#
# ``_base_cubical`` / ``_cubical_generators`` mirror ``_base_simplices`` /
# ``_lower_star_generators`` exactly -- same roles, same return contract (vertex
# generators as *point* indices) -- so the two backends are interchangeable and
# everything downstream is reused unchanged by both:
# ``_lower_star_diagram_tensor`` (plus ``_diagram_wasserstein_diff``, now in
# :mod:`obsolete.coherence_common_obsolete`) for the plain modes, and
# ``_creator_coords`` / ``_plan_spatial_matching`` for the spatially-aware ones.


class _CubicalGrid(NamedTuple):
    """Regular-grid layout recovered from a point cloud's coordinates.

    ``shape`` is the extent of the grid along each *non-degenerate* coordinate
    axis, ordered by axis (so a 2D field embedded in 3D with a constant z-plane,
    the layout used by both datasets here, yields a 2-tuple). ``grid_to_point``
    maps a row-major grid cell to the index of the point occupying it, and
    ``point_to_grid`` is its inverse. The two permutations are what let the
    cubical persistence -- which is computed in grid order -- report its
    generators back in the caller's point order, so the differentiable diagram
    assembly can gather straight from the live ``(N,)`` field tensor.
    """

    shape: Tuple[int, ...]
    grid_to_point: np.ndarray
    point_to_grid: np.ndarray


def _base_cubical(coords: torch.Tensor, decimals: int = 6) -> _CubicalGrid:
    """Recover the regular-grid layout of ``coords`` for the cubical complex.

    The counterpart of :func:`_base_simplices`: the layout depends only on the
    (fixed) point coordinates, so callers build it **once** and reuse it across
    every field, slice line and homological degree.

    Each axis is min-max normalized and rounded to ``decimals`` before its unique
    values are taken, so floating-point noise in the stored coordinates cannot
    split one grid line into several distinct values, and axes with a single
    unique value (the constant z-plane that both datasets use to embed their 2D
    grids in 3D coordinates) are dropped. The per-axis ranks then give a
    row-major cell index per point; requiring that index to be a permutation of
    ``range(N)`` verifies that the points really do form a complete
    tensor-product grid with exactly one point per cell.

    The layout is memoized against the coordinate contents, so the repeated calls
    a training loop makes with the same fixed grid resolve to one construction.

    Raises:
        ValueError: if ``coords`` is not a complete regular tensor-product grid,
            in which case the Alpha-complex backend is the applicable one.
    """
    return _cached_by_coords(f"cubical:{decimals}", coords, lambda: _build_cubical(coords, decimals))


def _build_cubical(coords: torch.Tensor, decimals: int) -> _CubicalGrid:
    """Uncached body of :func:`_base_cubical`."""
    pts = torch.squeeze(coords).detach().cpu().to(torch.float64).numpy()
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.ndim != 2:
        raise ValueError(f"coords must be (N, D); got shape {tuple(pts.shape)}.")

    n_points = int(pts.shape[0])
    shape: List[int] = []
    ranks: List[np.ndarray] = []
    for axis in range(pts.shape[1]):
        column = pts[:, axis]
        lo = float(column.min())
        span = float(column.max()) - lo
        if span <= 0.0:
            continue  # degenerate axis: a constant coordinate carries no grid direction
        quantized = np.round((column - lo) / span, decimals)
        unique = np.unique(quantized)
        if unique.size <= 1:
            continue
        shape.append(int(unique.size))
        ranks.append(np.searchsorted(unique, quantized))

    if not shape:
        raise ValueError(
            "The cubical backend requires gridded coordinates, but every coordinate "
            "axis is constant."
        )
    if int(np.prod(shape)) != n_points:
        raise ValueError(
            f"The cubical backend requires a complete tensor-product grid: the unique "
            f"coordinate values per axis give a {tuple(shape)} grid "
            f"({int(np.prod(shape))} cells) but there are {n_points} points. Use the "
            f"Alpha-complex mode for scattered point clouds."
        )

    point_to_grid = np.ravel_multi_index(tuple(ranks), tuple(shape)).astype(np.int64)
    grid_to_point = np.argsort(point_to_grid, kind="stable").astype(np.int64)
    if not np.array_equal(point_to_grid[grid_to_point], np.arange(n_points)):
        raise ValueError(
            "The cubical backend requires exactly one point per grid cell, but the "
            f"detected {tuple(shape)} grid has duplicate/empty cells. Use the "
            "Alpha-complex mode for scattered point clouds."
        )
    return _CubicalGrid(tuple(shape), grid_to_point, point_to_grid)


def _cubical_generators(
    values_np: np.ndarray,
    grid: _CubicalGrid,
    dims: Sequence[int],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Vertex generators of the cubical lower-star persistence of ``values_np``.

    The cubical analogue of :func:`_lower_star_generators`, with the same return
    contract so the two backends are interchangeable. The field is permuted into
    grid order and handed to GUDHI as *vertex* filtration values (the
    V-construction: every non-vertex cell takes the max over its vertices, which
    is exactly the lower-star convention); persistence is computed once and the
    pairs for every requested degree in ``dims`` are read off that single
    reduction, so H0 and H1 cost one reduction rather than two.

    GUDHI interprets a flat cell array in Fortran order, so the C-order grid
    layout is declared with its shape reversed -- the convention used by GUDHI's
    own differentiable cubical layer. The returned vertex indices then index the
    C-order grid array and are mapped back to point indices through
    ``grid.grid_to_point``.

    Returns one ``(finite, essential)`` pair per entry of ``dims`` (in order):

        - ``finite``: integer array (n, 2) of the (birth vertex, death vertex)
          *point* indices of the finite bars,
        - ``essential``: integer array (k,) of the birth-vertex point indices of
          the essential (never-dying) bars.

    As in the Alpha-complex backend everything here is purely combinatorial: it
    runs on the *detached* field values and carries no gradient; the caller turns
    the returned indices back into differentiable coordinates by gathering from
    the live tensor with :func:`_lower_star_diagram_tensor`.
    """
    cells = np.ascontiguousarray(values_np[grid.grid_to_point], dtype=np.float64)
    cc = gudhi.CubicalComplex(vertices=cells, dimensions=grid.shape[::-1])
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    finite_by_dim, essential_by_dim = cc.vertices_of_persistence_pairs()

    g2p = grid.grid_to_point
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for dim in dims:
        if 0 <= dim < len(finite_by_dim) and len(finite_by_dim[dim]):
            finite = g2p[np.asarray(finite_by_dim[dim], dtype=np.int64).reshape(-1, 2)]
        else:
            finite = np.zeros((0, 2), dtype=np.int64)
        if 0 <= dim < len(essential_by_dim) and len(essential_by_dim[dim]):
            essential = g2p[np.asarray(essential_by_dim[dim], dtype=np.int64).reshape(-1)]
        else:
            essential = np.zeros((0,), dtype=np.int64)
        out.append((finite, essential))
    return out


def compute_cubical_adjacency_matrix(coords: torch.Tensor) -> csr_matrix:
    """Grid adjacency matrix of a regular point cloud (the cubical 1-skeleton).

    The counterpart of :func:`compute_adjacency_matrix`, which returns the edges
    of the Alpha complex. Here every point is joined to its axis-neighbors on the
    grid recovered by :func:`_base_cubical` -- 4-connectivity in 2D -- which is
    exactly the edge set the cubical persistence reduces over, so connected
    components drawn from this matrix match the H0 bars the cubical distances
    actually measure.

    Args:
        coords (torch.Tensor): The coordinates of the points, shape (N, D); must
            form a complete regular grid.

    Returns:
        csr_matrix: Symmetric (N, N) adjacency matrix in point index space.
    """
    grid = _base_cubical(coords)
    n_points = int(grid.grid_to_point.shape[0])
    cells = np.arange(n_points, dtype=np.int64)
    multi_index = np.unravel_index(cells, grid.shape)

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    for axis, extent in enumerate(grid.shape):
        # Row-major stride: how far the flat cell index moves per step along `axis`.
        stride = int(np.prod(grid.shape[axis + 1:])) if axis + 1 < len(grid.shape) else 1
        interior = multi_index[axis] < extent - 1
        lo = grid.grid_to_point[cells[interior]]
        hi = grid.grid_to_point[cells[interior] + stride]
        rows += [lo, hi]
        cols += [hi, lo]

    if not rows:
        return csr_matrix((n_points, n_points), dtype=np.uint8)
    row_idx = np.concatenate(rows)
    col_idx = np.concatenate(cols)
    data = np.ones(row_idx.shape[0], dtype=np.uint8)
    return csr_matrix((data, (row_idx, col_idx)), shape=(n_points, n_points))

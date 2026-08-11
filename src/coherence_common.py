"""
Shared low-level utilities for the topological coherence distance modes.

The five coherence distances (gradient / persistence / hilbert / rank / fibered)
each live in their own module. This file collects the geometry and persistence
primitives they have in common so there is a single source of truth for:

- the fixed simplicial complex of the point cloud (``compute_simplex_tree`` /
  ``compute_adjacency_matrix``),
- the shared 2D grid + off-diagonal reduction used by the rasterized
  multiparameter invariants (``_regular_grid`` / ``_offdiag_mean``),
- the fan of monotone slice lines used by both fibered implementations, either
  evenly spaced or randomly drawn (``_fibered_line_fan``), and
- the "detach the combinatorics, keep the geometry" machinery that makes the
  single-parameter persistence and fibered-barcode distances autograd
  differentiable (``_base_simplices`` / ``_lower_star_generators`` /
  ``_lower_star_diagram_tensor`` / ``_diagram_wasserstein_diff``), and
- the cubical counterpart of that machinery for datasets that live on a regular
  grid (``_base_cubical`` / ``_cubical_generators`` /
  ``compute_cubical_adjacency_matrix``), shared by the ``*_dist_cubical`` modes.
"""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import gudhi
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix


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

def _regular_grid(values_a: np.ndarray, values_b: np.ndarray, resolution: int) -> List[np.ndarray]:
    """Build a shared 2D regular grid spanning the combined range of two value stacks.

    Each ``values_*`` argument concatenates the generated and reference samples
    for one field, so the resulting grid is identical for the generated and
    reference fields being compared. Evaluating both Hilbert functions on this
    common grid is what makes their pointwise difference meaningful.
    """
    axes: List[np.ndarray] = []
    for vals in (values_a, values_b):
        lo = float(np.min(vals))
        hi = float(np.max(vals))
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            hi = lo + 1e-6
        axes.append(np.linspace(lo, hi, int(resolution), dtype=np.float64))
    return axes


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
    """Reusable Alpha-complex simplex tree plus its simplices' vertex indices.

    ``tree`` is a GUDHI :class:`~gudhi.SimplexTree` holding the fixed Alpha-complex
    topology; its filtration values are placeholders re-assigned per call by
    :func:`_lower_star_generators`. ``simplices`` lists each simplex's vertex
    indices in the same order, so the lower-star filtration can be assigned back to
    the tree. ``vertex_idx`` is a dense ``(n_simplices, max_dim + 1)`` int array of
    the same vertex indices, with each row right-padded by repeating its first
    vertex (a no-op for a max), so the lower-star value of *every* simplex can be
    read off the field values in a single vectorized ``values[vertex_idx].max(1)``
    instead of one ``numpy.max`` per simplex -- the dominant cost of the fibered
    inner loop, which invokes the reduction hundreds of times per field.
    """

    tree: "gudhi.SimplexTree"
    simplices: List[List[int]]
    vertex_idx: np.ndarray


def _base_simplices(coords: torch.Tensor) -> _BaseComplex:
    """Build the reusable lower-star simplex tree for the Alpha complex of ``coords``.

    The complex depends only on the (fixed) point coordinates, so the GUDHI simplex
    tree is constructed **once** here (the costly step) and reused across every
    field, slice line, and homological degree. Each differentiable call merely
    re-assigns per-simplex lower-star filtration values on this tree via
    :func:`_lower_star_generators` instead of rebuilding it, which is a large saving
    in the fibered inner loop where the reduction is invoked hundreds of times.
    """
    tree = compute_simplex_tree(coords)
    simplices = [list(simplex) for simplex, _ in tree.get_filtration()]
    width = max((len(s) for s in simplices), default=1)
    vertex_idx = np.empty((len(simplices), width), dtype=np.int64)
    for k, s in enumerate(simplices):
        vertex_idx[k, : len(s)] = s
        vertex_idx[k, len(s) :] = s[0]  # pad by repeating a vertex; max is unchanged
    return _BaseComplex(tree, simplices, vertex_idx)


def _lower_star_generators(
    values_np: np.ndarray,
    base: _BaseComplex,
    dims: Sequence[int],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Vertex generators of the lower-star persistence of ``values_np`` for several dims.

    Re-assigns every simplex of the prebuilt :class:`_BaseComplex` tree its
    coordinatewise-max filtration over its vertices' ``values_np`` (the lower-star
    convention), computes the persistence *once*, and reads off
    ``lower_star_persistence_generators`` for every requested homological degree in
    ``dims``. Reusing the shared tree (built once in :func:`_base_simplices`) avoids
    reconstructing the simplex tree on every call. Computing all degrees from a
    single persistence pass is what lets callers obtain, e.g., the H0 and H1
    fibered barcodes for the price of one reduction.

    Returns one ``(finite, essential)`` pair per entry of ``dims`` (in order):

        - ``finite``: integer array (n, 2) of the (birth vertex, death vertex)
          indices of the finite bars,
        - ``essential``: integer array (k,) of the birth-vertex indices of the
          essential (never-dying) bars.

    Everything here is purely combinatorial -- it is evaluated on the *detached*
    field values and carries no gradient; the caller turns the returned vertex
    indices back into differentiable coordinates by gathering from the live tensor.
    """
    st = base.tree
    filtration = values_np[base.vertex_idx].max(axis=1)
    for simplex, value in zip(base.simplices, filtration.tolist()):
        st.assign_filtration(simplex, value)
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
    is ``None`` the essential bars are dropped (matching the finite-only
    persistence diagrams compared by the single-parameter persistence distance).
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


def _diagram_wasserstein_diff(
    dgm_gen: torch.Tensor,
    dgm_ref: torch.Tensor,
    order: float = 1.0,
    metric: str = "l2",
) -> torch.Tensor:
    """Differentiable order-``order`` Wasserstein distance between two diagrams.

    ``dgm_*`` are (n, 2) birth/death tensors. The optimal partial matching (points
    matched to each other or to the diagonal) is solved with the Hungarian
    algorithm on the *detached* coordinates -- the combinatorial part -- after
    which the matched transport cost is recomputed from the live tensors, so the
    returned scalar is differentiable with the correct (sub)gradient.

    ``metric`` selects the ground metric / diagonal convention:

        - ``"l2"``: L2 ground metric, diagonal cost ``|d - b| / sqrt(2)``. This
          reproduces ``gudhi.wasserstein.wasserstein_distance(..., internal_p=2)``
          exactly and is used by the per-field persistence distance.
        - ``"l1"``: L1 ground metric ``|Δb| + |Δd|`` with diagonal cost equal to the
          bar length ``d - b``. This reproduces the fibered per-line barcode
          Wasserstein distance.
    """
    m, n = dgm_gen.shape[0], dgm_ref.shape[0]
    if m == 0 and n == 0:
        return dgm_gen.new_zeros(())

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

    gen_d = dgm_gen.detach()
    ref_d = dgm_ref.detach()
    size = m + n
    cost = np.zeros((size, size), dtype=np.float64)
    if m and n:
        pair_cost = _pair(gen_d[:, None, :], ref_d[None, :, :])
        cost[:m, :n] = (pair_cost ** order).cpu().numpy()
    if m:
        gen_diag = (_diag(gen_d) ** order).cpu().numpy()
        cost[:m, n:] = np.broadcast_to(gen_diag[:, None], (m, m))
    if n:
        ref_diag = (_diag(ref_d) ** order).cpu().numpy()
        cost[m:, :n] = np.broadcast_to(ref_diag[None, :], (n, n))

    row_idx, col_idx = linear_sum_assignment(cost)

    # Split the (detached) matching into its three transport groups and recompute
    # each group's cost from the live tensors with a single batched gather, rather
    # than looping one matched pair at a time. ``gen``/``ref`` diagonal rows and
    # columns lie at indices >= m / >= n respectively; the diagonal-diagonal block
    # (r >= m and c >= n) contributes nothing and is dropped.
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
        terms.append(_pair(dgm_gen[gi], dgm_ref[ri]) ** order)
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
# ``_lower_star_generators`` exactly -- same roles, same return contract -- so the
# two backends are interchangeable and ``_lower_star_diagram_tensor`` /
# ``_diagram_wasserstein_diff`` are reused unchanged by both.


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

    Raises:
        ValueError: if ``coords`` is not a complete regular tensor-product grid,
            in which case the Alpha-complex backend is the applicable one.
    """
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

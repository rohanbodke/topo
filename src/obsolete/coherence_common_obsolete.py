"""
Shared primitives used only by the retired coherence modes.

These lived in :mod:`coherence_common` until that module was narrowed to the
machinery the ``*_satloss`` modes actually reach. Nothing in the satloss path
calls anything here:

- :func:`_diagram_wasserstein_diff` -- the **plain** (non-spatially-aware) diagram
  Wasserstein distance, used by the four plain persistence/fibered modes in this
  package. The satloss modes use :func:`coherence_common._plan_spatial_matching`
  plus :func:`coherence_common._apply_matching_plan` instead, which add the
  creator-separation term to the bar-to-bar cost. At ``lambda_spatial=0.0`` those
  two reduce to exactly this function -- that equivalence is what the plain modes
  are kept around to check.
- :func:`_regular_grid` -- the shared rasterization grid for the multiparameter
  invariants, used only by :mod:`obsolete.hilbert_dist` and
  :mod:`obsolete.rank_dist`.

One exp script also imports :func:`_diagram_wasserstein_diff` from here
(``exp/compute_fibered_barcode.py``), since the barcodes it dumps are those of the
plain ``fibered_dist`` mode.

The ground-metric helpers these build on (``_metric_fns``) stay in
:mod:`coherence_common`, because the satloss matching uses them too.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from coherence_common import _metric_fns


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
          exactly.
        - ``"l1"``: L1 ground metric ``|Δb| + |Δd|`` with diagonal cost equal to the
          bar length ``d - b``. This reproduces the fibered per-line barcode
          Wasserstein distance, and is what every current caller uses.
    """
    m, n = dgm_gen.shape[0], dgm_ref.shape[0]
    if m == 0 and n == 0:
        return dgm_gen.new_zeros(())

    _diag, _pair = _metric_fns(metric)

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

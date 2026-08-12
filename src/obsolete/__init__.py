"""
Superseded coherence modes, kept importable.

Two groups of retired modules live here. All of them are *moved*, not deleted,
and all stay registered in :data:`coherence_dist.COHERENCE_REGISTRY`, so
``evaluate_coherence.py --coherence-mode <name>`` still runs every one of them.

Group 1: the plain persistence and fibered distances
----------------------------------------------------

    - :mod:`obsolete.persistence_dist`         (Alpha complex)
    - :mod:`obsolete.persistence_dist_cubical` (cubical complex)
    - :mod:`obsolete.fibered_dist`             (Alpha complex)
    - :mod:`obsolete.fibered_dist_cubical`     (cubical complex)

These were the training objectives before the spatially-aware SATLoss variants
(:mod:`persistence_satloss`, :mod:`persistence_satloss_cubical`,
:mod:`fibered_satloss`, :mod:`fibered_satloss_cubical`) landed in training, and
nothing new is trained against them.

Every satloss mode reduces to its plain twin here **exactly**: at
``lambda_spatial=0.0`` under the default ``spatial_mode="multiplicative"`` the
spatial weight becomes the constant 1, and the four pairs agree bitwise in value
and gradient. All eight modules use the L1 ground metric on fields min-max
normalized against their reference. That equivalence is the main reason this group
stays runnable -- it is a claim several docstrings make, and it is only checkable
while both sides can still be executed.

The persistence pair did not always agree: ``persistence_dist`` and
``persistence_dist_cubical`` used the L2 ground metric on un-normalized values
until they were aligned with their satloss twins. Distances they report are
therefore on a different scale than in runs that predate that change -- the older
L2 numbers are recoverable from git history, not by re-running these modes.

Group 2: the pre-fibered coherence measures
-------------------------------------------

    - :mod:`obsolete.gradient_dist` -- soft ridge/skeleton overlap plus gradient-
      direction alignment, with gradients from a thin-plate-spline RBF fit. Not a
      topological measure at all; it predates the persistence work.
    - :mod:`obsolete.hilbert_dist` -- distance between the Hilbert functions of the
      2-parameter lower-star bifiltration of a field pair (``multipers``).
    - :mod:`obsolete.rank_dist`    -- distance between delta-offset rank invariants
      of the same bifiltration, a strictly finer summary than the Hilbert function
      (``multipers``).

The last two were the first attempts at a *cross-field* coherence measure and are
superseded by the fibered family, which fibers the same bifiltration along a fan of
monotone lines and is differentiable -- these two are not, so neither can serve as
a training objective. Both also carry the ``multipers`` dependency, whose compiled
extension needs a newer ``libstdc++`` than the login nodes provide; if importing
them fails with a ``GLIBCXX`` error, prepend ``$CONDA_PREFIX/lib`` to
``LD_LIBRARY_PATH`` as the job scripts do. :mod:`fibered_dist_multipers` also
depends on ``multipers`` but is *not* retired: it is the reference implementation
the differentiable fibered modes are verified against.

Notes for callers
-----------------
Nothing outside this package imports these modules except the mode registry in
:mod:`coherence_dist` and two historical experiment drivers under ``src/exp``. The
satloss modules do **not** depend on them -- the shared machinery they all build on
lives in :mod:`coherence_common`.

Import path note: these modules import their dependencies flatly
(``from coherence_common import ...``), which resolves because every entry point
puts ``src/`` on ``sys.path``. Import them as ``from obsolete.persistence_dist
import ...`` rather than relocating them back onto the flat namespace.
"""

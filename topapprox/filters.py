"""User-facing filters for arrays and graph signals.

All of them do the same three things: turn the input into a filtration (values
plus edges), hand it to a backend to obtain a :class:`~topapprox.merge_tree.MergeTree`,
and map the tree's answers back to the caller's layout.

What a filter removes is described by a criterion on basins; see
:mod:`topapprox.criteria`.  A number ``epsilon`` is short for
``persistence < epsilon``, the low-persistence filter.

Filtering ``1``-dimensional features is filtering ``0``-dimensional features of
the negated signal on the dual complex, so a single ``dual`` flag covers both.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .backends import resolve_backend
from .basins import BasinHierarchy
from .graph import GraphWithFaces
from .grids import grid_boundary, grid_faces
from .merge_tree import MergeTree
from .metrics import (
    _distance, _height_distribution, _indices, _pooled_profiles, _profiles, _soft_profiles,
)

__all__ = [
    "ImageFilter",
    "GraphFilter",
    "TopologicalFilter",
    "bands",
    "filter",
    "persistence_diagram",
]


class TopologicalFilter:
    """Shared front end: build the merge tree once, then answer queries about it."""

    def __init__(self, *, dual: bool = False, method: str = "auto") -> None:
        self.dual = bool(dual)
        self.backend = resolve_backend(method)
        self._tree: MergeTree | None = None

    @property
    def method(self) -> str:
        return self.backend.name

    @property
    def tree(self) -> MergeTree:
        """The merge tree of the filtration, built on first access."""
        if self._tree is None:
            self._tree = self._build_tree()
        return self._tree

    def _build_tree(self) -> MergeTree:
        raise NotImplementedError

    def _restore(self, values: NDArray[np.float64]) -> np.ndarray:
        """Map per-tree-vertex values back to the caller's signal layout."""
        raise NotImplementedError

    def filter(self, criterion, *, rule: str = "min"):
        """The signal with the basins selected by ``criterion`` filled.

        ``criterion`` is a :class:`~topapprox.criteria.Criterion`, e.g.
        ``(persistence < 0.1) & (area < 50)``, or a number ``epsilon``, short for
        ``persistence < epsilon``.  Removed basins are filled up to the level
        at which they merge, which raises the signal (lowers it, for a dual
        filter) by at most the largest persistence removed; every other
        feature keeps its persistence pair.  ``rule`` says what happens to
        basins nested in removed ones; see
        :meth:`~topapprox.merge_tree.MergeTree.removed_basins`.
        """
        return self._restore(self.tree.filter(criterion, rule=rule))

    def split(self, criterion, *, rule: str = "min") -> tuple[np.ndarray, np.ndarray]:
        """``(kept, removed)``: the filtered signal and what filtering took away.

        ``kept`` is :meth:`filter` and ``removed = signal - kept``, so the two
        add up to the signal (up to rounding), and the removed basins are
        carried by ``removed`` alone:

        * the persistence pairs of ``kept`` are those of the surviving basins;
        * those of ``removed`` are those of the removed basins, with the same
          persistence: each removed basin is translated so that the topmost
          removed basin containing it dies at ``0``.  For a primal filter the
          deepest one becomes the essential class of ``removed``.

        ``removed`` is ``<= 0`` (``>= 0`` for a dual filter), and its
        magnitude is below the largest persistence removed.  So
        ``split(epsilon)`` separates the features of persistence below
        ``epsilon`` (``removed``) from the others (``kept``).
        """
        kept = self.filter(criterion, rule=rule)
        return kept, self._basin_signal() - kept

    def bands(self, criteria: Iterable, *, rule: str = "min") -> np.ndarray:
        """Decompose the signal into the features removed by successive criteria.

        ``criteria`` ``c_1, ..., c_k`` must remove nested sets of basins: each
        removes every basin that the previous one removes, as increasing
        persistence thresholds do.  Returns ``k + 1`` arrays stacked along a
        new first axis, which add up to the signal (up to rounding):

        * band ``0`` is what ``c_1`` removes, ``signal - filter(c_1)``;
        * band ``i`` is what ``c_{i+1}`` removes beyond ``c_i``,
          ``filter(c_i) - filter(c_{i+1})``;
        * band ``k`` is ``filter(c_k)``, what survives them all.

        Each band carries exactly the persistence pairs of its basins, as in
        :meth:`split`.  For thresholds ``a < b``, ``low, mid, high =
        bands([a, b])`` holds the features of persistence below ``a``, in
        ``[a, b)``, and at least ``b`` (with the essential ones).
        """
        if not isinstance(criteria, Iterable) or isinstance(criteria, str):
            raise TypeError("bands expects a sequence of criteria; use split for a single one.")
        criteria = list(criteria)
        if not criteria:
            raise ValueError("bands needs at least one criterion.")
        removed = [self.tree.removed_basins(criterion, rule=rule) for criterion in criteria]
        for i, (inner, outer) in enumerate(zip(removed, removed[1:])):
            if np.any(inner & ~outer):
                raise ValueError(
                    f"Criterion {i + 1} keeps basins that criterion {i} removes; bands need "
                    "nested removals, e.g. increasing persistence thresholds."
                )
        levels = [self._basin_signal()] + [self.filter(c, rule=rule) for c in criteria]
        parts = [upper - lower for upper, lower in zip(levels, levels[1:])]
        return np.stack(parts + [levels[-1]])

    def basin_map(self, criterion=0.0, *, rule: str = "min"):
        """Birth value of the basin each sample belongs to once ``criterion`` is applied."""
        return self._restore(self.tree.basin_map(criterion, rule=rule))

    def _basin_signal(self):
        """Original sample values/layout, excluding all auxiliary vertices."""
        raise NotImplementedError

    def basin_labels(self, criterion=0.0, *, rule: str = "min"):
        """Integer birth-vertex IDs, even for equal births and dual filtrations.

        IDs are local to this tree. Use ``basin_hierarchy().labels()`` for
        compact row indices suitable for indexing node feature arrays.
        """
        signal = self._basin_signal()
        labels = self.tree.basin_representatives(criterion, rule=rule)
        return labels[: signal.size].reshape(signal.shape)

    def basin_hierarchy(self, criterion=0.0, *, rule: str = "min") -> BasinHierarchy:
        """Attributed nested regions of the basins that ``criterion`` keeps.

        Reuses the already-built merge tree.
        """
        return BasinHierarchy(
            self.tree, self._basin_signal(), criterion, rule=rule, dual=self.dual
        )

    @property
    def merge_index(self):
        """Full, unpruned merge-height index; input samples must be finite.

        Inputs and tree arrays must be treated as immutable after first access.
        Dual queries use the negated filtration coordinates without restoration.
        """
        signal = self._basin_signal()
        if signal.size == 0 or not np.isfinite(signal).all():
            raise ValueError("Merge-height features require nonempty finite input samples.")
        return self.tree.merge_index

    def merge_height(self, pairs):
        """Minimax connection heights for original-sample flat index pairs.

        Input shape (..., 2), output shape (...). Values are in filtration units:
        the diagonal is signal for primal filters and -signal for dual filters.
        Auxiliary face/hole vertices are never accepted as sample indices.
        """
        pairs = _indices(pairs, self._basin_signal().size, pairs=True)
        return self.merge_index.query(pairs)

    def spatial_merge_profiles(self, anchors, *, normalize=True, chunk_size=65536):
        """Return domain_shape + (K,) connection heights to K fixed sample anchors.

        Anchors are flat integer indices. By default divide channels by sqrt(K),
        giving a per-pixel Euclidean perturbation bound of ||f-g||_infinity.
        Use the same anchors and domain for every image. Repeated anchors are
        allowed; features are generally lossy. Query scratch space is chunked,
        but the explicitly requested output occupies N*K floating-point values.
        """
        signal = self._basin_signal()
        values = _profiles(self.merge_index, signal.size, anchors,
                           normalize=normalize, chunk_size=chunk_size)
        return values.reshape(signal.shape + (values.shape[-1],))

    def soft_component_profiles(self, levels, bandwidth, *, anchors=None, chunk_size=65536):
        """Smooth connected-area fractions with shape domain_shape + (len(levels),).

        At x and t, average sigmoid((t-C(x,a))/bandwidth) over anchors a. The
        default uses every original sample, giving a smooth area-fraction map.
        Supplying shared fixed anchors gives an empirical approximation. Each
        output channel is 1/(4*bandwidth)-Lipschitz in the input supremum norm
        on a fixed domain. Levels use filtration coordinates, also for duals.
        At exact merge heights the zero-bandwidth limit uses half weight; away
        from those heights it recovers the connected-component fraction.
        No full N*N matrix is constructed, though exact all-sample work is quadratic.
        """
        signal = self._basin_signal()
        values = _soft_profiles(self.merge_index, signal.size, levels, bandwidth,
                                anchors, chunk_size)
        return values.reshape(signal.shape + (values.shape[-1],))

    def _check_merge_domain(self, other):
        if not isinstance(other, TopologicalFilter):
            raise TypeError("Expected another image or graph filter.")
        if self.dual != other.dual or self._basin_signal().shape != other._basin_signal().shape:
            raise ValueError("Distances require the same sample layout and dual convention.")
        if isinstance(self, ImageFilter) and isinstance(other, ImageFilter):
            return
        if isinstance(self, GraphFilter) and isinstance(other, GraphFilter):
            def topology(graph):
                edges = graph.dual_edges if self.dual else graph.edges
                n = len(graph.dual_values) if self.dual else graph.n_vertices
                # Face and hole apexes can have identical adjacency but use
                # different value-extension rules. Their roles must also agree.
                faces = len(graph.faces) if self.dual and not graph.is_triangulated else 0
                return n, faces, np.unique(np.sort(edges, axis=1), axis=0)
            n, faces_a, a = topology(self.graph)
            m, faces_b, b = topology(other.graph)
            if n == m and faces_a == faces_b and np.array_equal(a, b):
                return
        raise ValueError("Distances require identical labeled graph topology and filter family.")

    def merge_height_distribution(self):
        """Return sorted heights and integer counts for all N*N ordered sample pairs.

        The diagonal is included; auxiliary vertices have zero sample mass.
        Counts sum to N*N. This distribution forgets spatial labels and is not
        a complete hierarchy invariant. A union sweep computes it without
        enumerating pairs, in O(n log n) time and O(n) extra space after the
        merge index is built. Returned arrays are independent of the tree.
        """
        return _height_distribution(self.merge_index, self._basin_signal().size)

    def pooled_component_profiles(self, levels, bandwidth):
        """Mean soft component-area features, one value per fixed filtration level.

        Exactly equals soft_component_profiles(levels, bandwidth).mean over
        all sample axes. Uses a weighted connection-height distribution, avoiding
        quadratic pair enumeration. Each coordinate is 1/(4*bandwidth)-Lipschitz
        in the input supremum norm on a fixed domain. Divide the vector by
        sqrt(len(levels)) for the same Euclidean bound.

        Pooling discards spatial location, and is invariant to graph relabeling
        that preserves original-sample mass. This does not by itself guarantee
        invariance to arbitrary interpolated warps or preserve every hierarchy.
        Dual outputs and levels remain in negated filtration coordinates.
        """
        heights, counts = self.merge_height_distribution()
        return _pooled_profiles(heights, counts, levels, bandwidth)

    def hierarchy_distance(self, other, *, p=2, pairs=None, chunk_size=65536):
        """Normalized Lp distance of spatially labeled merge-height matrices.

        With pairs=None, averages over ALL N*N ordered pairs, including the
        diagonal; p=infinity takes their maximum. This is a metric on full
        labeled hierarchies, bounded by ||f-g||_infinity on a fixed graph. With
        all original samples labeled, p=infinity equals that input norm.

        Explicit pairs select a generally non-separating pseudometric. Reuse
        the same pairs across comparisons. Uniform iid ordered pairs estimate
        the full p-th power without bias; the p-th root need not be unbiased.
        Arbitrary pairs carry no approximation-error guarantee. Both modes
        stream query batches; exact all-pair work remains quadratic.
        """
        self._check_merge_domain(other)
        return _distance(self.merge_index, other.merge_index, self._basin_signal().size,
                         p=p, pairs=pairs, chunk_size=chunk_size)

    def diagram(self, *, reduced: bool = True) -> NDArray[np.float64]:
        """Persistence pairs with columns :data:`~topapprox.merge_tree.DIAGRAM_COLUMNS`."""
        rows = self.tree.diagram(reduced=reduced)
        if not self.dual or rows.shape[0] == 0:
            return rows
        # The dual tree filters -signal, so its pairs read backwards.
        flipped = rows.copy()
        flipped[:, 0], flipped[:, 1] = -rows[:, 1], -rows[:, 0]
        flipped[:, 2], flipped[:, 3] = rows[:, 3], rows[:, 2]
        return flipped


class ImageFilter(TopologicalFilter):
    """Topological filtering of a signal sampled on a 1-D, 2-D or 3-D grid.

    Parameters
    ----------
    array
        The signal.  ``dual=False`` treats it with the ``2d`` axis-aligned
        neighbourhood (connected components), ``dual=True`` with full ``3^d - 1``
        connectivity plus a point at infinity (cycles / cavities).
    method
        ``"auto"``, ``"cpp"``, ``"numba"`` or ``"python"``.
    """

    def __init__(self, array: ArrayLike, *, dual: bool = False, method: str = "auto") -> None:
        signal = np.ascontiguousarray(array, dtype=np.float64)
        if signal.ndim not in (1, 2, 3):
            raise ValueError(f"Expected a 1-D, 2-D or 3-D array, got shape {signal.shape}.")
        super().__init__(dual=dual, method=method)
        self.signal = signal
        self.shape = signal.shape
        self.n_cells = signal.size

    def __repr__(self) -> str:
        return f"ImageFilter(shape={self.shape}, dual={self.dual}, method={self.method!r})"

    def _build_tree(self) -> MergeTree:
        values = -self.signal.ravel() if self.dual else self.signal.ravel()
        if self.dual:  # the point at infinity, born before everything else
            values = np.concatenate((values, [-np.inf]))
        parent, linking_vertex, root = self.backend.reduce_grid(values, self.shape, dual=self.dual)
        return MergeTree(values, parent, linking_vertex, root, n_samples=self.n_cells)

    def _restore(self, values: NDArray[np.float64]) -> np.ndarray:
        out = values[: self.n_cells]
        return (-out if self.dual else out).reshape(self.shape)

    def _basin_signal(self):
        return self.signal


class GraphFilter(TopologicalFilter):
    """Topological filtering of a signal on a :class:`~topapprox.graph.GraphWithFaces`."""

    def __init__(
        self, graph: GraphWithFaces, *, dual: bool = False, method: str = "auto"
    ) -> None:
        if not isinstance(graph, GraphWithFaces):
            raise TypeError("graph must be a GraphWithFaces; see GraphFilter.from_faces.")
        super().__init__(dual=dual, method=method)
        self.graph = graph
        self.shape: tuple[int, ...] | None = None

    @classmethod
    def from_faces(
        cls,
        faces: Iterable[Sequence[int]],
        holes: Iterable[Sequence[int]] = (),
        signal: ArrayLike | None = None,
        *,
        edges: ArrayLike | None = None,
        is_triangulated: bool = False,
        dual: bool = False,
        method: str = "auto",
    ) -> "GraphFilter":
        """Build the graph from its cells and filter the signal on it."""
        graph = GraphWithFaces(
            faces, holes, signal, edges=edges, is_triangulated=is_triangulated
        )
        return cls(graph, dual=dual, method=method)

    @classmethod
    def from_array(
        cls, array: ArrayLike, *, dual: bool = False, method: str = "auto"
    ) -> "GraphFilter":
        """Filter a 1-D or 2-D array through its canonical graph-with-faces structure."""
        signal = np.ascontiguousarray(array, dtype=np.float64)
        graph = GraphWithFaces(
            grid_faces(signal.shape), [grid_boundary(signal.shape)], signal.ravel()
        )
        instance = cls(graph, dual=dual, method=method)
        instance.shape = signal.shape
        return instance

    def __repr__(self) -> str:
        return f"GraphFilter({self.graph!r}, dual={self.dual}, method={self.method!r})"

    def _build_tree(self) -> MergeTree:
        if self.dual:
            values, edges = -self.graph.dual_values, self.graph.dual_edges
        else:
            values, edges = self.graph.signal, self.graph.edges
        parent, linking_vertex, root = self.backend.reduce_edges(values, edges)
        return MergeTree(
            values, parent, linking_vertex, root, n_samples=self.graph.n_vertices
        )

    def _restore(self, values: NDArray[np.float64]) -> np.ndarray:
        out = values[: self.graph.n_vertices]
        out = -out if self.dual else out
        return out.reshape(self.shape) if self.shape is not None else out

    def _basin_signal(self):
        return self.graph.signal.reshape(self.shape) if self.shape is not None else self.graph.signal

    def basin_hierarchy(self, criterion=0.0, *, rule: str = "min") -> BasinHierarchy:
        """Attributed nested regions of the basins that ``criterion`` keeps.

        Reuses the already-built merge tree. The hierarchy keeps a reference to
        the graph, for drawing, unless the graph was made from an array.
        """
        return BasinHierarchy(
            self.tree, self._basin_signal(), criterion, rule=rule, dual=self.dual,
            graph=self.graph if self.shape is None else None,
        )

    def with_dual(self, dual: bool) -> "GraphFilter":
        """The same graph and backend, filtered in the other degree."""
        if dual == self.dual:
            return self
        twin = GraphFilter(self.graph, dual=dual, method=self.method)
        twin.shape = self.shape
        return twin

    def diagrams(self) -> list[NDArray[np.float64]]:
        """``[H0, H1]`` persistence diagrams as ``(n, 2)`` birth/death arrays.

        The ``H0`` diagram includes the essential class of the global minimum.
        A list, so it can go straight into ``persim.plot_diagrams``.
        """
        primal = self.with_dual(False).diagram(reduced=False)
        dual = self.with_dual(True).diagram(reduced=True)
        return [primal[:, :2], dual[:, :2]]


# ----------------------------------------------------------------------
# One-shot helpers
# ----------------------------------------------------------------------


def _criteria(criterion, steps: tuple[str, ...]) -> tuple:
    """Resolve ``criterion`` into one criterion per filtering step."""
    if isinstance(criterion, Mapping):
        def pick(step):
            for key in (int(step), step):
                if key in criterion:
                    return criterion[key]
            raise KeyError(f"No criterion given for degree {step}.")
        return tuple(pick(step) for step in steps)
    if isinstance(criterion, (tuple, list)):
        if len(criterion) != 2:
            raise ValueError("A sequence of criteria must hold exactly two, for degrees 0 and 1.")
        return tuple(criterion[int(step)] for step in steps)
    return tuple(criterion for _ in steps)


def _make_filter(signal, *, dual: bool, method: str, template: GraphWithFaces | None):
    if template is None:
        return ImageFilter(signal, dual=dual, method=method)
    return GraphFilter(template.with_signal(signal), dual=dual, method=method)


def filter(
    signal: ArrayLike | GraphWithFaces,
    criterion,
    *,
    order: str = "01",
    rule: str = "min",
    method: str = "auto",
) -> np.ndarray:
    """Remove the basins selected by ``criterion`` from an array or a graph signal.

    Parameters
    ----------
    signal
        An array (1-D, 2-D or 3-D), or a :class:`~topapprox.graph.GraphWithFaces`
        carrying the signal to filter.
    criterion
        What to remove: a :class:`~topapprox.criteria.Criterion` or a number
        ``epsilon``, short for ``persistence < epsilon``.  Give a mapping keyed
        by ``0``/``1``, or a pair, for different criteria per degree.
    order
        Which degrees to filter and in which order, e.g. ``"01"`` for
        components (minima) first and cycles (maxima; cavities for 3-D arrays)
        second, or ``"0"`` for components only.  Each step builds the merge
        tree of the previous step's output.
    rule
        ``"min"`` or ``"max"``; see
        :meth:`~topapprox.merge_tree.MergeTree.removed_basins`.
    """
    steps = tuple(order)
    if any(step not in "01" for step in steps):
        raise ValueError(f"order must consist of '0' and '1' only, got {order!r}.")

    if isinstance(signal, GraphWithFaces):
        template, current = signal, signal.signal
    else:
        template, current = None, np.ascontiguousarray(signal, dtype=np.float64)

    for step, step_criterion in zip(steps, _criteria(criterion, steps)):
        step_filter = _make_filter(current, dual=step == "1", method=method, template=template)
        current = step_filter.filter(step_criterion, rule=rule)
    return current


def bands(
    signal: ArrayLike | GraphWithFaces,
    criteria: Iterable,
    *,
    dual: bool = False,
    rule: str = "min",
    method: str = "auto",
) -> np.ndarray:
    """Decompose an array or a graph signal into bands of features.

    ``bands(signal, [a, b])`` returns ``low, mid, high`` stacked along a new
    first axis: the features of persistence below ``a``, in ``[a, b)`` and at
    least ``b``, which add up to the signal.  Criteria other than thresholds
    are allowed as long as each removes everything the previous one removes;
    see :meth:`TopologicalFilter.bands`.  A decomposition concerns one degree
    at a time: ``dual=True`` decomposes cycles (maxima) instead of components.
    """
    if isinstance(signal, GraphWithFaces):
        front = GraphFilter(signal, dual=dual, method=method)
    else:
        front = ImageFilter(signal, dual=dual, method=method)
    return front.bands(criteria, rule=rule)


def persistence_diagram(
    signal: ArrayLike | GraphWithFaces,
    *,
    method: str = "auto",
) -> list[NDArray[np.float64]]:
    """Persistence diagrams of an array or a graph signal, as ``(n, 2)`` arrays.

    The first diagram is always ``H0`` (essential class included).  The second is
    the top-degree one: ``H1`` for graphs and 1-D/2-D arrays, ``H2`` for 3-D
    arrays.
    """
    if isinstance(signal, GraphWithFaces):
        return GraphFilter(signal, method=method).diagrams()
    array = np.ascontiguousarray(signal, dtype=np.float64)
    primal = ImageFilter(array, method=method).diagram(reduced=False)
    dual = ImageFilter(array, dual=True, method=method).diagram(reduced=True)
    return [primal[:, :2], dual[:, :2]]

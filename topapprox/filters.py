"""User-facing filters for arrays and graph signals.

All of them do the same three things: turn the input into a filtration (values
plus edges), hand it to a backend to obtain a :class:`~topapprox.merge_tree.MergeTree`,
and map the tree's answers back to the caller's layout.

Filtering ``1``-dimensional features is filtering ``0``-dimensional features of
the negated signal on the dual complex, so a single ``dual`` flag covers both.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .backends import resolve_backend
from .basins import BasinHierarchy, _epsilon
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
    "low_pers_filter",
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

    def low_pers_filter(self, epsilon: float, *, size_range: Sequence[float] | None = None):
        """Signal with every feature of persistence below ``epsilon`` removed."""
        return self._restore(self.tree.low_pers_filter(epsilon, size_range=size_range))

    def basin_map(self, epsilon: float = 0.0):
        """Birth value of the basin each sample belongs to at threshold ``epsilon``."""
        return self._restore(self.tree.basin_map(epsilon))

    def _basin_signal(self):
        """Original sample values/layout, excluding all auxiliary vertices."""
        raise NotImplementedError

    def basin_labels(self, epsilon: float = 0.0):
        """Integer birth-vertex IDs, even for equal births and dual filtrations.

        IDs are local to this tree. Use ``basin_hierarchy().labels()`` for
        compact row indices suitable for indexing node feature arrays.
        """
        signal = self._basin_signal()
        return self.tree.basin_representatives(_epsilon(epsilon))[:signal.size].reshape(signal.shape)

    def basin_hierarchy(self, epsilon: float = 0.0) -> BasinHierarchy:
        """Attributed nested regions, reusing the already-built merge tree."""
        return BasinHierarchy(self.tree, self._basin_signal(), epsilon=epsilon, dual=self.dual)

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
    """Low-persistence filtering of a signal sampled on a 1-D, 2-D or 3-D grid.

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
        return MergeTree(values, parent, linking_vertex, root)

    def _restore(self, values: NDArray[np.float64]) -> np.ndarray:
        out = values[: self.n_cells]
        return (-out if self.dual else out).reshape(self.shape)

    def _basin_signal(self):
        return self.signal


class GraphFilter(TopologicalFilter):
    """Low-persistence filtering of a signal on a :class:`~topapprox.graph.GraphWithFaces`."""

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
        return MergeTree(values, parent, linking_vertex, root)

    def _restore(self, values: NDArray[np.float64]) -> np.ndarray:
        out = values[: self.graph.n_vertices]
        out = -out if self.dual else out
        return out.reshape(self.shape) if self.shape is not None else out

    def _basin_signal(self):
        return self.graph.signal.reshape(self.shape) if self.shape is not None else self.graph.signal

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


def _thresholds(epsilon, steps: tuple[str, ...]) -> tuple[float, ...]:
    """Resolve ``epsilon`` into one threshold per filtering step."""
    if isinstance(epsilon, Mapping):
        return tuple(float(epsilon[int(step)] if int(step) in epsilon else epsilon[step])
                     for step in steps)
    if np.isscalar(epsilon):
        return tuple(float(epsilon) for _ in steps)
    values = tuple(float(value) for value in epsilon)
    if len(values) != 2:
        raise ValueError("A sequence epsilon must hold exactly two values, for H0 and H1.")
    return tuple(values[int(step)] for step in steps)


def _make_filter(signal, *, dual: bool, method: str, template: GraphWithFaces | None):
    if template is None:
        return ImageFilter(signal, dual=dual, method=method)
    return GraphFilter(template.with_signal(signal), dual=dual, method=method)


def low_pers_filter(
    signal: ArrayLike | GraphWithFaces,
    epsilon,
    *,
    order: str = "01",
    method: str = "auto",
    size_range: Sequence[float] | None = None,
) -> np.ndarray:
    """Remove low-persistence features from an array or a graph signal.

    Parameters
    ----------
    signal
        An array (1-D, 2-D or 3-D), or a :class:`~topapprox.graph.GraphWithFaces`
        carrying the signal to filter.
    epsilon
        A single threshold, a ``(eps_H0, eps_H1)`` pair, or a mapping keyed by
        ``0``/``1``.
    order
        Which homological degrees to filter and in which order, e.g. ``"01"``
        for components first and cycles second, or ``"0"`` for components only.
    size_range
        Optional ``(min, max)`` basin size; see :meth:`MergeTree.low_pers_filter`.
    """
    steps = tuple(order)
    if any(step not in "01" for step in steps):
        raise ValueError(f"order must consist of '0' and '1' only, got {order!r}.")

    if isinstance(signal, GraphWithFaces):
        template, current = signal, signal.signal
    else:
        template, current = None, np.ascontiguousarray(signal, dtype=np.float64)

    for step, threshold in zip(steps, _thresholds(epsilon, steps)):
        filtered = _make_filter(current, dual=step == "1", method=method, template=template)
        current = filtered.low_pers_filter(threshold, size_range=size_range)
    return current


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

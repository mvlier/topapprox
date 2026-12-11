"""The merge tree (basin hierarchy tree) of a scalar signal.

The tree is stored in the smallest form that determines it -- ``birth``,
``parent``, ``linking_vertex`` and ``root`` -- and every derived quantity is
computed lazily with vectorised NumPy.

Two structural facts drive the implementation:

* ``birth`` never decreases from a vertex towards its children, and ``death``
  never increases.  A query such as "the topmost ancestor whose basin is filled"
  therefore reduces to a *maximum along the path to the root*.
* That path maximum is computed by pointer doubling: ``ceil(log2(height))``
  fully vectorised passes.  No Python-level tree walk is needed, so filtering a
  megapixel image costs a handful of array operations.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .criteria import RULES, as_criterion

__all__ = ["MergeTree", "DIAGRAM_COLUMNS"]

#: Columns of the arrays returned by :meth:`MergeTree.diagram`.
DIAGRAM_COLUMNS = (
    "birth",  # value at which the basin appears
    "death",  # value at which it merges into an older basin
    "birth_vertex",  # the local minimum that started it
    "death_vertex",  # the saddle that merged it away (-1 for the essential pair)
    "area",  # number of samples in the basin just before it merges (MergeTree.area)
    "depth",  # distance from the root of the merge tree
    "height",  # distance to the deepest leaf of the positive-persistence subtree
)

WEIGHTS = ("area", "persistence", "area_x_persistence")


def _concatenate_ranges(start: NDArray[np.int64], length: NDArray[np.int64]) -> NDArray[np.int64]:
    """``np.concatenate([np.arange(s, s + n) for s, n in zip(start, length)])``."""
    total = int(length.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    shifted = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(length)[:-1]))
    # np.repeat casts its counts to intp only when that is safe: not int64 on 32-bit platforms.
    return np.arange(total, dtype=np.int64) + np.repeat(start - shifted, length.astype(np.intp))


class MergeTree:
    """Merge tree of a scalar signal on a graph.

    Parameters
    ----------
    birth
        Value of the signal at each vertex.
    parent
        Merge-tree parent of each vertex; the root is its own parent.
    linking_vertex
        Vertex whose arrival merged each basin into its parent, ``-1`` at the root.
    root
        Index of the root, i.e. of the global minimum.
    n_samples
        Number of original samples.  They are the vertices ``0, ...,
        n_samples - 1``; any further vertices are auxiliary (the point at
        infinity, or face apexes of a dual filtration) and carry no area.
        Defaults to every vertex.
    """

    def __init__(
        self,
        birth: ArrayLike,
        parent: ArrayLike,
        linking_vertex: ArrayLike,
        root: int,
        *,
        n_samples: int | None = None,
    ):
        self.birth = np.ascontiguousarray(birth, dtype=np.float64)
        self.parent = np.ascontiguousarray(parent, dtype=np.int64)
        self.linking_vertex = np.ascontiguousarray(linking_vertex, dtype=np.int64)
        self.root = int(root)
        if not self.birth.shape == self.parent.shape == self.linking_vertex.shape:
            raise ValueError("birth, parent and linking_vertex must have the same length.")
        if self.birth.ndim != 1:
            raise ValueError("birth must be one-dimensional.")
        self.n_samples = self.n_vertices if n_samples is None else int(n_samples)
        if not 0 < self.n_samples <= self.n_vertices:
            raise ValueError("n_samples must be between 1 and the number of vertices.")

    def __repr__(self) -> str:
        extra = "" if self.n_samples == self.n_vertices else f", n_samples={self.n_samples}"
        return f"MergeTree(n_vertices={self.n_vertices}, root={self.root}{extra})"

    @property
    def n_vertices(self) -> int:
        return int(self.birth.shape[0])

    @cached_property
    def merge_index(self):
        """Cached full-tree index for stable minimax connection-height queries."""
        from .metrics import MergeHeightIndex
        return MergeHeightIndex(self)

    def merge_height(self, pairs):
        """Connection heights for full-tree vertex pairs of shape (..., 2).

        This uses death-weighted paths, not the birth of an elder-tree LCA.
        Filter front ends restrict indices to original samples.
        """
        return self.merge_index.query(pairs)

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    @cached_property
    def death(self) -> NDArray[np.float64]:
        """Value at which each basin merges into an older one; ``inf`` at the root."""
        values = np.full(self.n_vertices, np.inf)
        merged = self.linking_vertex >= 0
        values[merged] = self.birth[self.linking_vertex[merged]]
        return values

    @cached_property
    def persistence(self) -> NDArray[np.float64]:
        """``death - birth``; ``0`` for basins that never existed, ``inf`` at the root."""
        return self.death - self.birth

    @cached_property
    def depth(self) -> NDArray[np.int64]:
        """Number of edges from each vertex to the root."""
        steps = (self.parent != np.arange(self.n_vertices)).astype(np.int64)
        for ancestor in self._doubling_ancestors():
            steps = steps + steps[ancestor]
        return steps

    @cached_property
    def subtree_size(self) -> NDArray[np.int64]:
        """Number of tree vertices in each basin, the vertex itself and auxiliaries included."""
        return np.rint(self.subtree_sum(np.ones(self.n_vertices))).astype(np.int64)

    @cached_property
    def area(self) -> NDArray[np.int64]:
        """Number of original samples in each basin just before it merges."""
        mass = np.zeros(self.n_vertices)
        mass[: self.n_samples] = 1.0
        return np.rint(self.subtree_sum(mass)).astype(np.int64)

    @cached_property
    def volume(self) -> NDArray[np.float64]:
        """Sum of ``death - birth`` over the samples of each basin; ``inf`` at the root.

        This is how much filling the basin up to its death level adds to the
        signal, in filtration units times samples.
        """
        values = self.birth[: self.n_samples]
        # Measure values from their minimum, so that the subtraction below does
        # not cancel a large common offset.
        offset = float(values.min()) if np.isfinite(values).all() else 0.0
        below = self.subtree_sum(np.where(np.isfinite(values), values - offset, 0.0))
        with np.errstate(invalid="ignore", over="ignore"):
            volume = self.area * (self.death - offset) - below
        volume = np.where(self.area > 0, volume, 0.0)
        return np.maximum(volume, 0.0)

    def subtree_sum(self, values: ArrayLike) -> NDArray[np.float64]:
        """Sum of per-vertex ``values`` over each basin, the vertex itself included.

        ``values`` has one entry per tree vertex, or one per original sample, in
        which case auxiliary vertices count as zero.  Values must be finite.
        """
        total = np.array(values, dtype=np.float64, copy=True).ravel()
        if total.size == self.n_samples < self.n_vertices:
            total = np.concatenate((total, np.zeros(self.n_vertices - self.n_samples)))
        if total.shape != (self.n_vertices,):
            raise ValueError("Expected one value per tree vertex or per original sample.")
        depth = self.depth
        reach = 1
        for ancestor in self._doubling_ancestors():
            # Each vertex holds the sum over its descendants less than `reach`
            # levels down, and hands it to the ancestor exactly `reach` levels
            # up -- when there is one, rather than the saturated root.
            deep_enough = depth >= reach
            if not deep_enough.any():
                break
            total = total + np.bincount(
                ancestor[deep_enough], weights=total[deep_enough], minlength=self.n_vertices
            )
            reach *= 2
        return total

    @cached_property
    def positive_height(self) -> NDArray[np.int64]:
        """Height of each vertex in the forest spanned by positive-persistence basins."""
        height = np.zeros(self.n_vertices, dtype=np.int64)
        basins = np.flatnonzero(self.is_basin)
        if basins.size == 0:
            return height

        by_depth = basins[np.argsort(self.depth[basins], kind="stable")]
        levels = self.depth[by_depth]
        bounds = np.searchsorted(levels, np.arange(int(levels[-1]) + 2))
        for level in range(len(bounds) - 2, 0, -1):
            block = by_depth[bounds[level] : bounds[level + 1]]
            if block.size:
                np.maximum.at(height, self.parent[block], height[block] + 1)
        return height

    @cached_property
    def is_basin(self) -> NDArray[np.bool_]:
        """Vertices that start a basin of positive persistence, the root excluded.

        Essential basins (infinite persistence, e.g. around the holes of a
        graph) are included.  Every other vertex is a leaf of the tree, or a
        minimum on a plateau whose whole subtree sits at one value.
        """
        return (self.persistence > 0) & (self.linking_vertex >= 0)

    @cached_property
    def removable(self) -> NDArray[np.bool_]:
        """Basins of finite persistence: the only ones a filter may remove."""
        return self.is_basin & np.isfinite(self.persistence)

    @cached_property
    def _children(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Children in compressed form: ``(offset, index)`` with CSR semantics."""
        vertices = np.arange(self.n_vertices, dtype=np.int64)
        vertices = vertices[vertices != self.root]
        index = vertices[np.argsort(self.parent[vertices], kind="stable")]

        counts = np.bincount(self.parent, minlength=self.n_vertices)
        counts[self.root] -= 1  # the root is listed as its own parent
        offset = np.zeros(self.n_vertices + 1, dtype=np.int64)
        np.cumsum(counts, out=offset[1:])
        return offset, index

    # ------------------------------------------------------------------
    # Tree traversal
    # ------------------------------------------------------------------

    def _doubling_ancestors(self):
        """Yield ``parent``, ``parent^2``, ``parent^4``, ... until it saturates.

        The last array yielded maps every vertex to the root, so a reduction run
        over the whole sequence covers each vertex's entire root path.
        """
        ancestor = self.parent
        while True:
            yield ancestor
            nxt = ancestor[ancestor]
            if np.array_equal(nxt, ancestor):
                return
            ancestor = nxt

    def _path_max(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Maximum of ``values`` over each vertex's ancestors, itself included."""
        best = np.array(values, dtype=np.float64, copy=True)
        for ancestor in self._doubling_ancestors():
            np.maximum(best, best[ancestor], out=best)
        return best

    def _path_argmax(self, values: NDArray[np.float64]) -> NDArray[np.int64]:
        """Deepest ancestor (itself included) attaining the maximum of ``values``."""
        best = np.array(values, dtype=np.float64, copy=True)
        argmax = np.arange(self.n_vertices, dtype=np.int64)
        for ancestor in self._doubling_ancestors():
            candidate = best[ancestor]
            better = candidate > best
            argmax = np.where(better, argmax[ancestor], argmax)
            best = np.where(better, candidate, best)
        return argmax

    def children(self, vertex: int) -> NDArray[np.int64]:
        """Direct children of ``vertex``."""
        offset, index = self._children
        return index[offset[vertex] : offset[vertex + 1]]

    def descendants(self, vertex: int) -> NDArray[np.int64]:
        """Every vertex in the basin of ``vertex``, itself included."""
        offset, index = self._children
        frontier = np.array([int(vertex)], dtype=np.int64)
        levels = []
        while frontier.size:  # one vectorised step per level of the subtree
            levels.append(frontier)
            start = offset[frontier]
            frontier = index[_concatenate_ranges(start, offset[frontier + 1] - start)]
        return np.concatenate(levels)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _selection(self, criterion, rule: str) -> NDArray[np.bool_]:
        """Basins that the filter fills, each together with everything inside it."""
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}.")
        selected = as_criterion(criterion)(self) & self.removable
        if rule == "max":
            # Spare every basin that contains a basin the criterion keeps.
            kept = (self.removable & ~selected).astype(np.float64)
            selected &= self.subtree_sum(kept) - kept < 0.5
        return selected

    def removed_basins(self, criterion, *, rule: str = "min") -> NDArray[np.bool_]:
        """Basins that ``filter(criterion, rule=rule)`` makes disappear.

        Removing a basin fills it up to its death level, and with it every
        basin nested inside, so the criterion's verdict is turned into a set of
        removed basins by one of two rules (Salembier, Oliveras and Garrido,
        1998):

        ``"min"``
            A basin is removed when the criterion selects it or any basin
            containing it: on a path from the root, the topmost selected basin
            is filled.  The result keeps exactly the basins whose ancestors
            all pass the criterion.
        ``"max"``
            A selected basin is removed only when the criterion selects every
            basin inside it as well, so no basin the criterion would keep is
            ever filled.

        The rules agree for *increasing* criteria, those that select every
        basin inside a selected one: ``a < t`` or ``a <= t`` for ``a`` among
        ``persistence``, ``area``, ``volume``, ``death`` and ``height``;
        ``birth > t``, ``depth > t``, ``persistence.rank() > k``; and ``&``
        and ``|`` combinations of these.
        """
        selected = self._selection(criterion, rule)
        return (self._path_max(np.where(selected, 1.0, 0.0)) > 0) & self.is_basin

    def filter(self, criterion, *, rule: str = "min") -> NDArray[np.float64]:
        """Vertex values with the removed basins filled up to their death level.

        See :meth:`removed_basins` for which basins go.  Filling only raises
        values, by at most the persistence of the filled basin, so

        * ``birth <= filter(c) <= birth + max(persistence of removed basins)``;
        * the merge tree of the result is this tree with the removed basins'
          subtrees collapsed, every other persistence pair being unchanged.

        Parameters
        ----------
        criterion
            A :class:`~topapprox.criteria.Criterion`, a callable from a
            merge tree to one boolean per vertex, or a number ``epsilon``,
            short for ``persistence < epsilon`` (the low-persistence filter).
        rule
            ``"min"`` or ``"max"``; see :meth:`removed_basins`.
        """
        selected = self._selection(criterion, rule)
        # Since `death` grows towards the root, the maximum over the root path
        # is the death value of the *topmost* selected ancestor -- exactly the
        # basin a top-down traversal would have stopped at.
        fill = self._path_max(np.where(selected, self.death, -np.inf))
        return np.where(np.isfinite(fill), fill, self.birth)

    # ------------------------------------------------------------------
    # Basins
    # ------------------------------------------------------------------

    def basin_representatives(self, criterion=0.0, *, rule: str = "min") -> NDArray[np.int64]:
        """Index of the basin each vertex belongs to once ``criterion`` is applied.

        A vertex belongs to the deepest surviving basin on its path to the
        root that is reachable through surviving basins only.  Depth strictly
        increases away from the root, so that is the unblocked ancestor of
        greatest depth.
        """
        surviving = self.is_basin & ~self._selection(criterion, rule)
        surviving[self.root] = True
        blocked = self._path_max(np.where(surviving, 0.0, 1.0)) > 0
        return self._path_argmax(np.where(blocked, -1.0, self.depth.astype(float)))

    def basin_map(self, criterion=0.0, *, rule: str = "min") -> NDArray[np.float64]:
        """Birth value of the basin each vertex belongs to once ``criterion`` is applied.

        Parents are born before their children, so feeding the result to a
        sequential colour map shows the ancestor order: colour differences
        encode birth-level differences, not persistence.
        """
        return self.birth[self.basin_representatives(criterion, rule=rule)]

    # ------------------------------------------------------------------
    # Persistence diagram
    # ------------------------------------------------------------------

    def diagram(self, *, reduced: bool = True) -> NDArray[np.float64]:
        """Persistence pairs, one row per basin, with columns :data:`DIAGRAM_COLUMNS`.

        ``reduced=False`` appends the essential pair of the global minimum.
        """
        basins = np.flatnonzero(self.is_basin)
        rows = np.column_stack(
            (
                self.birth[basins],
                self.death[basins],
                basins,
                self.linking_vertex[basins],
                self.area[basins],
                self.depth[basins],
                self.positive_height[basins],
            )
        ).astype(float)
        if reduced:
            return rows

        essential = np.array(
            [
                [
                    self.birth[self.root],
                    np.inf,
                    self.root,
                    -1.0,
                    np.inf,
                    self.depth[self.root],
                    self.positive_height[self.root],
                ]
            ]
        )
        return np.concatenate((rows, essential))

    def _diagram_weights(self, diagram: NDArray[np.float64], weight) -> NDArray[np.float64] | float:
        if weight is None:
            return 1.0
        if isinstance(weight, str):
            lifetime = diagram[:, 1] - diagram[:, 0]
            if weight == "area":
                return diagram[:, 4]
            if weight == "persistence":
                return lifetime
            if weight == "area_x_persistence":
                return diagram[:, 4] * lifetime
            raise ValueError(f"Unknown weight {weight!r}; expected one of {WEIGHTS} or an array.")
        return np.asarray(weight, dtype=float)

    def _distribution(self, column: int, value_range, ratio: bool, weight) -> NDArray[np.float64]:
        diagram = self.diagram()
        if diagram.shape[0] == 0:
            return np.zeros(0)
        weights = self._diagram_weights(diagram, weight)
        values = diagram[:, column].astype(np.int64)
        low, high = (int(values.min()), int(values.max())) if value_range is None else value_range
        counts = np.array(
            [np.sum((values == level) * weights) for level in range(int(low), int(high) + 1)],
            dtype=float,
        )
        total = counts.sum() if ratio else 1.0
        return counts / total if total else counts

    def depth_distribution(self, *, depth_range=None, ratio=False, weight=None):
        """Weighted number of basins per merge-tree depth."""
        return self._distribution(DIAGRAM_COLUMNS.index("depth"), depth_range, ratio, weight)

    def height_distribution(self, *, height_range=None, ratio=False, weight=None):
        """Weighted number of basins per merge-tree height."""
        return self._distribution(DIAGRAM_COLUMNS.index("height"), height_range, ratio, weight)

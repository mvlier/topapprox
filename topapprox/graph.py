"""Graphs with faces, cell complexes, and the two filtrations they carry.

A :class:`GraphWithFaces` is an embedded graph together with the 2-cells that
fill it: ``faces`` are filled, ``holes`` are not.  A :class:`CellComplex` is
the same in any dimension, a volumetric mesh for instance: its top cells are
filled, and its boundary components bound what is not.  Both expose the two
edge lists the filters need:

``edges``
    the 1-skeleton, whose merge tree gives the minima: the connected
    components of sub-level sets (``H_0``).
``dual_edges``
    the 1-skeleton plus one apex per cell and per hole or boundary component,
    cone-connected to its vertices.  Running the same merge-tree algorithm on
    ``-values`` there gives the maxima: the top degree, ``H_1`` of a graph with
    faces and ``H_{d-1}`` of a ``d``-dimensional complex.
"""

from __future__ import annotations

import random
from functools import cached_property
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CellComplex", "GraphWithFaces", "random_graph_with_faces", "sweep_order"]

Polygon = Sequence[int]


def sweep_order(values: NDArray[np.float64], edges: NDArray[np.int64]) -> NDArray[np.int64]:
    """Order undirected edges the way a vertex sweep over ``values`` visits them.

    Returns rows ``(passive, active)``, ``active`` being the endpoint whose
    arrival in the sub-level set creates the edge.  This is the input contract of
    every ``reduce_edges`` kernel; see :func:`topapprox.grids.sweep_edges` for
    the grid counterpart.
    """
    if edges.shape[0] == 0:
        return edges.reshape(0, 2)

    rank = np.empty(values.shape[0], dtype=np.int64)
    rank[np.argsort(values, kind="stable")] = np.arange(values.shape[0], dtype=np.int64)

    left, right = edges[:, 0], edges[:, 1]
    tied = values[left] == values[right]
    left_is_active = (values[left] > values[right]) | (tied & (rank[left] < rank[right]))
    active = np.where(left_is_active, left, right)
    passive = np.where(left_is_active, right, left)

    visit = np.argsort(rank[active], kind="stable")
    return np.ascontiguousarray(np.stack((passive[visit], active[visit]), axis=1))


def _flatten(polygons: Sequence[Polygon]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Concatenated vertex indices of ``polygons`` plus their lengths."""
    sizes = (len(polygon) for polygon in polygons)
    lengths = np.fromiter(sizes, dtype=np.int64, count=len(polygons))
    if lengths.size == 0:
        return np.empty(0, dtype=np.int64), lengths
    flat = np.concatenate([np.asarray(polygon, dtype=np.int64).ravel() for polygon in polygons])
    return flat, lengths


def _cycle_edges(polygons: Sequence[Polygon]) -> NDArray[np.int64]:
    """Boundary edges of every polygon, as consecutive pairs around each cycle."""
    flat, lengths = _flatten(polygons)
    if flat.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    starts = np.cumsum(lengths) - lengths
    following = np.arange(1, flat.size + 1, dtype=np.int64)
    following[starts + lengths - 1] = starts  # wrap each cycle back to its start
    return np.stack((flat, flat[following]), axis=1)


def _cone_edges(polygons: Sequence[Polygon], apexes: NDArray[np.int64]) -> NDArray[np.int64]:
    """Edges joining each polygon's boundary to its own apex vertex."""
    flat, lengths = _flatten(polygons)
    if flat.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.stack((flat, np.repeat(apexes, lengths.astype(np.intp))), axis=1)


def _unique_edges(pairs: NDArray[np.int64], n_vertices: int) -> NDArray[np.int64]:
    """Deduplicate undirected edges and drop self-loops."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    low = np.minimum(pairs[:, 0], pairs[:, 1])
    high = np.maximum(pairs[:, 0], pairs[:, 1])
    keep = low != high
    codes = np.unique(low[keep] * n_vertices + high[keep])
    return np.stack((codes // n_vertices, codes % n_vertices), axis=1)


class GraphWithFaces:
    """An embedded graph, its filled faces and its holes.

    Parameters
    ----------
    faces
        Vertex cycles bounding the filled 2-cells.
    holes
        Vertex cycles bounding the unfilled 2-cells, the outer boundary included.
    signal
        One value per vertex.
    edges
        Optional explicit 1-skeleton.  Defaults to the boundary edges of
        ``faces`` and ``holes``.
    is_triangulated
        Set for a triangulated surface: its faces need no apex, since the three
        vertices of a triangle are already mutually adjacent.
    """

    def __init__(
        self,
        faces: Iterable[Polygon] = (),
        holes: Iterable[Polygon] = (),
        signal: ArrayLike | None = None,
        *,
        edges: ArrayLike | None = None,
        is_triangulated: bool = False,
    ) -> None:
        if signal is None:
            raise ValueError("signal must be provided.")

        self.faces = [list(face) for face in faces]
        self.holes = [list(hole) for hole in holes]
        self.is_triangulated = bool(is_triangulated)
        self.signal = np.ascontiguousarray(signal, dtype=np.float64).ravel()
        self.n_vertices = int(self.signal.shape[0])

        skeleton = (
            _unique_edges(np.asarray(edges, dtype=np.int64), self.n_vertices)
            if edges is not None
            else _unique_edges(_cycle_edges(self.faces + self.holes), self.n_vertices)
        )
        if skeleton.size and int(skeleton.max()) >= self.n_vertices:
            raise ValueError("Edges reference vertices outside the signal.")
        self._skeleton = skeleton

    def __repr__(self) -> str:
        return (
            f"GraphWithFaces(n_vertices={self.n_vertices}, n_edges={len(self._skeleton)}, "
            f"n_faces={len(self.faces)}, n_holes={len(self.holes)}, "
            f"is_triangulated={self.is_triangulated})"
        )

    # ------------------------------------------------------------------
    # Filtrations
    # ------------------------------------------------------------------

    @cached_property
    def edges(self) -> NDArray[np.int64]:
        """1-skeleton edges, ordered for a sweep over :attr:`signal`."""
        return sweep_order(self.signal, self._skeleton)

    @cached_property
    def _apex_cells(self) -> tuple[list[Polygon], NDArray[np.float64]]:
        """Cells that receive an apex vertex, and the value assigned to each apex."""
        cells: list[Polygon] = [] if self.is_triangulated else list(self.faces)
        values = [
            float(self.signal[np.asarray(face, dtype=np.int64)].max()) for face in cells
        ]
        cells += self.holes
        values += [np.inf] * len(self.holes)
        return cells, np.asarray(values, dtype=np.float64)

    @cached_property
    def dual_values(self) -> NDArray[np.float64]:
        """Vertex values extended by one entry per apex; holes sit at ``+inf``."""
        _, apex_values = self._apex_cells
        return np.concatenate((self.signal, apex_values))

    @cached_property
    def dual_edges(self) -> NDArray[np.int64]:
        """Skeleton plus apex cones, ordered for a sweep over ``-dual_values``."""
        cells, apex_values = self._apex_cells
        apexes = self.n_vertices + np.arange(len(cells), dtype=np.int64)
        pairs = np.concatenate((self._skeleton, _cone_edges(cells, apexes)))
        return sweep_order(-self.dual_values, _unique_edges(pairs, self.dual_values.shape[0]))

    def with_signal(self, signal: ArrayLike) -> GraphWithFaces:
        """The same cells and 1-skeleton, carrying a different vertex signal."""
        return GraphWithFaces(
            self.faces,
            self.holes,
            signal,
            edges=self._skeleton,
            is_triangulated=self.is_triangulated,
        )

    def draw(self, **kwargs):
        """Plot the graph; see :func:`topapprox.plotting.draw_graph`."""
        from .plotting import draw_graph

        return draw_graph(self, **kwargs)


class CellComplex:
    """A signal on the vertices of a cell complex of any dimension.

    The complex is a union of filled top-dimensional ``cells`` (tetrahedra,
    hexahedra, ...), meeting along shared faces, as in a volumetric mesh.  Its
    minima are the components of sub-level sets (``H0``); its maxima, the
    bounded components of super-level sets, carry the top degree ``H_{d-1}``
    (cavities, for a volume), as for arrays and graphs with faces.

    Parameters
    ----------
    cells
        Vertex lists of the top cells.
    signal
        One value per vertex.
    edges
        The 1-skeleton, as ``(m, 2)`` vertex pairs.  Implied for simplices.
    boundary
        Vertex lists of the boundary components: the outer surface and the
        surface around each hole of the domain.  Each gets a vertex at
        ``+inf`` in the dual filtration, joined to its vertices, so that maxima
        reaching the boundary are never enclosed.  Found automatically for
        simplices.
    simplicial
        Set when the cells are simplices of one dimension (``d + 1`` vertices
        each): the edges are then all pairs of vertices of a cell, the boundary
        is made of the facets that lie on a single cell, and the cells need no
        apex in the dual filtration.  :meth:`from_simplices` sets it.

    Every vertex must lie on a cell: drop unreferenced vertices of a mesh
    before building the complex.
    """

    def __init__(
        self,
        cells: Iterable[Sequence[int]],
        signal: ArrayLike,
        *,
        edges: ArrayLike | None = None,
        boundary: Iterable[Sequence[int]] | None = None,
        simplicial: bool = False,
    ) -> None:
        self.cells = [np.asarray(cell, dtype=np.int64) for cell in cells]
        self.simplicial = bool(simplicial)
        self.signal = np.ascontiguousarray(signal, dtype=np.float64).ravel()
        self.n_vertices = int(self.signal.shape[0])
        if any(cell.size and (cell.min() < 0 or cell.max() >= self.n_vertices) for cell in self.cells):
            raise ValueError("Cells reference vertices outside the signal.")
        used = np.zeros(self.n_vertices, dtype=bool)
        for cell in self.cells:
            used[cell] = True
        if not used.all():
            stray = np.flatnonzero(~used)
            raise ValueError(
                f"{stray.size} vertices lie on no cell, e.g. {stray[:5].tolist()}; drop them "
                "from the signal and renumber the cells."
            )
        if self.simplicial:
            sizes = {cell.size for cell in self.cells}
            if len(sizes) > 1:
                raise ValueError("Simplicial cells must all have the same number of vertices.")
            simplices = np.array(self.cells, dtype=np.int64).reshape(len(self.cells), -1)
            if edges is None:
                pairs = [simplices[:, [i, j]] for i, j in combinations(range(simplices.shape[1]), 2)]
                edges = np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=np.int64)
            if boundary is None:
                boundary = _simplicial_boundary(simplices)
        elif edges is None or boundary is None:
            raise ValueError(
                "Cells other than simplices need explicit edges and boundary; "
                "for simplices use CellComplex.from_simplices."
            )
        self.boundary = [np.asarray(component, dtype=np.int64) for component in boundary]
        self._skeleton = _unique_edges(np.asarray(edges, dtype=np.int64), self.n_vertices)
        if self._skeleton.size and int(self._skeleton.max()) >= self.n_vertices:
            raise ValueError("Edges reference vertices outside the signal.")

    @classmethod
    def from_simplices(cls, simplices: ArrayLike, signal: ArrayLike) -> CellComplex:
        """A simplicial complex: triangles, tetrahedra, ..., one per row of ``simplices``."""
        return cls(np.asarray(simplices, dtype=np.int64), signal, simplicial=True)

    def __repr__(self) -> str:
        return (
            f"CellComplex(n_vertices={self.n_vertices}, n_edges={len(self._skeleton)}, "
            f"n_cells={len(self.cells)}, n_boundary_components={len(self.boundary)}, "
            f"simplicial={self.simplicial})"
        )

    @cached_property
    def edges(self) -> NDArray[np.int64]:
        """1-skeleton edges, ordered for a sweep over :attr:`signal`."""
        return sweep_order(self.signal, self._skeleton)

    @cached_property
    def _apex_cells(self) -> tuple[list, NDArray[np.float64]]:
        cells = [] if self.simplicial else list(self.cells)
        values = [float(self.signal[cell].max()) for cell in cells]
        return cells + self.boundary, np.asarray(values + [np.inf] * len(self.boundary))

    @cached_property
    def dual_values(self) -> NDArray[np.float64]:
        """Vertex values extended by one entry per apex; boundary apexes sit at ``+inf``."""
        return np.concatenate((self.signal, self._apex_cells[1]))

    @cached_property
    def dual_edges(self) -> NDArray[np.int64]:
        """Skeleton plus apex cones, ordered for a sweep over ``-dual_values``."""
        cells, _ = self._apex_cells
        apexes = self.n_vertices + np.arange(len(cells), dtype=np.int64)
        pairs = np.concatenate((self._skeleton, _cone_edges(cells, apexes)))
        return sweep_order(-self.dual_values, _unique_edges(pairs, self.dual_values.shape[0]))

    def with_signal(self, signal: ArrayLike) -> CellComplex:
        """The same cells, skeleton and boundary, carrying a different vertex signal."""
        return CellComplex(self.cells, signal, edges=self._skeleton, boundary=self.boundary,
                           simplicial=self.simplicial)


def _components(n: int, pairs: NDArray[np.int64]) -> NDArray[np.int64]:
    """Connected-component labels of ``n`` nodes joined by ``pairs``."""
    label = np.arange(n, dtype=np.int64)
    if pairs.size == 0:
        return label
    left, right = pairs[:, 0], pairs[:, 1]
    while True:
        low = np.minimum(label[left], label[right])
        updated = label.copy()
        np.minimum.at(updated, left, low)
        np.minimum.at(updated, right, low)
        updated = updated[updated]  # pointer jumping
        while not np.array_equal(updated, updated[updated]):
            updated = updated[updated]
        if np.array_equal(updated, label):
            return label
        label = updated


def _simplicial_boundary(simplices: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Vertex sets of the boundary components of a pure simplicial complex.

    The boundary is made of the facets that lie on exactly one simplex; two
    boundary facets belong to one component when they share a ridge.
    """
    n_simplices, size = simplices.shape
    if n_simplices == 0 or size < 2:
        return []
    facets = np.sort(np.concatenate(
        [np.delete(simplices, k, axis=1) for k in range(size)]), axis=1)
    unique, counts = np.unique(facets, axis=0, return_counts=True)
    outer = unique[counts == 1]
    if outer.size == 0:
        return []
    if size == 2:  # the boundary of a graph: its vertices of degree one, each alone
        return [row for row in outer]
    ridges = np.concatenate([np.delete(outer, k, axis=1) for k in range(size - 1)])
    owner = np.tile(np.arange(len(outer)), size - 1)
    _, ridge_id = np.unique(ridges, axis=0, return_inverse=True)
    order = np.argsort(ridge_id.ravel(), kind="stable")
    same = ridge_id.ravel()[order][1:] == ridge_id.ravel()[order][:-1]
    links = np.column_stack((owner[order][:-1][same], owner[order][1:][same]))
    label = _components(len(outer), links)
    return [np.unique(outer[label == root]) for root in np.unique(label)]


def random_graph_with_faces(
    n_faces: int,
    *,
    face_size_range: tuple[int, int] = (3, 12),
    n_holes: int = 1,
    unique_faces: bool = True,
    rng: random.Random | None = None,
) -> tuple[list[list[int]], list[list[int]], int]:
    """Generate a random planar graph with faces.

    Returns ``(faces, holes, n_vertices)``; useful for randomised testing.
    """
    rng = rng or random
    min_size, max_size = face_size_range
    n_vertices = rng.randint(min_size, max_size)
    boundary = list(range(n_vertices))
    faces = [boundary.copy()]
    min_new = 1 if unique_faces else 0

    for _ in range(n_faces - 1):
        start = rng.randint(0, len(boundary) - 1)
        increment = rng.randint(2, min(len(boundary) - 1, max_size - min_new))
        end = start + increment
        new_count = rng.randint(max(min_new, min_size - increment), max_size - increment)
        segment = list(range(n_vertices, n_vertices + new_count))

        faces.append(_wrap(boundary, start, end) + segment)
        n_vertices += new_count
        boundary = _wrap(boundary, end - 1, start + 1) + list(reversed(segment))

    faces.append(boundary.copy())
    holes = [faces.pop(rng.randrange(len(faces))) for _ in range(min(n_holes, len(faces)))]
    return faces, holes, n_vertices


def _wrap(values: list[int], start: int, end: int) -> list[int]:
    """Cyclic slice ``values[start:end]``."""
    size = len(values)
    start %= size
    end %= size
    return values[start:end] if start < end else values[start:] + values[:end]

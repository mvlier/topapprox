"""JIT-compiled "link and reduce" kernels.

Same algorithm and total order as :mod:`topapprox._reduce_python`, compiled by
numba; the grid kernel mirrors the C++ one.  Importing this module triggers the numba import, so it is only loaded on
demand by :mod:`topapprox.backends`.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .grids import neighbour_steps

__all__ = ["reduce_edges", "reduce_grid"]


@njit(cache=True, nogil=True)
def _find(vertex, ancestor):
    while ancestor[vertex] != vertex:
        ancestor[vertex] = ancestor[ancestor[vertex]]
        vertex = ancestor[vertex]
    return vertex


@njit(cache=True, nogil=True)
def _merge_at(witness, arrived, count, birth, parent, ancestor, linking_vertex, root):
    # Every component meeting at `witness` joins the oldest of them, ties broken
    # by index; `witness` itself joins last, so a basin's subtree is exactly the
    # component it had just before merging.
    survivor = _find(witness, ancestor)
    for k in range(count):
        candidate = _find(arrived[k], ancestor)
        if birth[candidate] < birth[survivor] or (
            birth[candidate] == birth[survivor] and candidate < survivor
        ):
            survivor = candidate
    for k in range(count + 1):
        vertex = witness if k == count else arrived[k]
        dying = _find(vertex, ancestor)
        if dying == survivor:
            continue
        parent[dying] = survivor
        ancestor[dying] = survivor
        linking_vertex[dying] = witness
        root = survivor
    return root


@njit(cache=True, nogil=True)
def _reduce_edges(birth, edges, parent, ancestor, linking_vertex):
    n_edges = edges.shape[0]
    root = 0
    first = 0
    while first < n_edges:
        witness = edges[first, 1]
        last = first
        while last < n_edges and edges[last, 1] == witness:
            last += 1
        root = _merge_at(
            witness, edges[first:last, 0], last - first, birth, parent, ancestor, linking_vertex, root
        )
        first = last
    return root


def reduce_edges(birth, edges):
    """Build a merge tree from edges in sweep order.

    See :func:`topapprox._reduce_python.reduce_edges` for the input contract.
    """
    n_vertices = birth.shape[0]
    parent = np.arange(n_vertices, dtype=np.int64)
    ancestor = np.arange(n_vertices, dtype=np.int64)
    linking_vertex = np.full(n_vertices, -1, dtype=np.int64)
    root = _reduce_edges(birth, edges, parent, ancestor, linking_vertex)
    return parent, linking_vertex, int(root)


@njit(cache=True, nogil=True)
def _reduce_grid(birth, order, extent, stride, steps, offsets, dual, parent, ancestor, linking_vertex):
    n_cells = order.shape[0]
    n_steps, dim = steps.shape
    coordinate = np.empty(dim, dtype=np.int64)
    arrived = np.empty(n_steps + 1, dtype=np.int64)
    root = 0
    for i in range(n_cells):
        vertex = order[i]
        rest = vertex
        on_boundary = False
        for axis in range(dim):
            coordinate[axis] = rest // stride[axis]
            rest %= stride[axis]
            if coordinate[axis] == 0 or coordinate[axis] == extent[axis] - 1:
                on_boundary = True

        count = 0
        for k in range(n_steps):
            if on_boundary:  # away from the boundary every step stays inside
                inside = True
                for axis in range(dim):
                    shifted = coordinate[axis] + steps[k, axis]
                    if shifted < 0 or shifted >= extent[axis]:
                        inside = False
                        break
                if not inside:
                    continue
            neighbour = vertex + offsets[k]
            if birth[neighbour] > birth[vertex]:
                continue  # the neighbour joins the sub-level set later
            arrived[count] = neighbour
            count += 1
        if dual and on_boundary:
            arrived[count] = n_cells  # the point at infinity
            count += 1
        if count != 0:
            root = _merge_at(vertex, arrived, count, birth, parent, ancestor, linking_vertex, root)
    return root


def reduce_grid(birth, order, shape, dual):
    """Build the merge tree of a signal on a regular grid, without an edge list.

    Mirrors ``reduce_grid`` of the C++ kernel: ``order`` sorts the grid cells by
    birth value, and with ``dual`` the trailing entry of ``birth`` is the point
    at infinity, adjacent to every boundary cell.
    """
    extent = np.asarray(shape, dtype=np.int64)
    stride = np.ones(extent.size, dtype=np.int64)
    for axis in range(extent.size - 2, -1, -1):
        stride[axis] = stride[axis + 1] * extent[axis + 1]
    steps = np.asarray(neighbour_steps(extent.size, dual=dual), dtype=np.int64).reshape(-1, extent.size)
    steps = steps[~((steps != 0) & (extent < 2)).any(axis=1)]
    offsets = steps @ stride

    n_vertices = birth.shape[0]
    parent = np.arange(n_vertices, dtype=np.int64)
    ancestor = np.arange(n_vertices, dtype=np.int64)
    linking_vertex = np.full(n_vertices, -1, dtype=np.int64)
    root = _reduce_grid(
        birth, order, extent, stride, np.ascontiguousarray(steps), offsets, bool(dual),
        parent, ancestor, linking_vertex,
    )
    return parent, linking_vertex, int(root)

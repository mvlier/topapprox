"""Stable merge-height queries and spatial descriptors, using only NumPy.

The stored elder-rule tree is not the geometric merge-event tree. Its child
edge weights are death levels; maxima along undirected tree paths recover the
minimax connection heights of the original filtration, independently of elder
choices. All values here remain in filtration coordinates, including for duals.
"""

from __future__ import annotations

from operator import index

import numpy as np

__all__ = ["MergeHeightIndex"]


def _chunk_size(value):
    value = index(value)
    if value < 1:
        raise ValueError("chunk_size must be a positive integer.")
    return value


def _indices(values, size, *, pairs=False):
    values = np.asarray(values)
    if values.dtype.kind not in "iu":
        raise ValueError("Expected integer vertex indices.")
    if pairs and (values.ndim == 0 or values.shape[-1] != 2):
        raise ValueError("pairs must have shape (..., 2).")
    if not pairs and (values.ndim != 1 or values.size == 0):
        raise ValueError("anchors must be a nonempty one-dimensional index array.")
    if np.any(values < 0) or np.any(values >= size):
        raise ValueError("Vertex index outside the sample domain.")
    return values.astype(np.int64, copy=False)


class MergeHeightIndex:
    """An immutable binary-lifting snapshot of a connected, unpruned MergeTree.

    query(pairs) returns the first sublevel height connecting each vertex pair.
    Preprocessing and storage cost O(n log(h+1)); q queries cost O(q log(h+1)),
    where h is the maximum elder-tree depth. Dense pair matrices are not stored.
    Negative-infinity auxiliary vertices are allowed. Original samples should
    be finite; the filter front end checks this and excludes virtual vertices.
    Tree arrays must not be mutated after building this cached snapshot.
    """

    def __init__(self, tree):
        birth = np.array(tree.birth, dtype=float, copy=True)
        parent = np.array(tree.parent, dtype=np.int64, copy=True)
        root, n = int(tree.root), birth.size
        if (
            n == 0 or not 0 <= root < n or parent.shape != (n,)
            or np.isnan(birth).any() or np.isposinf(birth).any()
            or np.any(parent < 0) or np.any(parent >= n)
            or not np.array_equal(np.flatnonzero(parent == np.arange(n)), [root])
        ):
            raise ValueError("Expected one connected rooted tree with valid filtration values.")
        if np.any(tree.linking_vertex < -1) or np.any(tree.linking_vertex >= n):
            raise ValueError("Invalid linking vertex.")
        edge = np.array(tree.death, copy=True)
        edge[root] = -np.inf  # The root has no incoming edge.
        if np.isnan(edge).any() or np.isposinf(edge).any():
            raise ValueError("Every non-root merge must have a finite or -infinite height.")

        self.n_vertices = n
        self.birth = birth
        self.depth = (parent != np.arange(n)).astype(np.int64)
        ancestors, maxima = [parent], [edge]
        # This bounded traversal also rejects a non-root directed cycle. Do not
        # call the existing unbounded depth cache before validating connectivity.
        for _ in range(n.bit_length()):
            previous = ancestors[-1]
            if np.all(previous == root):
                break
            self.depth += self.depth[previous]
            ancestors.append(previous[previous])
            maxima.append(np.maximum(maxima[-1], maxima[-1][previous]))
        else:
            raise ValueError("Expected one connected rooted tree without cycles.")
        self._ancestors, self._maxima = tuple(ancestors), tuple(maxima)
        for array in (self.birth, self.depth, *self._ancestors, *self._maxima):
            array.flags.writeable = False

    @property
    def storage_nbytes(self):
        """Bytes in index arrays; excludes Python objects and the source tree."""
        return sum(a.nbytes for a in (self.birth, self.depth, *self._ancestors, *self._maxima))

    def query(self, pairs):
        """Return shape pairs.shape[:-1]; indices address the original full tree.

        The diagonal is the vertex birth value. A virtual vertex born at
        -infinity therefore has a -infinite diagonal; filter methods only accept
        original-sample indices. Empty arrays with shape (0, 2) are supported.
        """
        pairs = _indices(pairs, self.n_vertices, pairs=True)
        shape = pairs.shape[:-1]
        a, b = pairs.reshape(-1, 2).T.copy()
        result = np.maximum(self.birth[a], self.birth[b])
        swap = self.depth[a] < self.depth[b]
        a[swap], b[swap] = b[swap], a[swap]
        difference = self.depth[a] - self.depth[b]
        for k, (ancestor, maximum) in enumerate(zip(self._ancestors, self._maxima)):
            move = (difference & (1 << k)) != 0
            result[move] = np.maximum(result[move], maximum[a[move]])
            a[move] = ancestor[a[move]]
        for ancestor, maximum in zip(reversed(self._ancestors), reversed(self._maxima)):
            move = ancestor[a] != ancestor[b]
            result[move] = np.maximum(
                result[move], np.maximum(maximum[a[move]], maximum[b[move]])
            )
            a[move], b[move] = ancestor[a[move]], ancestor[b[move]]
        move = a != b
        result[move] = np.maximum(
            result[move], np.maximum(self._maxima[0][a[move]], self._maxima[0][b[move]])
        )
        return result.reshape(shape)


def _cartesian_blocks(n_samples, anchors, chunk_size):
    """Enumerate sample-major pairs without constructing a full Cartesian product."""
    width = len(anchors)
    for start in range(0, n_samples * width, chunk_size):
        flat = np.arange(start, min(start + chunk_size, n_samples * width))
        rows = flat // width
        yield start, rows, np.column_stack((rows, anchors[flat % width]))


def _profiles(merge_index, n_samples, anchors, *, normalize, chunk_size):
    anchors = _indices(anchors, n_samples)
    chunk_size = _chunk_size(chunk_size)
    values = np.empty(n_samples * len(anchors))
    for start, _, pairs in _cartesian_blocks(n_samples, anchors, chunk_size):
        values[start:start + len(pairs)] = merge_index.query(pairs)
    if normalize:
        values /= np.sqrt(len(anchors))
    return values.reshape(n_samples, len(anchors))


def _soft_profiles(merge_index, n_samples, levels, bandwidth, anchors, chunk_size):
    levels = np.asarray(levels, dtype=float)
    bandwidth = float(bandwidth)
    if levels.ndim != 1 or levels.size == 0 or not np.isfinite(levels).all():
        raise ValueError("levels must be a nonempty finite one-dimensional array.")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive and finite.")
    anchors = np.arange(n_samples) if anchors is None else _indices(anchors, n_samples)
    chunk_size = _chunk_size(chunk_size)
    result = np.zeros((n_samples, len(levels)))
    for _, rows, pairs in _cartesian_blocks(n_samples, anchors, chunk_size):
        heights = merge_index.query(pairs)
        first, stop = int(rows[0]), int(rows[-1]) + 1
        local_rows = rows - first
        for j, level in enumerate(levels):
            # tanh implements the logistic sigmoid without exp overflow.
            with np.errstate(over="ignore"):
                scores = (1 + np.tanh((level - heights) / bandwidth / 2)) / 2
            result[first:stop, j] += np.bincount(
                local_rows, weights=scores, minlength=stop-first
            )
    return result / len(anchors)


def _height_distribution(merge_index, n_samples):
    """Exact counts of ordered original-sample pairs at each connection height.

    Sweep weighted tree edges, assigning 2*a*b pairs to a union of components
    carrying a and b original samples. Auxiliary vertices have zero mass.
    The diagonal contributes one pair per sample at its birth height.
    """
    parent = merge_index._ancestors[0]
    vertices = np.flatnonzero(parent != np.arange(merge_index.n_vertices))
    heights = np.maximum(merge_index._maxima[0][vertices],
                         np.maximum(merge_index.birth[vertices],
                                    merge_index.birth[parent[vertices]]))
    leaders = np.arange(merge_index.n_vertices)
    sizes = np.ones(merge_index.n_vertices, dtype=np.int64)
    mass = np.zeros(merge_index.n_vertices, dtype=np.int64)
    mass[:n_samples] = 1
    events = list(merge_index.birth[:n_samples])
    counts = [1] * n_samples

    def find(v):
        while leaders[v] != v:
            leaders[v] = leaders[leaders[v]]
            v = leaders[v]
        return v

    for i in np.argsort(heights, kind="stable"):
        a, b = find(vertices[i]), find(parent[vertices[i]])
        cross = 2 * int(mass[a]) * int(mass[b])
        if cross:
            events.append(heights[i])
            counts.append(cross)
        if sizes[a] < sizes[b]:
            a, b = b, a
        leaders[b] = a
        sizes[a] += sizes[b]
        mass[a] += mass[b]
    values, inverse = np.unique(events, return_inverse=True)
    weights = np.zeros(len(values), dtype=np.int64)
    np.add.at(weights, inverse, counts)
    return values, weights


def _pooled_profiles(heights, counts, levels, bandwidth):
    levels = np.asarray(levels, dtype=float)
    bandwidth = float(bandwidth)
    if levels.ndim != 1 or levels.size == 0 or not np.isfinite(levels).all():
        raise ValueError("levels must be a nonempty finite one-dimensional array.")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive and finite.")
    weights = counts / counts.sum()
    result = np.empty(len(levels))
    for j, level in enumerate(levels):
        with np.errstate(over="ignore"):
            scores = (1 + np.tanh((level - heights) / bandwidth / 2)) / 2
        result[j] = weights @ scores
    return result


def _distance(first, second, n_samples, *, p, pairs, chunk_size):
    p = float(p)
    if np.isnan(p) or p < 1:
        raise ValueError("p must be >= 1 (positive infinity is allowed).")
    chunk_size = _chunk_size(chunk_size)
    if pairs is None:
        blocks = (pair for _, _, pair in
                  _cartesian_blocks(n_samples, np.arange(n_samples), chunk_size))
    else:
        pairs = _indices(pairs, n_samples, pairs=True).reshape(-1, 2)
        if len(pairs) == 0:
            raise ValueError("A sampled distance needs at least one pair.")
        blocks = (pairs[start:start + chunk_size] for start in range(0, len(pairs), chunk_size))
    scale, powered_sum, count = 0.0, 0.0, 0
    for pair in blocks:
        with np.errstate(over="ignore"):
            difference = np.abs(first.query(pair) - second.query(pair))
        if not np.isfinite(difference).all():
            raise OverflowError("Merge-height differences overflowed; rescale the input values.")
        block_scale = float(difference.max(initial=0))
        count += len(pair)
        if np.isinf(p):
            scale = max(scale, block_scale)
        elif block_scale > 0:
            new_scale = max(scale, block_scale)
            powered_sum = (powered_sum * (scale / new_scale)**p
                           + np.sum((difference / new_scale)**p))
            scale = new_scale
    return scale if np.isinf(p) else scale * (powered_sum / count)**(1 / p)

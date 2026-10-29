"""Spatial, attributed views of a basin hierarchy.

Nodes have *compact row indices*, with the essential root at row zero.
``node_ids`` maps those rows back to vertices of the original merge tree.
``atom_id`` assigns each input sample to its deepest retained basin. Together
with ``parent`` it represents every nested support without storing dense masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from operator import index
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .merge_tree import MergeTree

__all__ = ["BasinHierarchy", "BasinEnergy"]


def _epsilon(value: float) -> float:
    value = float(value)
    if np.isnan(value) or value < 0:
        raise ValueError("epsilon must be nonnegative (positive infinity is allowed).")
    return value


def _divide(values, counts):
    """Divide rows, assigning zero to supports with no original samples."""
    denominator = counts.reshape((-1,) + (1,) * (values.ndim - 1))
    return np.divide(values, denominator, out=np.zeros_like(values), where=denominator > 0)


@dataclass(frozen=True)
class BasinEnergy:
    """Per-node, per-channel variance decomposition (unnormalized squared units).

    ``split`` measures contrasts between immediate child basins and the
    exclusive remainder. ``residual`` measures variation *within* exclusive
    remainders. Root terms are included; empty supports contribute zero.
    """

    split: NDArray[np.float64]
    residual: NDArray[np.float64]

    @property
    def total(self):
        """Total squared deviation from the domain mean, per channel."""
        return self.split.sum(axis=0) + self.residual.sum(axis=0)


class BasinHierarchy:
    """A persistence-pruned hierarchy with exact original-sample supports.

    Usually constructed with ``ImageFilter.basin_hierarchy`` or
    ``GraphFilter.basin_hierarchy``. ``signal`` contains original values, before
    any dual negation. ``sample_vertices`` excludes virtual graph vertices and
    the dual point at infinity. ``shape`` is the original sample layout.

    Birth/death metadata use the tree's filtration coordinates (``-signal``
    for dual trees). Feature means and variances always use ``signal``. The
    finite feature table encodes essential persistence/fill volume as zero and
    supplies ``is_root`` and ``is_essential`` flags. Graphs with multiple holes
    can have non-root essential nodes. Treat structural arrays as immutable.
    IDs are local to one tree, not correspondences between different images.
    """

    def __init__(
        self,
        tree: MergeTree,
        signal: ArrayLike,
        *,
        shape: tuple[int, ...] | None = None,
        sample_vertices: ArrayLike | None = None,
        epsilon: float = 0.0,
        dual: bool = False,
    ):
        self.epsilon = _epsilon(epsilon)
        self.dual = bool(dual)
        self._tree = tree
        self.signal = np.array(signal, dtype=float, copy=True)
        self.shape = self.signal.shape if shape is None else tuple(shape)
        if not self.shape or any(s <= 0 for s in self.shape):
            raise ValueError("The sample domain must be nonempty.")
        if self.signal.size != int(np.prod(self.shape)) or not np.isfinite(self.signal).all():
            raise ValueError("signal must be finite and match shape.")
        self.signal = self.signal.reshape(self.shape)
        self.n_samples = self.signal.size
        if sample_vertices is None:
            sample_vertices = np.arange(self.n_samples)
        raw_vertices = np.asarray(sample_vertices)
        if raw_vertices.dtype.kind not in "iu":
            raise ValueError("sample_vertices must be integer vertex indices.")
        self._sample_vertices = np.array(raw_vertices, dtype=np.int64, copy=True)
        if (
            self._sample_vertices.shape != (self.n_samples,)
            or np.any(self._sample_vertices < 0)
            or np.any(self._sample_vertices >= tree.n_vertices)
            or np.unique(self._sample_vertices).size != self.n_samples
        ):
            raise ValueError("sample_vertices must be distinct valid vertices, one per sample.")

        representatives = tree.basin_representatives(self.epsilon)
        retained = np.unique(representatives)
        others = retained[retained != tree.root]
        others = others[np.argsort(tree.depth[others], kind="stable")]
        self.node_ids = np.r_[tree.root, others].astype(np.int64)
        self.n_nodes = self.node_ids.size
        self.root = 0
        lookup = np.full(tree.n_vertices, -1, dtype=np.int64)
        lookup[self.node_ids] = np.arange(self.n_nodes)
        self.parent = lookup[representatives[tree.parent[self.node_ids]]]
        if np.any(self.parent[1:] < 0) or np.any(self.parent[1:] >= np.arange(1, self.n_nodes)):
            raise ValueError("BasinHierarchy requires one connected rooted merge tree.")
        self.atom_id = lookup[representatives[self._sample_vertices]].reshape(self.shape)
        self.birth = tree.birth[self.node_ids].copy()
        self.death = tree.death[self.node_ids].copy()
        self.persistence = tree.persistence[self.node_ids].copy()
        self.is_root = np.arange(self.n_nodes) == self.root
        self.is_essential = ~np.isfinite(self.persistence)
        # Retained nodes are ordered by original depth, hence parents precede children.
        self.depth = np.zeros(self.n_nodes, dtype=np.int64)
        for v in range(1, self.n_nodes):
            self.depth[v] = self.depth[self.parent[v]] + 1
        for array in (
            self.signal, self._sample_vertices, self.node_ids, self.parent,
            self.atom_id, self.birth, self.death, self.persistence, self.is_root,
            self.is_essential, self.depth,
        ):
            array.flags.writeable = False

    def __repr__(self):
        return (
            f"BasinHierarchy(n_nodes={self.n_nodes}, shape={self.shape}, "
            f"epsilon={self.epsilon}, dual={self.dual})"
        )

    @cached_property
    def _levels(self):
        bounds = np.searchsorted(self.depth, np.arange(int(self.depth[-1]) + 2))
        return [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]

    @cached_property
    def _children(self):
        order = np.argsort(self.parent[1:], kind="stable") + 1
        counts = np.bincount(self.parent[1:], minlength=self.n_nodes)
        offsets = np.r_[0, np.cumsum(counts)]
        return offsets, order

    def _node(self, node):
        node = index(node)
        if not 0 <= node < self.n_nodes:
            raise IndexError("Expected a compact basin row index.")
        return node

    def children(self, node: int) -> NDArray[np.int64]:
        """Compact indices of the immediate children."""
        node = self._node(node)
        offsets, order = self._children
        return order[offsets[node] : offsets[node + 1]].copy()

    @cached_property
    def _intervals(self):
        """Euler intervals on compact nodes; never expand nested pixel masks."""
        start = np.empty(self.n_nodes, dtype=np.int64)
        stop = np.empty(self.n_nodes, dtype=np.int64)
        offsets, children = self._children
        stack, clock = [(0, False)], 0
        while stack:
            node, exiting = stack.pop()
            if exiting:
                stop[node] = clock
            else:
                start[node] = clock
                clock += 1
                stack.append((node, True))
                stack.extend((int(c), False) for c in children[offsets[node]:offsets[node + 1]])
        return start, stop

    def labels(self, *, original_ids: bool = False):
        """Deepest retained basin per sample; no dual sign change is applied."""
        return self.node_ids[self.atom_id] if original_ids else self.atom_id.copy()

    def mask(self, node: int, *, support: str = "subtree"):
        """Boolean support: the nested basin or its exclusive remainder."""
        node = self._node(node)
        if support == "exclusive":
            return self.atom_id == node
        if support != "subtree":
            raise ValueError("support must be 'subtree' or 'exclusive'.")
        start, stop = self._intervals
        return (start[node] <= start[self.atom_id]) & (start[self.atom_id] < stop[node])

    def _sum_up(self, values):
        out = np.array(values, copy=True)
        for level in reversed(self._levels[1:]):
            np.add.at(out, self.parent[level], out[level])
        return out

    def _sum_down(self, values, decay: float = 1.0):
        out = np.array(values, copy=True)
        for level in self._levels[1:]:
            out[level] += decay * out[self.parent[level]]
        return out

    @cached_property
    def exclusive_area(self):
        """Number of original samples, excluding children and virtual vertices."""
        return np.bincount(self.atom_id.ravel(), minlength=self.n_nodes)

    @cached_property
    def area(self):
        """Number of original samples in each nested basin, including the root."""
        return self._sum_up(self.exclusive_area)

    @cached_property
    def height(self):
        height = np.zeros(self.n_nodes, dtype=np.int64)
        for level in reversed(self._levels[1:]):
            np.maximum.at(height, self.parent[level], height[level] + 1)
        return height

    def _samples(self, values):
        array = np.asarray(self.signal if values is None else values, dtype=float)
        if array.shape[:len(self.shape)] != self.shape or not np.isfinite(array).all():
            raise ValueError("Expected finite values with shape domain_shape + channel_shape.")
        channels = array.shape[len(self.shape):]
        if any(n == 0 for n in channels):
            raise ValueError("Feature channel dimensions must be nonempty.")
        return array.reshape(self.n_samples, -1), channels

    def _group(self, flat, support):
        if support not in ("subtree", "exclusive"):
            raise ValueError("support must be 'subtree' or 'exclusive'.")
        grouped = np.column_stack([
            np.bincount(self.atom_id.ravel(), weights=col, minlength=self.n_nodes)
            for col in flat.T
        ])
        return self._sum_up(grouped) if support == "subtree" else grouped

    def pool(self, values: ArrayLike | None = None, *, reduction="mean", support="subtree"):
        """Aggregate scalar or multichannel samples without materializing masks.

        Returns shape ``(n_nodes,) + channel_shape``. Supported reductions are
        ``sum``, ``mean`` and population ``var``. Empty supports return zero.
        """
        if support not in ("subtree", "exclusive"):
            raise ValueError("support must be 'subtree' or 'exclusive'.")
        flat, channels = self._samples(values)
        if reduction == "sum":
            result = self._group(flat, support)
        elif reduction in ("mean", "var"):
            # Center first: E[X^2] - E[X]^2 is inaccurate for large DC offsets.
            origin = flat.mean(axis=0)
            shifted = flat - origin
            counts = self.area if support == "subtree" else self.exclusive_area
            sums = self._group(shifted, "exclusive")
            atom_mean = _divide(sums, self.exclusive_area)
            mean = _divide(self._sum_up(sums), self.area) if support == "subtree" else atom_mean
            if reduction == "mean":
                result = mean + origin
                result[counts == 0] = 0
            else:
                # Within-atom squared residuals plus between-piece contrasts:
                # unlike subtracting two second moments, this does not create
                # spurious sqrt(machine-epsilon) stds on constant small basins.
                squared = (shifted - atom_mean[self.atom_id.ravel()])**2
                deviation = self._group(squared, "exclusive")
                if support == "subtree":
                    deviation += self.exclusive_area[:, None] * (atom_mean-mean)**2
                    child = self.area[1:, None] * (mean[1:]-mean[self.parent[1:]])**2
                    np.add.at(deviation, self.parent[1:], child)
                    deviation = self._sum_up(deviation)
                result = _divide(deviation, counts)
        else:
            raise ValueError("reduction must be 'sum', 'mean' or 'var'.")
        return result.reshape((self.n_nodes,) + channels)

    def _node_values(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim == 0 or values.shape[0] != self.n_nodes or not np.isfinite(values).all():
            raise ValueError("Expected finite values with one row per compact node.")
        return values

    def project(self, node_values: ArrayLike, *, mode="exclusive", include_root=True):
        """Map node values to samples, preserving trailing channel dimensions.

        ``exclusive`` selects the deepest node. ``path_sum`` / ``path_mean``
        aggregate all its ancestors. The root is included unless explicitly
        excluded from a path aggregation. These are feature values, never dual-
        negated signal values.
        """
        values = self._node_values(node_values)
        if mode == "exclusive":
            return values[self.atom_id]
        if mode not in ("path_sum", "path_mean"):
            raise ValueError("mode must be 'exclusive', 'path_sum' or 'path_mean'.")
        values = values.copy()
        if not include_root:
            values[0] = 0
        aggregated = self._sum_down(values)
        if mode == "path_mean":
            counts = self.depth + int(include_root)
            aggregated = _divide(aggregated, counts)
        return aggregated[self.atom_id]

    def project_contributions(self, contributions: ArrayLike, *, support="subtree"):
        """Distribute node contributions uniformly, conserving their total sum.

        Overlapping nested supports add. A nonzero contribution on an empty
        support is rejected rather than silently discarded. This is an additive
        accounting map, not a causal attribution or a segmentation probability.
        """
        values = self._node_values(contributions)
        if support not in ("subtree", "exclusive"):
            raise ValueError("support must be 'subtree' or 'exclusive'.")
        counts = self.area if support == "subtree" else self.exclusive_area
        if np.any(values[counts == 0] != 0):
            raise ValueError("A nonzero contribution cannot be assigned to an empty support.")
        scaled = _divide(values, counts)
        return self.project(scaled, mode="path_sum" if support == "subtree" else "exclusive")

    @cached_property
    def _signal_mean(self):
        return self.pool()

    @cached_property
    def _signal_var(self):
        return self.pool(reduction="var")

    def node_features(self) -> dict[str, np.ndarray]:
        """Finite named columns; counts measure original samples, not tree vertices.

        ``fill_volume`` uses the tree's polarity and is zero at the essential
        root. Areas are sample counts; physical units can be supplied by pooling
        a user-defined feature/measure map. Geometry is available via ``pool``
        on coordinate maps, without imposing coordinates on abstract graphs.
        """
        lifetime = np.where(self.is_essential, 0.0, self.persistence)
        fill = np.zeros(self.n_nodes)
        signed_mean = -self._signal_mean if self.dual else self._signal_mean
        finite = ~self.is_essential
        fill[finite] = self.area[finite] * (self.death[finite] - signed_mean[finite])
        return {
            "persistence": lifetime,
            "area": self.area.copy(),
            "area_fraction": self.area / self.n_samples,
            "exclusive_area": self.exclusive_area.copy(),
            "depth": self.depth.copy(),
            "height": self.height.copy(),
            "child_count": np.bincount(self.parent[1:], minlength=self.n_nodes),
            "mean": self._signal_mean.copy(),
            "std": np.sqrt(self._signal_var),
            "fill_volume": np.maximum(fill, 0),
            "is_root": self.is_root.astype(float),
            "is_essential": self.is_essential.astype(float),
        }

    def edge_features(self) -> dict[str, np.ndarray]:
        """One row per non-root child; contrast uses parent minus that child."""
        child, parent = np.arange(1, self.n_nodes), self.parent[1:]
        remaining = self.area[parent] - self.area[child]
        difference = self._signal_mean[child] - self._signal_mean[parent]
        contrast = np.divide(
            self.area[parent] * difference, remaining,
            out=np.zeros_like(difference), where=remaining > 0,
        )
        finite_ratio = ~(self.is_essential[child] | self.is_essential[parent])
        return {
            "child": child,
            "parent": parent.copy(),
            "area_ratio": np.divide(
                self.area[child], self.area[parent],
                out=np.zeros(child.size), where=self.area[parent] > 0,
            ),
            "persistence_ratio": np.divide(
                self.persistence[child], self.persistence[parent],
                out=np.zeros(child.size), where=finite_ratio,
            ),
            "finite_persistence_ratio": finite_ratio,
            "mean_contrast": contrast,
            "has_remainder": remaining > 0,
            "parent_is_root": parent == 0,
        }

    def at_threshold(self, epsilon: float):
        """Requery the original tree at a threshold, without rebuilding it."""
        return BasinHierarchy(
            self._tree, self.signal, shape=self.shape,
            sample_vertices=self._sample_vertices, epsilon=epsilon, dual=self.dual,
        )

    def path_features(
        self,
        epsilons: Sequence[float],
        *,
        features=("persistence", "area_fraction", "mean", "std", "depth", "child_count"),
    ):
        """Fixed-channel image: threshold-major concatenation of basin features.

        Each threshold reuses the original merge tree. Depth, height and child
        count refer to that threshold's retained hierarchy. The output has
        ``shape + (len(epsilons) * len(features),)``. Thresholds and feature names
        should be shared across images. Dense output costs O(samples * channels).
        """
        epsilons, features = tuple(epsilons), tuple(features)
        if not epsilons or not features:
            raise ValueError("At least one threshold and feature are required.")
        maps = []
        for epsilon in epsilons:
            h = self if float(epsilon) == self.epsilon else self.at_threshold(epsilon)
            table = h.node_features()
            if any(name not in table for name in features):
                raise ValueError("Unknown basin feature name.")
            maps.append(h.project(np.column_stack([table[name] for name in features])))
        return np.concatenate(maps, axis=-1)

    def contrast_energy(self, feature_map: ArrayLike | None = None) -> BasinEnergy:
        """Decompose variance into hierarchical splits and atomic residuals.

        Channels are treated separately. Summing both arrays over all nodes,
        including the root, equals the total squared deviation from the domain
        mean. A basis of child orderings is unnecessary. No dense masks are built.
        """
        flat, channels = self._samples(feature_map)
        centered = (flat - flat.mean(axis=0)).reshape(self.shape + channels)
        mean = self.pool(centered)
        atom_mean = self.pool(centered, support="exclusive")
        expand = (-1,) + (1,) * len(channels)
        split = self.exclusive_area.reshape(expand) * (atom_mean - mean)**2
        child_contrast = self.area[1:].reshape(expand) * (mean[1:] - mean[self.parent[1:]])**2
        np.add.at(split, self.parent[1:], child_contrast)
        residual = self.exclusive_area.reshape(expand) * self.pool(
            centered, reduction="var", support="exclusive"
        )
        return BasinEnergy(split=split, residual=residual)

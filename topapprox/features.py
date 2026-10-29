"""Fixed-length, permutation-invariant basin descriptors using only NumPy."""

from __future__ import annotations

import numpy as np

from .basins import BasinHierarchy

__all__ = ["BasinVectorizer"]


class BasinVectorizer:
    """Fit comparable feature coordinates, then vectorize basin hierarchies.

    Parameters
    ----------
    kind
        ``nodes`` averages node attributes. ``relations`` concatenates that
        block, parent-child outer products, and decayed ancestor-child outer
        products. ``energy`` weights the basis by split/residual energy per
        input sample, with two separate essential-root energy coordinates.
    features
        Named columns from ``BasinHierarchy.node_features``. ``is_root`` is
        always added separately. Defaults include structure; use only
        persistence/area/mean/std for a structure-free *node* baseline.
    basis
        ``linear`` standardizes attributes using training-basin means/stds.
        ``soft_bins`` uses triangular bins over training minima/maxima, clipping
        new values to that range. Both append a bias and an essential-root flag.
    ancestor_decay
        Weights of successive ancestor steps, in [0, 1]. Relevant to relations.
    normalize
        Average over non-root nodes with nonempty sample support instead of summing. Energy uses
        per-sample normalization, preserving squared signal units.

    Notes
    -----
    Call ``fit`` only on training hierarchies. No graph-library or sklearn
    dependency is required. The root's numerical attributes are masked to zero
    in the fitted basis, with its flag set to one. For q basis coordinates the
    default relation descriptor has q + (1 + len(ancestor_decay)) * q**2 entries;
    the default linear basis gives q=8 and 200 entries. These are lossy summary
    features, not a complete tree invariant or a proven stable tree metric.
    """

    def __init__(
        self,
        *,
        kind="relations",
        features=("persistence", "area_fraction", "mean", "std", "depth", "child_count"),
        basis="linear",
        n_bins=4,
        ancestor_decay=(0.5, 0.9),
        normalize=True,
    ):
        self.kind = kind
        self.features = features
        self.basis = basis
        self.n_bins = n_bins
        self.ancestor_decay = ancestor_decay
        self.normalize = normalize

    def _check_fitted(self):
        if not hasattr(self, "n_features_out_"):
            raise RuntimeError("Call fit on training hierarchies before transform.")

    def _raw(self, hierarchy):
        if not isinstance(hierarchy, BasinHierarchy):
            raise TypeError("Expected BasinHierarchy objects, e.g. filter.basin_hierarchy().")
        table = hierarchy.node_features()
        if any(name not in table for name in self.features_):
            raise ValueError(f"Unknown features; available columns are {tuple(table)}.")
        return np.column_stack([table[name] for name in self.features_])

    def fit(self, hierarchies, y=None):
        """Learn basis scaling/ranges from non-root training basins only."""
        del y
        if self.kind not in ("nodes", "relations", "energy"):
            raise ValueError("kind must be 'nodes', 'relations' or 'energy'.")
        if self.basis not in ("linear", "soft_bins"):
            raise ValueError("basis must be 'linear' or 'soft_bins'.")
        if isinstance(self.features, str):
            raise ValueError("features must be a sequence of distinct feature names.")
        self.features_ = tuple(self.features)
        if (
            not self.features_ or len(set(self.features_)) != len(self.features_)
            or "is_root" in self.features_
        ):
            raise ValueError("Use distinct nonempty feature names; is_root is added automatically.")
        if not isinstance(self.n_bins, (int, np.integer)) or self.n_bins < 2:
            raise ValueError("n_bins must be an integer >= 2.")
        self.ancestor_decay_ = tuple(float(a) for a in self.ancestor_decay)
        if any(not np.isfinite(a) or not 0 <= a <= 1 for a in self.ancestor_decay_):
            raise ValueError("Ancestor decay must lie in [0, 1].")
        if len(set(self.ancestor_decay_)) != len(self.ancestor_decay_):
            raise ValueError("Ancestor decay values must be distinct.")
        # Bound fitting storage by feature dimension rather than total basin count.
        count, mean, moment = 0, np.zeros(len(self.features_)), np.zeros(len(self.features_))
        minimum, maximum = np.full_like(mean, np.inf), np.full_like(mean, -np.inf)
        n_hierarchies = 0
        for h in hierarchies:
            n_hierarchies += 1
            raw = self._raw(h)[(~h.is_root) & (h.area > 0)]
            if raw.shape[0] == 0:
                continue
            n = raw.shape[0]
            batch_mean = raw.mean(axis=0)
            delta = batch_mean - mean
            moment += ((raw - batch_mean)**2).sum(axis=0) + delta**2 * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
            minimum = np.minimum(minimum, raw.min(axis=0))
            maximum = np.maximum(maximum, raw.max(axis=0))
        if n_hierarchies == 0:
            raise ValueError("At least one training hierarchy is required.")
        self.mean_ = mean
        self.scale_ = np.sqrt(moment / max(count, 1))
        self.scale_[self.scale_ < 1e-12] = 1.0
        self.minimum_ = minimum if count else np.zeros_like(mean)
        self.maximum_ = maximum if count else np.zeros_like(mean)
        self.kind_, self.basis_, self.n_bins_ = self.kind, self.basis, int(self.n_bins)
        self.normalize_ = bool(self.normalize)
        numerical_names = (
            list(self.features_) if self.basis_ == "linear" else
            [f"{name}.bin{b}" for name in self.features_ for b in range(self.n_bins_)]
        )
        self.basis_names_ = ("bias", *numerical_names, "is_root")
        names = [f"node:{name}" for name in self.basis_names_]
        if self.kind_ == "relations":
            for label in ("edge", *(f"ancestor[{a:g}]" for a in self.ancestor_decay_)):
                names.extend(
                    f"{label}:parent.{p}->child.{c}"
                    for p in self.basis_names_ for c in self.basis_names_
                )
        elif self.kind_ == "energy":
            names = [
                f"{part}:{name}" for part in ("split", "residual") for name in self.basis_names_
            ] + ["root:split", "root:residual"]
        self.feature_names_ = tuple(names)
        self.n_features_out_ = len(names)
        return self

    def _encode(self, hierarchy):
        self._check_fitted()
        raw = self._raw(hierarchy)
        if self.basis_ == "linear":
            numerical = (raw - self.mean_) / self.scale_
        else:
            width = self.maximum_ - self.minimum_
            position = np.divide(
                raw - self.minimum_, width, out=np.zeros_like(raw), where=width > 0,
            )
            position = np.clip(position, 0, 1) * (self.n_bins_ - 1)
            numerical = np.maximum(
                1 - np.abs(position[..., None] - np.arange(self.n_bins_)), 0
            ).reshape(hierarchy.n_nodes, -1)
        numerical[0] = 0
        return np.column_stack((np.ones(hierarchy.n_nodes), numerical, hierarchy.is_root))

    def _weights(self, h):
        weights = (h.area > 0).astype(float)
        weights[0] = 0
        if self.normalize_:
            weights /= max(weights.sum(), 1)
        return weights

    def _contexts(self, h, encoded):
        immediate = encoded[h.parent].copy()
        immediate[0] = 0
        yield immediate
        for decay in self.ancestor_decay_:
            yield h._sum_down(immediate, decay=decay)

    def transform_one(self, hierarchy):
        """Vectorize one hierarchy without constructing per-node feature vectors."""
        h = hierarchy
        x = self._encode(h)
        if self.kind_ == "energy":
            energy = h.contrast_energy()
            return np.r_[
                x[1:].T @ energy.split[1:], x[1:].T @ energy.residual[1:],
                energy.split[0], energy.residual[0],
            ] / h.n_samples
        weighted = x * self._weights(h)[:, None]
        blocks = [weighted.sum(axis=0)]
        if self.kind_ == "relations":
            blocks.extend((context.T @ weighted).ravel() for context in self._contexts(h, x))
        return np.concatenate(blocks)

    def transform(self, hierarchies):
        """Return shape (number of hierarchies, n_features_out_)."""
        self._check_fitted()
        rows = [self.transform_one(h) for h in hierarchies]
        return np.vstack(rows) if rows else np.empty((0, self.n_features_out_))

    def fit_transform(self, hierarchies, y=None):
        hierarchies = list(hierarchies)
        return self.fit(hierarchies, y).transform(hierarchies)

    def get_feature_names_out(self):
        self._check_fitted()
        return np.asarray(self.feature_names_, dtype=str)

    def linear_contributions(self, hierarchy, coefficients):
        """Exact node contributions to dot(transform_one(h), coefficients).

        The classifier intercept is not included. Coefficients must be in this
        vectorizer's output coordinates (undo any subsequent standardization).
        For relation blocks a parent/ancestor-child term is assigned to its
        child. Project with ``h.project_contributions`` to conserve the score.
        """
        x = self._encode(hierarchy)
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (self.n_features_out_,) or not np.isfinite(coefficients).all():
            raise ValueError("Expected one finite coefficient per output feature.")
        h, q = hierarchy, x.shape[1]
        if self.kind_ == "energy":
            energy = h.contrast_energy()
            result = (x @ coefficients[:q]) * energy.split
            result += (x @ coefficients[q:2*q]) * energy.residual
            result[0] = coefficients[-2] * energy.split[0] + coefficients[-1] * energy.residual[0]
            return result / h.n_samples
        result = x @ coefficients[:q]
        if self.kind_ == "relations":
            cursor = q
            for context in self._contexts(h, x):
                matrix = coefficients[cursor:cursor + q*q].reshape(q, q)
                result += np.sum((context @ matrix) * x, axis=1)
                cursor += q*q
        return result * self._weights(h)

"""Splitting a signal into kept and removed parts, and into persistence bands.

The contract is checked on the outputs themselves: the parts add up to the
signal, and rebuilding the merge tree of each part gives back exactly the
persistence values of the basins it is meant to carry.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

import topapprox as ta
from topapprox.criteria import area, persistence


def random_graph(seed):
    faces, holes, n_vertices = ta.random_graph_with_faces(12, n_holes=2, rng=random.Random(seed))
    return ta.GraphWithFaces(faces, holes, np.random.default_rng(seed).random(n_vertices))


FRONTS = [
    pytest.param(lambda: ta.ImageFilter(np.random.default_rng(0).random((30, 40))), id="image"),
    pytest.param(lambda: ta.ImageFilter(np.random.default_rng(1).random((30, 40)), dual=True),
                 id="image-dual"),
    pytest.param(lambda: ta.ImageFilter(np.random.default_rng(2).random((9, 10, 8))), id="volume"),
    pytest.param(lambda: ta.ImageFilter(np.random.default_rng(3).random((9, 10, 8)), dual=True),
                 id="volume-dual"),
    pytest.param(lambda: ta.ImageFilter(np.random.default_rng(4).random((5, 6, 5, 6))), id="4d"),
    pytest.param(lambda: ta.ImageFilter(np.random.default_rng(5).random((7, 8, 7, 8)), dual=True),
                 id="4d-dual"),
    pytest.param(lambda: ta.GraphFilter(random_graph(4)), id="graph"),
    pytest.param(lambda: ta.GraphFilter(random_graph(5), dual=True), id="graph-dual"),
    pytest.param(lambda: ta.GraphFilter.from_array(np.random.default_rng(6).random((12, 14))),
                 id="from-array"),
]


def signal_of(front):
    return front.signal if isinstance(front, ta.ImageFilter) else front.graph.signal.reshape(
        front.shape if front.shape is not None else -1)


def rebuild(front, values):
    """The same kind of filter, applied to ``values``."""
    if isinstance(front, ta.ImageFilter):
        return ta.ImageFilter(values, dual=front.dual)
    return ta.GraphFilter(front.graph.with_signal(np.ravel(values)), dual=front.dual)


def finite(front, values):
    """Finite persistence values of ``values``, sorted."""
    tree = rebuild(front, values).tree
    return np.sort(tree.persistence[tree.removable])


def carried(front, values):
    """Persistence values of a removed part, the depth of an essential well included."""
    tree = rebuild(front, values).tree
    finite = tree.persistence[tree.removable]
    lowest = tree.birth[tree.root]
    if np.isfinite(lowest) and lowest < 0:  # a primal part: its deepest well is essential
        finite = np.r_[finite, -lowest]
    return np.sort(finite)


def expected(tree, mask):
    return np.sort(tree.persistence[mask])


def thresholds(tree, quantiles):
    return list(np.quantile(tree.persistence[tree.removable], quantiles))


@pytest.mark.parametrize("make", FRONTS)
@pytest.mark.parametrize("rule", ["min", "max"])
def test_split_carries_the_removed_pairs(make, rule):
    front = make()
    tree = front.tree
    signal = signal_of(front)
    t1, t2 = thresholds(tree, [0.4, 0.8])
    for criterion in (t1, area < 6, area > 4, persistence.between(t1, t2),
                      persistence.rank() > 5):
        kept, removed = front.split(criterion, rule=rule)
        gone = tree.removed_basins(criterion, rule=rule)
        assert np.array_equal(kept, front.filter(criterion, rule=rule))
        assert np.allclose(kept + removed, signal)
        sign = -1 if front.dual else 1
        assert np.all(sign * removed <= 0)
        bound = tree.persistence[gone].max() if gone.any() else 0.0
        assert np.abs(removed).max() <= bound
        assert np.allclose(finite(front, kept), expected(tree, tree.removable & ~gone))
        assert np.allclose(carried(front, removed), expected(tree, gone))


@pytest.mark.parametrize("make", FRONTS)
def test_persistence_bands(make):
    front = make()
    tree = front.tree
    signal = signal_of(front)
    cuts = thresholds(tree, [0.3, 0.6, 0.9])
    parts = front.bands(cuts)
    assert parts.shape == (len(cuts) + 1,) + signal.shape
    assert np.allclose(parts.sum(axis=0), signal)
    p = tree.persistence
    edges = [0.0] + cuts + [np.inf]
    for i, part in enumerate(parts[:-1]):
        inside = tree.removable & (p >= edges[i]) & (p < edges[i + 1])
        assert np.allclose(carried(front, part), expected(tree, inside))
        assert np.abs(part).max() < edges[i + 1]
    assert np.allclose(finite(front, parts[-1]), expected(tree, tree.removable & (p >= cuts[-1])))
    assert np.abs(parts[-1] - signal).max() < cuts[-1]


def test_bands_with_nested_criteria():
    front = ta.ImageFilter(np.random.default_rng(8).random((25, 25)))
    tree = front.tree
    t = thresholds(tree, [0.5])[0]
    criteria = [area < 3, (area < 3) | (persistence < t), (area < 10) | (persistence < t)]
    parts = front.bands(criteria)
    removed = [np.zeros(tree.n_vertices, bool)] + [tree.removed_basins(c) for c in criteria]
    for i, part in enumerate(parts[:-1]):
        assert np.allclose(carried(front, part), expected(tree, removed[i + 1] & ~removed[i]))
    assert np.allclose(parts.sum(axis=0), front.signal)
    # One criterion: the same as split, in the other order.
    kept, gone = front.split(area > 4, rule="max")
    assert np.allclose(front.bands([area > 4], rule="max"), [gone, kept])


def test_bands_validation():
    front = ta.ImageFilter(np.random.default_rng(9).random((15, 15)))
    with pytest.raises(ValueError):
        front.bands([0.5, 0.1])  # not nested
    with pytest.raises(ValueError):
        front.bands([persistence < 0.5, area < 2])
    with pytest.raises(ValueError):
        front.bands([])
    with pytest.raises(TypeError):
        front.bands(0.1)
    front.bands([0.1, 0.1])  # equal criteria give an empty band
    assert np.all(front.bands([0.1, 0.1])[1] == 0)


def test_one_shot_bands():
    image = np.random.default_rng(10).random((20, 20))
    for dual in (False, True):
        assert np.array_equal(ta.bands(image, [0.1, 0.3], dual=dual),
                              ta.ImageFilter(image, dual=dual).bands([0.1, 0.3]))
    graph = random_graph(11)
    assert np.array_equal(ta.bands(graph, [0.2]), ta.GraphFilter(graph).bands([0.2]))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("dual", [False, True])
def test_split_with_plateaus(seed, dual):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 6, size=(rng.integers(3, 15), rng.integers(3, 15))).astype(float)
    front = ta.ImageFilter(image, dual=dual)
    tree = front.tree
    for criterion in (1.5, 3, area < 4, area > 3, persistence.rank() > 2):
        for rule in ("min", "max"):
            kept, removed = front.split(criterion, rule=rule)
            gone = tree.removed_basins(criterion, rule=rule)
            assert np.array_equal(kept + removed, image)  # exact for integers
            assert np.array_equal(finite(front, kept), expected(tree, tree.removable & ~gone))
            assert np.array_equal(carried(front, removed), expected(tree, gone))

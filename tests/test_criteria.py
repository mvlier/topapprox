"""Criteria and attributes, and what filtering with them guarantees.

Attributes are checked against explicit descendant sets.  The filtering
contract is checked on the output itself: rebuilding the merge tree of a
filtered signal must give back exactly the persistence pairs of the basins
that were not removed, and the signal must move by no more than the largest
persistence removed.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

import topapprox as ta
from topapprox.criteria import (
    Attribute,
    Criterion,
    area,
    as_criterion,
    birth,
    death,
    depth,
    height,
    integral,
    persistence,
    volume,
)


def descendants(tree, vertex):
    children = [[] for _ in range(tree.n_vertices)]
    for v in range(tree.n_vertices):
        if v != tree.root:
            children[tree.parent[v]].append(v)
    collected, stack = [], [vertex]
    while stack:
        current = stack.pop()
        collected.append(current)
        stack.extend(children[current])
    return np.array(collected)


def generic_image(shape, seed):
    """Distinct values, so that persistence pairs are unambiguous."""
    rng = np.random.default_rng(seed)
    return rng.permutation(int(np.prod(shape))).reshape(shape).astype(float)


def random_graph(seed):
    faces, holes, n_vertices = ta.random_graph_with_faces(12, n_holes=2, rng=random.Random(seed))
    signal = np.random.default_rng(seed).permutation(n_vertices).astype(float)
    return ta.GraphWithFaces(faces, holes, signal)


def finite_pairs(tree, vertices=None):
    if vertices is None:
        vertices = np.flatnonzero(tree.removable)
    rows = np.column_stack((tree.birth[vertices], tree.death[vertices]))
    return rows[np.lexsort(rows.T[::-1])]


FILTERS = [
    pytest.param(lambda: ta.ImageFilter(generic_image((9, 11), 0)), id="image"),
    pytest.param(lambda: ta.ImageFilter(generic_image((9, 11), 1), dual=True), id="image-dual"),
    pytest.param(lambda: ta.ImageFilter(generic_image((4, 5, 4), 2)), id="volume"),
    pytest.param(lambda: ta.ImageFilter(generic_image((4, 5, 4), 3), dual=True), id="volume-dual"),
    pytest.param(lambda: ta.ImageFilter(generic_image((4, 5, 3, 4), 4)), id="4d"),
    pytest.param(lambda: ta.ImageFilter(generic_image((7, 8, 7, 8), 5), dual=True), id="4d-dual"),
    pytest.param(lambda: ta.GraphFilter(random_graph(4)), id="graph"),
    pytest.param(lambda: ta.GraphFilter(random_graph(5), dual=True), id="graph-dual"),
]

CRITERIA = [
    persistence < 10,
    area < 6,
    volume < 40,
    (persistence < 20) & area.between(3, 15),
    area > 4,
    persistence.rank() > 3,
    (depth >= 2) | (birth > 60),
    (area / persistence) > 0.5,
]


def rebuilt(front):
    """The same front end, applied to its own filtered output."""
    def make(values):
        if isinstance(front, ta.ImageFilter):
            return ta.ImageFilter(values, dual=front.dual)
        return ta.GraphFilter(front.graph.with_signal(values), dual=front.dual)
    return make


# ----------------------------------------------------------------------
# Attributes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("make", FILTERS)
def test_attributes_against_descendant_sets(make):
    front = make()
    tree = front.tree
    samples = np.random.default_rng(7).random(tree.n_samples)
    weights = integral(samples)(tree)
    for vertex in np.flatnonzero(tree.removable):
        inside = descendants(tree, vertex)
        own = inside[inside < tree.n_samples]
        assert area(tree)[vertex] == own.size
        assert np.isclose(weights[vertex], samples[own].sum())
        expected = (tree.death[vertex] - tree.birth[own]).sum()
        assert np.isclose(volume(tree)[vertex], expected)
    assert np.array_equal(depth(tree), tree.depth)
    assert np.array_equal(height(tree), tree.positive_height)
    assert np.array_equal(death(tree) - birth(tree), persistence(tree))
    # The root holds every sample, and infinite water.
    assert tree.area[tree.root] == tree.n_samples
    assert np.isinf(tree.volume[tree.root])


def test_area_ignores_auxiliary_vertices():
    graph = random_graph(3)
    dual = ta.GraphFilter(graph, dual=True).tree
    assert dual.n_vertices > dual.n_samples == graph.n_vertices
    assert dual.area[dual.root] == graph.n_vertices
    assert np.all(dual.area <= dual.subtree_size)
    image = ta.ImageFilter(np.arange(12.0).reshape(3, 4), dual=True).tree
    assert image.n_vertices == image.n_samples + 1
    assert image.area[image.root] == 12


def test_volume_is_exact_with_a_large_offset():
    image = 1e6 + np.array([[0, 2, 2], [2, 1, 2], [2, 2, 2.0]])
    tree = ta.ImageFilter(image).tree
    basin = 4  # the minimum at value 1e6 + 1, filled up to 1e6 + 2
    assert tree.persistence[basin] == 1
    assert tree.volume[basin] == 1.0


def test_rank_keeps_exactly_k_basins():
    image = np.random.default_rng(0).integers(0, 6, size=(12, 12)).astype(float)
    front = ta.ImageFilter(image)
    n_finite = int(front.tree.removable.sum())
    for k in (0, 1, 3, 10, n_finite, n_finite + 5):
        h = front.basin_hierarchy(persistence.rank() > k)
        assert h.n_nodes == 1 + min(k, n_finite)
    ranks = persistence.rank()(front.tree)
    assert np.all(np.isinf(ranks[~front.tree.removable]))
    assert sorted(ranks[front.tree.removable]) == list(range(1, n_finite + 1))
    smallest = persistence.rank(largest=False)(front.tree)
    assert np.array_equal(np.isinf(smallest), np.isinf(ranks))


def test_attribute_arithmetic_and_reprs():
    tree = ta.ImageFilter(generic_image((6, 6), 9)).tree
    assert np.allclose((2 * area + 1)(tree), 2 * tree.area + 1)
    assert np.allclose((1 - persistence / 2)(tree)[tree.removable],
                       1 - tree.persistence[tree.removable] / 2)
    assert np.allclose((-birth)(tree), -tree.birth)
    assert np.allclose(abs(-birth)(tree), np.abs(tree.birth))
    assert np.allclose((area ** 2)(tree), tree.area ** 2.0)
    assert repr((persistence < 0.5) & ~(area >= 3)) == "(persistence < 0.5) & (~(area >= 3.0))"
    assert repr(area / persistence > 2) == "(area / persistence) > 2.0"
    assert repr(np.float64(0.5) > persistence) == "persistence < 0.5"
    assert repr(persistence.rank() > 3) == "persistence.rank() > 3.0"


def test_combinators():
    tree = ta.ImageFilter(generic_image((7, 7), 4)).tree
    a, b = area < 5, persistence < 20
    assert np.array_equal((a & b)(tree), a(tree) & b(tree))
    assert np.array_equal((a | b)(tree), a(tree) | b(tree))
    assert np.array_equal((a ^ b)(tree), a(tree) ^ b(tree))
    assert np.array_equal((~a)(tree), ~a(tree))
    assert np.array_equal(area.between(2, 4)(tree), (tree.area >= 2) & (tree.area <= 4))


def test_misuse_is_rejected():
    tree = ta.ImageFilter(generic_image((4, 4), 0)).tree
    with pytest.raises(TypeError):
        bool(persistence < 1)
    with pytest.raises(TypeError):
        0.1 < persistence < 0.5  # noqa: B015 - chained comparisons would drop a side
    with pytest.raises(TypeError):
        persistence < 0.1 & area < 5  # noqa: B015 - precedence trap
    with pytest.raises(TypeError):
        as_criterion(persistence)
    with pytest.raises(TypeError):
        as_criterion("persistence < 1")
    with pytest.raises(TypeError):
        persistence < np.ones(3)  # noqa: B015
    with pytest.raises(ValueError):
        as_criterion(-1)
    with pytest.raises(TypeError):
        tree.filter(lambda t: t.persistence)
    with pytest.raises(ValueError):
        tree.filter(lambda t: np.zeros(3, dtype=bool))
    with pytest.raises(ValueError):
        tree.filter(0.1, rule="direct")
    with pytest.raises(ValueError):
        integral(np.ones(3))(tree)


def test_custom_attributes_and_callables():
    front = ta.ImageFilter(generic_image((8, 8), 5))
    tree = front.tree
    log_area = Attribute(lambda t: np.log(t.area), "log_area")
    assert np.array_equal(front.filter(log_area < np.log(4)), front.filter(area < 4))
    as_function = Criterion(lambda t: t.area < 4, "small")
    assert repr(as_function) == "small"
    assert np.array_equal(front.filter(as_function), front.filter(area < 4))
    assert np.array_equal(front.filter(lambda t: t.area < 4), front.filter(area < 4))
    # A mean over basins, from attribute arithmetic.
    x = np.random.default_rng(1).random(front.signal.shape)
    mean_x = integral(x) / area
    vertex = int(np.flatnonzero(tree.removable)[0])
    inside = descendants(tree, vertex)
    assert np.isclose(mean_x(tree)[vertex], x.ravel()[inside].mean())


# ----------------------------------------------------------------------
# What filtering guarantees
# ----------------------------------------------------------------------


@pytest.mark.parametrize("make", FILTERS)
@pytest.mark.parametrize("rule", ["min", "max"])
@pytest.mark.parametrize("criterion", CRITERIA, ids=repr)
def test_filtering_keeps_exactly_the_surviving_pairs(make, rule, criterion):
    front = make()
    tree = front.tree
    removed = tree.removed_basins(criterion, rule=rule)
    surviving = np.flatnonzero(tree.removable & ~removed)

    values = tree.filter(criterion, rule=rule)
    assert np.all(values >= tree.birth)
    bound = tree.persistence[removed].max() if removed.any() else 0.0
    moved = values != tree.birth  # also skips the dual point at infinity
    assert np.all(values[moved] - tree.birth[moved] <= bound)
    assert np.all(values[~removed & tree.is_basin] == tree.birth[~removed & tree.is_basin])

    output = front.filter(criterion, rule=rule)
    signal = front.signal if isinstance(front, ta.ImageFilter) else front.graph.signal
    assert np.max(np.abs(output - signal), initial=0.0) <= bound
    again = rebuilt(front)(output).tree
    assert np.array_equal(finite_pairs(again), finite_pairs(tree, surviving))


@pytest.mark.parametrize("make", FILTERS)
def test_rules(make):
    tree = make().tree
    # Increasing criteria: both rules remove the same basins.
    for criterion in (persistence < 15, area < 8, volume < 30, (depth > 2) | (death < 50)):
        assert np.array_equal(tree.removed_basins(criterion),
                              tree.removed_basins(criterion, rule="max"))
    # Otherwise "max" removes less, and never a basin the criterion keeps.
    for criterion in (area > 3, persistence.rank() > 2, (area > 2) & (persistence < 30)):
        low = tree.removed_basins(criterion, rule="max")
        high = tree.removed_basins(criterion)
        assert np.all(high[low])
        assert np.all(criterion(tree)[low])


def test_one_shot_criteria_for_minima_and_maxima():
    image = np.random.default_rng(3).random((10, 10))
    first = ta.ImageFilter(image).filter(area < 4)
    expected = ta.ImageFilter(first, dual=True).filter(0.2)
    assert np.array_equal(ta.filter(image, {"minima": area < 4, "maxima": 0.2}), expected)
    assert np.array_equal(ta.filter(image, (area < 4, 0.2)), expected)
    assert np.array_equal(ta.filter(image, area < 4, order="minima"), first)
    maxima_first = ta.ImageFilter(ta.ImageFilter(image, dual=True).filter(0.2)).filter(area < 4)
    assert np.array_equal(ta.filter(image, (area < 4, 0.2), order=("maxima", "minima")),
                          maxima_first)
    with pytest.raises(KeyError, match="maxima"):
        ta.filter(image, {"minima": 0.1})
    with pytest.raises(ValueError, match="keyed by"):
        ta.filter(image, {0: 0.1, 1: 0.1})
    with pytest.raises(ValueError):
        ta.filter(image, (0.1, 0.2, 0.3))


def test_star_import_shadows_no_builtin():
    import builtins

    assert callable(ta.filter) and callable(ta.bands)
    assert not set(ta.__all__) & set(dir(builtins))
    namespace = {}
    exec("from topapprox import *", namespace)
    assert "filter" not in namespace and "bands" in namespace

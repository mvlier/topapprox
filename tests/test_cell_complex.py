"""Signals on cell complexes of any dimension (volumetric meshes)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import topapprox as ta
from topapprox.criteria import area, persistence
from topapprox.graph import _simplicial_boundary

from .test_backends import assert_same_tree


def finite(diagram):
    rows = np.asarray(diagram, dtype=float).reshape(-1, 2)
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 1] > rows[:, 0])]
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


def grid_boundary_vertices(shape):
    index = np.arange(int(np.prod(shape))).reshape(shape)
    return np.unique(np.concatenate([np.take(index, [0, n - 1], axis).ravel()
                                     for axis, n in enumerate(shape)]))


def cube_complex(values):
    """A grid as a complex of cubes: axis edges, one cell per cube, one boundary."""
    shape = values.shape
    index = np.arange(values.size).reshape(shape)
    edges = np.concatenate([
        np.column_stack((np.take(index, range(n - 1), axis).ravel(),
                         np.take(index, range(1, n), axis).ravel()))
        for axis, n in enumerate(shape)
    ])
    corners = itertools.product((0, 1), repeat=len(shape))
    cubes = np.stack([index[tuple(slice(c, c + n - 1) for c, n in zip(corner, shape))].ravel()
                      for corner in corners], axis=1)
    return ta.CellComplex(cubes, values.ravel(), edges=edges,
                          boundary=[grid_boundary_vertices(shape)])


def freudenthal(shape, skip=lambda corner: False):
    """Tetrahedra (d! per cube) along monotone paths through the cubes of a grid."""
    index = np.arange(int(np.prod(shape))).reshape(shape)
    simplices = []
    for corner in itertools.product(*(range(n - 1) for n in shape)):
        if skip(corner):
            continue
        for order in itertools.permutations(range(len(shape))):
            point = list(corner)
            simplex = [index[tuple(point)]]
            for axis in order:
                point[axis] += 1
                simplex.append(index[tuple(point)])
            simplices.append(simplex)
    return np.array(simplices)


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("shape", [(6, 7, 8), (4, 5, 3, 4)])
def test_cubes_reproduce_the_grid(shape, dual, method):
    values = np.random.default_rng(len(shape)).random(shape)
    if dual and len(shape) == 4:
        values = np.random.default_rng(7).random((5, 6, 5, 6))
    complex_ = cube_complex(values)
    graph_tree = ta.GraphFilter(complex_, dual=dual, method=method).diagram()
    grid_tree = ta.ImageFilter(values, dual=dual, method=method).diagram()
    np.testing.assert_allclose(finite(graph_tree[:, :2]), finite(grid_tree[:, :2]))
    if not dual:  # the 1-skeleton is the primal grid graph itself
        assert_same_tree(ta.GraphFilter(complex_, method=method).tree,
                         ta.ImageFilter(values, method=method).tree)


def test_tetrahedra_match_gudhi():
    gudhi = pytest.importorskip("gudhi")
    shape = (6, 7, 8)
    values = np.random.default_rng(5).random(shape).ravel()
    simplices = freudenthal(shape)
    tree = gudhi.SimplexTree()
    for simplex in simplices:
        tree.insert(simplex.tolist())
    for simplex, _ in tree.get_simplices():
        tree.assign_filtration(simplex, float(values[simplex].max()))
    tree.make_filtration_non_decreasing()
    tree.compute_persistence(persistence_dim_max=True)
    h0, h2 = ta.persistence_diagram(ta.CellComplex.from_simplices(simplices, values))
    assert len(finite(h2)) > 0
    np.testing.assert_allclose(finite(h0), finite(tree.persistence_intervals_in_dimension(0)))
    np.testing.assert_allclose(finite(h2), finite(tree.persistence_intervals_in_dimension(2)))


def test_simplicial_boundary_components():
    shape = (6, 6, 6)
    hollow = freudenthal(shape, skip=lambda corner: corner == (2, 2, 2))
    components = sorted(_simplicial_boundary(hollow), key=len)
    assert [len(c) for c in components] == [8, 6**3 - 4**3]
    inner = np.arange(6**3).reshape(shape)[2:4, 2:4, 2:4].ravel()
    np.testing.assert_array_equal(components[0], np.sort(inner))
    assert len(_simplicial_boundary(freudenthal(shape))) == 1
    # Triangles: the boundary of a disc is one cycle; an annulus has two.
    disc = freudenthal((5, 5))
    assert len(_simplicial_boundary(disc)) == 1
    annulus = freudenthal((5, 5), skip=lambda corner: corner in {(1, 1), (1, 2), (2, 1), (2, 2)})
    assert sorted(len(c) for c in _simplicial_boundary(annulus)) == [8, 16]


def test_a_hollow_domain_has_an_essential_cavity():
    shape = (7, 7, 7)
    hollow = freudenthal(shape, skip=lambda corner: all(2 <= c <= 3 for c in corner))
    used = np.unique(hollow)  # the point in the middle of the hole lies on no cell
    assert used.size == np.prod(shape) - 1
    hollow = np.searchsorted(used, hollow)
    values = np.random.default_rng(6).random(used.size)
    front = ta.GraphFilter(ta.CellComplex.from_simplices(hollow, values), dual=True)
    tree = front.tree
    merged = tree.parent != np.arange(tree.n_vertices)
    essential = np.flatnonzero(tree.is_basin & ~np.isfinite(tree.persistence) & merged)
    assert essential.size == 1  # the cavity of the domain itself, born at +inf
    # No criterion removes it, and filtering leaves it where it was.
    out = front.filter(np.inf)
    after = ta.GraphFilter(front.graph.with_signal(out), dual=True).tree
    assert np.isclose(after.death[after.n_samples:].max(), tree.death[tree.n_samples:].max())
    gudhi = pytest.importorskip("gudhi")
    simplex_tree = gudhi.SimplexTree()
    for simplex in hollow:
        simplex_tree.insert(simplex.tolist())
    for simplex, _ in simplex_tree.get_simplices():
        simplex_tree.assign_filtration(simplex, float(values[simplex].max()))
    simplex_tree.make_filtration_non_decreasing()
    simplex_tree.compute_persistence(persistence_dim_max=True)
    born = [b for b, d in simplex_tree.persistence_intervals_in_dimension(2) if np.isinf(d)]
    assert len(born) == 1
    assert np.isclose(-tree.death[essential[0]], born[0])


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("criterion", [0.15, (persistence < 0.3) & (area < 30), persistence.rank() > 3])
def test_filter_guarantees_on_tetrahedra(dual, criterion):
    values = np.random.default_rng(8).random(6 * 7 * 8)
    complex_ = ta.CellComplex.from_simplices(freudenthal((6, 7, 8)), values)
    front = ta.GraphFilter(complex_, dual=dual)
    tree = front.tree
    removed = tree.removed_basins(criterion)
    out = front.filter(criterion)
    change = (values - out) if dual else (out - values)
    assert np.all(change >= 0)
    gone = tree.persistence[removed]
    assert change.max() <= (gone.max() if gone.size else 0.0) + 1e-12
    kept = tree.removable & ~removed
    rebuilt = ta.GraphFilter(complex_.with_signal(out), dual=dual).tree
    before = np.sort(tree.persistence[kept])
    after = np.sort(rebuilt.persistence[rebuilt.removable])
    np.testing.assert_allclose(after, before)


def test_one_shot_functions_take_complexes():
    values = np.random.default_rng(9).random(5 * 6 * 7)
    complex_ = ta.CellComplex.from_simplices(freudenthal((5, 6, 7)), values)
    both = ta.filter(complex_, 0.2)
    minima = ta.GraphFilter(complex_).filter(0.2)
    expected = ta.GraphFilter(complex_.with_signal(minima), dual=True).filter(0.2)
    np.testing.assert_array_equal(both, expected)
    parts = ta.bands(complex_, [0.1, 0.3], dual=True)
    np.testing.assert_allclose(parts.sum(axis=0), values)
    h0, top = ta.persistence_diagram(complex_)
    assert np.isinf(h0[:, 1]).sum() == 1  # the global minimum
    assert np.isfinite(top).all()  # a solid box encloses no cavity for good
    assert ta.GraphFilter(complex_).basin_hierarchy(0.1).graph is complex_


def test_complexes_draw_their_merge_tree_only():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.random.default_rng(10).random(4 * 5 * 6)
    h = ta.GraphFilter(ta.CellComplex.from_simplices(freudenthal((4, 5, 6)), values)).basin_hierarchy(0.1)
    with pytest.raises(ValueError, match="cell complex"):
        ta.plot_basin_hierarchy(h)
    ta.plot_merge_tree(h)
    plt.close("all")


def test_cell_complex_validation():
    with pytest.raises(ValueError, match="explicit edges and boundary"):
        ta.CellComplex([[0, 1, 2, 3]], np.zeros(4))
    with pytest.raises(ValueError, match="same number"):
        ta.CellComplex([[0, 1, 2], [1, 2, 3, 4]], np.zeros(5), simplicial=True)
    with pytest.raises(ValueError, match="outside"):
        ta.CellComplex.from_simplices([[0, 1, 2, 9]], np.zeros(4))
    with pytest.raises(ValueError, match=r"1 vertices lie on no cell, e.g. \[4\]"):
        ta.CellComplex.from_simplices([[0, 1, 2, 3]], np.zeros(5))
    with pytest.raises(TypeError, match="CellComplex"):
        ta.GraphFilter(np.zeros(4))
    complex_ = ta.CellComplex.from_simplices([[0, 1, 2, 3]], np.arange(4.0))
    assert "n_cells=1" in repr(complex_) and len(complex_.boundary) == 1
    assert complex_.with_signal(np.ones(4)).simplicial

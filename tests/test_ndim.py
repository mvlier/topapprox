"""Grids of any dimension.

The grid kernels take the dimension at run time beyond three axes.  Merge trees
reach the minima (``H0``) and the maxima (``H_{d-1}``) of a ``d``-dimensional
array; these tests check both against independent references where one exists
(CubicalRipser up to four axes, GUDHI's vertex-valued cubical complexes beyond),
and against invariants that hold in every dimension.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import topapprox as ta

from .test_backends import assert_same_tree


def finite(diagram):
    rows = np.asarray(diagram, dtype=float).reshape(-1, 2)
    rows = rows[np.isfinite(rows).all(axis=1) & (np.abs(rows) < 1e300).all(axis=1)]
    rows = rows[rows[:, 1] > rows[:, 0]]
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


def shell(ndim, n, seed=0):
    """Distance to a sphere of radius ``(n - 1) / 3``: one cavity, filled at the centre."""
    x = np.indices((n,) * ndim, dtype=float) - (n - 1) / 2
    radius = (n - 1) / 3
    values = np.abs(np.sqrt((x**2).sum(axis=0)) - radius)
    return values + 1e-3 * np.random.default_rng(seed).random(values.shape), radius


# Extent-1 axes and plateaus (integer values) included.
SHAPES = [(3, 4, 2, 3), (1, 3, 1, 4), (2, 3, 2, 2, 3), (2, 2, 2, 2, 2, 2), (3, 1, 2, 1, 2, 1, 2)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("plateaus", [False, True])
def test_backends_agree_in_any_dimension(shape, dual, plateaus):
    rng = np.random.default_rng(len(shape))
    array = rng.integers(0, 3, size=shape).astype(float) if plateaus else rng.random(shape)
    reference = ta.ImageFilter(array, dual=dual, method="python").tree
    for name in ta.available_backends():
        assert_same_tree(ta.ImageFilter(array, dual=dual, method=name).tree, reference, name)


def test_4d_diagrams_match_cripser():
    cripser = pytest.importorskip("cripser")
    array = np.random.default_rng(1).random((5, 6, 7, 8))
    pairs = cripser.computePH(array, maxdim=3)
    h0, h3 = ta.persistence_diagram(array)
    assert np.allclose(finite(h0), finite(pairs[pairs[:, 0] == 0, 1:3]))
    assert len(finite(h3)) > 0
    assert np.allclose(finite(h3), finite(pairs[pairs[:, 0] == 3, 1:3]))


def test_5d_diagrams_match_gudhi():
    gudhi = pytest.importorskip("gudhi")
    array, _ = shell(5, 9)
    array = array + 0.05 * np.random.default_rng(2).random(array.shape)
    complex_ = gudhi.CubicalComplex(vertices=array)
    complex_.compute_persistence()
    h0, h4 = ta.persistence_diagram(array)
    assert np.allclose(finite(h0), finite(complex_.persistence_intervals_in_dimension(0)))
    assert len(finite(h4)) > 0
    assert np.allclose(finite(h4), finite(complex_.persistence_intervals_in_dimension(4)))


@pytest.mark.parametrize(("ndim", "n"), [(4, 13), (5, 9)])
def test_a_spherical_shell_encloses_one_cavity(ndim, n):
    array, radius = shell(ndim, n)
    _, top = ta.persistence_diagram(array)
    deep = top[top[:, 1] - top[:, 0] > radius / 2]
    assert len(deep) == 1
    assert deep[0, 1] == array[(n // 2,) * ndim]  # the cavity is filled at the centre
    # Cutting the maxima down removes the cavity: its inside drops to the level
    # at which the shell closes.  (Here the minima happen to stay as they were.)
    cut = ta.filter(array, {"maxima": deep[0, 1] - deep[0, 0] + 1e-9}, order="maxima")
    assert cut[(n // 2,) * ndim] == deep[0, 0]
    assert np.all(cut <= array)
    assert len(finite(ta.persistence_diagram(cut)[1])) == 0
    assert np.allclose(finite(ta.persistence_diagram(cut)[0]), finite(ta.persistence_diagram(array)[0]))


def test_diagrams_are_invariant_under_axis_symmetries():
    rng = np.random.default_rng(3)
    array = rng.random((3, 4, 3, 2, 3))
    reference = [finite(d) for d in ta.persistence_diagram(array)]
    for permutation in itertools.islice(itertools.permutations(range(5)), 0, None, 17):
        flipped = np.flip(np.transpose(array, permutation), axis=tuple(rng.permutation(5)[:2]))
        for got, want in zip(ta.persistence_diagram(flipped), reference):
            assert np.allclose(finite(got), want)


def test_a_thickened_array_keeps_its_minima():
    # f(x, t) = f(x) on G x {0, 1}: its sub-level sets are those of f times an
    # interval, so the minima stay; the thickened grid lies on its own boundary,
    # so no maxima can be enclosed.
    array = np.random.default_rng(4).random((4, 5, 4, 3))
    thick = np.stack((array, array), axis=-1)
    h0, top = ta.persistence_diagram(thick)
    assert np.allclose(finite(h0), finite(ta.persistence_diagram(array)[0]))
    assert len(finite(top)) == 0

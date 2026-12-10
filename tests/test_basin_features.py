"""Spatial and descriptor contracts, checked against explicit small masks/walks."""

from __future__ import annotations

import numpy as np
import pytest

import topapprox as ta


PAIR = ([0, 2, 5, 10, 1, 5, 2], [5, 2, 1, 10, 0, 5, 2])
ATTRIBUTES = ("persistence", "area_fraction", "mean", "std")


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("shape", [(9,), (5, 7), (3, 4, 3)])
def test_regions_and_pruning_against_merge_tree(method, dual, shape):
    image = np.random.default_rng(2).integers(0, 8, size=shape)
    f = ta.ImageFilter(image, dual=dual, method=method)
    for epsilon in (0, 2, 4, np.inf):
        h = f.basin_hierarchy(epsilon)
        expected = f.tree.basin_representatives(epsilon)[:image.size].reshape(shape)
        assert np.array_equal(f.basin_labels(epsilon), expected)
        assert np.array_equal(h.labels(original_ids=True), expected)
        assert h.area[0] == image.size
        assert h.exclusive_area.sum() == image.size
        assert h.parent[0] == 0
        assert np.all(h.parent[1:] < np.arange(1, h.n_nodes))
        atoms = np.zeros(shape, dtype=int)
        for v, original_id in enumerate(h.node_ids):
            members = f.tree.descendants(int(original_id))
            members = members[members < image.size]
            mask = np.zeros(image.size, dtype=bool)
            mask[members] = True
            np.testing.assert_array_equal(h.mask(v), mask.reshape(shape))
            assert h.area[v] == len(members)
            atom = h.mask(v, support="exclusive")
            atoms += atom
            union = atom.copy()
            for child in h.children(v):
                assert not (union & h.mask(int(child))).any()
                union |= h.mask(int(child))
            np.testing.assert_array_equal(union, h.mask(v))
        np.testing.assert_array_equal(atoms, np.ones(shape))
        assert all(np.isfinite(value).all() for value in h.node_features().values())


def test_equal_birth_labels_and_dual_root():
    f = ta.ImageFilter([0, 5, 1, 4, 1])
    assert len(np.unique(f.basin_labels())) == 3
    assert len(np.unique(f.basin_map())) == 2
    image = np.zeros((5, 5))
    image[2, 2] = 5
    dual = ta.ImageFilter(image, dual=True)
    h = dual.basin_hierarchy()
    assert h.node_ids[0] == image.size
    assert np.all(dual.basin_labels() >= 0)
    assert h.area[0] == image.size
    np.testing.assert_allclose(h.pool(), [image.mean(), 5])


def test_multiple_graph_holes_and_empty_essential_supports():
    graph = ta.GraphWithFaces([], [[0, 1, 2, 3], [0, 1, 2, 3]], [0., 1., 2., 3.])
    h = ta.GraphFilter(graph, dual=True).basin_hierarchy()
    assert h.is_essential.sum() == 2
    assert np.any(h.area == 0)
    assert all(np.isfinite(column).all() for column in h.node_features().values())
    assert np.isfinite(h.edge_features()["persistence_ratio"]).all()
    v = ta.BasinVectorizer().fit([h])
    assert np.isfinite(v.transform([h])).all()
    contributions = v.linear_contributions(h, np.ones(v.n_features_out_))
    np.testing.assert_allclose(h.project_contributions(contributions).sum(), contributions.sum())
    with pytest.raises(ValueError, match="empty support"):
        h.project_contributions(np.ones(h.n_nodes))


def test_constant_small_basin_has_no_spurious_standard_deviation():
    image = np.tile([0., 2., 5., 10., 1., 5., 2.], (7, 1)) * 1.0623423 - .3021
    h = ta.ImageFilter(image).basin_hierarchy()
    assert h.node_features()["std"][-1] < 1e-12


@pytest.mark.parametrize("dual", [False, True])
def test_graph_auxiliary_vertices_are_not_samples(dual):
    image = np.array([[0., 4, 1], [5, 7, 5], [2, 6, 3]])
    f = ta.GraphFilter.from_array(image, dual=dual)
    h = f.basin_hierarchy()
    assert h.labels().shape == image.shape
    assert h.area[0] == image.size
    for v, original_id in enumerate(h.node_ids):
        vertices = f.tree.descendants(int(original_id))
        vertices = vertices[vertices < image.size]
        assert h.area[v] == vertices.size
        if vertices.size:
            np.testing.assert_allclose(h.pool()[v], image.ravel()[vertices].mean())
    np.testing.assert_allclose(h.contrast_energy().total, np.square(image-image.mean()).sum())


@pytest.mark.parametrize("support", ["subtree", "exclusive"])
def test_multichannel_pool_matches_explicit_masks(support):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 6, (7, 8))
    h = ta.ImageFilter(image).basin_hierarchy(1)
    values = rng.normal(size=image.shape + (2, 3)) + 1e8
    for reduction in ("sum", "mean", "var"):
        actual = h.pool(values, reduction=reduction, support=support)
        for v in range(h.n_nodes):
            selected = values[h.mask(v, support=support)]
            expected = getattr(selected, reduction)(axis=0) if selected.size else np.zeros((2, 3))
            np.testing.assert_allclose(actual[v], expected, atol=1e-8)


def test_projection_and_conserved_contributions():
    h = ta.ImageFilter(PAIR[0]).basin_hierarchy()
    values = np.array([[1., -2], [4, 3], [-2, 7]])
    for include_root in (False, True):
        for mode in ("path_sum", "path_mean"):
            expected = []
            for atom in h.atom_id:
                chain = [int(atom)]
                while chain[-1] != 0:
                    chain.append(int(h.parent[chain[-1]]))
                if not include_root:
                    chain.remove(0)
                result = values[chain].sum(axis=0)
                if mode == "path_mean" and chain:
                    result /= len(chain)
                expected.append(result)
            np.testing.assert_allclose(h.project(values, mode=mode, include_root=include_root), expected)
    for support in ("subtree", "exclusive"):
        projected = h.project_contributions(values, support=support)
        np.testing.assert_allclose(projected.sum(axis=0), values.sum(axis=0))


def test_contrast_decomposition_against_explicit_region_means():
    rng = np.random.default_rng(9)
    image = rng.integers(0, 5, (6, 7))
    values = rng.normal(size=image.shape + (3,))
    h = ta.ImageFilter(image).basin_hierarchy()
    energy = h.contrast_energy(values)
    details = []
    residual = np.zeros_like(values)
    for v in range(h.n_nodes):
        mask = h.mask(v)
        atom = h.mask(v, support="exclusive")
        mean = values[mask].mean(axis=0)
        detail = np.zeros_like(values)
        for piece in [atom] + [h.mask(int(c)) for c in h.children(v)]:
            if piece.any():
                detail[piece] = values[piece].mean(axis=0) - mean
        if atom.any():
            residual[atom] = values[atom] - values[atom].mean(axis=0)
        details.append(detail)
        np.testing.assert_allclose(energy.split[v], (detail**2).sum(axis=(0, 1)), atol=1e-12)
        np.testing.assert_allclose(energy.residual[v], (residual[atom]**2).sum(axis=0), atol=1e-12)
    mean = values.mean(axis=(0, 1))
    np.testing.assert_allclose(mean + np.sum(details, axis=0) + residual, values, atol=1e-12)
    np.testing.assert_allclose(energy.total, ((values-mean)**2).sum(axis=(0, 1)))


def test_profiles_are_threshold_major_and_recompute_structure():
    f = ta.ImageFilter(PAIR[0])
    h = f.basin_hierarchy()
    epsilons = (0, 3, 3.01, 10)
    names = ("area", "depth", "child_count")
    profiles = h.path_features(epsilons, features=names)
    assert profiles.shape == (7, 12)
    for i, epsilon in enumerate(epsilons):
        cut = f.basin_hierarchy(epsilon)
        expected = np.column_stack([cut.node_features()[name] for name in names])[cut.atom_id]
        np.testing.assert_allclose(profiles[..., i*3:(i+1)*3], expected)
    assert h.with_criterion(3).n_nodes == 3  # equality survives
    assert h.with_criterion(3.01).n_nodes == 2
    # Other criteria and rules: the basin of area 3 contains the one of area 1.
    area = ta.criteria.area
    assert h.with_criterion(area < 3).n_nodes == 2
    assert h.with_criterion(area > 2).n_nodes == 1  # the small basin goes with it
    assert h.with_criterion(area > 2, rule="max").n_nodes == 3  # it protects its parent
    small_and_deep = h.with_criterion((area < 3) | (ta.criteria.persistence > 100))
    assert small_and_deep.rule == "min" and repr(small_and_deep.criterion).startswith("(area")


@pytest.mark.parametrize("basis", ["linear", "soft_bins"])
def test_same_pd_and_node_attributes_distinct_relations(basis):
    filters = [ta.ImageFilter(x) for x in PAIR]
    hs = [f.basin_hierarchy() for f in filters]
    np.testing.assert_array_equal(filters[0].diagram()[:, :2], filters[1].diagram()[:, :2])
    for name in ATTRIBUTES:
        np.testing.assert_allclose(hs[0].node_features()[name], hs[1].node_features()[name])
    nodes = ta.BasinVectorizer(kind="nodes", features=ATTRIBUTES, basis=basis).fit_transform(hs)
    np.testing.assert_allclose(nodes[0], nodes[1])
    vectors = ta.BasinVectorizer(features=ATTRIBUTES, basis=basis).fit_transform(hs)
    assert not np.allclose(vectors[0], vectors[1])
    np.testing.assert_allclose(hs[0].contrast_energy().split[1:].sum(), 2/3)
    np.testing.assert_allclose(hs[1].contrast_energy().split[1:].sum(), 0)


def test_relations_match_explicit_ancestor_walk():
    hs = [ta.ImageFilter(x).basin_hierarchy() for x in PAIR]
    vec = ta.BasinVectorizer(ancestor_decay=(0, .4, 1)).fit(hs)
    h = hs[0]
    x = vec._encode(h)
    expected = [x[1:].mean(axis=0)]
    for decay in (None, 0, .4, 1):
        block = np.zeros((x.shape[1], x.shape[1]))
        for v in range(1, h.n_nodes):
            ancestor, factor = int(h.parent[v]), 1.
            while True:
                block += factor * np.outer(x[ancestor], x[v]) / (h.n_nodes - 1)
                if ancestor == 0 or decay is None:
                    break
                ancestor = int(h.parent[ancestor])
                factor *= decay
        expected.append(block.ravel())
    np.testing.assert_allclose(vec.transform_one(h), np.concatenate(expected), atol=1e-12)


@pytest.mark.parametrize("kind", ["nodes", "relations", "energy"])
@pytest.mark.parametrize("basis", ["linear", "soft_bins"])
def test_linear_contributions_fit_freeze_and_degenerate_images(kind, basis):
    hs = [ta.ImageFilter(x).basin_hierarchy() for x in (*PAIR, [4]*7, [0])]
    vec = ta.BasinVectorizer(kind=kind, basis=basis).fit(hs[:1])
    mean, scale = vec.mean_.copy(), vec.scale_.copy()
    coefficients = np.random.default_rng(3).normal(size=vec.n_features_out_)
    assert len(vec.get_feature_names_out()) == vec.n_features_out_
    assert len(set(vec.get_feature_names_out())) == vec.n_features_out_
    assert vec.transform([]).shape == (0, vec.n_features_out_)
    for h in hs:
        vector = vec.transform_one(h)
        contributions = vec.linear_contributions(h, coefficients)
        np.testing.assert_allclose(contributions.sum(), vector @ coefficients, atol=1e-10)
        np.testing.assert_allclose(h.project_contributions(contributions).sum(), vector @ coefficients,
                                   atol=1e-10)
        assert np.isfinite(vector).all()
    np.testing.assert_array_equal(vec.mean_, mean)
    np.testing.assert_array_equal(vec.scale_, scale)


def test_relabeling_and_geometric_isomorphism():
    rng = np.random.default_rng(5)
    image = rng.permutation(30).reshape(5, 6).astype(float)
    original = ta.ImageFilter(image)
    tree = original.tree
    permutation = rng.permutation(image.size)  # old vertex -> new vertex
    inverse = np.argsort(permutation)
    linking = np.where(tree.linking_vertex[inverse] >= 0,
                       permutation[np.maximum(tree.linking_vertex[inverse], 0)], -1)
    renamed = ta.MergeTree(tree.birth[inverse], permutation[tree.parent[inverse]],
                           linking, int(permutation[tree.root]))
    hs = [original.basin_hierarchy(),
          ta.BasinHierarchy(renamed, image.ravel()[inverse]),
          ta.ImageFilter(np.rot90(image)).basin_hierarchy()]
    vec = ta.BasinVectorizer().fit(hs[:1])
    vectors = vec.transform(hs)
    np.testing.assert_allclose(vectors, np.repeat(vectors[:1], 3, axis=0), atol=1e-11)


def test_validation():
    f = ta.ImageFilter(PAIR[0])
    h = f.basin_hierarchy()
    for epsilon in (-1, np.nan):
        with pytest.raises(ValueError):
            f.basin_hierarchy(epsilon)
    with pytest.raises(TypeError):
        f.basin_hierarchy(ta.criteria.area)
    with pytest.raises(ValueError):
        f.basin_hierarchy(rule="direct")
    with pytest.raises(ValueError):
        ta.BasinHierarchy(f.tree, np.zeros(3))
    with pytest.raises(ValueError):
        h.pool(np.ones((2, 3)))
    with pytest.raises(ValueError):
        h.pool(support="unknown")
    with pytest.raises(ValueError):
        h.project([1, 2])
    with pytest.raises(ValueError):
        h.path_features([])
    with pytest.raises(RuntimeError):
        ta.BasinVectorizer().transform([h])
    for kwargs in ({"kind": "bad"}, {"basis": "bad"}, {"features": ["missing"]},
                   {"ancestor_decay": [np.nan]}, {"n_bins": 1}):
        with pytest.raises(ValueError):
            ta.BasinVectorizer(**kwargs).fit([h])

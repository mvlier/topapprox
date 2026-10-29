"""Stable hierarchy contracts against graph paths, rather than tree internals."""

import numpy as np
import pytest

import topapprox as ta
from topapprox.grids import sweep_edges


def minimax_reference(values, edges):
    """Independent min-max Floyd-Warshall on the original filtration graph."""
    matrix = np.full((len(values), len(values)), np.inf)
    np.fill_diagonal(matrix, values)
    for a, b in edges:
        matrix[a, b] = matrix[b, a] = max(values[a], values[b])
    for k in range(len(values)):
        matrix = np.minimum(matrix, np.maximum(matrix[:, k, None], matrix[None, k, :]))
    return matrix


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("graph_domain", [False, True])
def test_pooled_profiles_match_original_graph_and_full_maps(method, dual, graph_domain):
    image = np.random.default_rng(13).integers(-2, 4, (4, 5)).astype(float)
    if graph_domain:
        f = ta.GraphFilter.from_array(image, method=method, dual=dual)
        values, edges = ((-f.graph.dual_values, f.graph.dual_edges) if dual
                         else (f.graph.signal, f.graph.edges))
    else:
        f = ta.ImageFilter(image, method=method, dual=dual)
        values = np.r_[-image.ravel(), -np.inf] if dual else image.ravel()
        edges = sweep_edges(values, image.shape, dual=dual)
    reference = minimax_reference(values, edges)[:image.size, :image.size]
    expected_heights, expected_counts = np.unique(reference, return_counts=True)
    heights, counts = f.merge_height_distribution()
    np.testing.assert_array_equal(heights, expected_heights)
    np.testing.assert_array_equal(counts, expected_counts)
    assert counts.sum() == image.size**2 and counts.dtype.kind in "iu"
    levels = [-3., -1., 0., .4, 2., 4.]
    actual = f.pooled_component_profiles(levels, .2)
    np.testing.assert_allclose(actual, f.soft_component_profiles(levels, .2).mean(axis=(0, 1)))


def test_pooling_is_stable_and_rotation_invariant():
    rng = np.random.default_rng(91)
    image = rng.random((6, 6))
    levels, bandwidth = np.linspace(0, 1, 13), .08
    f = ta.ImageFilter(image)
    actual = f.pooled_component_profiles(levels, bandwidth)
    rotated = ta.ImageFilter(np.rot90(image))
    np.testing.assert_allclose(actual, rotated.pooled_component_profiles(levels, bandwidth))
    delta = .01
    changed = ta.ImageFilter(image + rng.uniform(-delta, delta, image.shape))
    error = actual - changed.pooled_component_profiles(levels, bandwidth)
    assert np.linalg.norm(error)/np.sqrt(len(levels)) <= delta/(4*bandwidth)
    for dual in (False, True):
        single = ta.ImageFilter([2.], dual=dual)
        heights, counts = single.merge_height_distribution()
        np.testing.assert_array_equal(heights, [-2. if dual else 2.])
        np.testing.assert_array_equal(counts, [1])
    for bad_h in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            f.pooled_component_profiles(levels, bad_h)
    for bad_levels in ([], [[1]], [np.inf], [np.nan]):
        with pytest.raises(ValueError):
            f.pooled_component_profiles(bad_levels, bandwidth)


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("shape", [(9,), (4, 5), (3, 3, 2)])
def test_merge_heights_match_original_graph_minimax(method, dual, shape):
    image = np.random.default_rng(27).integers(-3, 5, shape).astype(float)
    f = ta.ImageFilter(image, dual=dual, method=method)
    values = -image.ravel() if dual else image.ravel()
    if dual:
        values = np.r_[values, -np.inf]
    expected = minimax_reference(values, sweep_edges(values, shape, dual=dual))
    actual = f.spatial_merge_profiles(np.arange(image.size), normalize=False, chunk_size=7)
    np.testing.assert_array_equal(actual.reshape(image.size, -1), expected[:image.size, :image.size])
    diagonal = np.column_stack((np.arange(image.size), np.arange(image.size)))
    np.testing.assert_array_equal(f.merge_height(diagonal), values[:image.size])
    assert f.merge_index is f.tree.merge_index


@pytest.mark.parametrize("dual", [False, True])
def test_graph_faces_holes_and_auxiliary_vertices(method, dual):
    image = np.array([[0., 4, 1], [5, 2, 3]])
    f = ta.GraphFilter.from_array(image, method=method, dual=dual)
    graph = f.graph
    values, edges = ((-graph.dual_values, graph.dual_edges) if dual
                     else (graph.signal, graph.edges))
    expected = minimax_reference(values, edges)[:image.size, :image.size]
    actual = f.spatial_merge_profiles(np.arange(image.size), normalize=False).reshape(image.size, -1)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="sample domain"):
        f.merge_height([[0, image.size]])
    g = ta.GraphFilter(graph.with_signal(graph.signal + .03), method=method, dual=dual)
    # from_array retains a 2D layout, so compare like with like.
    g.shape = image.shape
    assert f.hierarchy_distance(g) == pytest.approx(.03)


def test_elder_flip_is_discontinuous_but_connection_heights_are_stable():
    for eta in (1e-1, 1e-3, 1e-7):
        f = ta.ImageFilter([0, 2, 1, 3, eta])
        g = ta.ImageFilter([eta, 2, 1, 3, 0])
        np.testing.assert_array_equal(f.basin_hierarchy().parent, [0, 0, 0])
        np.testing.assert_array_equal(g.basin_hierarchy().parent, [0, 0, 1])
        assert f.hierarchy_distance(g) == pytest.approx(np.sqrt(2) * eta / 5)
        assert f.hierarchy_distance(g, p=np.inf) == pytest.approx(eta)
        assert f.merge_height([0, 2]) == 2  # Elder-LCA birth would incorrectly be 0.
        # Fixed anchors can miss all differences: a compressed pseudometric.
        np.testing.assert_array_equal(f.spatial_merge_profiles([1, 2, 3]),
                                      g.spatial_merge_profiles([1, 2, 3]))
        assert f.hierarchy_distance(g, pairs=[[0, 2], [1, 4]]) == 0


@pytest.mark.parametrize("p", [1, 2, 3, 1000, np.inf])
def test_metric_axioms_dense_agreement_and_chunking(p):
    rng = np.random.default_rng(6)
    filters = [ta.ImageFilter(rng.normal(size=(5, 4))) for _ in range(3)]
    a, b, c = filters
    diff = np.abs(a.spatial_merge_profiles(np.arange(20), normalize=False)
                  - b.spatial_merge_profiles(np.arange(20), normalize=False)).ravel()
    scale = diff.max()
    expected = scale if np.isinf(p) else scale * np.mean((diff / scale)**p)**(1 / p)
    distance = a.hierarchy_distance(b, p=p, chunk_size=13)
    assert distance == pytest.approx(expected)
    assert distance == pytest.approx(b.hierarchy_distance(a, p=p, chunk_size=1))
    assert a.hierarchy_distance(a, p=p) == 0
    assert distance > 0
    assert distance <= a.hierarchy_distance(c, p=p) + c.hierarchy_distance(b, p=p) + 1e-12
    assert distance <= np.max(np.abs(a.signal - b.signal)) + 1e-12


@pytest.mark.parametrize("dual", [False, True])
def test_fixed_anchor_and_soft_profile_bounds(dual):
    rng = np.random.default_rng(100)
    image = rng.normal(size=(6, 5))
    noise = rng.uniform(-.01, .01, image.shape)
    delta = np.abs(noise).max()
    a, b = [ta.ImageFilter(x, dual=dual) for x in (image, image + noise)]
    anchors = np.array([0, 9, 9, 16, 29])  # Multiplicity is empirical mass.
    profiles = a.spatial_merge_profiles(anchors, chunk_size=4)
    error = profiles - b.spatial_merge_profiles(anchors)
    assert np.linalg.norm(error, axis=-1).max() <= delta + 1e-12
    np.testing.assert_allclose(profiles * np.sqrt(len(anchors)),
                               a.spatial_merge_profiles(anchors, normalize=False))
    for selected in (None, anchors):
        levels, h = [-1.5, 0, 1.2], .17
        actual = a.soft_component_profiles(levels, h, anchors=selected, chunk_size=11)
        other = b.soft_component_profiles(levels, h, anchors=selected)
        assert np.max(np.abs(actual - other)) <= delta / (4*h) + 1e-12
        use = np.arange(image.size) if selected is None else selected
        matrix = a.spatial_merge_profiles(use, normalize=False)
        expected = np.stack([((1+np.tanh((t-matrix)/h/2))/2).mean(axis=-1)
                             for t in levels], axis=-1)
        np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_soft_profiles_limit_matches_explicit_components_away_from_events():
    image = np.array([0., 2., 1., 3., .1])
    f = ta.ImageFilter(image)
    levels = [.5, 1.5, 2.5, 3.5]
    expected = np.zeros((len(image), len(levels)))
    for j, level in enumerate(levels):
        for x in range(len(image)):
            visited, stack = set(), [x] if image[x] <= level else []
            while stack:
                vertex = stack.pop()
                if vertex in visited:
                    continue
                visited.add(vertex)
                stack.extend(y for y in (vertex-1, vertex+1)
                             if 0 <= y < len(image) and image[y] <= level and y not in visited)
            expected[x, j] = len(visited)/len(image)
    np.testing.assert_allclose(f.soft_component_profiles(levels, .001), expected)
    assert ta.ImageFilter([2.]).soft_component_profiles([2.], .01)[0, 0] == .5


def test_reindexing_preserves_merge_heights_and_snapshot_is_readonly():
    f = ta.ImageFilter([0, 5, 2, 3, 1, 6, 2])
    t = f.tree
    order = np.random.default_rng(72).permutation(t.n_vertices)
    inverse = np.argsort(order)
    links = t.linking_vertex[order]
    other = ta.MergeTree(t.birth[order], inverse[t.parent[order]],
                         np.where(links < 0, -1, inverse[links]), inverse[t.root])
    pairs = np.array([[a,b] for a in range(t.n_vertices) for b in range(t.n_vertices)])
    np.testing.assert_array_equal(t.merge_height(pairs), other.merge_height(inverse[pairs]))
    assert not t.merge_index.birth.flags.writeable
    assert not t.merge_index.depth.flags.writeable
    assert t.merge_index.storage_nbytes > 0


def test_large_offset_constant_single_sample_and_pair_shapes():
    f = ta.ImageFilter(np.full((3, 4), 1e8))
    g = ta.ImageFilter(np.full((3, 4), 1e8 + .125))
    assert f.hierarchy_distance(g, p=1000, chunk_size=3) == .125
    pairs = np.array([[[0,1], [3,8]], [[4,4], [11,0]]])
    assert f.merge_height(pairs).shape == (2,2)
    assert f.merge_height(np.empty((0,2), dtype=int)).shape == (0,)
    assert ta.ImageFilter([3.]).hierarchy_distance(ta.ImageFilter([-4.])) == 7
    np.testing.assert_array_equal(ta.ImageFilter([3.], dual=True).merge_height([0,0]), -3)


def test_queries_are_bounded_even_for_exact_soft_profiles(monkeypatch):
    f = ta.ImageFilter(np.arange(40.))
    original, sizes = f.merge_index.query, []
    def recording(pairs):
        sizes.append(np.asarray(pairs).reshape(-1,2).shape[0])
        return original(pairs)
    monkeypatch.setattr(f.merge_index, "query", recording)
    f.soft_component_profiles([2., 10.], .1, chunk_size=7)
    f.hierarchy_distance(f, chunk_size=7)
    assert max(sizes) <= 7


def test_domain_and_parameter_errors():
    f = ta.ImageFilter([0,1,2])
    for pair in ([[0.,1.]], [[-1,1]], [[0,3]], [0,1,2], [[True,False]]):
        with pytest.raises(ValueError):
            f.merge_height(pair)
    for anchors in ([], [3], [-1], [[0,1]], [0.,1.]):
        with pytest.raises(ValueError):
            f.spatial_merge_profiles(anchors)
    for p in (0, .5, -np.inf, np.nan):
        with pytest.raises(ValueError):
            f.hierarchy_distance(f, p=p)
    for h in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            f.soft_component_profiles([0], h)
    for levels in ([], [[0]], [np.nan]):
        with pytest.raises(ValueError):
            f.soft_component_profiles(levels, .1)
    with pytest.raises(ValueError):
        f.hierarchy_distance(f, pairs=np.empty((0,2), dtype=int))
    with pytest.raises(ValueError):
        f.hierarchy_distance(f, chunk_size=0)
    for g in (ta.ImageFilter([[0,1,2]]), ta.ImageFilter([0,1,2], dual=True)):
        with pytest.raises(ValueError, match="layout"):
            f.hierarchy_distance(g)
    a = ta.GraphFilter(ta.GraphWithFaces([], [], [0,1,2], edges=[[0,1],[1,2]]))
    b = ta.GraphFilter(ta.GraphWithFaces([], [], [0,1,2], edges=[[0,2],[1,2]]))
    with pytest.raises(ValueError, match="topology"):
        a.hierarchy_distance(b)
    with pytest.raises(ValueError, match="topology"):
        f.hierarchy_distance(a)
    face = ta.GraphFilter(ta.GraphWithFaces([[0,1,2]], [], [0,1,2]), dual=True)
    hole = ta.GraphFilter(ta.GraphWithFaces([], [[0,1,2]], [0,1,2]), dual=True)
    with pytest.raises(ValueError, match="topology"):
        face.hierarchy_distance(hole)
    for values in ([0,np.nan], [np.inf,0], []):
        with pytest.raises(ValueError, match="finite"):
            ta.ImageFilter(values).merge_height(np.empty((0,2), dtype=int))


def test_invalid_tree_and_disconnected_domain_are_rejected():
    for parent, links in (([0,2,1], [-1,2,1]), ([0,1,1], [-1,-1,1]),
                          ([0,3,0], [-1,2,0])):
        with pytest.raises(ValueError):
            ta.MergeHeightIndex(ta.MergeTree([0.,1.,2.], parent, links, 0))
    disconnected = ta.GraphFilter(ta.GraphWithFaces([], [], [0,1,2], edges=[[0,1]]))
    with pytest.raises(ValueError, match="connected"):
        disconnected.merge_height([[0,2]])

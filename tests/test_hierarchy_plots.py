"""Basin hierarchies drawn over their signal and as merge trees."""

from __future__ import annotations

import random

import numpy as np
import pytest

import topapprox as ta

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.contour import ContourSet  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from topapprox.plotting import (  # noqa: E402
    _deepest_sample,
    _merge_tree_layout,
    _Section,
    _shown,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def image(seed, shape=(24, 30)):
    return np.random.default_rng(seed).random(shape)


def graph_hierarchy(seed, dual):
    faces, holes, n = ta.random_graph_with_faces(30, rng=random.Random(seed))
    signal = np.random.default_rng(seed).random(n)
    graph = ta.GraphWithFaces(faces, holes, signal)
    return ta.GraphFilter(graph, dual=dual).basin_hierarchy(0.1)


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("shape", [(24, 30), (300,)])
def test_saddles_are_where_basins_merge(dual, shape):
    values = image(1, shape)
    hierarchy = ta.ImageFilter(values, dual=dual).basin_hierarchy(0.1)
    filtration = -values.ravel() if dual else values.ravel()
    assert hierarchy.saddle[hierarchy.root] == -1
    merged = ~hierarchy.is_root
    saddle = hierarchy.saddle[merged]
    assert np.all(saddle >= 0)
    np.testing.assert_array_equal(filtration[saddle], hierarchy.death[merged])
    # The saddle lies just outside the basin, next to one of its samples.
    for v in np.flatnonzero(merged)[:10]:
        inside = hierarchy.mask(v).ravel()
        assert not inside[hierarchy.saddle[v]]
        here = np.array(np.unravel_index(hierarchy.saddle[v], values.shape))
        there = np.array(np.unravel_index(np.flatnonzero(inside), values.shape))
        assert np.abs(there - here[:, None]).max(axis=0).min() <= 1


@pytest.mark.parametrize("dual", [False, True])
def test_basin_colours(dual):
    hierarchy = ta.ImageFilter(image(2), dual=dual).basin_hierarchy(0.05)
    colours = ta.basin_colors(hierarchy)
    assert colours.shape == (hierarchy.n_nodes, 4)
    np.testing.assert_array_equal(colours[hierarchy.root], [0, 0, 0, 1])
    tops = np.flatnonzero((hierarchy.parent == hierarchy.root) & ~hierarchy.is_root)
    tops = tops[np.argsort(-hierarchy.persistence[tops], kind="stable")]
    palette = np.array(matplotlib.colormaps["tab10"].colors)
    for top, colour in zip(tops, palette):
        np.testing.assert_allclose(colours[top, :3], colour)
    # Nested basins are paler versions of their branch colour.
    for v in range(1, hierarchy.n_nodes):
        top = v
        while hierarchy.parent[top] != hierarchy.root:
            top = hierarchy.parent[top]
        base, colour = colours[top, :3], colours[v, :3]
        assert np.all(colour >= base - 1e-12)
        if hierarchy.depth[v] > 1:
            assert np.all(colour > base - 1e-12) and not np.allclose(colour, base)


@pytest.mark.parametrize(
    "hierarchy",
    [
        ta.ImageFilter(image(3)).basin_hierarchy(0.05),
        ta.ImageFilter(image(4), dual=True).basin_hierarchy(0.05),
        ta.ImageFilter(image(5, (400,))).basin_hierarchy(0.05),
        graph_hierarchy(6, False),
        graph_hierarchy(7, True),
    ],
    ids=["image", "image-dual", "signal", "graph", "graph-dual"],
)
def test_merge_tree_layout_is_planar(hierarchy):
    column = _merge_tree_layout(hierarchy)
    assert sorted(column) == list(range(hierarchy.n_nodes))
    for v in np.flatnonzero(~hierarchy.is_root):
        parent = hierarchy.parent[v]
        assert column[parent] < column[v]
        between = (column > column[parent]) & (column < column[v])
        # Every bar the connector passes over ends below it.
        assert np.all(hierarchy.death[between] <= hierarchy.death[v])
    ax = ta.plot_merge_tree(hierarchy)
    bars, joins = by_url(ax, "bar"), by_url(ax, "join")
    assert sorted(bars) == list(range(hierarchy.n_nodes))
    assert sorted(joins) == list(range(1, hierarchy.n_nodes))
    for v, (collection, i) in bars.items():
        assert np.all(collection.get_segments()[i][:, 0] == column[v])
    for v, (collection, i) in joins.items():
        xs = sorted(collection.get_segments()[i][:, 0])
        assert xs == [column[hierarchy.parent[v]], column[v]]
    # The virtual root of a dual hierarchy is born at infinity: no dot.
    assert sorted(by_url(ax, "bar_birth")) == np.flatnonzero(np.isfinite(hierarchy.birth)).tolist()
    assert sorted(by_gid(ax, "bar_label")) == list(range(hierarchy.n_nodes))


def contour_sets(ax):
    return [c for c in ax.collections if isinstance(c, ContourSet)]


def enclosed(contour, points):
    """Even-odd containment of points in the closed curves of one contour level."""
    inside = np.zeros(len(points), dtype=bool)
    for path in contour.get_paths():
        for polygon in path.to_polygons():
            inside ^= Path(polygon).contains_points(points)
    return inside


@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("dual", [False, True])
def test_outlines_enclose_exactly_the_basin(smooth, dual):
    values = image(8)
    values[5:9, 0:4] = values[5, 0]  # a plateau on the edge
    hierarchy = ta.ImageFilter(values, dual=dual).basin_hierarchy(0.1)
    ax = ta.plot_basin_hierarchy(hierarchy, fill=0, smooth=smooth)
    outlines = contour_sets(ax)
    drawn = [v for v in np.argsort(hierarchy.depth, kind="stable") if not hierarchy.is_root[v]]
    assert len(outlines) == len(drawn) == hierarchy.n_nodes - 1
    rows, cols = np.indices(values.shape)
    centres = np.column_stack([cols.ravel(), rows.ravel()]).astype(float)
    for v, outline in zip(drawn, outlines):
        np.testing.assert_array_equal(enclosed(outline, centres), hierarchy.mask(v).ravel())


def test_fill_adds_one_region_per_basin():
    hierarchy = ta.ImageFilter(image(9)).basin_hierarchy(0.1)
    ax = ta.plot_basin_hierarchy(hierarchy)
    assert len(contour_sets(ax)) == 2 * (hierarchy.n_nodes - 1)
    born = hierarchy.node_ids < hierarchy.n_samples
    assert len(ax.texts) == born.sum()
    assert len(ta.plot_basin_hierarchy(hierarchy, labels=False).texts) == 0


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("shape", [(300,), (1, 300)])
def test_one_dimensional_lakes(dual, shape):
    values = image(10, shape)
    hierarchy = ta.ImageFilter(values, dual=dual).basin_hierarchy(0.1)
    assert hierarchy.n_nodes > 3 or (dual and shape == (1, 300))
    ax = ta.plot_basin_hierarchy(hierarchy)
    merged = ~hierarchy.is_root
    born = hierarchy.node_ids < hierarchy.n_samples
    # The signal, one water line per merged basin, then saddles and births.
    assert len(ax.lines) == 1 + merged.sum() + merged.sum() + born.sum()
    death = -hierarchy.death if dual else hierarchy.death
    lines = ax.lines[1:1 + merged.sum()]
    order = [v for v in np.argsort(hierarchy.depth, kind="stable") if merged[v]]
    for v, line in zip(order, lines):
        assert np.allclose(line.get_ydata(), death[v])
        members = np.flatnonzero(hierarchy.mask(v).ravel())
        np.testing.assert_allclose(line.get_xdata(), [members[0] - 0.5, members[-1] + 0.5])


# --------------------------------------------------------------------------
# Sections of arrays with more axes


SECTIONS = [None, np.s_[3], np.s_[:, 4], np.s_[..., 5], np.s_[1:6, 2, 2:7], np.s_[2, 3]]
SECTION_IDS = ["default", "first", "second", "ellipsis", "cropped", "line"]


def ringed(marker):
    face = marker.get_markerfacecolor()
    return isinstance(face, str) and face == "none"


@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("section", SECTIONS, ids=SECTION_IDS)
def test_sections_show_where_basins_meet_them(section, dual, smooth):
    values = image(11, (6, 7, 8))
    h = ta.ImageFilter(values, dual=dual).basin_hierarchy(0.05)
    ax = ta.plot_basin_hierarchy(h, fill=0, smooth=smooth, section=section)
    view = _Section(h, section, through=_deepest_sample(h, _shown(h, None)))
    if section is None:  # through the birth of the most persistent basin
        finite = np.where(~h.is_root & np.isfinite(h.persistence), h.persistence, -np.inf)
        deepest = np.unravel_index(h.node_ids[np.argmax(finite)], h.shape)
        assert view.index[0] == deepest[0]
    assert ax.get_title() == f"section {view.label}"

    def cut(mask):
        return mask[view.index].reshape(view.shape)

    drawn = [v for v in np.argsort(h.depth, kind="stable")
             if not h.is_root[v] and cut(h.mask(v)).any()]
    outlines = by_gid(ax, "outline")
    assert sorted(outlines) == sorted(drawn)
    if len(view.shape) == 2:
        rows, cols = np.indices(view.shape)
        centres = np.column_stack([cols.ravel(), rows.ravel()]).astype(float)
        for v in drawn:
            np.testing.assert_array_equal(enclosed(outlines[v], centres), cut(h.mask(v)).ravel())
    else:
        level = -h.death if dual else h.death
        for v in drawn:
            members = np.flatnonzero(cut(h.mask(v)))
            np.testing.assert_allclose(outlines[v].get_xdata(), [members[0] - 0.5, members[-1] + 0.5])
            assert np.allclose(outlines[v].get_ydata(), level[v])

    # A basin born in the section has a dot there; one born elsewhere a ring
    # at its lowest point in the section (highest, if dual).
    filtration = cut(-values if dual else values)
    marks = by_gid(ax, "birth")
    for v in drawn:
        point = np.unravel_index(h.node_ids[v], h.shape)
        inside = all(item == c if isinstance(item, int) else item.start <= c < item.stop
                     for item, c in zip(view.index, point))
        if inside:
            local = tuple(c - item.start for item, c in zip(view.index, point)
                          if isinstance(item, slice) and item.stop - item.start > 1)
            assert not ringed(marks[v])
        else:
            region = np.where(cut(h.mask(v)), filtration, np.inf)
            local = np.unravel_index(np.argmin(region), view.shape)
            assert ringed(marks[v])
        x, y = marks[v].get_xydata()[0]
        if len(view.shape) == 2:
            assert (y, x) == local
        else:
            assert (x, y) == (local[0], cut(values)[local])


def test_sections_of_four_dimensions_and_crops():
    h = ta.ImageFilter(image(12, (5, 6, 7, 8))).basin_hierarchy(0.1)
    ax = ta.plot_basin_hierarchy(h, section=np.s_[2, 3])
    assert ax.get_title() == "section [2, 3, :, :]"
    assert ax.get_images()[0].get_array().shape == (7, 8)
    ax = ta.plot_basin_hierarchy(h, section=np.s_[1, :, 4])
    assert ax.get_images()[0].get_array().shape == (6, 8)
    flat = ta.ImageFilter(image(13)).basin_hierarchy(0.1)
    assert ta.plot_basin_hierarchy(flat).get_title() == ""  # nothing is cut
    ax = ta.plot_basin_hierarchy(flat, section=np.s_[5:15, 10:])
    assert ax.get_title() == "section [5:15, 10:30]"
    assert ax.get_images()[0].get_array().shape == (10, 20)


def test_bad_sections():
    h = ta.ImageFilter(image(11, (6, 7, 8))).basin_hierarchy(0.1)
    with pytest.raises(ValueError, match="at most two axes"):
        ta.plot_basin_hierarchy(h, section=np.s_[:, :])
    for bad in (np.s_[1, 2, 3, 4], np.s_[::2], np.s_[9], np.s_[..., 1, ...], np.s_[2:2]):
        with pytest.raises(IndexError):
            ta.plot_basin_hierarchy(h, section=bad)
    with pytest.raises(ValueError, match="not to graphs"):
        ta.plot_basin_hierarchy(graph_hierarchy(3, False), section=np.s_[0])
    ta.plot_merge_tree(h)  # the tree itself has no shape


# --------------------------------------------------------------------------
# Hiding basins


def by_url(ax, part):
    """{node: (collection, element index)} for collection elements tagged by URL."""
    import re

    found = {}
    for collection in ax.collections:
        for i, url in enumerate(collection.get_urls() or ()):
            match = re.fullmatch(r"#basin-(\d+)-([a-z_]+)", url or "")
            if match and match[2] == part:
                found[int(match[1])] = (collection, i)
    return found


def by_gid(ax, part):
    artists = list(ax.collections) + list(ax.lines) + list(ax.texts)
    found = {}
    for artist in artists:
        gid = artist.get_gid() or ""
        if gid.startswith("basin-") and gid.endswith("-" + part):
            found[int(gid.split("-")[1])] = artist
    return found


def test_hiding_by_persistence_and_area():
    from topapprox.criteria import area, persistence

    hierarchy = ta.ImageFilter(image(12)).basin_hierarchy(0.02)
    hide = (persistence < 0.2) | (area < 15)
    ax = ta.plot_basin_hierarchy(hierarchy, hide=hide)
    visible = ~hierarchy.is_root & (hierarchy.persistence >= 0.2) & (hierarchy.area >= 15)
    assert 0 < visible.sum() < hierarchy.n_nodes - 1
    assert sorted(by_gid(ax, "outline")) == sorted(np.flatnonzero(visible))
    assert sorted(by_gid(ax, "fill")) == sorted(np.flatnonzero(visible))
    # Node numbers are those of the hierarchy, root included.
    assert sorted(by_gid(ax, "label")) == sorted([0, *np.flatnonzero(visible)])
    tree = ta.plot_merge_tree(hierarchy, hide=hide)
    assert len(tree.texts) == visible.sum() + 1
    column = _merge_tree_layout(hierarchy, visible | hierarchy.is_root)
    assert sorted(column[np.isfinite(column)]) == list(range(visible.sum() + 1))


def test_hiding_takes_the_basins_inside():
    from topapprox.criteria import area, persistence
    from topapprox.plotting import _shown

    hierarchy = ta.ImageFilter(image(13)).basin_hierarchy(0.02)
    hide = (area > 10) & (persistence < 0.5)  # not monotone: spares basins inside
    shown = _shown(hierarchy, hide)
    selected = hide(hierarchy._tree)[hierarchy.node_ids] & ~hierarchy.is_root
    assert 0 < selected.sum() < (~shown).sum()
    for v in range(1, hierarchy.n_nodes):
        ancestors, u = [], v
        while u != hierarchy.root:
            ancestors.append(u)
            u = hierarchy.parent[u]
        assert shown[v] == (not selected[ancestors].any())
    assert np.array_equal(_shown(hierarchy, 0.1), _shown(hierarchy, persistence < 0.1))
    with pytest.raises(TypeError):
        ta.plot_basin_hierarchy(hierarchy, hide=area)


def test_colours_rank_visible_branches():
    from topapprox.criteria import area

    hierarchy = ta.ImageFilter(image(14)).basin_hierarchy(0.02)
    hide = area < 30
    colours = ta.basin_colors(hierarchy, hide)
    from topapprox.plotting import _shown

    shown = _shown(hierarchy, hide)
    np.testing.assert_allclose(colours[~shown], [matplotlib.colors.to_rgba("0.6")] * (~shown).sum())
    tops = np.flatnonzero((hierarchy.parent == 0) & ~hierarchy.is_root & shown)
    first = tops[np.argmax(hierarchy.persistence[tops])]
    np.testing.assert_allclose(colours[first, :3], matplotlib.colormaps["tab10"].colors[0])


# --------------------------------------------------------------------------
# Graphs


def mesh(seed, n=14):
    """A jittered, randomly triangulated grid with a smooth field and noise."""
    from topapprox.grids import grid_boundary

    rng = np.random.default_rng(seed)
    rows, cols = np.indices((n, n))
    points = np.column_stack((cols.ravel(), rows.ravel())) + rng.uniform(-0.3, 0.3, (n * n, 2))
    index = np.arange(n * n).reshape(n, n)
    triangles = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = index[i, j], index[i, j + 1], index[i + 1, j + 1], index[i + 1, j]
            triangles += [[a, b, c], [a, c, d]] if rng.random() < 0.5 else [[a, b, d], [b, c, d]]
    x, y = points.T / n
    field = (np.sin(5 * x) * np.cos(4 * y) + 0.3 * rng.standard_normal(n * n))
    graph = ta.GraphWithFaces(triangles, [grid_boundary((n, n))], field, is_triangulated=True)
    return graph, points, triangles


def test_graph_hierarchies_keep_their_graph():
    graph, _, _ = mesh(15)
    hierarchy = ta.GraphFilter(graph).basin_hierarchy(0.1)
    assert hierarchy.graph is graph
    assert hierarchy.with_criterion(0.2).graph is graph
    assert ta.GraphFilter.from_array(image(15)).basin_hierarchy(0.1).graph is None
    other, _, _ = mesh(16, n=10)
    with pytest.raises(ValueError, match="vertices"):
        ta.BasinHierarchy(hierarchy._tree, graph.signal, graph=other)


def segments_as_edges(collection, points):
    lookup = {tuple(np.round(p, 9)): i for i, p in enumerate(points)}
    return {tuple(sorted((lookup[tuple(np.round(a, 9))], lookup[tuple(np.round(b, 9))])))
            for a, b in collection.get_segments()}


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("triangulated", [True, False])
def test_graph_regions(dual, triangulated):
    graph, points, triangles = mesh(17)
    if not triangulated:
        graph = ta.GraphWithFaces(triangles, graph.holes, graph.signal)
    hierarchy = ta.GraphFilter(graph, dual=dual).basin_hierarchy(0.1)
    assert hierarchy.n_nodes > 3
    ax = ta.plot_basin_hierarchy(hierarchy, pos=points)
    fills, outlines, alone = by_gid(ax, "fill"), by_gid(ax, "outline"), by_gid(ax, "alone")
    edges = {tuple(sorted(e)) for e in graph.edges.tolist()}
    for v in range(1, hierarchy.n_nodes):
        inside = hierarchy.mask(v)
        faces_in = [f for f in triangles if inside[f].all()]
        assert len(fills[v].get_paths()) == len(faces_in) if faces_in else v not in fills
        induced = {e for e in edges if inside[list(e)].all()}
        interior = set()
        for e in induced:
            around = [f for f in faces_in if set(e) <= set(f)]
            if len(around) == 2:
                interior.add(e)
        if induced - interior:
            assert segments_as_edges(outlines[v], points) == induced - interior
        lonely = set(np.flatnonzero(inside)) - {u for e in induced for u in e}
        if lonely:
            assert len(alone[v].get_offsets()) == len(lonely)
        else:
            assert v not in alone


@pytest.mark.parametrize("dual", [False, True])
def test_graph_births_and_saddles(dual):
    graph, points, triangles = mesh(18)
    graph = ta.GraphWithFaces(triangles, graph.holes, graph.signal)  # faces get apexes
    hierarchy = ta.GraphFilter(graph, dual=dual).basin_hierarchy(0.1)
    ax = ta.plot_basin_hierarchy(hierarchy, pos=points)
    births, crosses = by_gid(ax, "birth"), by_gid(ax, "saddle")
    n = graph.n_vertices
    for v in range(hierarchy.n_nodes):
        vertex = hierarchy.node_ids[v]
        if vertex < n:
            line = births[v]
            np.testing.assert_allclose([line.get_xdata()[0], line.get_ydata()[0]], points[vertex])
        else:  # the point at infinity of a dual hierarchy
            assert dual and hierarchy.is_root[v] and v not in births
        if hierarchy.is_root[v]:
            assert v not in crosses
        else:
            line = crosses[v]
            saddle = hierarchy.saddle[v]
            np.testing.assert_allclose([line.get_xdata()[0], line.get_ydata()[0]], points[saddle])


def test_graph_positions_are_checked():
    graph, points, _ = mesh(19)
    hierarchy = ta.GraphFilter(graph).basin_hierarchy(0.1)
    with pytest.raises(ValueError, match="positions"):
        ta.plot_basin_hierarchy(hierarchy, pos=points[:-1])
    pytest.importorskip("networkx")
    ta.plot_basin_hierarchy(hierarchy)  # spring layout
    ta.plot_basin_hierarchy(hierarchy, pos={v: tuple(p) for v, p in enumerate(points)})

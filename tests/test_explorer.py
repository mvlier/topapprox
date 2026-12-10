"""Linked overlay and merge-tree views (topapprox.explorer)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

import topapprox as ta
from topapprox.criteria import area, persistence

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

from .test_hierarchy_plots import mesh  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def image_hierarchy(seed=21, dual=False):
    image = np.random.default_rng(seed).random((18, 22))
    return ta.ImageFilter(image, dual=dual).basin_hierarchy(0.05)


def innermost(hierarchy, shown, atoms):
    """The deepest drawn basin containing each atom, by brute force (-1 if none)."""
    result = np.full(atoms.shape, -1)
    depth = np.full(atoms.shape, -1)
    for v in np.flatnonzero(shown & ~hierarchy.is_root & np.isfinite(hierarchy.death)):
        start, stop = hierarchy._intervals
        inside = (start[v] <= start[atoms]) & (start[atoms] < stop[v])
        deeper = inside & (hierarchy.depth[v] > depth)
        result[deeper], depth[deeper] = v, hierarchy.depth[v]
    return result


@pytest.mark.parametrize("dual", [False, True])
def test_pixels_point_at_the_innermost_drawn_basin(dual):
    h = image_hierarchy(dual=dual)
    explorer = ta.explore_basin_hierarchy(h, hide=area < 4, mode="html")
    expected = innermost(h, explorer.shown, h.atom_id)
    assert (expected >= 0).any() and (expected < 0).any()
    for row in range(h.shape[0]):
        for col in range(h.shape[1]):
            found = explorer.node_at(explorer.overlay_ax, col + 0.3, row - 0.3)
            assert found == (None if expected[row, col] < 0 else expected[row, col])
    assert explorer.node_at(explorer.overlay_ax, -3, 2) is None
    assert explorer.node_at(explorer.overlay_ax, None, None) is None


@pytest.mark.parametrize("dual", [False, True])
def test_signal_points_inside_lakes(dual):
    x = np.linspace(0, 4 * np.pi, 200)
    signal = np.sin(x) + 0.4 * np.sin(3.7 * x)
    h = ta.ImageFilter(signal, dual=dual).basin_hierarchy(0.05)
    explorer = ta.explore_basin_hierarchy(h, mode="html")
    levels = -h.death if dual else h.death
    sign = -1 if dual else 1
    atoms = h.atom_id.ravel()
    checked = 0
    for v in np.flatnonzero(~h.is_root & np.isfinite(h.death)):
        i = int(h.node_ids[v])  # where v is born, at the bottom of its lake
        # Just above the bottom, the innermost basin there; just above v's water, an ancestor.
        inner = innermost(h, explorer.shown, atoms[[i]])[0]
        assert explorer.node_at(explorer.overlay_ax, i, signal[i] + sign * 1e-9) == inner
        above = explorer.node_at(explorer.overlay_ax, i, levels[v] + sign * 1e-9)
        assert above != v
        if above is not None:
            start, stop = h._intervals
            assert start[above] < start[v] < stop[above]
        assert explorer.node_at(explorer.overlay_ax, i, signal[i] - sign * 0.01) is None
        checked += 1
    assert checked > 3


@pytest.mark.parametrize("dual", [False, True])
def test_graph_vertices_point_at_their_basins(dual):
    graph, points, _ = mesh(22)
    h = ta.GraphFilter(graph, dual=dual).basin_hierarchy(0.05)
    explorer = ta.explore_basin_hierarchy(h, pos=points, hide=persistence < 0.1, mode="html")
    expected = innermost(h, explorer.shown, h.atom_id)
    for vertex, (x, y) in enumerate(points):
        found = explorer.node_at(explorer.overlay_ax, x + 0.05, y - 0.05)
        assert found == (None if expected[vertex] < 0 else expected[vertex])
    assert explorer.node_at(explorer.overlay_ax, -50.0, -50.0) is None


def test_bars_point_at_their_nodes():
    h = image_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, hide=0.1, mode="html")
    low, high = explorer.tree_ax.get_ylim()
    for v in np.flatnonzero(explorer.shown):
        column = explorer._column[v]
        ends = np.clip([h.birth[v], h.death[v]], low, high)
        assert explorer.node_at(explorer.tree_ax, column + 0.2, ends.mean()) == v
    hidden_column = np.nanmax(explorer._column) + 3
    assert explorer.node_at(explorer.tree_ax, hidden_column, h.birth[0]) is None
    root_top = np.clip(h.death[0], low, high)
    # Far below every bar there is nothing.
    assert explorer.node_at(explorer.tree_ax, explorer._column[1], low - (high - low)) is None
    assert explorer.node_at(explorer.tree_ax, 0, root_top) == 0


def basin_artists(explorer, node):
    return explorer._artists[node]


def test_selection_fades_unrelated_basins_and_restores():
    h = image_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, mode="html")
    before = {v: [(a.get_alpha(), np.copy(a.get_linewidth()) if w is not None else None)
                  for a, _, _, w in artists]
              for v, artists in explorer._artists.items()}
    start, stop = h._intervals
    node = next(v for v in range(1, h.n_nodes)
                if h.depth[v] >= 2 and stop[v] - start[v] > 1)
    explorer.select(node)
    assert explorer.selected == node
    for v, artists in explorer._artists.items():
        for artist, part, alpha, width in artists:
            opaque = 1.0 if alpha is None else alpha
            if v == node:
                expected = max(0.5, opaque) if part == "fill" else alpha
                if width is not None:
                    np.testing.assert_allclose(artist.get_linewidth(), np.asarray(width) * 1.6)
            elif start[node] <= start[v] < stop[node]:
                expected = alpha
            elif start[v] <= start[node] < stop[v]:
                expected = 0.45 * opaque
            else:
                expected = 0.12 * opaque
            assert artist.get_alpha() == pytest.approx(expected) if expected is not None \
                else artist.get_alpha() is None
    for collection, nodes, part, edge, face, width in explorer._collections:
        colours = collection.get_edgecolor() if face is None else collection.get_facecolor()
        base = edge if face is None else face
        for k, v in enumerate(nodes):
            if start[node] <= start[v] < stop[node]:
                factor = 1.0
            elif start[v] <= start[node] < stop[v]:
                factor = 0.45
            else:
                factor = 0.12
            assert colours[k, 3] == pytest.approx(base[k, 3] * factor)
            if part == "bar":
                expected = width[k] * (1.6 if v == node else 1.0)
                assert collection.get_linewidth()[k] == pytest.approx(expected)
    assert explorer._info.get_text().startswith(f"basin {node}")
    explorer.clear()
    for collection, nodes, part, edge, face, width in explorer._collections:
        np.testing.assert_allclose(collection.get_edgecolor(), edge)
        if face is not None:
            np.testing.assert_allclose(collection.get_facecolor(), face)
        np.testing.assert_allclose(np.broadcast_to(collection.get_linewidth(), width.shape), width)
    assert explorer.selected is None and explorer._info.get_text() == ""
    for v, artists in explorer._artists.items():
        for (artist, _, _, width), (alpha, linewidth) in zip(artists, before[v]):
            assert artist.get_alpha() == alpha
            if width is not None:
                np.testing.assert_allclose(artist.get_linewidth(), linewidth)
    hidden = ta.explore_basin_hierarchy(h, hide=0.2, mode="html")
    with pytest.raises(ValueError, match="not drawn"):
        hidden.select(int(np.flatnonzero(~hidden.shown)[0]))


def test_both_views_carry_every_drawn_node():
    h = image_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, hide=area < 6, mode="html")
    shown = set(np.flatnonzero(explorer.shown).tolist())
    parts = {}
    for v, artists in explorer._artists.items():
        for _, part, _, _ in artists:
            parts.setdefault(part, set()).add(v)
    for _, nodes, part, _, _, _ in explorer._collections:
        parts.setdefault(part, set()).update(nodes.tolist())
    assert set(explorer._artists) == shown
    assert parts["bar_birth"] == shown & set(np.flatnonzero(np.isfinite(h.birth)).tolist())
    assert parts["bar"] == shown and parts["bar_label"] == shown
    drawn = shown - {h.root}
    assert parts["outline"] == drawn and parts["fill"] == drawn
    assert parts["join"] == drawn


def test_description():
    h = image_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, hide=0.15, mode="html")
    start, stop = h._intervals
    v = max((u for u in range(1, h.n_nodes) if explorer.shown[u]),
            key=lambda u: stop[u] - start[u])
    text = explorer.describe(v)
    nested = [u for u in range(h.n_nodes) if start[v] < start[u] < stop[v]]
    shown = sum(explorer.shown[u] for u in nested)
    assert f"basin {v}" in text and f"parent {h.parent[v]}" in text
    assert f"area {h.area[v]}" in text
    assert f"{shown} nested basin" in text
    if len(nested) > shown:
        assert f"{len(nested) - shown} hidden" in text
    assert "essential" in explorer.describe(0)
    dual = ta.explore_basin_hierarchy(image_hierarchy(dual=True), mode="html")
    u = 1
    assert f"birth {-dual.hierarchy.birth[u]:.4g}" in dual.describe(u)


def test_html_links_the_svg():
    h = image_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, hide=area < 6, mode="html")
    node = int(np.flatnonzero(explorer.shown & ~h.is_root)[1])
    explorer.select(node)
    page = explorer._repr_html_()
    assert explorer.selected == node  # the figure keeps its selection
    assert 'id="basin-' not in page and "<a " not in page and "</a>" not in page
    for v in np.flatnonzero(explorer.shown):
        assert f'data-basin="{v}" data-part="bar"' in page
    nodes = {int(v) for v in re.findall(r'data-basin="(\d+)"', page)}
    assert nodes == set(np.flatnonzero(explorer.shown).tolist())
    assert re.search(r'<svg[^>]*width="100%"', page) and "height=" not in re.search(
        r"<svg[^>]*>", page).group(0)
    payload = json.loads(re.search(r"var data = (\{.*?\});\n", page).group(1))
    start, stop = h._intervals
    assert payload["start"] == start.tolist() and payload["stop"] == stop.tolist()
    assert payload["pinned"] == node
    assert payload["info"][node] == explorer.describe(node)
    assert payload["info"][int(np.flatnonzero(~explorer.shown)[0])] == ""
    # Two explorers on one page do not share element ids.
    other = ta.explore_basin_hierarchy(h, mode="html").to_html()
    uid = re.search(r'<div id="(tb\w+)"', page).group(1)
    assert uid not in other


def test_save_html(tmp_path):
    h = image_hierarchy()
    path = tmp_path / "explorer.html"
    ta.explore_basin_hierarchy(h, mode="html").save_html(path, title="A & B")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>") and "<title>A &amp; B</title>" in text
    assert text.count("<script>") == 1


def display_point(ax, x, y):
    return ax.transData.transform((x, y))


def send(figure, name, ax, x, y, button=None):
    px, py = display_point(ax, x, y)
    event = MouseEvent(name, figure.canvas, px, py, button=button)
    figure.canvas.callbacks.process(name, event)


def test_live_mode_follows_the_mouse():
    h = image_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, mode="live")
    assert explorer.live and explorer._repr_html_() is None
    figure, ax = explorer.figure, explorer.overlay_ax
    expected = innermost(h, explorer.shown, h.atom_id)
    rows, cols = np.nonzero(expected >= 0)
    r, c = rows[0], cols[0]
    send(figure, "motion_notify_event", ax, c, r)
    assert explorer.selected == expected[r, c]
    empty = np.argwhere(expected < 0)[0]
    send(figure, "motion_notify_event", ax, empty[1], empty[0])
    assert explorer.selected is None
    # A click pins; moving away keeps the selection; a second click releases it.
    send(figure, "button_press_event", ax, c, r, button=1)
    send(figure, "motion_notify_event", ax, empty[1], empty[0])
    assert explorer.selected == expected[r, c]
    send(figure, "button_press_event", ax, c, r, button=1)
    assert explorer.selected == expected[r, c] and not explorer._pinned
    send(figure, "motion_notify_event", ax, empty[1], empty[0])
    assert explorer.selected is None
    # The tree drives the same selection.
    v = int(np.flatnonzero(explorer.shown & ~h.is_root)[-1])
    send(figure, "motion_notify_event", explorer.tree_ax, explorer._column[v],
         (h.birth[v] + h.death[v]) / 2)
    assert explorer.selected == v
    explorer.disconnect()
    send(figure, "motion_notify_event", ax, empty[1], empty[0])
    assert explorer.selected == v


def test_auto_mode_and_arguments():
    h = image_hierarchy()
    assert not ta.explore_basin_hierarchy(h).live  # Agg is not interactive
    with pytest.raises(ValueError, match="mode"):
        ta.explore_basin_hierarchy(h, mode="svg")
    signal = np.sin(np.linspace(0, 9, 120)) * 3
    explorer = ta.explore_basin_hierarchy(ta.ImageFilter(signal).basin_hierarchy(0.1),
                                          mode="html", fill=0.2, cmap="viridis")
    low, high = explorer.tree_ax.get_ylim()
    assert low <= signal.min() and high >= signal.max()
    assert explorer.overlay_ax.get_ylim() == (low, high)


# --------------------------------------------------------------------------
# Sections


def volume_hierarchy(seed=31, dual=False):
    volume = np.random.default_rng(seed).random((7, 9, 10))
    return ta.ImageFilter(volume, dual=dual).basin_hierarchy(0.05)


@pytest.mark.parametrize("dual", [False, True])
def test_sections_point_at_their_basins(dual):
    h = volume_hierarchy(dual=dual)
    explorer = ta.explore_basin_hierarchy(h, section=np.s_[3], mode="html")
    assert explorer.section == (3, slice(0, 9), slice(0, 10))
    expected = innermost(h, explorer.shown, h.atom_id[3])
    for row in range(9):
        for col in range(10):
            found = explorer.node_at(explorer.overlay_ax, col + 0.2, row - 0.2)
            assert found == (None if expected[row, col] < 0 else expected[row, col])
    assert "<svg" in explorer.to_html()


def test_moving_the_section():
    h = volume_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, mode="html")
    first = explorer.section
    assert isinstance(first[0], int)
    explorer.select(int(np.flatnonzero(explorer.shown & ~h.is_root)[0]), pin=True)
    selected = explorer.selected
    explorer.step(1)
    assert explorer.section[0] == min(first[0] + 1, 6)
    assert explorer.selected == selected and explorer._pinned
    assert explorer.overlay_ax.get_title() == f"section [{explorer.section[0]}, :, :]"
    explorer.set_section(np.s_[0])
    explorer.step(-1)
    assert explorer.section[0] == 0  # clamped
    expected = innermost(h, explorer.shown, h.atom_id[0])
    rows, cols = np.nonzero(expected >= 0)
    assert explorer.node_at(explorer.overlay_ax, cols[0], rows[0]) == expected[rows[0], cols[0]]
    # Through a basin's birth; its description says where it is born.
    absent = np.flatnonzero(explorer.shown & ~h.is_root & ~explorer._present)
    v = int(absent[0])
    assert "misses this section" in explorer.describe(v)
    explorer.set_section(through=v)
    born = np.unravel_index(h.node_ids[v], h.shape)
    assert explorer.section[0] == born[0] and explorer._present[v]
    assert f"born at {tuple(int(c) for c in born)}" in explorer.describe(v)
    assert "misses" not in explorer.describe(v)
    with pytest.raises(ValueError, match="2 axes"):
        explorer.set_section(np.s_[1, 2])
    with pytest.raises(TypeError):
        explorer.set_section()
    meshed = ta.explore_basin_hierarchy(ta.GraphFilter(mesh(5)[0]).basin_hierarchy(0.05), mode="html")
    with pytest.raises(ValueError, match="no sections"):
        meshed.step(1)
    flat = ta.explore_basin_hierarchy(image_hierarchy(), mode="html")
    flat.step(1)  # nothing is fixed in a 2-D image: nothing moves
    assert flat.section == (slice(0, 18), slice(0, 22))


def test_live_sections_follow_the_wheel_and_the_tree():
    h = volume_hierarchy()
    explorer = ta.explore_basin_hierarchy(h, section=np.s_[2], mode="live")
    figure = explorer.figure
    px, py = display_point(explorer.overlay_ax, 4, 4)
    for button, expected in (("up", 3), ("up", 4), ("down", 3)):
        event = MouseEvent("scroll_event", figure.canvas, px, py, button=button, step=1)
        figure.canvas.callbacks.process("scroll_event", event)
        assert explorer.section[0] == expected
    # Clicking the bar of a basin that misses the section moves it there.
    absent = np.flatnonzero(explorer.shown & ~h.is_root & ~explorer._present)
    v = int(absent[0])
    send(figure, "button_press_event", explorer.tree_ax, explorer._column[v],
         (h.birth[v] + h.death[v]) / 2, button=1)
    assert explorer.selected == v and explorer._pinned and explorer._present[v]
    assert explorer.section[0] == np.unravel_index(h.node_ids[v], h.shape)[0]

"""Matplotlib helpers for inspecting basins and graphs.

``matplotlib`` and ``networkx`` are imported lazily, so the package itself only
depends on NumPy.

Basin maps colour basins by the **birth value** of their representative.
Parents are born before their children. Use ``plot_basin_features`` to display
persistence or other attributes directly instead of birth levels.

``plot_basin_hierarchy`` draws the nested basins of a
:class:`~topapprox.basins.BasinHierarchy` over the signal itself, and
``plot_merge_tree`` the same hierarchy as a tree, in the same colours
(``basin_colors``) and with the same node numbers.
"""

from __future__ import annotations

import numpy as np

from .criteria import as_criterion

__all__ = [
    "basin_colors",
    "draw_graph",
    "plot_basin_features",
    "plot_basin_graph",
    "plot_basin_hierarchy",
    "plot_basin_image",
    "plot_merge_tree",
]


def _colormap(cmap):
    import matplotlib as mpl

    return mpl.colormaps[cmap] if isinstance(cmap, str) else cmap


def _axes(ax, **kwargs):
    import matplotlib.pyplot as plt

    if ax is not None:
        return ax
    return plt.subplots(**kwargs)[1]


def _title(criterion) -> str:
    return f"Basin map ({as_criterion(criterion)!r} removed)"


def plot_basin_image(
    image_filter, criterion=0.0, *, rule: str = "min", ax=None, cmap="turbo", **kwargs
):
    """Show the basin map of an :class:`~topapprox.filters.ImageFilter` as an image."""
    ax = _axes(ax)
    kwargs.setdefault("origin", "upper")
    image = ax.imshow(image_filter.basin_map(criterion, rule=rule), cmap=cmap, **kwargs)
    ax.set_title(_title(criterion))
    return image


def plot_basin_features(hierarchy, values="persistence", *, mode="exclusive", ax=None,
                       cmap="viridis", **kwargs):
    """Display a scalar node feature or prediction on a 2-D sample domain.

    ``values`` is a feature name or one scalar per compact node. Returns the
    matplotlib image artist; add a colorbar with the feature's own units.
    """
    label = values if isinstance(values, str) else "Basin feature"
    if isinstance(values, str):
        table = hierarchy.node_features()
        if values not in table:
            raise ValueError(f"Unknown basin feature {values!r}.")
        values = table[values]
    projected = hierarchy.project(values, mode=mode)
    if len(hierarchy.shape) != 2 or projected.ndim != 2:
        raise ValueError("plot_basin_features expects a 2-D domain and scalar node values.")
    ax = _axes(ax)
    kwargs.setdefault("origin", "upper")
    artist = ax.imshow(projected, cmap=cmap, **kwargs)
    ax.set_title(label)
    return artist


def plot_basin_graph(
    graph_filter,
    criterion=0.0,
    *,
    rule: str = "min",
    pos=None,
    ax=None,
    cmap="turbo",
    node_size: int = 300,
    with_labels: bool = False,
    edge_color="gray",
    colorbar: bool = True,
    **kwargs,
):
    """Colour the nodes of a :class:`~topapprox.filters.GraphFilter` by their basin."""
    import matplotlib.pyplot as plt
    import networkx as nx

    labels = np.asarray(graph_filter.basin_map(criterion, rule=rule)).ravel()
    graph = _networkx_graph(graph_filter.graph, len(labels))
    pos = pos if pos is not None else nx.spring_layout(graph, seed=42)
    ax = _axes(ax)

    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color=edge_color)
    nodes = nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_color=labels, cmap=cmap, node_size=node_size, **kwargs
    )
    if with_labels:
        nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)
    ax.set_title(_title(criterion))
    if colorbar:
        plt.colorbar(nodes, ax=ax, label="basin birth")
    return nodes


def _networkx_graph(gwf, n_vertices: int):
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(n_vertices))
    edges = gwf.edges
    inside = (edges[:, 0] < n_vertices) & (edges[:, 1] < n_vertices)
    graph.add_edges_from(map(tuple, edges[inside].tolist()))
    return graph


def draw_graph(
    gwf,
    signal=None,
    *,
    pos=None,
    ax=None,
    cmap="viridis",
    figsize=(6, 6),
    face_alpha: float = 0.4,
    node_size: int = 300,
    node_edgecolors="black",
    edge_width: float = 2.5,
    linewidth: float = 1.5,
    edge_boundary_color=None,
    vmin=None,
    vmax=None,
    threshold=None,
    colorbar: bool = True,
    gray_faces: bool = False,
):
    """Draw a :class:`~topapprox.graph.GraphWithFaces` with its faces filled in.

    ``threshold`` hides every cell whose value reaches it, which shows the
    sub-level set of the signal.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import networkx as nx

    signal = gwf.signal if signal is None else np.asarray(signal, dtype=float).ravel()
    graph = _networkx_graph(gwf, gwf.n_vertices)
    pos = pos if pos is not None else nx.spring_layout(graph, seed=42)
    ax = _axes(ax, figsize=figsize)

    def cell_values(cells):
        return np.array([signal[np.asarray(cell, dtype=np.int64)].max() for cell in cells])

    edge_values = signal[gwf.edges].max(axis=1)
    face_values = cell_values(gwf.faces) if gwf.faces else np.empty(0)
    hole_values = cell_values(gwf.holes) if gwf.holes else np.empty(0)

    finite = np.concatenate((signal, edge_values, face_values))
    vmin = float(finite.min()) if vmin is None else vmin
    vmax = float(finite.max()) if vmax is None else vmax
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    colors = _colormap(cmap)

    def faded(color):
        red, green, blue, _ = mcolors.to_rgba(color)
        return (red, green, blue, 0.0)

    def hidden(value):
        return threshold is not None and value >= threshold

    for hole, value in zip(gwf.holes, hole_values):
        polygon = np.array([pos[vertex] for vertex in hole])
        alpha = 0.0 if hidden(value) else face_alpha
        ax.fill(
            *zip(*polygon),
            color="none",
            alpha=alpha,
            edgecolor="none" if alpha == 0.0 else "black",
            linewidth=linewidth,
        )

    for face, value in zip(gwf.faces, face_values):
        polygon = np.array([pos[vertex] for vertex in face])
        color = "lightgray" if gray_faces else colors(norm(value))
        ax.fill(
            *zip(*polygon),
            color=faded(color) if hidden(value) else color,
            alpha=0.0 if hidden(value) else face_alpha,
            edgecolor="none" if hidden(value) else "black",
            linewidth=linewidth,
        )

    for (start, end), value in zip(gwf.edges.tolist(), edge_values):
        color = edge_boundary_color if edge_boundary_color is not None else colors(norm(value))
        ax.plot(
            [pos[start][0], pos[end][0]],
            [pos[start][1], pos[end][1]],
            color=faded(color) if hidden(value) else color,
            linewidth=edge_width,
            solid_capstyle="round",
        )

    nodes = nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_color=[signal[node] for node in graph.nodes],
        cmap=cmap,
        node_size=node_size,
        edgecolors=node_edgecolors,
        vmin=vmin,
        vmax=vmax,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax)
    ax.set_axis_off()
    ax.set_aspect("equal")
    if colorbar:
        plt.colorbar(nodes, ax=ax)
    return ax


# --------------------------------------------------------------------------
# Basin hierarchies drawn over their signal, and as merge trees


def _palette(palette):
    cmap = _colormap(palette)
    colors = getattr(cmap, "colors", None)
    if colors is not None and len(colors) <= 32:
        return np.array([_rgba(c) for c in colors])
    return cmap(np.linspace(0.0, 1.0, 10))


def _rgba(color):
    import matplotlib.colors as mcolors

    return np.array(mcolors.to_rgba(color))


def _shown(hierarchy, hide):
    """The root and every basin that neither ``hide`` nor an ancestor's hiding selects."""
    h = hierarchy
    shown = np.ones(h.n_nodes, dtype=bool)
    if hide is None:
        return shown
    selected = as_criterion(hide)(h._tree)[h.node_ids] & ~h.is_root
    for level in h._levels[1:]:
        shown[level] = ~selected[level] & shown[h.parent[level]]
    return shown


def basin_colors(hierarchy, hide=None, *, palette="tab10", other="0.6"):
    """One RGBA colour per node of a :class:`~topapprox.basins.BasinHierarchy`.

    Each child of the root starts a *branch*. The most persistent branches take
    the colours of ``palette`` in turn and the others ``other``; a nested basin
    takes the colour of its branch, paler the deeper it sits. The root is
    black. Branches are ranked among the basins that ``hide`` leaves visible,
    and hidden basins are coloured ``other``. :func:`plot_basin_hierarchy` and
    :func:`plot_merge_tree` use these colours, so the two pictures can be read
    side by side.
    """
    h = hierarchy
    shown = _shown(h, hide)
    branch = np.zeros(h.n_nodes, dtype=np.int64)
    for level in h._levels[1:]:
        parents = h.parent[level]
        branch[level] = np.where(parents == h.root, np.arange(level.start, level.stop), branch[parents])
    tops = np.flatnonzero((h.parent == h.root) & ~h.is_root & shown)
    importance = np.where(np.isfinite(h.persistence), h.persistence, np.inf)
    tops = tops[np.argsort(-importance[tops], kind="stable")]
    base = np.tile(_rgba(other), (h.n_nodes, 1))
    for top, colour in zip(tops, _palette(palette)):
        base[branch == top] = colour
    paler = np.minimum(0.18 * np.maximum(h.depth - 1, 0), 0.55)[:, None]
    result = base * (1.0 - paler) + paler
    result[:, 3] = 1.0
    result[~shown] = _rgba(other)
    result[h.root] = _rgba("black")
    return result


def _basin_widths(hierarchy, linewidths, shown):
    thin, thick = linewidths
    h = hierarchy
    finite = np.isfinite(h.persistence) & ~h.is_root & shown
    scale = h.persistence[finite].max() if finite.any() else 0.0
    if not scale > 0:
        scale = 1.0
    ratio = np.where(np.isfinite(h.persistence), h.persistence / scale, 1.0)
    return thin + (thick - thin) * np.sqrt(np.clip(ratio, 0.0, 1.0))


def _signal_levels(hierarchy, values):
    return -values if hierarchy.dual else values


def _inside(hierarchy, node, atoms):
    start, stop = hierarchy._intervals
    return (start[node] <= start[atoms]) & (start[atoms] < stop[node])


class _Section:
    """A one- or two-dimensional section through the grid of a hierarchy.

    ``section`` indexes the hierarchy's array as NumPy does, with integers,
    slices of step 1 and an ellipsis, for instance ``np.s_[12]`` or
    ``np.s_[:, :, 30]``; it must leave at most two axes of extent above one,
    which are kept, the others being dropped. ``None`` takes the whole array
    when it has at most two such axes, and otherwise keeps the last two axes
    and cuts the others through ``through``, a sample index.
    """

    def __init__(self, hierarchy, section=None, *, through=0):
        h = hierarchy
        shape = tuple(int(n) for n in h.shape)
        if section is None:
            if sum(n > 1 for n in shape) <= 2:
                section = ()
            else:
                point = np.unravel_index(int(through), shape)
                section = tuple(int(c) for c in point[:-2])
        items = section if isinstance(section, tuple) else (section,)
        if sum(item is Ellipsis for item in items) > 1:
            raise IndexError("A section takes at most one ellipsis.")
        if Ellipsis in items:
            at = items.index(Ellipsis)
            items = items[:at] + (slice(None),) * (len(shape) - len(items) + 1) + items[at + 1:]
        if len(items) > len(shape):
            raise IndexError(f"Too many indices for a section of shape {shape}.")
        items = items + (slice(None),) * (len(shape) - len(items))
        index, start, stop = [], [], []
        for item, n in zip(items, shape):
            if isinstance(item, slice):
                first, last, step = item.indices(n)
                if step != 1 or last <= first:
                    raise IndexError("Section slices must be non-empty, with step 1.")
                index.append(slice(first, last))
            else:
                position = int(item)
                position += n if position < 0 else 0
                if not 0 <= position < n:
                    raise IndexError(f"Index {item} is out of range for an axis of extent {n}.")
                first, last = position, position + 1
                index.append(position)
            start.append(first)
            stop.append(last)
        self.index = tuple(index)
        self.grid_shape = shape
        self.start, self.stop = np.array(start), np.array(stop)
        self.kept = np.array([isinstance(item, slice) and b - a > 1
                              for item, a, b in zip(index, start, stop)])
        self.shape = tuple(int(b - a) for a, b, k in zip(start, stop, self.kept) if k) or (1,)
        if len(self.shape) > 2:
            raise ValueError(
                f"A section must leave at most two axes of extent above one; {self.label} leaves "
                f"{len(self.shape)}. Fix more axes, e.g. section=np.s_[{shape[0] // 2}]."
            )
        self.cut = any(isinstance(item, int) and n > 1 for item, n in zip(index, shape)) or any(
            isinstance(item, slice) and (item.start > 0 or item.stop < n) for item, n in zip(index, shape)
        )
        self.signal = np.asarray(h.signal).reshape(shape)[self.index].reshape(self.shape)
        self.atoms = np.asarray(h.atom_id).reshape(shape)[self.index].reshape(self.shape)

    @property
    def label(self) -> str:
        parts = []
        for item, n in zip(self.index, self.grid_shape):
            if isinstance(item, slice):
                parts.append(":" if (item.start, item.stop) == (0, n) else f"{item.start}:{item.stop}")
            else:
                parts.append(str(item))
        return "[" + ", ".join(parts) + "]"

    def place(self, samples):
        """Section coordinates (one row per sample, NaN where not in the section)."""
        samples = np.asarray(samples, dtype=np.int64)
        size = int(np.prod(self.grid_shape))
        ok = (samples >= 0) & (samples < size)
        coords = np.array(np.unravel_index(np.where(ok, samples, 0), self.grid_shape)).T
        ok &= ((coords >= self.start) & (coords < self.stop)).all(axis=1)
        local = (coords - self.start)[:, self.kept].astype(float)
        if not self.kept.any():  # a single sample
            local = np.zeros((samples.size, 1))
        local[~ok] = np.nan
        return local


def _subtree_boxes(hierarchy, atoms):
    """Row and column bounds of every nested basin within a 2-D array of atoms.

    Basins absent from ``atoms`` get the bounds ``(max, -1)``.
    """
    h = hierarchy
    rows, cols = np.indices(atoms.shape)
    atoms = atoms.ravel()
    bounds = []
    for coordinate in (rows.ravel(), cols.ravel()):
        low = np.full(h.n_nodes, np.iinfo(np.int64).max)
        high = np.full(h.n_nodes, -1)
        np.minimum.at(low, atoms, coordinate)
        np.maximum.at(high, atoms, coordinate)
        for level in reversed(h._levels[1:]):
            np.minimum.at(low, h.parent[level], low[level])
            np.maximum.at(high, h.parent[level], high[level])
        bounds += [low, high]
    return np.column_stack(bounds)


def _present(hierarchy, atoms):
    """Whether each node's region meets the samples whose atoms are given."""
    h = hierarchy
    count = np.bincount(np.ravel(atoms), minlength=h.n_nodes)
    for level in reversed(h._levels[1:]):
        np.add.at(count, h.parent[level], count[level])
    return count > 0


def _deepest_sample(hierarchy, shown):
    """Where the most persistent drawn basin is born; the lowest sample if none is."""
    h = hierarchy
    candidates = shown & ~h.is_root & np.isfinite(h.persistence) & (h.node_ids < h.n_samples)
    if candidates.any():
        return int(h.node_ids[np.argmax(np.where(candidates, h.persistence, -np.inf))])
    return int(np.argmin(_signal_levels(h, np.ravel(h.signal))))


def _lowest_in_section(hierarchy, view, nodes):
    """Index into ``view`` of the lowest sample of each node's region, -1 if absent."""
    h = hierarchy
    filtration = _signal_levels(h, view.signal.ravel())
    start, stop = h._intervals
    key = start[view.atoms.ravel()]
    order = np.argsort(key, kind="stable")
    low = np.searchsorted(key[order], start[nodes])
    high = np.searchsorted(key[order], stop[nodes])
    lowest = np.full(len(nodes), -1, dtype=np.int64)
    for i, (a, b) in enumerate(zip(low, high)):
        if b > a:
            members = order[a:b]
            lowest[i] = members[np.argmin(filtration[members])]
    return lowest


def _mark_basins(ax, colours, widths, nodes, births, saddles, *, labels, label_offset,
                 hollow=None):
    """Dots where basins are born, crosses where they merge, node numbers.

    ``births`` and ``saddles`` hold one position per node, NaN where there is
    nothing to draw; ``saddles`` is None to omit the crosses. Nodes flagged in
    ``hollow`` get a ring instead of a dot: in a section, the lowest point of a
    basin born elsewhere.
    """
    import matplotlib.patheffects as effects

    halo = [effects.withStroke(linewidth=2.5, foreground="white")]
    if saddles is not None:
        for v in nodes:
            if np.isfinite(saddles[v]).all():
                ax.plot(*saddles[v], marker="x", markersize=5, markeredgewidth=1.6,
                        color=colours[v], linestyle="none", zorder=6, gid=f"basin-{v}-saddle")
    for v in nodes:
        if not np.isfinite(births[v]).all():
            continue
        ring = hollow is not None and hollow[v]
        ax.plot(*births[v], marker="o", markersize=4 + widths[v], color=colours[v],
                markerfacecolor="none" if ring else colours[v],
                markeredgecolor=colours[v] if ring else "white",
                markeredgewidth=1.4 if ring else 0.8, linestyle="none", zorder=7,
                gid=f"basin-{v}-birth")
        if labels:
            ax.annotate(str(v), tuple(births[v]), xytext=label_offset, textcoords="offset points",
                        fontsize=8, fontweight="bold", color=colours[v], zorder=8,
                        path_effects=halo, gid=f"basin-{v}-label")


def _draw_hierarchy_2d(ax, h, view, colours, widths, drawn, *, cmap, fill, smooth):
    ax.imshow(view.signal, cmap=cmap, interpolation="nearest")
    filtration = -view.signal if h.dual else view.signal
    boxes = _subtree_boxes(h, view.atoms)
    n_rows, n_cols = view.shape
    for v in drawn:
        row0, row1, col0, col1 = boxes[v]
        if row1 < 0:
            continue  # the basin does not meet this section
        row0, col0 = max(row0 - 1, 0), max(col0 - 1, 0)
        row1, col1 = min(row1 + 2, n_rows), min(col1 + 2, n_cols)
        inside = _inside(h, v, view.atoms[row0:row1, col0:col1])
        if smooth:
            # The basin is the component below its death level: trace that level set,
            # pushing every other sample of the window above it.
            level = h.death[v]
            gap = 1e-9 * max(1.0, abs(level))
            values = filtration[row0:row1, col0:col1]
            field = np.where(inside, np.minimum(values, level - gap), np.maximum(values, level + gap))
            data = np.pad(field, 1, constant_values=level + max(1.0, abs(level)))
            threshold = level
        else:
            data = np.pad(np.where(inside, -1.0, 1.0), 1, constant_values=1.0)
            threshold = 0.0
        x = np.arange(col0 - 1, col1 + 1)
        y = np.arange(row0 - 1, row1 + 1)
        if fill > 0:
            ax.contourf(x, y, data, levels=[data.min() - 1.0, threshold], colors=[colours[v]],
                        alpha=fill).set_gid(f"basin-{v}-fill")
        ax.contour(x, y, data, levels=[threshold], colors=[colours[v]], linewidths=widths[v],
                   linestyles="solid").set_gid(f"basin-{v}-outline")
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)


def _draw_hierarchy_1d(ax, h, view, colours, widths, drawn, *, fill):
    signal = view.signal.ravel()
    atoms = view.atoms.ravel()
    x = np.arange(signal.size)
    ax.plot(x, signal, color="0.2", linewidth=0.9, zorder=3)
    death = _signal_levels(h, h.death)
    for v in drawn:
        members = np.flatnonzero(_inside(h, v, atoms))
        if members.size == 0:
            continue  # the basin does not meet this section
        first, last = members[0], members[-1]
        part = slice(first, last + 1)
        level = death[v]
        if fill > 0:
            under = signal[part] >= level if h.dual else signal[part] <= level
            ax.fill_between(x[part], signal[part], level, where=under, interpolate=True,
                            color=colours[v], alpha=fill, linewidth=0, gid=f"basin-{v}-fill")
        ax.plot([first - 0.5, last + 0.5], [level, level], color=colours[v],
                linewidth=widths[v], zorder=2, gid=f"basin-{v}-outline")


def _graph_positions(graph, pos, n_vertices):
    """Vertex positions as an ``(n_vertices, 2)`` array."""
    if pos is None:
        import networkx as nx

        pos = nx.spring_layout(_networkx_graph(graph, n_vertices), seed=42)
    if isinstance(pos, dict):
        xy = np.array([pos[v] for v in range(n_vertices)], dtype=float)
    else:
        xy = np.array(pos, dtype=float)
    if xy.shape != (n_vertices, 2):
        raise ValueError(f"pos must give 2-D positions for all {n_vertices} vertices.")
    return xy


def _draw_hierarchy_graph(ax, h, graph, xy, colours, widths, drawn, *, cmap, fill):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    n = h.n_samples
    signal = h.signal.ravel()
    norm = plt.Normalize(signal.min(), signal.max())
    colormap = _colormap(cmap)
    faces = [np.asarray(face, dtype=np.int64) for face in graph.faces]
    edges = np.sort(np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2), axis=1)

    # The data: faces shaded by their highest vertex, edges, vertices by value.
    if faces:
        tops = np.array([signal[face].max() for face in faces])
        ax.add_collection(PolyCollection([xy[face] for face in faces], facecolors=colormap(norm(tops)),
                                         edgecolors="none", alpha=0.45, zorder=0))
    ax.add_collection(LineCollection(xy[edges], colors="0.72", linewidths=0.6, zorder=1))
    ax.scatter(xy[:, 0], xy[:, 1], c=signal, cmap=colormap, norm=norm, s=16,
               edgecolors="0.35", linewidths=0.4, zorder=2)

    # Which skeleton edges bound which faces.
    keys = edges[:, 0] * n + edges[:, 1]
    order = np.argsort(keys)
    entry_face, entry_edge = [], []
    for k, face in enumerate(faces):
        sides = np.sort(np.column_stack((face, np.roll(face, -1))), axis=1)
        wanted = sides[:, 0] * n + sides[:, 1]
        found = np.searchsorted(keys, wanted, sorter=order)
        found = order[np.minimum(found, keys.size - 1)]
        known = keys[found] == wanted
        entry_face.append(np.full(known.sum(), k))
        entry_edge.append(found[known])
    entry_face = np.concatenate(entry_face) if faces else np.empty(0, dtype=np.int64)
    entry_edge = np.concatenate(entry_edge) if faces else np.empty(0, dtype=np.int64)
    corners = np.concatenate(faces) if faces else np.empty(0, dtype=np.int64)
    offsets = np.cumsum([0] + [face.size for face in faces[:-1]]) if faces else np.empty(0, dtype=np.int64)

    atoms = h.atom_id.ravel()
    for v in drawn:
        inside = _inside(h, v, atoms)
        if not inside.any():
            continue
        face_in = (np.logical_and.reduceat(inside[corners], offsets) if faces
                   else np.zeros(0, dtype=bool))
        if fill > 0 and face_in.any():
            ax.add_collection(PolyCollection([xy[faces[k]] for k in np.flatnonzero(face_in)],
                                             facecolors=[colours[v]], edgecolors="none",
                                             alpha=fill, zorder=3, gid=f"basin-{v}-fill"))
        induced = inside[edges[:, 0]] & inside[edges[:, 1]]
        # An edge between two faces of the region is interior; the others outline it.
        covered = np.bincount(entry_edge, weights=face_in[entry_face], minlength=edges.shape[0])
        outline = induced & (covered < 2)
        if outline.any():
            ax.add_collection(LineCollection(xy[edges[outline]], colors=[colours[v]],
                                             linewidths=widths[v], capstyle="round", zorder=4,
                                             gid=f"basin-{v}-outline"))
        touched = np.zeros(n, dtype=bool)
        touched[edges[induced].ravel()] = True
        alone = inside & ~touched
        if alone.any():
            ax.scatter(xy[alone, 0], xy[alone, 1], s=(7 + 2 * widths[v]) ** 2,
                       facecolors="none", edgecolors=[colours[v]], linewidths=widths[v], zorder=4,
                       gid=f"basin-{v}-alone")
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_basin_hierarchy(
    hierarchy,
    *,
    ax=None,
    hide=None,
    graph=None,
    pos=None,
    section=None,
    cmap="gray",
    palette="tab10",
    fill=None,
    smooth: bool = True,
    labels: bool = True,
    saddles: bool = True,
    linewidths=(0.6, 3.2),
):
    """Draw a :class:`~topapprox.basins.BasinHierarchy` over its own signal.

    Every basin other than the root occupies the region below the level at which
    it merges into its parent (above it for dual hierarchies); regions nest as
    the hierarchy does.

    * Two-dimensional signals: each region is outlined and filled with a
      translucent colour over the signal, shown with ``cmap``, so nested basins
      appear as nested, darker regions. With ``smooth`` the outline is the
      level set of the signal at the merge level, otherwise the pixel edges.
    * One-dimensional signals: each region is filled, like a lake, up to its
      merge level, drawn as a line across it.
    * Arrays of three or more dimensions: a two-dimensional ``section``,
      drawn as above. ``section`` indexes the array as NumPy does, with
      integers, slices and an ellipsis, and must leave at most two axes, for
      instance ``np.s_[12]`` (``array[12]``) or ``np.s_[:, :, 30]``. By default
      the last two axes are kept and the others pass through the birth of the
      most persistent drawn basin. A basin appears where its region meets the
      section; one born elsewhere is marked by a ring at its lowest point in
      the section (its highest, if dual), and saddles off the section are
      omitted. Sections of one- and two-dimensional arrays crop them.
    * Graphs (``hierarchy.graph``, or ``graph``): the graph is drawn at the
      vertex positions ``pos`` (a dict or an ``(n, 2)`` array; a spring layout
      if omitted), faces shaded and vertices coloured by the signal with
      ``cmap``. Each region fills the faces all of whose vertices it contains
      and is outlined by its edges that do not lie between two such faces.

    ``hide`` selects basins not to draw, with a criterion as for filtering (a
    number ``epsilon`` stands for ``persistence < epsilon``), for instance
    ``(persistence < 0.2) | (area < 50)``; a hidden basin hides the basins
    inside it as well. Hiding changes nothing else: the drawn regions, colours
    and node numbers are those of ``hierarchy``.

    Dots mark where basins are born, crosses (``saddles``) where they merge,
    and numbers (``labels``) the node indices of the hierarchy, as in
    :func:`plot_merge_tree`. The artists of node ``v`` carry the gid
    ``f"basin-{v}-<part>"``, with part ``outline``, ``fill``, ``alone`` (rings
    round region vertices without edges, on graphs), ``birth``, ``saddle`` or
    ``label``, so they can be found or styled afterwards. Colours come from :func:`basin_colors`; line
    widths grow with persistence between ``linewidths``. ``fill`` is the
    opacity of the regions (default 0.15, or 0.35 in 1-D; 0 to omit).
    Returns the axes.
    """
    h = hierarchy
    graph = h.graph if graph is None else graph
    if graph is not None and section is not None:
        raise ValueError("section applies to arrays, not to graphs.")
    if graph is not None and not hasattr(graph, "faces"):
        raise ValueError(
            "plot_basin_hierarchy draws arrays and graphs with faces; a cell complex has no "
            "picture here, but plot_merge_tree draws its hierarchy."
        )
    shown = _shown(h, hide)
    colours = basin_colors(h, hide, palette=palette)
    widths = _basin_widths(h, linewidths, shown)
    drawn = [v for v in np.argsort(h.depth, kind="stable")
             if shown[v] and not h.is_root[v] and np.isfinite(h.death[v])]
    nodes = np.flatnonzero(shown)
    ax = _axes(ax)
    if graph is not None:
        if graph.n_vertices != h.n_samples:
            raise ValueError("The graph does not carry the hierarchy's signal.")
        xy = _graph_positions(graph, pos, h.n_samples)
        _draw_hierarchy_graph(ax, h, graph, xy, colours, widths, drawn, cmap=cmap,
                              fill=0.15 if fill is None else fill)

        def place(samples):
            ok = (samples >= 0) & (samples < h.n_samples)
            return np.where(ok[:, None], xy[np.where(ok, samples, 0)], np.nan)

        births, crossings = place(h.node_ids), place(h.saddle)
        offset = (4, 4)
        hollow = None
    else:
        view = _Section(h, section, through=_deepest_sample(h, shown))
        present = _present(h, view.atoms)
        drawn = [v for v in drawn if present[v]]
        nodes = nodes[present[nodes]]
        births, crossings = view.place(h.node_ids), view.place(h.saddle)
        hollow = np.zeros(h.n_nodes, dtype=bool)
        hollow[drawn] = ~np.isfinite(births[drawn]).all(axis=1)
        lowest = _lowest_in_section(h, view, np.flatnonzero(hollow))
        signal = view.signal.ravel()
        if len(view.shape) == 2:
            _draw_hierarchy_2d(ax, h, view, colours, widths, drawn, cmap=cmap,
                               fill=0.15 if fill is None else fill, smooth=smooth)
            rows, cols = np.unravel_index(lowest, view.shape)
            births[hollow] = np.column_stack((rows, cols))
            births, crossings = births[:, ::-1], crossings[:, ::-1]  # as (x, y) = (col, row)
            offset = (3, 3)
        else:
            _draw_hierarchy_1d(ax, h, view, colours, widths, drawn,
                               fill=0.35 if fill is None else fill)
            births[hollow, 0] = lowest

            def with_values(points):
                ok = np.isfinite(points[:, 0])
                index = np.where(ok, points[:, 0], 0).astype(np.int64)
                return np.where(ok[:, None], np.column_stack((index, signal[index])), np.nan)

            births, crossings = with_values(births), with_values(crossings)
            offset = (0, 5) if h.dual else (0, -11)
        if view.cut:
            ax.set_title(f"section {view.label}", fontsize=10)
    _mark_basins(ax, colours, widths, nodes, births, crossings if saddles else None,
                 labels=labels, label_offset=offset, hollow=hollow)
    return ax


def _merge_tree_layout(hierarchy, shown=None):
    """Columns for :func:`plot_merge_tree`: a parent, then its children's subtrees
    to its right, the earliest merge nearest, so that no connector crosses a bar.
    Hidden nodes get NaN."""
    h = hierarchy
    shown = np.ones(h.n_nodes, dtype=bool) if shown is None else shown
    offsets, children = h._children
    column = np.full(h.n_nodes, np.nan)
    stack, next_column = [h.root], 0
    while stack:
        v = stack.pop()
        column[v] = next_column
        next_column += 1
        kids = children[offsets[v]:offsets[v + 1]]
        kids = kids[shown[kids]]
        stack.extend(kids[np.argsort(-h.death[kids], kind="stable")].tolist())
    return column


def plot_merge_tree(hierarchy, *, ax=None, hide=None, palette="tab10", labels=True,
                    linewidths=(0.6, 3.2)):
    """Draw a :class:`~topapprox.basins.BasinHierarchy` as its merge tree.

    Each basin is a vertical bar from the signal value where it is born to the
    value where it merges, joined there to the bar of its parent; for dual
    hierarchies maxima sit at the top of their bars. Children stand to the right
    of their parent, the earliest merge nearest, so no connector crosses a bar.
    Bars of essential nodes, and of the virtual root of a dual hierarchy, run to
    the edge of the plot. ``hide``, colours, widths and node numbers are those
    of :func:`plot_basin_hierarchy`. Works for any hierarchy, graphs included.
    Bars, joins and birth dots are three collections (gids ``merge-tree-bars``,
    ``merge-tree-joins``, ``merge-tree-births``) whose elements carry the URL
    ``f"#basin-{v}-<part>"`` (part ``bar``, ``join`` or ``bar_birth``); node
    numbers are texts with gid ``f"basin-{v}-bar_label"``. Returns the axes.
    """
    h = hierarchy
    shown = _shown(h, hide)
    nodes = np.flatnonzero(shown)
    colours = basin_colors(h, hide, palette=palette)
    widths = _basin_widths(h, linewidths, shown)
    column = _merge_tree_layout(h, shown)
    birth = _signal_levels(h, h.birth)
    death = _signal_levels(h, h.death)
    values = np.r_[birth[nodes], death[nodes]]
    values = values[np.isfinite(values)]
    low, high = (values.min(), values.max()) if values.size else (0.0, 1.0)
    margin = 0.06 * (high - low) or 1.0
    birth = np.clip(birth, low - margin, high + margin)
    death = np.clip(death, low - margin, high + margin)

    from matplotlib.collections import LineCollection

    ax = _axes(ax)
    # Bars, joins and dots are collections, fast for large trees; each element
    # carries the URL "#basin-<v>-<part>", which names its node (and becomes a
    # link in SVG output; see topapprox.explorer).
    bars = [[(column[v], birth[v]), (column[v], death[v])] for v in nodes]
    ax.add_collection(LineCollection(bars, colors=colours[nodes], linewidths=widths[nodes],
                                     capstyle="butt", zorder=2, gid="merge-tree-bars",
                                     urls=[f"#basin-{v}-bar" for v in nodes]))
    joined = nodes[~h.is_root[nodes]]
    joins = [[(column[h.parent[v]], death[v]), (column[v], death[v])] for v in joined]
    ax.add_collection(LineCollection(joins, colors=colours[joined], linewidths=0.8, zorder=1,
                                     gid="merge-tree-joins",
                                     urls=[f"#basin-{v}-join" for v in joined]))
    born = nodes[np.isfinite(h.birth[nodes])]
    ax.scatter(column[born], birth[born], s=(3 + widths[born]) ** 2, c=colours[born],
               edgecolors="white", linewidths=0.6, zorder=3, gid="merge-tree-births",
               urls=[f"#basin-{v}-bar_birth" for v in born])
    if labels:
        offset = (0, 4) if h.dual else (0, -10)
        for v in nodes:
            ax.annotate(str(v), (column[v], birth[v]), xytext=offset, textcoords="offset points",
                        ha="center", fontsize=7, fontweight="bold", color=colours[v],
                        gid=f"basin-{v}-bar_label")
    ax.set_xlim(-0.8, nodes.size - 0.2)
    ax.set_ylim(low - 1.6 * margin, high + 1.6 * margin)
    ax.set_xticks([])
    ax.set_ylabel("signal value")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    return ax

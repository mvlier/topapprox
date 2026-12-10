"""Linked views of a basin hierarchy: its regions over the signal, and its merge tree.

:func:`explore_basin_hierarchy` draws :func:`~topapprox.plotting.plot_basin_hierarchy`
and :func:`~topapprox.plotting.plot_merge_tree` side by side and links them:
pointing at a basin in either view highlights it in both, together with the
basins nested in it, fades the rest, and shows the basin's numbers. Clicking
pins the selection.

The link works in two ways, chosen by ``mode``:

* ``"live"`` -- matplotlib events, for interactive backends (``%matplotlib
  widget``, Qt, macOS, ...).
* ``"html"`` -- a self-contained SVG with a small script, shown by Jupyter
  through ``_repr_html_`` or written by :meth:`BasinExplorer.save_html`. It needs
  no kernel, so it keeps working in saved notebooks and exported pages
  (where the notebook is trusted).

``"auto"`` picks ``"live"`` when pyplot's backend is interactive and ``"html"``
otherwise, for instance under Jupyter's default inline backend.
:meth:`BasinExplorer.select` highlights a basin from code, also for static
figures.

Arrays of three or more dimensions are shown as a two-dimensional section (see
:func:`~topapprox.plotting.plot_basin_hierarchy`). In live mode the mouse wheel
moves the section along its first fixed axis, and clicking the bar of a basin
that misses the section moves the section through the basin's birth;
:meth:`BasinExplorer.set_section` does either from code.
"""

from __future__ import annotations

import io
import json
import re
import uuid

import numpy as np

from .plotting import (
    _deepest_sample,
    _graph_positions,
    _merge_tree_layout,
    _present,
    _Section,
    _shown,
    _signal_levels,
    plot_basin_hierarchy,
    plot_merge_tree,
)

__all__ = ["BasinExplorer", "explore_basin_hierarchy"]

_GID = re.compile(r"basin-(\d+)-([a-z_]+)")
_URL = re.compile(r"#basin-(\d+)-([a-z_]+)")
_SVG_GID = re.compile(r'id="basin-(\d+)-([a-z_]+)"')
_SVG_URL = re.compile(r'<a xlink:href="#basin-(\d+)-([a-z_]+)"[^>]*>')
_FADED, _CONTEXT, _FOCUS_FILL = 0.12, 0.45, 0.5
_EMPHASISED = ("outline", "bar")


def _live_backend() -> bool:
    """Whether pyplot's backend delivers mouse events to figures."""
    import matplotlib

    name = matplotlib.get_backend().lower()
    if "inline" in name:
        return False
    if any(key in name for key in ("ipympl", "widget", "nbagg")):
        return True
    try:
        from matplotlib.backends import BackendFilter, backend_registry

        interactive = backend_registry.list_builtin(BackendFilter.INTERACTIVE)
    except ImportError:  # matplotlib < 3.9
        from matplotlib import rcsetup

        interactive = rcsetup.interactive_bk
    return name in {b.lower() for b in interactive}


def explore_basin_hierarchy(
    hierarchy,
    *,
    hide=None,
    graph=None,
    pos=None,
    section=None,
    mode: str = "auto",
    figsize=None,
    palette="tab10",
    labels: bool = True,
    linewidths=(0.6, 3.2),
    **overlay,
):
    """Linked views of a :class:`~topapprox.basins.BasinHierarchy`.

    Draws the basins over the signal (left; 1-D, 2-D, a section of an array
    of more dimensions, or a graph, as
    :func:`~topapprox.plotting.plot_basin_hierarchy`) and the merge tree
    (right), and links them: pointing at a region, outline or bar highlights
    that basin in both views with the basins nested in it, fades unrelated
    basins, dims its ancestors, and shows birth, death, persistence and area.
    A click pins the selection; a second click, or a click elsewhere, releases
    it. One-dimensional signals share the value axis with the tree, so lakes
    line up with their bars.

    ``hide``, ``graph``, ``pos``, ``section``, ``palette``, ``labels`` and
    ``linewidths`` are those of the plotting functions; other keywords
    (``cmap``, ``fill``, ``smooth``, ``saddles``) go to the overlay. ``mode`` is ``"auto"``,
    ``"live"`` or ``"html"`` (see :mod:`topapprox.explorer`).

    Returns a :class:`BasinExplorer`. In a notebook, make it the last
    expression of the cell to display it.
    """
    if mode not in ("auto", "live", "html"):
        raise ValueError("mode must be 'auto', 'live' or 'html'.")
    live = _live_backend() if mode == "auto" else mode == "live"
    h = hierarchy
    graph = h.graph if graph is None else graph
    view = None
    if graph is None:
        view = _Section(h, section, through=_deepest_sample(h, _shown(h, hide)))
    elif section is not None:
        raise ValueError("section applies to arrays, not to graphs.")
    one_dimensional = view is not None and len(view.shape) == 1
    if figsize is None:
        figsize = (13, 5) if one_dimensional else (13, 6)
    if live:
        import matplotlib.pyplot as plt

        figure = plt.figure(figsize=figsize)
    else:
        from matplotlib.figure import Figure

        figure = Figure(figsize=figsize)
    ratios = [1.5, 1] if one_dimensional else [1.15, 1]
    overlay_ax, tree_ax = figure.subplots(1, 2, sharey=one_dimensional,
                                          gridspec_kw={"width_ratios": ratios})
    style = {"hide": hide, "palette": palette, "labels": labels, "linewidths": linewidths}
    plot_basin_hierarchy(h, ax=overlay_ax, graph=graph, pos=pos,
                         section=None if view is None else view.index, **style, **overlay)
    plot_merge_tree(h, ax=tree_ax, **style)
    if one_dimensional:
        tree_ax.set_ylabel("")
        _share_values(overlay_ax, tree_ax)
    # Keep a strip at the bottom for the description of the selected basin,
    # one line longer for sections (where the basin is born).
    strip = 0.8 if view is not None and len(view.grid_shape) > 2 else 0.6
    figure.tight_layout(rect=(0, min(strip / figure.get_figheight(), 0.3), 1, 1))
    return BasinExplorer(h, figure, overlay_ax, tree_ax, hide=hide, graph=graph, pos=pos,
                         live=live, view=view, overlay={**style, **overlay})


def _share_values(overlay_ax, tree_ax):
    """One value range for a 1-D overlay and the tree, whose y-axes are shared."""
    (a, b), (c, d) = overlay_ax.dataLim.intervaly, tree_ax.get_ylim()
    pad = 0.04 * (max(b, d) - min(a, c))
    tree_ax.set_ylim(min(a - pad, c), max(b + pad, d))


class BasinExplorer:
    """Two linked views of a basin hierarchy; see :func:`explore_basin_hierarchy`.

    Attributes
    ----------
    hierarchy
        The :class:`~topapprox.basins.BasinHierarchy` shown.
    figure, overlay_ax, tree_ax
        The matplotlib figure and its two axes.
    shown
        Boolean per node: drawn, i.e. not hidden by ``hide``.
    selected
        The highlighted node, or None.
    live
        Whether matplotlib events drive the link (else it is HTML).
    """

    def __init__(self, hierarchy, figure, overlay_ax, tree_ax, *, hide=None, graph=None,
                 pos=None, live=False, view=None, overlay=None):
        h = hierarchy
        self.hierarchy = h
        self.figure = figure
        self.overlay_ax = overlay_ax
        self.tree_ax = tree_ax
        self.live = live
        self.shown = _shown(h, hide)
        self.selected = None
        self._pinned = False
        self._graph = graph
        self._overlay = {"hide": hide, **(overlay or {})}
        self.section = None
        self._present = np.ones(h.n_nodes, dtype=bool)
        if graph is None:
            self._set_view(view if view is not None else _Section(
                h, None, through=_deepest_sample(h, self.shown)))
        self._xy = None if graph is None else _graph_positions(graph, pos, h.n_samples)
        if self._xy is not None:
            edges = np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
            edges = edges[(edges < h.n_samples).all(axis=1)]
            lengths = np.linalg.norm(self._xy[edges[:, 0]] - self._xy[edges[:, 1]], axis=1)
            self._reach = 0.5 * float(np.median(lengths)) if lengths.size else np.inf

        # The innermost drawn basin containing each node: itself if drawn, else
        # the nearest drawn ancestor (the root when there is none).
        drawn = self.shown & ~h.is_root & np.isfinite(h.death)
        nearest = np.full(h.n_nodes, h.root)
        for level in h._levels[1:]:
            nodes = np.arange(level.start, level.stop)
            nearest[level] = np.where(drawn[level], nodes, nearest[h.parent[level]])
        self._nearest = nearest
        self._column = _merge_tree_layout(h, self.shown)
        start, stop = h._intervals
        self._start, self._stop = start, stop
        in_order = np.zeros(h.n_nodes + 1)
        in_order[start + 1] = self.shown
        self._shown_before = np.cumsum(in_order)

        self._collect()
        self._info = figure.text(0.01, 0.01, "", fontsize=9, ha="left", va="bottom",
                                 family="monospace")
        self._connections = []
        if live:
            canvas = figure.canvas
            self._connections = [
                canvas.mpl_connect("motion_notify_event", self._on_move),
                canvas.mpl_connect("button_press_event", self._on_click),
                canvas.mpl_connect("figure_leave_event", self._on_leave),
                canvas.mpl_connect("scroll_event", self._on_scroll),
            ]

    def _collect(self):
        """Index the artists of both views by the nodes they draw."""
        # Artists of one node (gid "basin-<v>-<part>"), and collections whose
        # elements name their nodes by URL ("#basin-<v>-<part>").
        self._artists: dict[int, list] = {}
        self._collections = []
        for ax in (self.overlay_ax, self.tree_ax):
            for artist in ax.findobj():
                match = _GID.fullmatch(artist.get_gid() or "")
                if match:
                    node, part = int(match[1]), match[2]
                    width = artist.get_linewidth() if part in _EMPHASISED else None
                    self._artists.setdefault(node, []).append(
                        (artist, part, artist.get_alpha(), width))
                    continue
                urls = artist.get_urls() if hasattr(artist, "get_urls") else None
                matches = [_URL.fullmatch(url or "") for url in urls or ()]
                if matches and all(matches):
                    nodes = np.array([int(m[1]) for m in matches])
                    part = matches[0][2]
                    size = (nodes.size, 4)
                    self._collections.append((
                        artist, nodes, part,
                        np.broadcast_to(artist.get_edgecolor(), size).copy(),
                        np.broadcast_to(artist.get_facecolor(), size).copy()
                        if len(artist.get_facecolor()) else None,
                        np.broadcast_to(artist.get_linewidth(), nodes.shape).copy(),
                    ))

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------

    def _set_view(self, view):
        self._view = view
        self.section = view.index
        self._present = _present(self.hierarchy, view.atoms)

    def set_section(self, section=None, *, through=None):
        """Show another section of the array, keeping the selection.

        ``section`` is as for :func:`~topapprox.plotting.plot_basin_hierarchy`
        and must leave as many axes as the current one. Alternatively,
        ``through`` names a node: the current section's fixed axes then move
        through the sample where that basin is born. Returns ``self``.
        """
        h = self.hierarchy
        if self._graph is not None:
            raise ValueError("A graph has no sections.")
        if (section is None) == (through is None):
            raise TypeError("Give either section or through.")
        if through is not None:
            section = self._through(int(through))
        view = _Section(h, section)
        if len(view.shape) != len(self._view.shape):
            raise ValueError(f"The section must leave {len(self._view.shape)} axes, as before.")
        selected, pinned = self.selected, self._pinned
        self.select(None)
        self.overlay_ax.clear()
        plot_basin_hierarchy(h, ax=self.overlay_ax, section=view.index, **self._overlay)
        if len(view.shape) == 1:
            _share_values(self.overlay_ax, self.tree_ax)
        self._set_view(view)
        self._collect()
        if selected is not None:
            self.select(selected, pin=pinned)
        elif self.figure.canvas is not None:
            self.figure.canvas.draw_idle()
        return self

    def _through(self, node):
        """The current section moved through the birth of ``node``."""
        h = self.hierarchy
        sample = int(h.node_ids[node])
        if not 0 <= sample < h.n_samples:
            raise ValueError(f"Node {node} is not born at a sample.")
        point = np.unravel_index(sample, self._view.grid_shape)
        return tuple(int(c) if isinstance(item, int) else item
                     for c, item in zip(point, self.section))

    def step(self, delta: int = 1):
        """Move the section by ``delta`` along its first fixed axis. Returns ``self``."""
        if self._graph is not None:
            raise ValueError("A graph has no sections.")
        index = list(self.section)
        for axis, (item, n) in enumerate(zip(index, self._view.grid_shape)):
            if isinstance(item, int) and n > 1:
                index[axis] = int(np.clip(item + delta, 0, n - 1))
                if index[axis] != item:
                    self.set_section(tuple(index))
                break
        return self

    def __repr__(self):
        mode = "live" if self.live else "html"
        return f"BasinExplorer({self.hierarchy!r}, shown={int(self.shown.sum())}, mode={mode!r})"

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _relation(self, node, other):
        if node is None:
            return None
        if other == node:
            return "focus"
        start, stop = self._start, self._stop
        if start[node] <= start[other] < stop[node]:
            return "inside"
        if start[other] <= start[node] < stop[other]:
            return "around"
        return "other"

    def select(self, node=None, *, pin: bool = False):
        """Highlight ``node`` (a compact node index) in both views; None clears.

        The node's region, outline and bar are emphasised, the basins nested
        in it keep their look, its ancestors are dimmed and every other basin
        fades. With ``pin`` the selection stays while the mouse moves. Works on
        static figures too, before ``savefig``. Returns ``self``.
        """
        h = self.hierarchy
        if node is not None:
            node = int(node)
            if not (0 <= node < h.n_nodes and self.shown[node]):
                raise ValueError(f"Node {node} is not drawn.")
        self.selected = node
        self._pinned = pin and node is not None
        start, stop = self._start, self._stop
        for artist, nodes, part, edge, face, width in self._collections:
            if node is None:
                factor = np.ones(nodes.size)
                focus = np.zeros(nodes.size, dtype=bool)
            else:
                focus = nodes == node
                inside = (start[node] <= start[nodes]) & (start[nodes] < stop[node])
                around = (start[nodes] <= start[node]) & (start[node] < stop[nodes])
                factor = np.where(inside, 1.0, np.where(around, _CONTEXT, _FADED))
            faded = edge.copy()
            faded[:, 3] *= factor
            artist.set_edgecolor(faded)
            if face is not None:
                faded = face.copy()
                faded[:, 3] *= factor
                artist.set_facecolor(faded)
            if part in _EMPHASISED:
                artist.set_linewidth(np.where(focus, 1.6 * width, width))
        for other, artists in self._artists.items():
            relation = self._relation(node, other)
            for artist, part, alpha, width in artists:
                opaque = 1.0 if alpha is None else alpha
                if relation is None or relation == "inside":
                    artist.set_alpha(alpha)
                elif relation == "focus":
                    artist.set_alpha(max(_FOCUS_FILL, opaque) if part == "fill" else alpha)
                else:
                    artist.set_alpha(opaque * (_CONTEXT if relation == "around" else _FADED))
                if width is not None:
                    artist.set_linewidth(np.asarray(width) * 1.6 if relation == "focus" else width)
        self._info.set_text("" if node is None else self.describe(node))
        if self.figure.canvas is not None:
            self.figure.canvas.draw_idle()
        return self

    def clear(self):
        """Remove the highlight. Returns ``self``."""
        return self.select(None)

    def describe(self, node: int) -> str:
        """A few lines about ``node``: values in signal units, area, nesting."""
        h = self.hierarchy
        birth = _signal_levels(h, h.birth)[node]
        death = _signal_levels(h, h.death)[node]
        inside = int(self._stop[node] - self._start[node] - 1)
        shown = int(self._shown_before[self._stop[node]] - self._shown_before[self._start[node]]) - 1
        head = "root" if h.is_root[node] else f"basin {node}"
        lines = [f"{head}  (depth {int(h.depth[node])}"
                 + ("" if h.is_root[node] else f", parent {int(h.parent[node])}") + ")"]
        lines.append(f"birth {birth:.4g}   death {death:.4g}   persistence "
                     + (f"{h.persistence[node]:.4g}" if np.isfinite(h.persistence[node])
                        else "inf (essential)"))
        nested = f"{shown} nested basin{'s' * (shown != 1)} shown"
        if inside > shown:
            nested += f", {inside - shown} hidden"
        lines.append(f"area {int(h.area[node])}   {nested}")
        if self._graph is None and len(self._view.grid_shape) > 2:
            sample = int(h.node_ids[node])
            where = ("" if not 0 <= sample < h.n_samples else "born at "
                     + str(tuple(int(c) for c in np.unravel_index(sample, self._view.grid_shape))))
            if not self._present[node]:
                where += ("; " if where else "") + "misses this section"
            if where:
                lines.append(where)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Pointing
    # ------------------------------------------------------------------

    def node_at(self, ax, x, y):
        """The drawn basin under the data point ``(x, y)`` of ``ax``, or None.

        On the overlay this is the innermost drawn basin whose region contains
        the point: the pixel under it, the nearest vertex of a graph, or the
        lake (island, if dual) of a 1-D signal. On the tree it is the bar at
        that column, within a small margin of its ends.
        """
        if x is None or y is None:
            return None
        h = self.hierarchy
        if ax is self.tree_ax:
            column = int(round(x))
            match = np.flatnonzero(self._column == column)
            if match.size == 0:
                return None
            node = int(match[0])
            ends = _signal_levels(h, np.array([h.birth[node], h.death[node]]))
            low, high = ax.get_ylim()
            ends = np.clip(ends, min(low, high), max(low, high))
            margin = 0.03 * abs(high - low)
            return node if ends.min() - margin <= y <= ends.max() + margin else None
        if ax is not self.overlay_ax:
            return None
        if self._xy is not None:
            distance = np.hypot(self._xy[:, 0] - x, self._xy[:, 1] - y)
            vertex = int(np.argmin(distance))
            if distance[vertex] > self._reach:
                return None
            node = self._nearest[h.atom_id.ravel()[vertex]]
        elif len(self._view.shape) == 2:
            rows, cols = self._view.shape
            row, col = int(round(y)), int(round(x))
            if not (0 <= row < rows and 0 <= col < cols):
                return None
            node = self._nearest[self._view.atoms[row, col]]
        else:
            atoms = self._view.atoms.ravel()
            signal = self._view.signal.ravel()
            i = int(round(x))
            if not 0 <= i < signal.size:
                return None
            # Above the curve inside a lake (below it inside an island, if dual).
            sign = -1.0 if h.dual else 1.0
            if sign * (y - signal[i]) < 0:
                return None
            levels = _signal_levels(h, h.death)
            node = self._nearest[atoms[i]]
            while node != h.root and sign * (y - levels[node]) > 0:
                node = self._nearest[h.parent[node]]
        return None if node == h.root else int(node)

    def _on_move(self, event):
        if self._pinned:
            return
        node = self.node_at(event.inaxes, event.xdata, event.ydata)
        if node != self.selected:
            self.select(node)

    def _on_click(self, event):
        node = self.node_at(event.inaxes, event.xdata, event.ydata)
        if node is None or (self._pinned and node == self.selected):
            self.select(node)
            return
        if self._graph is None and not self._present[node]:
            h = self.hierarchy
            if 0 <= h.node_ids[node] < h.n_samples:
                self.set_section(through=node)
        self.select(node, pin=True)

    def _on_scroll(self, event):
        if event.inaxes is self.overlay_ax and self._graph is None:
            self.step(1 if event.button == "up" else -1)

    def _on_leave(self, event):
        if not self._pinned and self.selected is not None:
            self.select(None)

    def disconnect(self):
        """Stop reacting to mouse events (live mode)."""
        for connection in self._connections:
            self.figure.canvas.mpl_disconnect(connection)
        self._connections = []

    # ------------------------------------------------------------------
    # HTML
    # ------------------------------------------------------------------

    def to_html(self) -> str:
        """A self-contained HTML fragment: the figure as SVG, linked by a script.

        The current selection, if any, starts pinned.
        """
        h = self.hierarchy
        selected, pinned = self.selected, self._pinned
        if selected is not None:
            self.select(None)
        buffer = io.StringIO()
        try:
            self.figure.savefig(buffer, format="svg", bbox_inches="tight")
        finally:
            if selected is not None:
                self.select(selected, pin=pinned)
        svg = buffer.getvalue()
        svg = svg[svg.index("<svg"):]
        width = re.search(r'<svg[^>]*?\swidth="([\d.]+)pt"', svg)
        max_width = int(float(width.group(1)) * 4 / 3) if width else 1200
        svg = re.sub(r'(<svg[^>]*?)\swidth="[^"]*"\s+height="[^"]*"', r'\1 width="100%"', svg,
                     count=1)
        svg = _SVG_GID.sub(r'data-basin="\1" data-part="\2"', svg)
        # Elements of collections come wrapped in links named by their URLs.
        svg = _SVG_URL.sub(r'<g data-basin="\1" data-part="\2">', svg).replace("</a>", "</g>")
        data = {
            "start": self._start.tolist(),
            "stop": self._stop.tolist(),
            "info": [self.describe(v) if self.shown[v] else "" for v in range(h.n_nodes)],
            "pinned": selected,
        }
        payload = json.dumps(data).replace("</", "<\\/")
        uid = "tb" + uuid.uuid4().hex[:12]
        return (_HTML.replace("__UID__", uid).replace("__WIDTH__", str(max_width))
                .replace("__SVG__", svg).replace("__DATA__", payload))

    def _repr_html_(self):
        return None if self.live else self.to_html()

    def save_html(self, path, *, title: str = "Basin hierarchy"):
        """Write a standalone HTML page with the linked views."""
        from html import escape

        page = (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                f"<title>{escape(title)}</title>\n</head>\n<body>\n{self.to_html()}\n</body>\n"
                f"</html>\n")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(page)


_HTML = """<div id="__UID__" class="tb-explorer" style="position:relative;max-width:__WIDTH__px">
<style>
#__UID__ [data-basin]{transition:opacity .12s}
#__UID__.tb-active [data-rel="other"]{opacity:.12}
#__UID__.tb-active [data-rel="around"]{opacity:.45}
#__UID__.tb-active [data-rel="focus"]{filter:drop-shadow(0 0 1.5px rgba(0,0,0,.6))}
#__UID__.tb-active [data-rel="focus"][data-part="fill"] path{fill-opacity:.5 !important}
#__UID__ .tb-hit{stroke:transparent !important;fill:none !important;stroke-width:9px !important;pointer-events:stroke}
#__UID__ .tb-tip{position:absolute;display:none;pointer-events:none;z-index:10;white-space:pre;
 font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:rgba(255,255,255,.95);
 border:1px solid #aaa;border-radius:4px;padding:4px 8px;box-shadow:0 1px 4px rgba(0,0,0,.2)}
#__UID__ .tb-hint{font:11px sans-serif;color:#666;margin:2px 0 0 4px}
</style>
__SVG__
<div class="tb-tip"></div>
<div class="tb-hint">Point at a basin or a bar to highlight it in both views; click to pin it, click again to release.</div>
<script>
(function () {
  var root = document.getElementById("__UID__");
  var data = __DATA__;
  var tip = root.querySelector(".tb-tip");
  var groups = Array.prototype.slice.call(root.querySelectorAll("[data-basin]"));
  groups.forEach(function (g) {
    var part = g.getAttribute("data-part");
    if (part !== "bar" && part !== "outline" && part !== "join") return;
    Array.prototype.slice.call(g.querySelectorAll("path, use")).forEach(function (p) {
      var hit = p.cloneNode(false);
      hit.removeAttribute("style");
      hit.setAttribute("class", "tb-hit");
      p.parentNode.insertBefore(hit, p.nextSibling);
    });
  });
  var pinned = null, current = null;
  function relation(v, u) {
    if (u === v) return "focus";
    var s = data.start, t = data.stop;
    if (s[v] <= s[u] && s[u] < t[v]) return "inside";
    if (s[u] <= s[v] && s[v] < t[u]) return "around";
    return "other";
  }
  function show(v) {
    current = v;
    root.classList.toggle("tb-active", v !== null);
    groups.forEach(function (g) {
      if (v === null) g.removeAttribute("data-rel");
      else g.setAttribute("data-rel", relation(v, +g.getAttribute("data-basin")));
    });
    if (v === null) { tip.style.display = "none"; }
    else { tip.textContent = data.info[v]; tip.style.display = "block"; }
  }
  function place(event) {
    var box = root.getBoundingClientRect();
    var x = event.clientX - box.left + 14, y = event.clientY - box.top + 14;
    if (x + tip.offsetWidth > box.width) x = Math.max(0, x - tip.offsetWidth - 28);
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function nodeOf(event) {
    var g = event.target.closest ? event.target.closest("[data-basin]") : null;
    return g && root.contains(g) ? +g.getAttribute("data-basin") : null;
  }
  root.addEventListener("mousemove", function (event) {
    if (pinned === null) { var v = nodeOf(event); if (v !== current) show(v); }
    if (current !== null) place(event);
  });
  root.addEventListener("mouseleave", function () { if (pinned === null) show(null); });
  root.addEventListener("click", function (event) {
    var v = nodeOf(event);
    pinned = (v === null || v === pinned) ? null : v;
    show(v === null ? null : v);
    if (current !== null) place(event);
  });
  if (data.pinned !== null) {
    pinned = data.pinned; show(pinned);
    tip.style.left = "8px"; tip.style.top = "8px";
  }
})();
</script>
</div>"""

"""Glue between the browser demo and topapprox.

The page runs this module in Pyodide, next to the pure-Python package, so every
number it shows comes from the library itself. Arrays cross into JavaScript
flattened and contiguous (1-D NumPy arrays become typed arrays); shapes travel
separately. The functions take plain numbers, strings and dicts, so the page
needs no knowledge of Python objects.
"""

from __future__ import annotations

import numpy as np

import topapprox as ta
from topapprox.criteria import area, persistence
from topapprox.plotting import _merge_tree_layout, _shown

SIDES = ("minima", "maxima")


# ---------------------------------------------------------------- sample data


def _smooth_noise(shape, scale, rng):
    """Gaussian-smoothed white noise (``scale`` in samples), scaled to [-1, 1]."""
    spectrum = np.fft.fftn(rng.standard_normal(shape))
    frequencies = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    spectrum *= np.exp(-2 * (np.pi * scale) ** 2 * sum(f**2 for f in frequencies))
    field = np.real(np.fft.ifftn(spectrum))
    return field / np.abs(field).max()


def _bumps(shape, rng, count, radius, height):
    """Sum of Gaussian bumps of random sign at random places."""
    grid = np.indices(shape, dtype=float) / (max(shape) - 1)
    field = np.zeros(shape)
    for _ in range(count):
        centre = rng.random(len(shape)) * (np.array(shape) - 1) / (max(shape) - 1)
        r = radius * (0.6 + 0.8 * rng.random())
        h = height * (0.4 + 0.6 * rng.random()) * rng.choice([-1.0, 1.0])
        d2 = sum((g - c) ** 2 for g, c in zip(grid, centre))
        field += h * np.exp(-d2 / (2 * r**2))
    return field


def make_sample(kind: str, seed: int = 0) -> dict:
    """A synthetic signal; ``kind`` is one of :data:`SAMPLES`."""
    rng = np.random.default_rng(seed)
    if kind == "waves":
        t = np.linspace(0, 1, 600)
        x = np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 11 * t + 1.0)
        x += 0.25 * _smooth_noise((600,), 3, rng) + 0.08 * rng.standard_normal(600)
    elif kind == "walk":
        x = np.cumsum(rng.standard_normal(600))
    elif kind == "spectrum":
        t = np.linspace(0, 1, 800)
        x = 0.03 * rng.standard_normal(800) + 0.05 * _smooth_noise((800,), 4, rng)
        for position, height, width in [
            (0.15, 1.0, 0.006),
            (0.32, 0.45, 0.008),
            (0.5, 0.8, 0.005),
            (0.62, 0.2, 0.006),
            (0.71, 0.35, 0.007),
            (0.86, 0.12, 0.005),
        ]:
            x += height * np.exp(-((t - position) ** 2) / (2 * width**2))
        x = -x  # lines as minima
    elif kind == "terrain":
        x = _smooth_noise((160, 160), 7, rng) + 0.35 * _smooth_noise((160, 160), 2.5, rng)
        x += 0.06 * rng.standard_normal((160, 160))
    elif kind == "craters":
        x = _bumps((160, 160), rng, 14, 0.06, 1.0) + 0.12 * _smooth_noise((160, 160), 1.5, rng)
    elif kind == "noise":
        x = rng.random((128, 128))
    elif kind == "volume":
        n = 40
        grid = np.indices((n, n, n)) / (n - 1)

        def blob(centre, radius, height):
            d2 = sum((g - c) ** 2 for g, c in zip(grid, centre))
            return height * np.exp(-d2 / (2 * radius**2))

        x = (
            blob((0.35, 0.40, 0.45), 0.16, -0.30)
            + blob((0.28, 0.32, 0.40), 0.05, -0.30)
            + blob((0.42, 0.50, 0.52), 0.05, -0.22)
            + blob((0.75, 0.70, 0.30), 0.07, -0.70)
            + blob((0.70, 0.30, 0.70), 0.07, 0.45)
            + blob((0.25, 0.75, 0.75), 0.06, 0.40)
        )
        x = x + 0.04 * _smooth_noise((n, n, n), 1.5, rng) + 0.01 * rng.standard_normal((n, n, n))
    else:
        raise ValueError(f"Unknown sample {kind!r}.")
    return {"values": x.ravel(), "shape": list(x.shape)}


SAMPLES = ("waves", "walk", "spectrum", "terrain", "craters", "noise", "volume")


# ---------------------------------------------------------------- criteria


def criterion(spec: dict):
    """Build a criterion from the page's controls.

    ``spec["kind"]`` is ``persistence`` (``persistence < eps``), ``area``
    (``area < size``), ``and`` / ``or`` of the two, or ``rank`` (keep the
    ``keep`` most persistent basins).
    """
    kind = spec["kind"]
    eps, size = float(spec.get("eps", 0.0)), float(spec.get("size", 0.0))
    if kind == "persistence":
        return persistence < eps
    if kind == "area":
        return area < size
    if kind == "and":
        return (persistence < eps) & (area < size)
    if kind == "or":
        return (persistence < eps) | (area < size)
    if kind == "rank":
        return persistence.rank() > int(spec.get("keep", 0))
    raise ValueError(f"Unknown criterion {kind!r}.")


# ---------------------------------------------------------------- the session


class Demo:
    """One signal and its two merge trees, built once and reused."""

    def __init__(self):
        self.signal = None
        self._fronts = {}

    def load(self, values, shape, normalise: bool = True) -> dict:
        if hasattr(values, "to_py"):  # a JavaScript typed array
            values = values.to_py()
        x = np.asarray(values, dtype=float).reshape([int(n) for n in shape])
        if normalise:
            low, high = float(x.min()), float(x.max())
            x = (x - low) / (high - low) if high > low else np.zeros_like(x)
        self.signal = x
        self._fronts = {}
        return {"values": x.ravel(), "shape": list(x.shape)}

    def sample(self, kind: str, seed: int = 0) -> dict:
        data = make_sample(kind, seed)
        return self.load(data["values"], data["shape"])

    def front(self, side: str) -> ta.ImageFilter:
        if side not in self._fronts:
            self._fronts[side] = ta.ImageFilter(self.signal, dual=side == "maxima", method="auto")
        return self._fronts[side]

    # ------------------------------------------------------------ filtering

    def filter(self, spec: dict, side: str = "both", rule: str = "min") -> dict:
        """Filter one side or both (minima first), as ``ta.filter`` does.

        Returns the result, what it removed, and for each step the diagram of
        the signal it filtered with the basins it removed marked.
        """
        c = criterion(spec)
        steps = SIDES if side == "both" else (side,)
        current = self.signal
        out = {"steps": []}
        for step in steps:
            front = (
                self.front(step)
                if current is self.signal
                else ta.ImageFilter(current, dual=step == "maxima")
            )
            rows = front.diagram()
            # The dual diagram reads its pairs backwards: the basin is column 3.
            basin = rows[:, 3 if front.dual else 2].astype(np.int64)
            removed = front.tree.removed_basins(c, rule=rule)[basin]
            out["steps"].append(
                {
                    "side": step,
                    "birth": rows[:, 0].copy(),
                    "death": rows[:, 1].copy(),
                    "removed": removed.astype(np.uint8),
                }
            )
            current = front.filter(c, rule=rule)
        change = current - self.signal
        removed_pers = np.concatenate(
            [(s["death"] - s["birth"])[s["removed"].astype(bool)] for s in out["steps"]]
            + [np.zeros(0)]
        )
        out.update(
            filtered=current.ravel(),
            removed=(self.signal - current).ravel(),
            sup=float(np.abs(change).max()),
            bound=float(removed_pers.max()) if removed_pers.size else 0.0,
            n_removed=int(removed_pers.size),
            n_pairs=int(sum(s["birth"].size for s in out["steps"])),
        )
        return out

    def bands(self, low: float, high: float, side: str = "minima") -> dict:
        """``bands([low, high])`` of one side, and which band each pair is in."""
        front = self.front(side)
        parts = front.bands([low, high])
        rows = front.diagram()
        lifetime = rows[:, 1] - rows[:, 0]
        band = np.where(lifetime < low, 0, np.where(lifetime < high, 1, 2)).astype(np.uint8)
        return {
            "parts": [p.ravel() for p in parts],
            "birth": rows[:, 0].copy(),
            "death": rows[:, 1].copy(),
            "band": band,
            "max_abs": [float(np.abs(p).max()) for p in parts],
            "residual": float(np.abs(parts.sum(axis=0) - self.signal).max()),
        }

    # ------------------------------------------------------------ hierarchy

    def hierarchy(
        self, eps: float, hide_persistence: float, hide_area: float, side: str = "minima"
    ) -> dict:
        """The basin hierarchy at ``eps``, with what the page needs to draw it.

        Node values are in signal units (the dual tree's are negated back).
        ``start``/``stop`` are Euler intervals: sample ``p`` lies in the region
        of ``v`` when ``start[v] <= start[atom[p]] < stop[v]``. ``shown_as[v]``
        is the deepest shown node on the path from ``v`` to the root.
        """
        front = self.front(side)
        h = front.basin_hierarchy(persistence < eps)
        hide = (persistence < hide_persistence) | (area < hide_area)
        shown = _shown(h, hide)
        column = _merge_tree_layout(h, shown)
        sign = -1.0 if h.dual else 1.0
        start, stop = h._intervals
        shown_as = np.arange(h.n_nodes)
        branch = np.full(h.n_nodes, -1, dtype=np.int64)
        for level in h._levels[1:]:
            parents = h.parent[level]
            shown_as[level] = np.where(
                shown[level], np.arange(level.start, level.stop), shown_as[parents]
            )
            branch[level] = np.where(
                parents == h.root, np.arange(level.start, level.stop), branch[parents]
            )
        # Branches (subtrees of the root's children) ranked by persistence among the shown.
        tops = np.flatnonzero((h.parent == h.root) & ~h.is_root & shown)
        importance = np.where(np.isfinite(h.persistence), h.persistence, np.inf)
        tops = tops[np.argsort(-importance[tops], kind="stable")]
        rank = np.full(h.n_nodes, -1, dtype=np.int64)
        rank[tops] = np.arange(tops.size)
        colour = np.where(branch >= 0, rank[np.maximum(branch, 0)], -1)
        colour[~shown] = -1
        birth_sample = np.where(h.node_ids < h.n_samples, h.node_ids, -1)
        finite = np.isfinite(h.death)
        return {
            "n_nodes": int(h.n_nodes),
            "n_shown": int(shown.sum()),
            "atom": h.atom_id.ravel().astype(np.int32),
            "parent": h.parent.astype(np.int32),
            "birth": sign * h.birth,
            "death": np.where(finite, sign * h.death, np.nan),
            "persistence": np.where(np.isfinite(h.persistence), h.persistence, np.inf),
            "area": h.area.astype(np.float64),
            "depth": h.depth.astype(np.int32),
            "shown": shown.astype(np.uint8),
            "shown_as": shown_as.astype(np.int32),
            "column": np.nan_to_num(column, nan=-1.0),
            "colour": colour.astype(np.int32),
            "start": start.astype(np.int32),
            "stop": stop.astype(np.int32),
            "birth_sample": birth_sample.astype(np.int32),
            "saddle": h.saddle.astype(np.int32),
            "dual": bool(h.dual),
        }


SESSIONS: dict[str, Demo] = {}


def call(session: str, name: str, *args):
    """Entry point for the page: ``call("images", "filter", spec, side, rule)``.

    Each tab of the page has its own session, so each keeps its own signal.
    """
    if session not in SESSIONS:
        SESSIONS[session] = Demo()
    return getattr(SESSIONS[session], name)(*args)


def version() -> dict:
    return {
        "topapprox": ta.__version__,
        "numpy": np.__version__,
        "backend": ta.ImageFilter(np.zeros(3)).method,
    }

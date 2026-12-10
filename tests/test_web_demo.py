"""The Python behind the interactive demo (web/demo.py) agrees with the package."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import topapprox as ta
from topapprox.criteria import persistence

DEMO = Path(__file__).resolve().parents[1] / "web" / "demo.py"
if not DEMO.exists():
    pytest.skip("web/demo.py is not part of this checkout", allow_module_level=True)

spec = importlib.util.spec_from_file_location("topapprox_web_demo", DEMO)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

CRITERIA = [
    {"kind": "persistence", "eps": 0.1},
    {"kind": "area", "size": 12},
    {"kind": "and", "eps": 0.1, "size": 20},
    {"kind": "or", "eps": 0.03, "size": 6},
    {"kind": "rank", "keep": 4},
]


@pytest.mark.parametrize("kind", demo.SAMPLES)
def test_filter_reports_what_it_did(kind):
    session = demo.Demo()
    session.sample(kind, 3)
    x = session.signal
    assert x.min() == 0 and x.max() == 1
    for spec_ in CRITERIA:
        for side in ("minima", "maxima", "both"):
            for rule in ("min", "max"):
                r = session.filter(spec_, side, rule)
                assert r["sup"] <= r["bound"] + 1e-12
                g = r["filtered"].reshape(x.shape)
                order = ("minima", "maxima") if side == "both" else side
                c = demo.criterion(spec_)
                assert np.array_equal(g, ta.filter(x, c, order=order, rule=rule))
                assert np.allclose(r["removed"], (x - g).ravel())
                if side == "both":
                    continue
                # The pairs left unmarked are exactly the pairs of the result.
                step = r["steps"][0]
                kept = ~step["removed"].astype(bool)
                after = ta.ImageFilter(g, dual=side == "maxima").diagram()
                assert np.allclose(
                    np.sort(step["death"][kept] - step["birth"][kept]),
                    np.sort(after[:, 1] - after[:, 0]),
                )


@pytest.mark.parametrize("side", ["minima", "maxima"])
def test_bands_sum_to_the_signal(side):
    session = demo.Demo()
    session.sample("terrain", 4)
    r = session.bands(0.03, 0.15, side)
    assert r["residual"] < 1e-12
    assert r["max_abs"][0] < 0.03 and r["max_abs"][1] < 0.15
    lifetime = r["death"] - r["birth"]
    assert np.all((lifetime < 0.03) == (r["band"] == 0))
    assert np.all((lifetime >= 0.15) == (r["band"] == 2))


@pytest.mark.parametrize("kind", ["terrain", "noise", "volume"])
@pytest.mark.parametrize("side", ["minima", "maxima"])
def test_hierarchy_regions_and_values(kind, side):
    session = demo.Demo()
    session.sample(kind, 5)
    r = session.hierarchy(0.02, 0.05, 10, side)
    h = session.front(side).basin_hierarchy(persistence < 0.02)
    assert r["n_nodes"] == h.n_nodes
    atom, start, stop = r["atom"], r["start"], r["stop"]
    for v in range(0, h.n_nodes, max(1, h.n_nodes // 25)):
        region = (start[v] <= start[atom]) & (start[atom] < stop[v])
        assert np.array_equal(region, h.mask(v).ravel())
    # Node values are in signal units, births at their samples.
    born = r["birth_sample"] >= 0
    assert np.allclose(r["birth"][born], session.signal.ravel()[r["birth_sample"][born]])
    # A shown node's parent is shown, and shown_as points to a shown ancestor.
    shown = r["shown"].astype(bool)
    assert shown[0] and np.all(shown[r["parent"][shown][1:]])
    assert np.all(shown[r["shown_as"]])
    # Shown nodes get distinct columns; hidden ones none.
    columns = r["column"][shown]
    assert np.unique(columns).size == columns.size and np.all(r["column"][~shown] == -1)


def test_sessions_are_separate():
    demo.call("a", "sample", "walk", 0)
    demo.call("b", "sample", "terrain", 0)
    assert demo.SESSIONS["a"].signal.shape == (600,)
    assert demo.SESSIONS["b"].signal.shape == (160, 160)
    assert set(demo.version()) == {"topapprox", "numpy", "backend"}

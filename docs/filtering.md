# Topological filtering with criteria

A topological filter removes some basins of a signal's merge tree and leaves the
rest of the signal's topology untouched. *Which* basins go is described by a
**criterion**; what happens to basins nested inside a removed one by a **rule**.
The low-persistence filter is the special case "remove every basin of
persistence below `epsilon`".

```python
import numpy as np
import topapprox as ta
from topapprox.criteria import persistence, area, volume

image = np.random.rand(256, 256)
f = ta.ImageFilter(image)            # builds the merge tree once

f.filter(0.1)                        # low-persistence filter: persistence < 0.1
f.filter(persistence < 0.1)          # the same, spelled out
f.filter(area < 20)                  # basins of fewer than 20 pixels
f.filter(volume < 1.5)               # basins that little water fills
f.filter((persistence < 0.1) & (area < 50))   # only shallow *and* small basins
f.filter(persistence.rank() > 10)    # all but the ten most persistent basins

ta.filter(image, area < 20, order="01")       # components, then cycles
```

The notebook [Filtering_with_Criteria.ipynb](../notebook/Filtering_with_Criteria.ipynb)
demonstrates criteria, rules, `split` and `bands` with figures.

## What a filter does

Sweep the signal upwards. A *basin* is born at a local minimum and dies at the
saddle where it merges into an older basin; its persistence is
`death - birth`, and its region, just before it merges, is a subtree of the
merge tree.

Removing a basin fills its region up to its death level. Everything nested in
the basin is filled with it. Filling only raises values, by at most the
persistence of the basin filled, and the region's boundary already sits at or
above the death level, so nothing outside changes connectivity. Hence, for a
single filtering pass:

* the output is at least the input (at most, for dual filters);
* `max |output - input| <= max persistence of the removed basins`, so a
  criterion that only removes basins of persistence below `epsilon` keeps the
  output within `epsilon` of the input in the supremum norm;
* the merge tree of the output is the input's tree with the removed subtrees
  collapsed: every surviving basin keeps its persistence pair exactly.

The vectorised implementation needs one maximum along root paths, whatever the
criterion: the death level of the topmost removed basin above each vertex.

Only basins of finite positive persistence can be removed. The essential basin
(the root), essential basins around the holes of a graph, and vertices that
never start a basin are ignored by every criterion.

## Attributes

Criteria are built from attributes, real numbers attached to every basin.

| Attribute | Value on a basin |
| --- | --- |
| `persistence` | `death - birth` |
| `birth`, `death` | Filtration values of the minimum and of the merging saddle |
| `area` | Number of original samples in the basin just before it merges |
| `volume` | Sum of `death - value` over those samples: what filling adds |
| `depth` | Number of basins strictly containing it, root included |
| `height` | Length of the longest chain of basins nested inside it |
| `integral(values)` | Sum of a per-sample quantity over the basin |

`birth` and `death` are in *filtration coordinates*: for dual filters, those of
the negated signal. `area`, `volume` and `integral` count original samples only,
never the dual point at infinity or the face apexes of a graph's dual.

Attributes support arithmetic with numbers and with each other
(`+ - * / **`, unary `-`, `abs`), so derived quantities need no new code:

```python
from topapprox.criteria import integral

mean_x = integral(x) / area          # mean of another channel over each basin
flatness = area / persistence
f.filter((mean_x < 0.2) & (flatness > 100))
```

`attribute.rank()` numbers the removable basins from `1` for the largest value
(`rank(largest=False)` from the smallest), breaking ties in favour of the basin
nearer the root. `persistence.rank() > k` therefore keeps exactly the `k` most
persistent finite basins.

Any function of the merge tree is an attribute:

```python
from topapprox.criteria import Attribute

log_area = Attribute(lambda tree: np.log(tree.area), "log_area")
```

## Criteria

Comparing an attribute with a number or another attribute gives a criterion,
true on the basins to **remove**. Combine criteria with `&`, `|`, `^` and `~`.
Mind Python's precedence and parenthesise comparisons:
`(persistence < 0.1) & (area < 50)`. Chained comparisons such as
`0.1 < persistence < 0.5`, and `and`/`or`/`not`, raise a `TypeError` rather than
silently dropping one side; write `persistence.between(0.1, 0.5)` or combine
with `&`.

Anything that maps a `MergeTree` to one boolean per tree vertex is a criterion
too, e.g. `f.filter(lambda tree: tree.area < 4)`; wrap it in
`ta.Criterion(func, name)` to give it a readable `repr`. A number `epsilon` is
short for `persistence < epsilon`.

## Rules

Persistence, area and volume never increase from a basin to the basins inside
it, so "remove if below a threshold" never asks to remove a basin while keeping
its parent. Such criteria are *increasing*. Others are not: `area > 100` selects
large basins, which may contain small ones the criterion would keep. The `rule`
argument resolves the conflict, following Salembier, Oliveras and Garrido
(1998):

`rule="min"` (default)
: A basin is removed when the criterion selects it or any basin containing it.
  Along each path from the root the topmost selected basin is filled. The
  result keeps exactly the basins whose ancestors all pass the criterion.

`rule="max"`
: A selected basin is removed only when the criterion selects every basin
  inside it as well. No basin the criterion would keep is ever filled.

Both rules agree on increasing criteria: `a < t` (or `a <= t`) for `a` among
`persistence`, `area`, `volume`, `death` and `height`; `birth > t`,
`depth > t` and `persistence.rank() > k`; and `&` and `|` combinations of
these.

```python
f.filter(area > 100)                 # large basins go, with whatever they contain
f.filter(area > 100, rule="max")     # large basins go only if nothing inside stays
```

`tree.removed_basins(criterion, rule=...)` returns the removed basins as a
boolean mask over tree vertices, for inspection.

## Where criteria are accepted

Every operation that used to take a persistence threshold takes a criterion and
a rule:

| Operation | Result |
| --- | --- |
| `f.filter(criterion, rule="min")` | Filtered signal |
| `f.basin_map(criterion)`, `f.basin_labels(criterion)` | Surviving basin of each sample |
| `f.basin_hierarchy(criterion)` | `BasinHierarchy` of the surviving basins |
| `h.with_criterion(criterion)` | Same hierarchy, requeried on the original tree |
| `h.path_features([c1, c2, ...])` | Spatial features across several criteria |
| `ta.plot_basin_image(f, criterion)`, `ta.plot_basin_graph(f, criterion)` | Plots |
| `f.split(criterion)` | `(kept, removed)`, adding up to the signal |
| `f.bands([c1, c2, ...])`, `ta.bands(signal, [c1, ...])` | Features removed by successive criteria |
| `f.tree.filter(criterion)`, `f.tree.removed_basins(criterion)` | Per tree vertex |
| `ta.filter(signal, criterion, order="01")` | One-shot filtering |

In the one-shot function, `criterion` can be a mapping `{0: c0, 1: c1}` or a
pair `(c0, c1)`, one criterion per degree. Each step of `order` builds the merge
tree of the previous step's output, so the guarantees above hold per step; the
second step may change the diagram of the first degree.

`from topapprox import *` leaves out `filter`, which would shadow Python's
built-in; call it as `ta.filter`.

## Kept and removed parts, and persistence bands

A filter discards what it removes. `split` keeps it:

```python
kept, removed = f.split(0.1)           # kept = f.filter(0.1), removed = image - kept
low, mid, high = f.bands([0.05, 0.2])  # persistence < 0.05, in [0.05, 0.2), >= 0.2
assert np.allclose(low + mid + high, image)
```

`removed` is zero outside the filled basins and equals `signal - death` on
each of them: the removed basins hang as wells from level `0` (`removed <= 0`;
`>= 0`, as peaks, for dual filters). For any criterion and rule:

* `kept + removed` is the signal (up to rounding);
* the persistence pairs of `kept` are those of the surviving basins;
* the persistence pairs of `removed` have exactly the persistence values of the
  removed basins. Each is translated so that the topmost removed basin
  containing it dies at `0`; in a primal filtration the deepest of them becomes
  the essential class of `removed`;
* `|removed|` stays below the largest persistence removed.

`bands([c1, ..., ck])` applies this to a chain of criteria, each removing
everything the previous one removes (as increasing persistence thresholds do;
other chains are rejected). Band `0` is `signal - filter(c1)`, band `i` is
`filter(ci) - filter(c(i+1))`, and the last band is `filter(ck)`. They add up
to the signal, and each carries exactly the persistence values of its own
basins. For thresholds `a < b`, `low` holds the features of persistence below
`a`, `mid` those in `[a, b)`, `high` those of at least `b` and the essential
ones, with `|low| < a`, `|mid| < b` and `|signal - high| < b`. A decomposition
concerns one degree; `dual=True` in `ta.bands` decomposes cycles (maxima).

*Why.* Let `v` run over the topmost removed basins, with regions `R(v)`.
`removed` is `0` off these regions and `signal - death(v)` on `R(v)`. Two such
regions are never adjacent: if `w` in `R(v)` and `u` in `R(v')` were
neighbours, then in the sweep order `s(v) <= u < s(v') <= w < s(v)`, `s` being
the merging saddle. So below level `0` the sublevel sets of `removed` are
disjoint translates of the sublevel sets of the signal inside the regions,
which carry the nested pairs with unchanged persistence, and at `0` everything
merges. Bands follow because the removal sets are nested and the tree of
`filter(ci)` is the original tree with the subtrees removed by `ci` collapsed.
The test suite checks all of this on images, volumes and graphs, both
polarities, including plateaus.

### Removing large or middle-sized features

`f.filter(persistence >= b)` and `f.filter(persistence.between(a, b))` are
valid criteria but not increasing: a selected basin contains basins of smaller
persistence. Under `rule="min"` those are filled along with it, so small
features nested in large ones are lost too; under `rule="max"` the selected
basins that contain them are kept instead. Either way the general guarantees
hold (surviving pairs exact, change bounded by the largest persistence
removed), but the removed set is not the band.

No method can remove large features within a small change: if `g` has no
finite pair of persistence `>= b`, the stability theorem gives
`max |signal - g| >= d_B(dgm signal, dgm g) >= (P - b) / 2`, `P` being the
largest finite persistence of the signal. To isolate the small or middle
features, use the decomposition instead: `f.split(b)[1]` (equivalently
`f.bands([b])[0]`) carries exactly the features of persistence below `b`, and
`f.bands([a, b])[1]` exactly those in `[a, b)`.

## Recipes

| Goal | Criterion |
| --- | --- |
| Low-persistence filter | `epsilon`, or `persistence < epsilon` |
| Former `size_range=(low, high)` | `(persistence < epsilon) & area.between(low, high)` |
| Area opening (remove small basins) | `area < a` |
| Volume opening | `volume < v` |
| Keep the `k` deepest basins | `persistence.rank() > k` |
| Shallow or tiny | `(persistence < epsilon) \| (area < a)` |
| Deep basins starting above a level | `birth > level` (filtration coordinates) |
| Weighted area (non-uniform pixels) | `integral(pixel_area) < a` |

| Goal | Call |
| --- | --- |
| The noise a low-persistence filter takes away | `f.split(epsilon)[1]` |
| Only the features of persistence below `b` | `f.split(b)[1]` |
| Only the features of persistence in `[a, b)` | `f.bands([a, b])[1]` |
| A multiscale decomposition | `f.bands([t1, t2, t3])`, summing to the signal |

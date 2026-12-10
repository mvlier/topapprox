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

ta.filter(image, area < 20)                   # minima, then maxima
```

The notebook [Filtering_with_Criteria.ipynb](../notebook/Filtering_with_Criteria.ipynb)
demonstrates criteria, rules, `split` and `bands` with figures, and
[Volumes_and_Higher_Dimensions.ipynb](../notebook/Volumes_and_Higher_Dimensions.ipynb)
volumes, four-dimensional arrays and tetrahedral meshes.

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

## Minima, maxima and dimensions

A signal has two kinds of basins. Its *minima* are the components of sub-level
sets, which carry `H0`. Its *maxima* are the components of super-level sets
that stay away from the boundary of the domain; a filter for the maxima cuts
them down instead of filling them up. The maxima are the minima of `-signal` on
the *dual* filtration, which is what `dual=True` selects:

| Domain | `dual=False`: minima | `dual=True`: maxima |
| --- | --- | --- |
| `d`-dimensional array | `H0`, `2d` axis neighbours | `H_{d-1}`, all `3^d - 1` neighbours, boundary attached to a point at infinity |
| graph with faces | `H0` of the 1-skeleton | `H1`, through one apex per face and hole |
| `d`-dimensional cell complex | `H0` of the 1-skeleton | `H_{d-1}`, through one apex per cell (none for simplices) and per boundary component |

By Alexander duality a bounded component of a super-level set is a hole of
the sub-level set: a cycle of an image, a cavity of a volume, in general a
class of the top degree `H_{d-1}`. Both diagrams agree with cubical persistent
homology (vertex-valued cubes), tested against CubicalRipser up to four
dimensions and against GUDHI in five. In one dimension the maxima give `H0`
again, read off from the other side.

A volumetric mesh is a `CellComplex`: top cells (tetrahedra, hexahedra, ...)
with a signal on their vertices. `CellComplex.from_simplices(simplices,
signal)` takes the edges of the simplices as the 1-skeleton and finds the
boundary components itself, from the facets lying on one simplex only; other
cells need `edges` and `boundary` given. Every vertex must lie on a cell:
drop the unused points of a mesh (inside a hole, say) and renumber the cells
before building the complex. Each boundary component (the outer
surface, and the surface around each hole of the domain) joins a vertex at
`+inf` in the dual filtration, so maxima touching it are never enclosed, and a
cavity of the domain itself is an essential class that no criterion removes.
`GraphFilter`, `ta.filter`, `ta.bands` and `ta.persistence_diagram` take a
`CellComplex` wherever they take a `GraphWithFaces`. The lower-star diagrams of
a tetrahedral mesh agree with GUDHI's, and a grid given as a complex of cubes
gives the same trees as `ImageFilter`.

`ImageFilter` takes arrays with any number of axes. The minima cost `2d`
neighbour visits per sample and the maxima `3^d - 1`, which is 80 in four
dimensions and 242 in five; the C++ and numba kernels sweep the grid without
listing edges, while the Python reference lists them all and is meant for small
grids only.

**The middle degrees are out of reach.** For `d >= 3` the classes of
`H1, ..., H_{d-2}` (tunnels of a volume, for instance) do not form a tree under
inclusion, and no filter here selects or removes them. They are not protected
either: filtering the minima and maxima changes them by at most the sup-norm
change, by the stability theorem, and in practice hardly at all. On noisy
`30^3` volumes, filtering `H0` and `H2` at levels `0.003` and `0.01` moved the
`H1` diagram by at most `0.0004` in bottleneck distance, and left all but at
most one of its pairs of persistence below `epsilon` in place.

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
| `ta.filter(signal, criterion, order=("minima", "maxima"))` | One-shot filtering |

The one-shot function fills the minima and then cuts down the maxima of the
result; `order="maxima"` does the maxima only, `("maxima", "minima")` swaps the
steps. `criterion` can be a mapping `{"minima": c0, "maxima": c1}` or a pair
`(c0, c1)`, one criterion per side. Each step builds the merge tree of the
previous step's output, so the guarantees above hold per step; the second step
may change the diagram of the first.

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

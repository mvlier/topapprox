# Nested basin features

`BasinHierarchy` preserves the relation between a merge tree and the original
samples. `BasinVectorizer` turns that hierarchy into fixed-length NumPy arrays.
The executed [demo notebook](../notebook/Basin_Features_Demo.ipynb) compares
global and spatial descriptors on controlled synthetic images and handwritten
digits. Its data generation and model code are in
[`examples/basin_features_demo.py`](../examples/basin_features_demo.py).

## Region representation and IDs

```python
import numpy as np
import topapprox as ta

f = ta.ImageFilter(image)
h = f.basin_hierarchy(0.1)          # or any criterion, e.g. ta.criteria.area < 20
compact_labels = h.labels()
original_labels = f.basin_labels(0.1)
assert (h.node_ids[compact_labels] == original_labels).all()
```

`h.parent`, `h.node_ids`, and node feature rows share compact indices. Root 0
is its own parent; every other parent precedes its children. `h.node_ids` gives
the corresponding vertices of the original merge tree. Neither kind of ID is
a correspondence between independently computed images. Equal birth values
can belong to different basins; `basin_map()` remains a display of birth values,
whereas `basin_labels()` returns integer IDs without dual sign changes.

`h.atom_id` assigns each original sample to the deepest retained basin. For a
node `v`, `h.mask(v, support="subtree")` includes all its descendants, and
`support="exclusive"` removes its immediate child basins. Exclusive regions
partition the sample domain but need not be connected. Nested supports are
recovered from Euler intervals on the compact tree, not stored as an
image-by-basin mask array. The representation costs O(samples + nodes).

A hierarchy keeps the basins that its criterion does not remove (see the
[filtering guide](filtering.md)); `h.criterion` and `h.rule` record which. A
number `epsilon` stands for `persistence < epsilon`, so a finite basin with
persistence equal to epsilon survives. Nonnegative epsilon, including infinity,
is accepted. `h.with_criterion(criterion)` requeries the original cached merge
tree, so it can also restore finer structure than the current view. Invalid/nonfinite input
sample values are rejected by the hierarchy API. Graph hierarchies require a
connected rooted merge tree; disconnected domains must be handled componentwise.

## Drawing the hierarchy

```python
import matplotlib.pyplot as plt
from topapprox.criteria import area, persistence

fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6))
hide = (persistence < 0.2) | (area < 50)      # what not to draw
ta.plot_basin_hierarchy(h, ax=left, hide=hide)  # the nested basins over the signal
ta.plot_merge_tree(h, ax=right, hide=hide)      # the same hierarchy as a tree

g = ta.GraphFilter(graph).basin_hierarchy(0.1)  # keeps its graph
ta.plot_basin_hierarchy(g, pos=positions)       # dict or (n, 2) array of vertex positions

v = ta.ImageFilter(volume).basin_hierarchy(0.1)
ta.plot_basin_hierarchy(v, section=np.s_[:, 30])  # the basins cut by volume[:, 30]
```

`plot_basin_hierarchy` draws every basin other than the root as the region
below the level at which it merges into its parent (above it on dual trees), so
the regions nest as the hierarchy does.

- On 2-D signals each region is outlined by that level set (`smooth=False`
  uses pixel edges instead) and lightly filled, so nested basins appear as
  nested, darker regions.
- On 1-D signals each region is filled like a lake up to that level.
- On graphs (`h.graph`, set by `GraphFilter` except for graphs made from
  arrays, or the `graph` argument) the graph is drawn at the positions `pos`
  (a spring layout if omitted), with faces shaded and vertices coloured by the
  signal. Each region fills the faces all of whose vertices it contains and is
  outlined by its edges that do not lie between two such faces; vertices with
  no edge inside the region are ringed.
- On arrays of three or more dimensions a two-dimensional `section` is drawn
  as above. It indexes the array as NumPy does (`np.s_[12]` for `volume[12]`,
  `np.s_[:, :, 30]`, with slices to crop) and must leave at most two axes; by
  default the last two axes are kept and the others pass through the birth of
  the most persistent drawn basin. Each basin appears where its region meets
  the section. A basin born elsewhere is marked by a ring at its lowest point
  in the section (highest, if dual) instead of a dot, and saddles off the
  section are left out. The title names the section.
- Cell complexes have no overlay; `plot_merge_tree` draws their hierarchy.

Dots mark where basins are born, crosses where they merge, and numbers are
compact node indices. `plot_merge_tree` draws each basin as a bar from its
birth to its merge level, joined there to its parent's bar, children to the
right of their parent so that no connector crosses a bar; it works for every
hierarchy.

`hide` takes a criterion, as for filtering (a number `epsilon` stands for
`persistence < epsilon`), and leaves out the basins it selects together with
the basins inside them. Thresholds on `persistence` and `area` are the usual
choice for readability, and `persistence.rank() > k` keeps the `k` most
persistent basins. Hiding changes nothing else: regions, colours and node
numbers stay those of `h`.

Both functions colour with `ta.basin_colors(h, hide)`: each child of the root
starts a branch with its own colour (the ten most persistent visible branches;
others grey) and nested basins take paler shades of it. Line widths grow with
persistence. The artists of node `v` carry the gid `basin-{v}-<part>`
(`outline`, `fill`, `alone`, `birth`, `saddle`, `label`), so they can be found
or restyled afterwards, or addressed in SVG output.

`h.saddle` gives the sample where each basin merges into its parent (`-1` for
the root and other essential nodes); its value is the basin's death level.

### Linked views

```python
explorer = ta.explore_basin_hierarchy(h, hide=(persistence < 0.1) | (area < 50))
explorer                          # in a notebook: the interactive view
explorer.save_html("basins.html") # a standalone page
explorer.select(5)                # highlight node 5 from code
explorer.figure.savefig("basin_5.png")
```

`explore_basin_hierarchy` draws the overlay and the merge tree side by side and
links them. Pointing at a region, an outline or a bar highlights that basin in
both views together with the basins nested in it, dims its ancestors, fades
every other basin, and shows its birth, death, persistence, area and nesting. A
click pins the selection and a second click releases it. One-dimensional
signals share the value axis with the tree, so each lake lines up with its bar.
It takes the arguments of the two plotting functions (`hide`, `graph`, `pos`,
`palette`, `cmap`, `fill`, ...).

The link works in two ways (`mode`):

- `"html"` renders the figure as SVG with a short script, shown by Jupyter
  (`_repr_html_`) or written by `save_html`. It needs no running kernel, so it
  keeps working in saved notebooks (once trusted) and exported pages.
- `"live"` uses matplotlib's mouse events, for interactive backends
  (`%matplotlib widget`, Qt, macOS, ...).

The default, `"auto"`, picks `"live"` when pyplot's backend is interactive and
`"html"` otherwise, as under Jupyter's inline backend. `explorer.node_at(ax, x,
y)` gives the basin under a data point of either axes: the innermost drawn
basin containing the pixel, the nearest graph vertex, or the 1-D lake, and the
bar of the tree.

On arrays of three or more dimensions the overlay is a `section`, as above,
and the description adds where the basin is born, or that it misses the
section. `explorer.set_section(np.s_[20])` shows another section and
`explorer.set_section(through=v)` moves the fixed axes through the birth of
basin `v`; `explorer.step(k)` moves along the first fixed axis. In live mode
the mouse wheel steps through sections, and clicking the bar of a basin that
misses the section moves the section to it. A saved HTML view keeps the section
it was made with.

## Attributes, pooling and projection

`h.node_features()` returns a dictionary of finite NumPy columns:

| Column | Meaning |
| --- | --- |
| `persistence` | Lifetime in filtration units; essential nodes encoded as 0 |
| `area`, `area_fraction` | Nested original-sample count, and fraction of domain |
| `exclusive_area` | Original-sample count after removing children |
| `depth`, `height`, `child_count` | Structure of the retained hierarchy |
| `mean`, `std` | Original signal statistics on the nested support |
| `fill_volume` | Sum of death level minus filtration value on finite supports |
| `is_root`, `is_essential` | Explicit flags; essential nodes may be non-root on graphs |

Birth/death metadata in `h.birth` and `h.death` retain the tree's filtration
coordinates and infinities. For dual trees these are the coordinates of the
negated signal. Mean/std always describe the original unnegated signal. Areas
exclude virtual face/hole vertices and the point at infinity. The dual image
construction represents H1 in 2D and H2 in 3D, not 3D H1.

`h.edge_features()` supplies one row per non-root child, with `child`, `parent`,
area and persistence ratios, and mean contrast against the parent's remainder.
`has_remainder` and `finite_persistence_ratio` flag unavailable contrasts/ratios,
whose numerical entries are zero. `parent_is_root` identifies root edges.

```python
pooled = h.pool(feature_map, reduction="mean", support="subtree")
variances = h.pool(feature_map, reduction="var", support="exclusive")
prediction_map = h.project(node_predictions, mode="path_mean", include_root=False)
ta.plot_basin_features(h, "persistence")
```

Feature maps have shape `h.shape + channel_shape`; returned pools have shape
`(h.n_nodes,) + channel_shape`. Reductions are sum, mean and population variance.
Empty supports yield zero. Pool coordinate maps to compute centroids, or supply
user-defined physical measures; built-in areas are sample counts, not physical
volumes. Large mean offsets and constant basins are handled by centered
within-region residuals and between-region contrasts.

`project(..., mode="exclusive")` selects the deepest node. `path_sum` and
`path_mean` aggregate ancestors, including the root unless requested otherwise.
Projection never changes the sign of arbitrary feature values on dual trees.

## Fixed-length vectorization

```python
v = ta.BasinVectorizer(
    kind="relations",
    features=("persistence", "area_fraction", "mean", "std"),
    basis="linear",                 # or "soft_bins", n_bins=4
    ancestor_decay=(0.5, 0.9),
)
X_train = v.fit_transform(train_hierarchies)
X_test = v.transform(test_hierarchies)
names = v.get_feature_names_out()
```

Fit learns scaling or bin ranges from training basins only. Linear coordinates
are standardized attributes, with a bias and root flag. Soft bins are triangular
bases over each attribute's training range; out-of-range values clip to endpoint
bins, and constant training attributes use the first bin. Numerical root
coordinates are zero. Non-root nodes with empty original-sample supports receive
zero pooling weight. Essential flags can be selected as additional attributes.

For encoded rows `x[v]`, the descriptor contains:

- `nodes`: mean of non-root, nonempty node rows (sum if `normalize=False`).
- `relations`: that mean, flattened parent/child outer products, and flattened
  ancestor/child outer products. Ancestor context obeys
  `c[v] = x[parent[v]] + decay * c[parent[v]]`, with `c[root] = 0`.
- `energy`: basis-weighted split/residual energies of the original scalar
  signal on non-root nodes, plus two separate root energies. All terms are
  divided by the number of input samples, in squared signal units.

With q basis coordinates and L decay rates the dimensions are q, q+(1+L)q²,
and 2q+2, respectively. Defaults use six attributes, q=8 and L=2: **8, 200,
18 dimensions**. For a structure-free node baseline omit depth and child count
as in the example above. Mean normalization intentionally discards node count;
use sums or append counts if count is a target-relevant signal.

These vectors are invariant to node numbering and child order, but are lossy.
They do not include absolute spatial positions. Soft bins smooth the attribute
encoding, not changes to the underlying tree. Persistence sorting, saddle
plateaus and near ties can change supports/parents under perturbation; there is
no claimed stability theorem for these descriptors. Deterministic backend tie
handling does not imply rotation invariance on tied inputs.

The fitting pass streams basin statistics. Relation aggregation uses matrix
products and depth batches, avoiding an all-ancestor matrix or per-node copies
of the entire final descriptor. Only explicitly requested dense pixel maps
cost O(samples × output channels).

## Spatial profiles and energy decomposition

```python
maps = h.path_features(
    [0.05, 0.15, 0.4],                  # criteria; numbers are persistence thresholds
    features=("persistence", "area_fraction", "mean"),
)
# shape: image.shape + (9,), criterion-major then feature-major

energy = h.contrast_energy()            # or a multichannel feature map
assert np.allclose(energy.total, ((image-image.mean())**2).sum())
```

`path_features` recomputes retained depth/height/child count for each criterion
and reuses the original tree. Use the same criteria and channel definitions
across images. Dense profiles preserve position and can feed pixel predictors
or spatially aligned image models.

For a node's partition into immediate children and its exclusive remainder,
split energy is `sum(|piece| * (mean(piece) - mean(basin))**2)`. Residual energy
is the variance sum inside that exclusive remainder. Summing split and residual
over **all nodes, including the root**, gives total squared deviation from the
domain mean, channel by channel. The decomposition follows hierarchical Haar /
conditional-mean contrasts. Pooling every energy into a single number loses the
hierarchical information; retain node attributes, scale bins, or spatial maps.

## Exact additive contribution maps

```python
terms = v.linear_contributions(h, coefficients)
heatmap = h.project_contributions(terms)
assert np.allclose(heatmap.sum(), v.transform_one(h) @ coefficients)
```

Coefficients must be in vectorizer output coordinates; undo a later scaler
first. The classifier intercept remains separate. Relation terms are assigned
to their child. Projection spreads each term uniformly over that basin and
adds overlaps, conserving the total. Nonzero terms on empty supports are rejected.
The result is an accounting visualization of a linear prediction, not a causal
explanation, a probability map, or an independent pixel classifier.

## Running the demonstration

```bash
python -m pip install -e ".[demo]"
python -m jupyter nbconvert --execute --to notebook --inplace notebook/Basin_Features_Demo.ipynb
```

The notebook generates 80 paired synthetic groups (160 images), splits entire
groups, and tests fixed clean-trained models under increasing noise. Each clean
pair is checked for identical image histograms, H0 PDs, basin-attribute multisets,
and depth/height profiles with all three existing weight options. Thin saddle
barriers avoid index-dependent partial absorption of thick death-level plateaus.
This is a controlled construction, not evidence about natural-image performance.

It also uses 360 bundled UCI digit images (0, 6, 8, 9): 240 training and 120 test,
with original dataset row indices saved. Both H0 and dual H1 descriptors are
concatenated. A fixed spatial-profile model and a raw-pixel model show what is
lost by global pooling. All models use logistic regression with C=1; scaling is
training-only. No writer-level split or broad benchmark claim is made.

Executed outputs, PNG figures, exact sample/split arrays and JSON measurements
are written under `notebook/basin_feature_demo/`. The notebook prints package
versions and contains explicit scope, failure cases and numerical checks.

Related methods: [attribute/feature profiles](https://arxiv.org/abs/1806.06985),
[merge-tree neural networks](https://arxiv.org/abs/2404.05879), and
[hierarchical wavelets](https://www.weizmann.ac.il/math/Nadler/sites/math.Nadler/files/publications/wavelets_trees_p18.pdf).

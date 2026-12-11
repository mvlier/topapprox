# topapprox

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Authors**:
[Matias de Jong van Lier](https://sites.google.com/view/matiasvanlier), [Junyan Chu](https://sites.google.com/view/junyan-chu/), Sebastían Elías Graiff Zurita, [Shizuo Kaji](https://www.skaji.org/)

`topapprox` is a Python package for persistent-homology-based filtering of scalar signals on:

- arrays of any dimension: signals, images, volumes and beyond
- graphs with faces
- cell complexes of any dimension, such as tetrahedral meshes

A topological filter removes selected features of a signal and leaves the rest of its topology untouched:

1. Build the merge tree of the signal: every basin, with its birth, death, area and other attributes.
2. Select the basins to remove with a *criterion*, such as `persistence < epsilon`, `area < 20`, or a combination.
3. Fill each removed basin up to the level at which it merges, so it disappears while every other feature keeps its persistence pair.

The classic choice, the low-persistence filter, removes features whose persistence is below a threshold `epsilon`: small oscillations, shallow basins and weak cycles go, large-scale structure stays, and the output remains within `epsilon` of the input in the `L^inf` norm. In general the output moves by at most the largest persistence removed.

**Try it in your browser:** the [interactive demo](https://shizuo-kaji.github.io/topapprox/) runs this package in the page (through Pyodide). Draw a signal, open a picture or step through a volume, and watch the filters, the persistence bands and the basin hierarchy respond; each view shows the Python call that produces it.

## Installation

From PyPI:

```bash
pip install topapprox
```

From source:

```bash
python -m pip install -e ".[dev]"
```

## Quick start

```python
import numpy as np
import topapprox as ta

image = np.random.rand(256, 256)

# One call: fill the minima of persistence below 0.1, then cut down such maxima.
filtered = ta.filter(image, 0.1)

# Persistence diagrams as (birth, death) arrays: H0 and the top degree (H1 here).
pd0, pd1 = ta.persistence_diagram(image)
```

Keep the filter object around when you want several criteria: the merge tree is
built once and every query after that is a handful of array operations.

```python
from topapprox.criteria import persistence, area, volume

image_filter = ta.ImageFilter(image)           # H0 (connected components)
mild   = image_filter.filter(0.05)             # persistence < 0.05
strong = image_filter.filter(0.30)
small  = image_filter.filter(area < 20)        # basins of fewer than 20 pixels
both   = image_filter.filter((persistence < 0.3) & (area < 50))
top10  = image_filter.filter(persistence.rank() > 10)   # keep the ten deepest
basins = image_filter.basin_map(0.10)          # which basin each pixel belongs to

cycle_filter = ta.ImageFilter(image, dual=True)  # H1 (cycles); H2 for 3D arrays
```

`split` and `bands` keep what filtering removes: the parts add up to the
signal and each carries exactly the persistence values of its own basins.

```python
kept, removed = image_filter.split(0.1)        # removed: the features below 0.1
low, mid, high = image_filter.bands([0.05, 0.3])  # persistence < 0.05, [0.05, 0.3), >= 0.3
```

Criteria are built from basin attributes (`persistence`, `birth`, `death`,
`area`, `volume`, `depth`, `height`, `integral(values)` or your own) with
comparisons, `&`, `|`, `~` and arithmetic. For criteria that may select a basin
while sparing one inside it, such as `area > 100`, `rule="min"` (default) fills
the outer basin anyway and `rule="max"` keeps it. See the
[filtering guide](docs/filtering.md) for attributes, rules, guarantees and
recipes, and for why the decomposition, not a criterion such as
`persistence >= b`, is the way to isolate small or middle-sized features.
The [criteria notebook](notebook/Filtering_with_Criteria.ipynb) demonstrates
all of this on a spectrum, a synthetic landscape and a photograph.

### Nested basin features

Keep spatial supports and parent relations when turning basins into features:

```python
hierarchy = image_filter.basin_hierarchy(0.10)   # or any criterion
labels = hierarchy.labels()                  # compact integer IDs, including root 0
table = hierarchy.node_features()             # one row per basin
mask = hierarchy.mask(1)                     # nested support of compact basin 1
means = hierarchy.pool(image)                 # arbitrary multichannel maps also work
local = hierarchy.path_features([0.05, 0.1, 0.2])

# Learn scaling only on training images; then reuse it for new images.
vectorizer = ta.BasinVectorizer(kind="relations")
X_train = vectorizer.fit_transform(training_hierarchies)
X_test = vectorizer.transform(test_hierarchies)
```

`ta.plot_basin_hierarchy(hierarchy)` draws the nested basins over the signal
(1-D, 2-D or a graph) and `ta.plot_merge_tree(hierarchy)` the same hierarchy as
a tree, in matching colours; `hide=(persistence < 0.2) | (area < 50)` leaves
out small basins for readability. `ta.explore_basin_hierarchy(hierarchy)` links
the two: pointing at a basin in either view highlights it in both, in a
notebook or a standalone HTML page. See the
[BHT notebook](notebook/BHT_Basin_Visualization.ipynb).

`kind="nodes"` pools node attributes, `"relations"` adds parent/ancestor
interactions, and `"energy"` encodes hierarchical contrasts. Core features need
only NumPy. See [the feature API guide](docs/basin_features.md) and the executed
[small-data demonstration](notebook/Basin_Features_Demo.ipynb), which includes
controlled synthetic pairs, 8×8 handwritten digits, spatial feature maps, and
additive prediction contributions. Demo dependencies: `pip install -e ".[demo]"`.

For features with a proved bound under intensity perturbations, query the full
hierarchy through its minimax connection heights:

```python
f = ta.ImageFilter([0., 2., 1., 3., .01])
g = ta.ImageFilter([.01, 2., 1., 3., 0.])
heights = f.merge_height([[0, 2], [0, 4]])      # [2., 3.]
distance = f.hierarchy_distance(g, p=2)         # exact normalized all-pair distance
maps = f.spatial_merge_profiles([0, 2, 4])      # fixed anchor channels
soft = f.soft_component_profiles([.5, 1.5, 2.5], bandwidth=.1)
```

The exact distance is bounded by the input supremum error on a fixed graph.
Anchor and sampled-pair features are generally lossy; exact all-pair work is
quadratic, with bounded query batches. See the
[metric API and limits](docs/stable_hierarchy_metrics.md),
[executed stability notebook](notebook/Stable_Basin_Hierarchies.ipynb), and
[LaTeX research note](research/stable_basin_hierarchies/main.tex) for proofs,
counterexamples, spatial maps, and the small digit comparison.

For a compact descriptor without fixed spatial labels, use
`f.pooled_component_profiles(levels, bandwidth=.04)`. It averages the soft
component maps exactly, using a weighted merge-height distribution without
enumerating all pixel pairs. The
[few-label notebook](notebook/Fewshot_Basin_Hierarchies.ipynb) contrasts digits
with synthetic merger-order tasks, and includes nonlinear raw-pixel and
registration controls.

Signals on an embedded graph work the same way. A `GraphWithFaces` carries the
vertex signal together with the 2-cells that are filled (`faces`) and those that
are not (`holes`, including the outer boundary):

```python
faces  = [[0, 1, 2, 3]]
holes  = [[0, 1, 2, 3]]
signal = np.array([0.0, 1.0, 0.5, 0.2])

graph = ta.GraphWithFaces(faces, holes, signal)
pd0, pd1 = ta.persistence_diagram(graph)

graph_filter = ta.GraphFilter(graph)
filtered = graph_filter.filter(0.5)
filtered_cycles = graph_filter.with_dual(True).filter(0.5)
```

### Volumes, higher dimensions and meshes

Arrays may have any number of axes. A filter reaches the *minima* (`H0`) and
the *maxima*, which carry the top degree: `H1` of an image, `H2` (cavities) of
a volume, `H_{d-1}` in general. The middle degrees, such as the tunnels of a
volume, are out of reach of merge trees. A volumetric mesh is a `CellComplex`:

```python
volume = np.random.rand(64, 64, 64)
smooth = ta.filter(volume, 0.1)                    # minima, then cavities
pd0, pd2 = ta.persistence_diagram(volume)          # H0 and H2

h = ta.ImageFilter(volume).basin_hierarchy(0.1)
ta.plot_basin_hierarchy(h, section=np.s_[32])      # basins cut by the slice volume[32]

# tetrahedra: (m, 4) vertex indices; values: one per vertex
mesh = ta.CellComplex.from_simplices(tetrahedra, values)  # boundary found automatically
ta.GraphFilter(mesh, dual=True).filter(0.1)
```

See [Minima, maxima and dimensions](docs/filtering.md#minima-maxima-and-dimensions)
and the [volumes notebook](notebook/Volumes_and_Higher_Dimensions.ipynb).

## How it works

| Module | Role |
| --- | --- |
| `topapprox.grids` | grid neighbourhoods and sweep edges |
| `topapprox.graph` | `GraphWithFaces` and `CellComplex`: the primal and dual filtrations of signals on graphs and meshes |
| `topapprox.backends` | backend discovery; each kernel builds a merge tree from edges |
| `topapprox.criteria` | basin attributes and the criteria built from them: what a filter removes |
| `topapprox.merge_tree` | `MergeTree`: basin attributes, filtering, basins and diagrams, vectorised |
| `topapprox.basins` | compact basin hierarchy, spatial supports, pooling and projection |
| `topapprox.features` | fitted fixed-length node, relation and energy descriptors |
| `topapprox.metrics` | stable connection heights, spatial profiles and hierarchy distances |
| `topapprox.filters` | `ImageFilter`, `GraphFilter` and the one-shot `filter` / `persistence_diagram` |
| `topapprox.plotting` | optional matplotlib/networkx helpers |

The kernels return only `parent`, `linking_vertex` and `root`; children, subtree
sums (areas, volumes), depths and persistence pairs are recovered with NumPy. Path
queries on the tree use pointer doubling, so filtering with any criterion is
`O(n log h)` vectorised operations rather than a Python-level tree walk.

Three kernels are interchangeable and produce identical merge trees, plateaus
included:

```python
ta.available_backends()          # ('python', 'numba', 'cpp'), depending on the install
ta.ImageFilter(image, method="python")   # NumPy reference implementation
```

`method="auto"` (the default) picks the fastest one available.

## Documentation & examples

- [Interactive demo](https://shizuo-kaji.github.io/topapprox/) (source in [web/](web/README.md))
- [Filtering with criteria](docs/filtering.md)
- [Interactive Tutorial](notebook/Interactive_Tutorial_topapprox.ipynb)
- [Filtering with criteria, rules and persistence bands](notebook/Filtering_with_Criteria.ipynb)
- [BHT Basin Visualization](notebook/BHT_Basin_Visualization.ipynb)
- [Volumes, higher dimensions and meshes](notebook/Volumes_and_Higher_Dimensions.ipynb)
- [Reproducing Paper Examples](notebook/ExamplesInPaper.ipynb)
- [API migration notes](docs/migration.md)
- [Original paper on arXiv](https://arxiv.org/abs/2408.14109)

## Development

```bash
python -m pytest -q
```

Tests that compare against [CubicalRipser](https://github.com/shizuo-kaji/CubicalRipser_3dim)
are skipped when `cripser` is not installed.

To try the demo site locally:

```bash
python web/build.py
python -m http.server 8765 --directory _site
```

and open <http://localhost:8765>. See [web/README.md](web/README.md) for how it works and how it is published.

## Citation

If you use this package in your work, please cite:

> Matias de Jong van Lier, Sebastían Elías Graiff Zurita, Shizuo Kaji.
> Topological filtering of a signal over a network (2024).
> [arXiv:2408.14109](https://arxiv.org/abs/2408.14109)

```bibtex
@article{vanlier2024topological,
  title={Topological filtering of a signal over a network},
  author={de Jong van Lier, Matias and Graiff Zurita, Sebastían Elías and Kaji, Shizuo},
  journal={arXiv preprint arXiv:2408.14109},
  year={2024}
}
```

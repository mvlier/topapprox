# Migration notes

## Arrays of any dimension; minima and maxima

`ImageFilter` accepts arrays with any number of axes, and the C++ and numba
backends sweep such grids without listing edges. Because the second filtration
of a `d`-dimensional array carries `H_{d-1}` (cavities for volumes), not `H1`,
the one-shot function names the two sides by the extrema they remove:

| Old | New |
| --- | --- |
| `ta.filter(signal, c, order="01")` | `ta.filter(signal, c)`, or `order=("minima", "maxima")` |
| `ta.filter(signal, c, order="0")` | `ta.filter(signal, c, order="minima")` |
| `ta.filter(signal, c, order="1")` | `ta.filter(signal, c, order="maxima")` |
| `ta.filter(signal, {0: c0, 1: c1})` | `ta.filter(signal, {"minima": c0, "maxima": c1})` |
| `ta.filter(signal, (c0, c1))` | unchanged: the pair is `(minima, maxima)` |

`dual=True` keeps its meaning (the maxima), and `persistence_diagram` still
returns `[H0, top degree]`. See [Minima, maxima and
dimensions](filtering.md#minima-maxima-and-dimensions).

Also new: `CellComplex` (volumetric meshes, accepted wherever a
`GraphWithFaces` is), and `section=` in `plot_basin_hierarchy` and
`explore_basin_hierarchy` for arrays of three or more dimensions, with
`BasinExplorer.set_section` and `step`. `plot_basin_hierarchy` no longer
rejects such arrays.

## From persistence thresholds to criteria

Filtering is no longer tied to persistence: what a filter removes is a
*criterion* on basins (see the [filtering guide](filtering.md)). A number
`epsilon` still means `persistence < epsilon`, so most code only needs the new
method name.

| Old | New |
| --- | --- |
| `ta.low_pers_filter(signal, eps, order="01")` | `ta.filter(signal, eps)` |
| `f.low_pers_filter(eps)` | `f.filter(eps)` |
| `f.low_pers_filter(eps, size_range=(lo, hi))` | `f.filter((persistence < eps) & area.between(lo, hi))` |
| `tree.low_pers_filter(eps)` | `tree.filter(eps)` |
| `f.basin_map(epsilon=eps)`, `f.basin_labels(epsilon=eps)` | `f.basin_map(eps)`, `f.basin_labels(eps)`, or any criterion |
| `f.basin_hierarchy(epsilon=eps)` | `f.basin_hierarchy(eps)`, or any criterion |
| `h.epsilon` | `h.criterion` (a `Criterion`) and `h.rule` |
| `h.at_threshold(eps)` | `h.with_criterion(eps)` |
| `h.path_features(epsilons, ...)` | `h.path_features(criteria, ...)`; numbers still work |
| `ta.plot_basin_image(f, epsilon=eps)` | `ta.plot_basin_image(f, eps)` (parameter `criterion`) |
| `BasinHierarchy(tree, signal, sample_vertices=..., shape=..., epsilon=...)` | `BasinHierarchy(tree, signal, criterion, rule=...)` |

`persistence` and `area` come from `topapprox.criteria`. `size_range` counted
merge-tree vertices; `area` counts original samples, which differs only on
dual graphs, whose face apexes are not samples.

`MergeTree` gained `n_samples` (its samples are the vertices
`0, ..., n_samples - 1`; the rest are auxiliary), `area`, `volume`,
`subtree_sum(values)`, `is_basin` (formerly the private `_is_basin`),
`removable` and `removed_basins(criterion, rule=...)`. A `BasinHierarchy`
always takes the tree's first `n_samples` vertices as its samples, which is why
`sample_vertices` is gone: relabel the signal instead.

New: `rule="max"` for criteria that may select a basin while sparing one
inside it, attribute arithmetic and `rank()`, separate criteria for minima and
maxima in `ta.filter` (`{"minima": c0, "maxima": c1}` or `(c0, c1)`), and `split` / `bands` /
`ta.bands`, which decompose the signal into parts carrying exactly the
persistence pairs of the basins kept or removed.

## The vectorised rewrite

The package was restructured for readability and speed, and the API was allowed
to change. This page maps the old names onto the new ones.

### Module layout

| Old | New |
| --- | --- |
| `topapprox/bht.py` (`BasinHierarchyTree`) | `topapprox/merge_tree.py` (`MergeTree`) |
| `topapprox/gwf.py` (`GraphWithFaces`) | `topapprox/graph.py` (`GraphWithFaces`) |
| `topapprox/filter_image.py`, `filter_graph.py`, `_filter_base.py`, `persistence_filter.py`, `persistence.py` | `topapprox/filters.py` |
| `topapprox/_backends.py` | `topapprox/backends.py` |
| `topapprox/_grid.py` | `topapprox/grids.py` |
| `topapprox/link_reduce.py` | `topapprox/_reduce_python.py` |
| `topapprox/link_reduce_numba.py` | `topapprox/_reduce_numba.py` |
| `topapprox/link_reduce_cpp.cpp` | `topapprox/_reduce_cpp.cpp` |
| `topapprox/visualize.py` | `topapprox/plotting.py`, `topapprox/explorer.py` (linked views) |
| `topapprox/tools.py` (`Tools.gwf_generator`) | `topapprox.random_graph_with_faces` |

### API changes

1. **`TopologicalFilterImage` / `TopologicalFilterGraph` are gone.**
   Use `ImageFilter` and `GraphFilter`.

2. **`GraphFilter` takes a `GraphWithFaces`.**

   ```python
   # before
   tfg = ta.GraphFilter(method="cpp")
   tfg.compute_gwf(F=faces, H=holes, signal=signal)

   # after
   tfg = ta.GraphFilter.from_faces(faces, holes, signal)
   # or, when you already have the complex:
   tfg = ta.GraphFilter(ta.GraphWithFaces(faces, holes, signal))
   ```

   `GraphFilter.from_array(array)` replaces `TopologicalFilterGraph(array)`.

3. **`GraphWithFaces` uses positional `faces, holes, signal`** and keyword
   `edges=` / `is_triangulated=`. The `compute="normal"|"dual"|"both"` switch is
   gone: `edges` and `dual_edges` are both computed lazily, on demand.
   `E` / `dualE` / `E_signal` / `dualE_signal` are now `edges`, `dual_edges` and
   `dual_values`. `with_signal(new_signal)` reuses the complex for a new signal.

4. **`PersistenceFilter` was replaced by a function.**

   ```python
   # before
   lpf = ta.PersistenceFilter().load_signal(img).low_pers_filter(eps, iteration_order="01")

   # after
   lpf = ta.filter(img, eps)
   ```

   `epsilon` may be a scalar, a `(minima, maxima)` pair, or a mapping keyed by
   `"minima"`/`"maxima"`. The per-run caching went away; hold on to an `ImageFilter` or
   `GraphFilter` instead — its merge tree is reused across thresholds.

5. **`get_PD_gwf(F, H, signal)` became `persistence_diagram(graph_or_array)`**,
   returning the same `(pd0, pd1)` pair of `(n, 2)` arrays.

6. **`filter.bht` became `filter.tree`**, a `MergeTree`. Renamed methods:

   | Old | New |
   | --- | --- |
   | `get_persistence(reduced=...)` | `diagram(reduced=...)` |
   | `get_diagram()` | `diagrams()` (on `GraphFilter`) |
   | `_update_BHT()` / `get_BHT()` | `filter.tree` |
   | `get_descendants(v)` | `tree.descendants(v)` |
   | `basin_representative_map(eps)` | `tree.basin_representatives(eps)` |
   | `describe_pers()` | `topapprox.DIAGRAM_COLUMNS` |

   The diagram still has the seven columns named by `DIAGRAM_COLUMNS`; the
   fifth, formerly `basin_size`, is now `area`, the number of samples in the
   basin (`MergeTree.area`). It no longer counts the auxiliary vertices of dual
   trees (graph faces, the point at infinity).

7. **Backend selection is `method="auto"` by default**, and falls back to
   `"python"` with a warning when a named backend is unavailable.
   `available_backends()` no longer takes a `dimensions` argument: all three
   backends now handle 1D, 2D and 3D grids. The dropped arguments `bht_method`,
   `recursive` and `iter_vertex` no longer have any effect and were removed.

8. **Weight names for `depth_distribution` / `height_distribution`** are now
   `"area"`, `"persistence"` and `"area_x_persistence"`, or an array
   of per-pair weights. The parametrised `basin_size_+_persistence(a,b)` string
   form is gone — pass `a * pd[:, 4] + b * (pd[:, 1] - pd[:, 0])` as an array.

### Behaviour changes

- **Merge trees are canonical.** All backends and both routes (grid sweep and
  edge list) now follow one total order — by value, then by vertex index — and
  merge every component meeting at a vertex into the oldest of them. Results no
  longer depend on which kernel ran, and a basin's subtree is exactly the
  component it had just before merging, so `area` is well defined on
  plateaus. Filtered signals are unchanged; individual persistence *pairings*
  may differ from earlier releases where several minima shared a value.
- **`grid_boundary` (was `boundary_from_array_shape`) is fixed.** It used to
  repeat one vertex and emit a wrap-around edge joining the two ends of a row,
  which added a spurious adjacency to `GraphFilter.from_array`.
- **3D works on every backend**, not just C++.

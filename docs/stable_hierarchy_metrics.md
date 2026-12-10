# Stable spatial hierarchy metrics

The [research note](../research/stable_basin_hierarchies/main.tex) gives definitions,
proofs, limitations and measured results. The executed
[illustrative notebook](../notebook/Stable_Basin_Hierarchies.ipynb) recreates its
figures and result table. Experiment functions are in
[examples/stable_basin_demo.py](../examples/stable_basin_demo.py).

## What is being compared

For a fixed connected graph and finite signal, `C(x, y)` is the minimum,
over graph paths from x to y, of the maximum filtration value along the path.
The diagonal is the sample value. Thresholding this matrix recovers the full
family of connected sublevel regions and their sample labels.

The normalized Lp norm of differences between full matrices is a metric on
these spatially labeled hierarchies. It is at most the input supremum error.
All ordered pairs, including the diagonal, count equally. For p=infinity this
distance **equals** the input supremum error. Finite-p distances weight changes
according to how many sample pairs they affect. They do not, in general, have
a constant-one bound in terms of input RMS error.

This representation retains all sample intensities and is not a compressed
topological summary. It also differs from the existing elder-rule basin view:
the latter's parent relations and death-time supports can jump under small
perturbations. The new guarantee does not transfer to `BasinVectorizer` or to
hard masks merely by sharing the underlying tree.

## Query and compare

```python
import numpy as np
import topapprox as ta

f = ta.ImageFilter([0., 2., 1., 3., .01])
g = ta.ImageFilter([.01, 2., 1., 3., 0.])

heights = f.merge_height([[0, 2], [0, 4], [4, 4]])
# [2., 3., .01]
distance = f.hierarchy_distance(g, p=2)
assert np.isclose(distance, np.sqrt(2) * .01 / 5)
assert np.isclose(f.hierarchy_distance(g, p=np.inf), .01)
```

- Pair indices address **original samples in flattened C order**, not compact
  basin rows. Input shape `(..., 2)` produces shape `(...)`; `(0, 2)` is a valid
  empty query. Use `np.ravel_multi_index` for coordinate tuples.
- Filters reject auxiliary face/hole indices, invalid indices, nonfinite
  sample values, and disconnected domains.
- Comparisons require matching sample shape, polarity and labeled graph
  topology. Dual face/hole roles must agree as well as their adjacency. Different
  filter families are rejected; this avoids silently claiming a stability bound
  after changing the graph or value-extension rule.
- Values are always in **filtration coordinates**. Dual diagonals are
  `-signal`, and thresholds for dual soft profiles use those coordinates.
  No plotting-oriented sign reversal occurs.
- The distance always uses the full unpruned tree; it is independent of an
  optional `basin_hierarchy(criterion)` view created elsewhere.
- The finite p parameter must be at least one; positive infinity is supported.

## Fixed spatial features

```python
anchors = np.array([0, 2, 4])
maps = f.spatial_merge_profiles(anchors)
# shape: f.signal.shape + (len(anchors),)

soft = f.soft_component_profiles([.5, 1.5, 2.5], bandwidth=.1)
soft_sampled = f.soft_component_profiles([.5, 1.5, 2.5], .1, anchors=anchors)
```

Anchor maps default to `C(x, anchor) / sqrt(K)`. For shared fixed anchors,
the Euclidean difference at each pixel is bounded by the input supremum
error. To obtain the same guarantee for a single flattened vector, divide
it by `sqrt(number_of_samples)`. `normalize=False` returns unscaled heights.
Repeated anchors are allowed and represent multiplicities. Adaptive selection
of minima or image-dependent anchors is not covered by the theorem.

Soft profiles average `sigmoid((level - C(x, y)) / bandwidth)` over all samples,
or over the supplied anchors. They return shape `domain_shape + (n_levels,)`.
Every channel has supremum perturbation bound `delta / (4 * bandwidth)`.
The bandwidth must be positive and finite. In the zero-bandwidth limit this
approaches the connected-area fraction away from critical levels; at equality
the sigmoid contributes one half rather than the closed-sublevel indicator.
An anchor average measures an empirical mass and need not exactly equal the
full connected-area fraction.

Compressed maps can coincide for different full hierarchies. For example,
anchors `[1, 2, 3]` give identical maps for f and g above. The distance of
these compressed vectors is generally a **pseudometric**.

## Global pooling for few-label learning

```python
levels = np.linspace(.15, .85, 15)
vector = f.pooled_component_profiles(levels, bandwidth=.04)
heights, pair_counts = f.merge_height_distribution()
assert pair_counts.sum() == f.signal.size**2
```

The pooled vector is **exactly** the mean of `soft_component_profiles` over
all sample axes. Its channel at t averages the logistic function over the
connection heights of all ordered sample pairs. Away from critical levels,
the zero-bandwidth limit is the sum of squared component-area fractions.
For example, components with 21 and 21 pixels differ from components with
33 and 9 pixels, even if their finite persistence birth/death pairs agree.

Each channel still has perturbation bound `delta / (4 * bandwidth)`. Divide
the vector by `sqrt(len(levels))` for the same Euclidean bound. These bounds
are before feature standardization and model fitting.

Pooling removes spatial labels. It is invariant under graph relabelings that
preserve sample mass, but is lossy and does not identify every hierarchy.
It has no general invariance guarantee for interpolated deformations. The
spatial soft maps remain available to explain which regions contribute.

The implementation sweeps weighted tree edges. Joining components with a and
b original samples contributes `2*a*b` ordered pairs at that height; each
sample also contributes one diagonal pair at birth. Auxiliary vertices have
zero mass. This gives an exact distribution in O(n log n) time and O(n)
additional space after constructing the merge index, avoiding quadratic pair
enumeration. Evaluating L levels then costs O(L*U) for U unique heights.

The [few-label notebook](../notebook/Fewshot_Basin_Hierarchies.ipynb) compares
digits learning curves and controlled synthetic merger-order tasks, including
raw-pixel RBF and label-blind registration controls. The synthetic task is a
mechanism study, not evidence of a universal advantage on small datasets.

## Shared pair sampling

```python
rng = np.random.default_rng(20261029)
pairs = rng.integers(0, f.signal.size, size=(1024, 2))
estimate = f.hierarchy_distance(g, pairs=pairs)
vector = f.merge_height(pairs) / np.sqrt(len(pairs))
```

Use the same pairs for every comparison. A fixed subset generally induces a
pseudometric. Uniform iid ordered pairs with replacement give an unbiased
estimate of the **p-th power** of the full distance. Taking the p-th root
need not be unbiased. Deterministic or adaptively selected subsets carry no
automatic approximation guarantee. An empty sampled distance is rejected.
The research note states a pointwise concentration bound for squared distance.

## Index and complexity

`f.merge_index` caches a public `MergeHeightIndex`. Low-level
`tree.merge_height(pairs)` addresses full-tree vertices; unlike filter methods,
it permits an auxiliary vertex with a negative-infinite diagonal.

The stored elder-rule parent tree is queried using **death-weighted path
maxima**, including endpoint birth levels. Taking the birth of its LCA is
incorrect. Binary lifting uses O(n log(H+1)) storage/preprocessing and
O(Q log(H+1)) time for Q pair queries, where H is the full elder-tree depth.
`index.storage_nbytes` reports array storage only, excluding the source tree
and Python object overhead.

Distances and profile construction accept `chunk_size=65536`. Full distance
and full-area profiles still have quadratic query work. They stream pairs
without storing an N-by-N matrix. Soft profile time also scales with the
number of requested levels. Explicit anchor-map output requires N*K values.
Input arrays and tree arrays must be treated as immutable after constructing
a filter or its cached index.

The core adds no dependency beyond NumPy. The existing demo extra includes
the plotting, notebook and classification dependencies.

## Reproduce

```bash
python -m pip install -e ".[demo,test]"
python -m pytest -q
python -m jupyter nbconvert --execute --to notebook --inplace notebook/Stable_Basin_Hierarchies.ipynb
```

The notebook writes figures, exact input/split arrays and JSON measurements to
`notebook/stable_basin_hierarchies/`. It also updates the research project's
vector figures and `results.tex` when that project exists. Compile `main.tex`
after re-executing the notebook to refresh the research note.

The digit illustration uses the same 360-image split as the earlier demo:
60 training and 30 test images per class (0, 6, 8, 9), seed 20261007. Parameters
are fixed and scaling is fitted on training data only. A small single split
and one shared test-noise realization are not a generalization or classifier
robustness certificate. The mathematical feature bounds apply before the
classifier's standardization.

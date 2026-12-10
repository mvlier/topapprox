"""Persistent-homology-based filtering of scalar signals.

A topological filter removes the basins of a signal's merge tree selected by a
*criterion* -- by default those of persistence below a threshold ``epsilon``,
which leaves the significant features, and the signal itself within
``epsilon`` in the supremum norm.  Removed basins are filled up to the level at
which they merge; every other feature keeps its persistence pair.

Quick start::

    import numpy as np
    import topapprox as ta
    from topapprox.criteria import persistence, area

    image = np.random.rand(256, 256)

    ta.filter(image, 0.1)                          # low persistence: minima, then maxima
    f = ta.ImageFilter(image)                      # keep the merge tree for reuse
    f.filter((persistence < 0.1) & (area < 50))    # only shallow, small basins
    f.filter(persistence.rank() > 10)              # the ten deepest basins stay
    kept, removed = f.split(0.1)                   # the two add up to the image
    low, mid, high = f.bands([0.05, 0.2])          # features by persistence band
    pd0, pd1 = ta.persistence_diagram(image)       # H0 and the top degree

The building blocks are :class:`GraphWithFaces` (a signal on an embedded graph),
:class:`CellComplex` (a signal on a mesh of any dimension),
:class:`ImageFilter` / :class:`GraphFilter` (filtration front ends),
:class:`MergeTree` (the basin hierarchy, where the actual work happens) and
:mod:`topapprox.criteria` (what to remove).
"""

from __future__ import annotations

from . import criteria
from ._version import __version__
from .backends import available_backends, resolve_backend
from .basins import BasinEnergy, BasinHierarchy
from .criteria import Attribute, Criterion
from .explorer import BasinExplorer, explore_basin_hierarchy
from .features import BasinVectorizer
from .filters import (
    GraphFilter,
    ImageFilter,
    TopologicalFilter,
    bands,
    persistence_diagram,
)
from .filters import (
    filter as filter,  # public, but not in __all__ (see below)
)
from .graph import CellComplex, GraphWithFaces, random_graph_with_faces
from .merge_tree import DIAGRAM_COLUMNS, MergeTree
from .metrics import MergeHeightIndex
from .plotting import (
    basin_colors,
    draw_graph,
    plot_basin_features,
    plot_basin_graph,
    plot_basin_hierarchy,
    plot_basin_image,
    plot_merge_tree,
)

# ``filter`` is public (``ta.filter``) but left out of ``__all__``, so that
# ``from topapprox import *`` does not shadow the built-in ``filter``.
__all__ = [
    "Attribute",
    "BasinEnergy",
    "BasinExplorer",
    "BasinHierarchy",
    "BasinVectorizer",
    "Criterion",
    "DIAGRAM_COLUMNS",
    "GraphFilter",
    "CellComplex",
    "GraphWithFaces",
    "ImageFilter",
    "MergeTree",
    "MergeHeightIndex",
    "TopologicalFilter",
    "__version__",
    "available_backends",
    "bands",
    "criteria",
    "basin_colors",
    "draw_graph",
    "explore_basin_hierarchy",
    "persistence_diagram",
    "plot_basin_features",
    "plot_basin_graph",
    "plot_basin_hierarchy",
    "plot_basin_image",
    "plot_merge_tree",
    "random_graph_with_faces",
    "resolve_backend",
]

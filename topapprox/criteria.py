"""Criteria that select which basins of a merge tree a filter removes.

A *criterion* is a predicate on basins: it is true on the basins to remove.
Criteria are built from *attributes*, real-valued quantities attached to every
basin, by comparing them with numbers or with each other, and are combined with
``&``, ``|``, ``^`` and ``~``::

    from topapprox.criteria import persistence, area, volume

    persistence < 0.1                        # the low-persistence filter
    (persistence < 0.1) & (area < 50)        # only shallow *and* small basins
    volume < 2.0                             # basins that little water fills
    persistence.rank() > 5                   # all but the five most persistent
    (area / persistence) > 100               # attributes support arithmetic

A plain number ``epsilon`` is shorthand for ``persistence < epsilon``.  Any
callable taking a :class:`~topapprox.merge_tree.MergeTree` and returning one
boolean per tree vertex is accepted as a criterion as well.

Attributes are evaluated on the merge tree, so ``birth`` and ``death`` are in
filtration coordinates: the negated signal for dual filters.  ``area``,
``volume`` and :func:`integral` count original samples only, never the
auxiliary vertices of dual filtrations.

Only basins of finite, positive persistence can be removed: whatever a
criterion says about the root, about essential basins, or about vertices that
never started a basin, is ignored.
"""

from __future__ import annotations

import numbers
import operator
from typing import TYPE_CHECKING, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:  # pragma: no cover
    from .merge_tree import MergeTree

__all__ = [
    "Attribute",
    "Criterion",
    "RULES",
    "area",
    "as_criterion",
    "birth",
    "death",
    "depth",
    "height",
    "integral",
    "persistence",
    "volume",
]

#: Ways of turning a criterion into a set of removed basins; see
#: :meth:`~topapprox.merge_tree.MergeTree.removed_basins`.
RULES = ("min", "max")


def _operand(value) -> tuple[Callable[["MergeTree"], NDArray[np.float64]], str]:
    """An attribute or a real number, as an evaluator plus a display name."""
    if isinstance(value, Attribute):
        return value._evaluate, value._operand_name
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        return (lambda tree: number), repr(number)
    raise TypeError(
        f"Attributes can be combined with attributes and real numbers, not {type(value).__name__}."
    )


class Attribute:
    """A real-valued quantity attached to every vertex of a merge tree.

    Calling an attribute on a :class:`~topapprox.merge_tree.MergeTree` returns
    one float per tree vertex; only the entries of basins matter to filters.
    Comparing an attribute with a number or another attribute gives a
    :class:`Criterion`; arithmetic gives a new attribute.

    Parameters
    ----------
    evaluate
        Function from a merge tree to an array of shape ``(tree.n_vertices,)``.
    name
        Name used in ``repr``.
    """

    __array_ufunc__ = None  # let `np.float64(1) < attribute` reach our reflected methods

    def __init__(self, evaluate: Callable[["MergeTree"], ArrayLike], name: str):
        self._evaluate = evaluate
        self.name = str(name)
        self._compound = False

    def __repr__(self) -> str:
        return self.name

    @property
    def _operand_name(self) -> str:
        return f"({self.name})" if self._compound else self.name

    def __call__(self, tree: "MergeTree") -> NDArray[np.float64]:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            values = np.asarray(self._evaluate(tree), dtype=np.float64)
        values = np.broadcast_to(values, (tree.n_vertices,))
        return np.array(values, dtype=np.float64, copy=True)

    # -- comparisons give criteria ---------------------------------------

    def _compare(self, other, op, symbol: str) -> "Criterion":
        right, right_name = _operand(other)
        left = self._evaluate
        return Criterion(
            lambda tree: op(np.asarray(left(tree)), np.asarray(right(tree))),
            f"{self._operand_name} {symbol} {right_name}",
        )

    def __lt__(self, other) -> "Criterion":
        return self._compare(other, operator.lt, "<")

    def __le__(self, other) -> "Criterion":
        return self._compare(other, operator.le, "<=")

    def __gt__(self, other) -> "Criterion":
        return self._compare(other, operator.gt, ">")

    def __ge__(self, other) -> "Criterion":
        return self._compare(other, operator.ge, ">=")

    def between(self, low: float, high: float) -> "Criterion":
        """``(self >= low) & (self <= high)``."""
        return (self >= low) & (self <= high)

    # -- arithmetic gives attributes -------------------------------------

    def _combine(self, other, op, symbol: str, *, reflected: bool = False) -> "Attribute":
        other_eval, other_name = _operand(other)
        mine = self._evaluate
        if reflected:
            evaluate = lambda tree: op(np.asarray(other_eval(tree)), np.asarray(mine(tree)))
            name = f"{other_name} {symbol} {self._operand_name}"
        else:
            evaluate = lambda tree: op(np.asarray(mine(tree)), np.asarray(other_eval(tree)))
            name = f"{self._operand_name} {symbol} {other_name}"
        result = Attribute(evaluate, name)
        result._compound = True
        return result

    def __add__(self, other) -> "Attribute":
        return self._combine(other, operator.add, "+")

    def __radd__(self, other) -> "Attribute":
        return self._combine(other, operator.add, "+", reflected=True)

    def __sub__(self, other) -> "Attribute":
        return self._combine(other, operator.sub, "-")

    def __rsub__(self, other) -> "Attribute":
        return self._combine(other, operator.sub, "-", reflected=True)

    def __mul__(self, other) -> "Attribute":
        return self._combine(other, operator.mul, "*")

    def __rmul__(self, other) -> "Attribute":
        return self._combine(other, operator.mul, "*", reflected=True)

    def __truediv__(self, other) -> "Attribute":
        return self._combine(other, operator.truediv, "/")

    def __rtruediv__(self, other) -> "Attribute":
        return self._combine(other, operator.truediv, "/", reflected=True)

    def __pow__(self, other) -> "Attribute":
        return self._combine(other, operator.pow, "**")

    def __neg__(self) -> "Attribute":
        mine = self._evaluate
        return Attribute(lambda tree: -np.asarray(mine(tree)), f"-{self._operand_name}")

    def __abs__(self) -> "Attribute":
        mine = self._evaluate
        return Attribute(lambda tree: np.abs(np.asarray(mine(tree))), f"abs({self.name})")

    # -- order statistics -------------------------------------------------

    def rank(self, *, largest: bool = True) -> "Attribute":
        """Rank among the removable basins: ``1`` for the largest value.

        With ``largest=False`` rank ``1`` goes to the smallest value instead.
        Ties are broken in favour of the basin closer to the root, then of the
        smaller vertex index, so ``persistence.rank() > k`` keeps exactly the
        ``k`` most persistent finite basins (persistence never increases from a
        basin to the basins inside it).  Vertices that cannot be removed get
        rank ``inf``; ``NaN`` values rank last.
        """
        mine = self._evaluate
        sign = -1.0 if largest else 1.0

        def evaluate(tree):
            values = np.broadcast_to(np.asarray(mine(tree), dtype=np.float64), (tree.n_vertices,))
            basins = np.flatnonzero(tree.removable)
            keys = sign * values[basins]
            order = np.lexsort((basins, tree.depth[basins], keys, np.isnan(keys)))
            ranks = np.full(tree.n_vertices, np.inf)
            ranks[basins[order]] = np.arange(1, basins.size + 1, dtype=np.float64)
            return ranks

        direction = "" if largest else "largest=False"
        return Attribute(evaluate, f"{self._operand_name}.rank({direction})")


class Criterion:
    """A predicate on the basins of a merge tree: true on the basins to remove.

    Calling a criterion on a :class:`~topapprox.merge_tree.MergeTree` returns a
    boolean array of shape ``(tree.n_vertices,)``.  Combine criteria with
    ``&``, ``|``, ``^`` and ``~``; Python's ``and``/``or``/``not`` and chained
    comparisons such as ``0.1 < persistence < 0.5`` are rejected, because they
    would silently discard one side.
    """

    __array_ufunc__ = None

    def __init__(self, evaluate: Callable[["MergeTree"], ArrayLike], name: str = "criterion"):
        if not callable(evaluate):
            raise TypeError("A criterion needs a callable taking a MergeTree.")
        self._evaluate = evaluate
        self.name = str(name)

    def __repr__(self) -> str:
        return self.name

    def __call__(self, tree: "MergeTree") -> NDArray[np.bool_]:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            selected = np.asarray(self._evaluate(tree))
        if selected.dtype != np.bool_:
            raise TypeError(f"Criterion {self.name!r} must give booleans, got {selected.dtype}.")
        if selected.shape != (tree.n_vertices,):
            raise ValueError(
                f"Criterion {self.name!r} must give one value per tree vertex "
                f"({tree.n_vertices}), got shape {selected.shape}."
            )
        return selected

    def __bool__(self):
        raise TypeError(
            "A criterion has no truth value: combine criteria with &, | and ~, and write "
            "'(low < a) & (a < high)' instead of 'low < a < high'."
        )

    def _combine(self, other, op, symbol: str) -> "Criterion":
        if not isinstance(other, Criterion):
            return NotImplemented
        left, right = self._evaluate, other._evaluate
        return Criterion(
            lambda tree: op(np.asarray(left(tree)), np.asarray(right(tree))),
            f"({self.name}) {symbol} ({other.name})",
        )

    def __and__(self, other) -> "Criterion":
        return self._combine(other, operator.and_, "&")

    def __or__(self, other) -> "Criterion":
        return self._combine(other, operator.or_, "|")

    def __xor__(self, other) -> "Criterion":
        return self._combine(other, operator.xor, "^")

    def __invert__(self) -> "Criterion":
        mine = self._evaluate
        return Criterion(lambda tree: ~np.asarray(mine(tree)), f"~({self.name})")


def as_criterion(value) -> Criterion:
    """Normalise what filters accept into a :class:`Criterion`.

    A :class:`Criterion` is returned unchanged; a nonnegative number
    ``epsilon`` becomes ``persistence < epsilon`` (``inf`` removes every finite
    basin, ``0`` removes nothing); any other callable is wrapped.
    """
    if isinstance(value, Criterion):
        return value
    if isinstance(value, Attribute):
        raise TypeError(f"{value!r} is an attribute; compare it with a threshold, e.g. {value!r} < 1.")
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        epsilon = float(value)
        if np.isnan(epsilon) or epsilon < 0:
            raise ValueError("A persistence threshold must be nonnegative (infinity is allowed).")
        return persistence < epsilon
    if callable(value):
        return Criterion(value, getattr(value, "__name__", "criterion"))
    raise TypeError(
        "Expected a Criterion, a persistence threshold, or a callable taking a MergeTree; "
        f"got {type(value).__name__}."
    )


# ----------------------------------------------------------------------
# Built-in attributes
# ----------------------------------------------------------------------

persistence = Attribute(lambda tree: tree.persistence, "persistence")
persistence.__doc__ = "``death - birth``: how deep a basin is below the saddle that ends it."

birth = Attribute(lambda tree: tree.birth, "birth")
birth.__doc__ = "Filtration value of a basin's minimum."

death = Attribute(lambda tree: tree.death, "death")
death.__doc__ = "Filtration value at which a basin merges into an older one."

area = Attribute(lambda tree: tree.area, "area")
area.__doc__ = "Number of original samples in a basin just before it merges."

volume = Attribute(lambda tree: tree.volume, "volume")
volume.__doc__ = "Sum of ``death - value`` over the basin's samples: what filling it adds."

depth = Attribute(lambda tree: tree.depth, "depth")
depth.__doc__ = "Number of basins strictly containing a basin, the root included."

height = Attribute(lambda tree: tree.positive_height, "height")
height.__doc__ = "Length of the longest chain of basins nested inside a basin."


def integral(values: ArrayLike, name: str = "integral") -> Attribute:
    """Sum of a per-sample quantity over each basin.

    ``values`` holds one finite number per original sample, in the layout of
    the filtered signal.  ``integral(weights)`` is a weighted area (for example
    pixel areas on a non-uniform grid), and ``integral(x) / area`` the mean of
    ``x`` over a basin.
    """
    samples = np.array(values, dtype=np.float64, copy=True).ravel()
    if not np.isfinite(samples).all():
        raise ValueError("integral expects finite values.")

    def evaluate(tree):
        if samples.size != tree.n_samples:
            raise ValueError(
                f"integral was given {samples.size} values for {tree.n_samples} samples."
            )
        return tree.subtree_sum(samples)

    return Attribute(evaluate, name)

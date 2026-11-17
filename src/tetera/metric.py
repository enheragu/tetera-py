"""The metric specification that every analysis takes."""

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tetera import defaults
from tetera._validation import as_level, as_runs

__all__ = [
    "Metric",
]


@dataclass(frozen=True)
class Metric:
    """Name, orientation and bounds of a performance metric.

    The orientation and the bounds are stated once, here, and every analysis reads them from this
    object. Neither is ever inferred from the name.

    Parameters
    ----------
    name : str
        Name used in results and reports, for example ``"accuracy"``.
    higher_is_better : bool
        Whether larger values mean better performance. Keyword only, and always explicit.
    bounds : tuple of (float or None, float or None), default (None, None)
        Lower and upper bound of the metric, with ``None`` for an unbounded side. Keyword only.

    Raises
    ------
    TypeError
        If ``name`` is not a string or ``higher_is_better`` is not a bool.
    ValueError
        If ``name`` is empty, or the bounds are not finite or not in increasing order.

    Examples
    --------
    >>> Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    Metric(name='accuracy', higher_is_better=True, bounds=(0.0, 1.0))
    """

    name: str
    higher_is_better: bool = field(kw_only=True)
    bounds: tuple[float | None, float | None] = field(default=(None, None), kw_only=True)

    def __post_init__(self) -> None:
        """Validate the fields, also for callers that do not use type checking."""
        name: object = self.name
        if not isinstance(name, str):
            msg = f"name must be a string, got {type(name).__name__}"
            raise TypeError(msg)
        if not name.strip():
            msg = "name must not be empty"
            raise ValueError(msg)
        orientation: object = self.higher_is_better
        if isinstance(orientation, np.bool_):
            orientation = bool(orientation)
            object.__setattr__(self, "higher_is_better", orientation)
        if not isinstance(orientation, bool):
            msg = f"higher_is_better must be a bool, got {type(orientation).__name__}"
            raise TypeError(msg)
        bounds: object = self.bounds
        if not isinstance(bounds, tuple) or len(bounds) != 2:
            msg = f"bounds must be a pair (lower, upper), got {bounds!r}"
            raise ValueError(msg)
        lower, upper = self.bounds
        for side, bound in (("lower", lower), ("upper", upper)):
            if bound is not None and (
                isinstance(bound, bool) or not isinstance(bound, int | float | np.number)
            ):
                msg = f"the {side} bound must be a number or None, got {bound!r}"
                raise TypeError(msg)
            if bound is not None and not math.isfinite(bound):
                msg = f"the {side} bound must be finite or None, got {bound}"
                raise ValueError(msg)
        if lower is not None and upper is not None and not lower < upper:
            msg = f"the lower bound must be below the upper bound, got {self.bounds!r}"
            raise ValueError(msg)
        # Bounds given as NumPy scalars are stored as Python floats, so that what is computed
        # from them, such as the flag of a clipped quantile, is a plain value too.
        plain = tuple(None if bound is None else float(bound) for bound in (lower, upper))
        object.__setattr__(self, "bounds", plain)

    def check_runs(self, values: ArrayLike, *, name: str = "values") -> NDArray[np.float64]:
        """Return the per-run values as an array, after checking them against the bounds.

        Parameters
        ----------
        values : array_like
            One value of the metric per run.
        name : str, default "values"
            Name of the argument, used in error messages.

        Returns
        -------
        numpy.ndarray
            A one-dimensional ``float64`` copy of ``values``.

        Raises
        ------
        ValueError
            If ``values`` is not a valid set of runs or a value lies outside the bounds. A value
            outside the bounds usually means a unit mismatch, such as a percentage given for a rate.
        """
        array = as_runs(values, name=name)
        lower, upper = self.bounds
        if lower is not None and np.any(array < lower):
            msg = f"{name} has values below the lower bound {lower} of {self.name}"
            raise ValueError(msg)
        if upper is not None and np.any(array > upper):
            msg = f"{name} has values above the upper bound {upper} of {self.name}"
            raise ValueError(msg)
        return array

    def best(self, values: ArrayLike) -> float:
        """Return the best value: the maximum if higher is better, the minimum otherwise."""
        array = self.check_runs(values)
        return float(np.max(array) if self.higher_is_better else np.min(array))

    def worst(self, values: ArrayLike) -> float:
        """Return the worst value: the minimum if higher is better, the maximum otherwise."""
        array = self.check_runs(values)
        return float(np.min(array) if self.higher_is_better else np.max(array))

    def reported_level(
        self,
        *,
        upper: float = defaults.UPPER_QUANTILE,
        lower: float = defaults.LOWER_QUANTILE,
    ) -> float:
        """Return the quantile level reported for this metric.

        It is the upper tail for a higher-is-better metric (the P90) and the lower tail otherwise
        (the P10), so that the reported quantile is always a demanding but reachable value.

        Parameters
        ----------
        upper : float, default 0.9
            Level used when higher is better.
        lower : float, default 0.1
            Level used when lower is better.

        Returns
        -------
        float
            ``upper`` or ``lower``.

        Raises
        ------
        ValueError
            If the level is not strictly between 0 and 1.
        """
        return as_level(upper if self.higher_is_better else lower, name="the reported level")

    def at_or_better(self, values: ArrayLike, threshold: float | ArrayLike) -> NDArray[np.bool_]:
        """Return, for each run, whether it is at the threshold or better than it.

        Parameters
        ----------
        values : array_like
            One value of the metric per run.
        threshold : float or array_like
            The value to compare with, one for every run or one per run.

        Returns
        -------
        numpy.ndarray of bool
            ``values >= threshold`` if higher is better, ``values <= threshold`` otherwise.
        """
        array = self.check_runs(values)
        limit = np.asarray(threshold, dtype=np.float64)
        if self.higher_is_better:
            return np.asarray(array >= limit, dtype=np.bool_)
        return np.asarray(array <= limit, dtype=np.bool_)

    def clip(self, value: float) -> tuple[float, bool]:
        """Clip a derived value, such as a fitted quantile, to the bounds.

        Parameters
        ----------
        value : float
            The value to clip.

        Returns
        -------
        tuple of (float, bool)
            The clipped value, and whether clipping changed it.
        """
        lower, upper = self.bounds
        clipped = value
        if lower is not None and clipped < lower:
            clipped = lower
        if upper is not None and clipped > upper:
            clipped = upper
        return float(clipped), bool(clipped != value) and not math.isnan(value)

    def clip_array(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Clip an array of derived values, such as simulated quantiles, to the bounds.

        Parameters
        ----------
        values : numpy.ndarray
            The values to clip; the array is not modified.

        Returns
        -------
        numpy.ndarray
            A clipped copy. An open bound leaves its side as it is.
        """
        lower, upper = self.bounds
        clipped = np.asarray(values, dtype=np.float64)
        if lower is not None:
            clipped = np.maximum(clipped, lower)
        if upper is not None:
            clipped = np.minimum(clipped, upper)
        return np.array(clipped, dtype=np.float64)

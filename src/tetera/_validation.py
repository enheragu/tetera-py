"""Input validation shared by the analyses."""

import numbers

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_runs(values: ArrayLike, *, name: str = "values", min_runs: int = 1) -> NDArray[np.float64]:
    """Return the per-run values as a one-dimensional float array.

    Parameters
    ----------
    values : array_like
        One value of the metric per run.
    name : str, default "values"
        Name of the argument, used in error messages.
    min_runs : int, default 1
        Minimum number of runs required.

    Returns
    -------
    numpy.ndarray
        A one-dimensional ``float64`` copy of ``values``.

    Raises
    ------
    ValueError
        If ``values`` is not one-dimensional, has fewer than ``min_runs`` runs or contains a value
        that is not finite.
    """
    array = np.array(values, dtype=np.float64)
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional, got shape {array.shape}"
        raise ValueError(msg)
    if array.size < min_runs:
        msg = f"{name} needs at least {min_runs} runs, got {array.size}"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} contains values that are not finite (NaN or infinity)"
        raise ValueError(msg)
    return array


def as_level(q: float, *, name: str = "q") -> float:
    """Return a probability level strictly between 0 and 1.

    Parameters
    ----------
    q : float
        The level, for example 0.9 for a 90th percentile.
    name : str, default "q"
        Name of the argument, used in error messages.

    Returns
    -------
    float
        ``q`` as a Python float.

    Raises
    ------
    ValueError
        If ``q`` is not strictly between 0 and 1.
    """
    level = float(q)
    if not 0.0 < level < 1.0:
        msg = f"{name} must be strictly between 0 and 1, got {q}"
        raise ValueError(msg)
    return level


def as_unit_matrix(values: ArrayLike, *, name: str = "values") -> NDArray[np.float64]:
    """Return a (units, seeds) matrix of per-run values, with NaN marking a missing run.

    Parameters
    ----------
    values : array_like
        One row per evaluation unit (subject, fold, test problem) and one column per seed.
    name : str, default "values"
        Name of the argument, used in error messages.

    Returns
    -------
    numpy.ndarray
        A two-dimensional ``float64`` copy of ``values``.

    Raises
    ------
    ValueError
        If ``values`` is not two-dimensional, contains an infinite value, or has no value at all.
    """
    matrix = np.array(values, dtype=np.float64)
    if matrix.ndim != 2:
        msg = f"{name} must be a (units, seeds) matrix, got shape {matrix.shape}"
        raise ValueError(msg)
    if np.any(np.isinf(matrix)):
        msg = f"{name} contains infinite values; mark missing runs with NaN"
        raise ValueError(msg)
    if np.all(np.isnan(matrix)):
        msg = f"{name} has no runs"
        raise ValueError(msg)
    return matrix


def check_alpha(alpha: float, *, name: str = "alpha") -> None:
    """Raise unless ``alpha`` is a significance level strictly between 0 and 0.5.

    Parameters
    ----------
    alpha : float
        The level of a test, or one minus the level of a two-sided interval.
    name : str, default "alpha"
        Name of the argument, used in error messages.

    Raises
    ------
    ValueError
        If ``alpha`` is not strictly between 0 and 0.5, which includes NaN.
    """
    if not 0.0 < alpha < 0.5:
        msg = f"{name} must be strictly between 0 and 0.5, got {alpha}"
        raise ValueError(msg)


def check_resamples(n_resamples: object, *, minimum: int = 1, name: str = "n_resamples") -> None:
    """Raise unless ``n_resamples`` is an integer of at least ``minimum``.

    Parameters
    ----------
    n_resamples : int
        Number of resamples, simulations or draws.
    minimum : int, default 1
        Smallest number accepted: 2 when a spread or a percentile is taken over the resamples.
    name : str, default "n_resamples"
        Name of the argument, used in error messages.

    Raises
    ------
    TypeError
        If ``n_resamples`` is not an integer.
    ValueError
        If ``n_resamples`` is below ``minimum``.
    """
    if isinstance(n_resamples, bool | np.bool_) or not isinstance(n_resamples, numbers.Integral):
        msg = f"{name} must be an integer, got {n_resamples!r}"
        raise TypeError(msg)
    if int(n_resamples) < minimum:
        msg = f"{name} must be at least {minimum}, got {n_resamples}"
        raise ValueError(msg)


def has_spread(values: ArrayLike, *, tolerance: float = 0.0) -> bool:
    """Return whether the values are not all the same.

    The range is compared with zero, not the standard deviation: the standard deviation of equal
    values is a rounding residue of about 1e-16 times their size, and not exactly zero, so a test
    of ``sd == 0`` misses constant values such as 0.1 or 0.7.

    Parameters
    ----------
    values : array_like
        The values, of any shape. Missing values (NaN) are ignored.
    tolerance : float, default 0.0
        Range, as a share of the largest absolute value, up to which the values count as equal.
        Zero suits observed runs, where equal runs are identical; computed values such as means
        need a small tolerance, because equal means differ by their rounding.

    Returns
    -------
    bool
        ``False`` when fewer than two values are present or all of them are equal.
    """
    array = np.asarray(values, dtype=np.float64)
    present = array[~np.isnan(array)]
    if present.size < 2:
        return False
    return bool(np.ptp(present) > tolerance * float(np.max(np.abs(present))))


def check_ddof(ddof: int, n_runs: int) -> None:
    """Raise unless ``ddof`` leaves degrees of freedom to a scale fitted to ``n_runs`` runs.

    Parameters
    ----------
    ddof : int
        Delta degrees of freedom of the fitted scale.
    n_runs : int
        The smallest number of runs that the scale is fitted to.

    Raises
    ------
    ValueError
        If ``ddof`` is negative or not below ``n_runs``.
    """
    if ddof < 0 or ddof >= n_runs:
        msg = f"ddof must be between 0 and the smallest number of runs ({n_runs}), got {ddof}"
        raise ValueError(msg)


def as_resamples(
    resamples: ArrayLike, n_items: int, *, name: str = "resamples"
) -> NDArray[np.intp]:
    """Return resamples of items as a (resamples, size) matrix of positions into the items.

    Parameters
    ----------
    resamples : array_like
        One resample per row, as integer positions of the items it takes.
    n_items : int
        Number of items the positions refer to.
    name : str, default "resamples"
        Name of the argument, used in error messages.

    Returns
    -------
    numpy.ndarray
        The positions, as ``intp``.

    Raises
    ------
    ValueError
        If ``resamples`` is not a matrix of at least two rows, holds values that are not integers,
        or holds positions outside the items.
    """
    array = np.asarray(resamples)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        msg = f"{name} must be a (resamples, size) matrix with at least 2 resamples, got shape {array.shape}"
        raise ValueError(msg)
    if not np.issubdtype(array.dtype, np.integer):
        msg = f"{name} must hold integer positions of the items, got dtype {array.dtype}"
        raise ValueError(msg)
    if array.min() < 0 or array.max() >= n_items:
        msg = f"{name} holds positions outside the {n_items} items"
        raise ValueError(msg)
    return array.astype(np.intp, copy=False)

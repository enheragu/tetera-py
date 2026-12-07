"""Distribution families of the runs: fit, quantile, probability, draws and likelihood.

The families are few and grouped by the shape they give to the runs, because within a group they
are nearly interchangeable with the numbers of runs a study can afford:

- symmetric: ``"normal"``;
- skewed upward on the scale of the metric: ``"lognormal"`` and ``"gamma"``, for positive values;
- skewed with respect to the bound in the direction of improvement: ``"lognormal_to_bound"`` and
  ``"gamma_to_bound"``, fitted to the distance between each run and that bound (``1 - accuracy``
  for an accuracy, the error itself for an error bounded below by zero), and, for a metric with
  both bounds, ``"logit_normal"`` and ``"beta"`` on the metric rescaled to ``[0, 1]``.

The bounds come from the :class:`~tetera.metric.Metric`, so the families that need them require
it. Every family has two parameters, so the likelihoods of different families are comparable as
they are, and their ranking is the ranking by AIC. The families built on a normal scale (normal,
lognormal, lognormal to bound, logit-normal) use ``ddof`` in the scale of their quantiles and
draws, as the rest of the package does; the gamma and beta families, and every
likelihood, use the maximum-likelihood fit.

The functions work on one set of runs or on many at once, one per row, so that simulations can
refit every family to every simulated set.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats

from tetera import defaults
from tetera._serialize import plain_dict
from tetera._validation import as_runs
from tetera.metric import Metric

__all__ = [
    "FAMILIES",
    "Family",
    "FittedFamily",
    "candidates",
    "fit",
    "support_problem",
]

Family = Literal[
    "normal", "lognormal", "gamma", "lognormal_to_bound", "gamma_to_bound", "logit_normal", "beta"
]
FAMILIES: tuple[Family, ...] = (
    "normal",
    "lognormal",
    "gamma",
    "lognormal_to_bound",
    "gamma_to_bound",
    "logit_normal",
    "beta",
)
"""Every family, in the order of the shape groups."""

_Base = Literal["normal", "gamma", "beta"]
_BASE_OF: dict[str, _Base] = {
    "normal": "normal",
    "lognormal": "normal",
    "gamma": "gamma",
    "lognormal_to_bound": "normal",
    "gamma_to_bound": "gamma",
    "logit_normal": "normal",
    "beta": "beta",
}
_NEWTON_STEPS = 100
_NEWTON_TOLERANCE = 1e-12


@dataclass(frozen=True)
class _Scale:
    """The map from the metric to the scale where a family is a normal, gamma or beta."""

    family: Family
    lower: float | None
    upper: float | None
    higher_is_better: bool

    @property
    def increasing(self) -> bool:
        """Whether the transformed value grows with the metric."""
        if self.family in ("lognormal_to_bound", "gamma_to_bound"):
            return not self.higher_is_better
        return True

    @property
    def support(self) -> tuple[float, float]:
        """The values of the metric that the family can produce."""
        if self.family == "normal":
            return -math.inf, math.inf
        if self.family in ("lognormal", "gamma"):
            return 0.0, math.inf
        if self.family in ("lognormal_to_bound", "gamma_to_bound"):
            bound = self.bound
            return (-math.inf, bound) if self.higher_is_better else (bound, math.inf)
        return self.low, self.high

    @property
    def low(self) -> float:
        """The lower bound, for the families that need both."""
        if self.lower is None:  # pragma: no cover - guarded by support_problem
            msg = f"the {self.family} family needs a lower bound"
            raise ValueError(msg)
        return float(self.lower)

    @property
    def high(self) -> float:
        """The upper bound, for the families that need both."""
        if self.upper is None:  # pragma: no cover - guarded by support_problem
            msg = f"the {self.family} family needs an upper bound"
            raise ValueError(msg)
        return float(self.upper)

    @property
    def bound(self) -> float:
        """The bound in the direction of improvement."""
        value = self.upper if self.higher_is_better else self.lower
        if value is None:  # pragma: no cover - guarded by support_problem
            msg = f"the {self.family} family needs the bound in the direction of improvement"
            raise ValueError(msg)
        return float(value)

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map runs to the scale of the base distribution."""
        if self.family in ("normal", "gamma"):
            return x
        if self.family == "lognormal":
            return np.log(x)
        if self.family in ("lognormal_to_bound", "gamma_to_bound"):
            distance = self.bound - x if self.higher_is_better else x - self.bound
            return np.log(distance) if self.family == "lognormal_to_bound" else distance
        unit = (x - self.low) / (self.high - self.low)
        return np.asarray(special.logit(unit) if self.family == "logit_normal" else unit)

    def backward(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map values of the base distribution back to the metric."""
        if self.family in ("normal", "gamma"):
            return y
        if self.family == "lognormal":
            return np.exp(y)
        if self.family in ("lognormal_to_bound", "gamma_to_bound"):
            distance = np.exp(y) if self.family == "lognormal_to_bound" else y
            return self.bound - distance if self.higher_is_better else self.bound + distance
        unit = np.asarray(special.expit(y) if self.family == "logit_normal" else y)
        result: NDArray[np.float64] = self.low + (self.high - self.low) * unit
        return result

    def log_jacobian(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum over each row of ``log |dy/dx|``, the change of variables of the likelihood."""
        if self.family in ("normal", "gamma"):
            return np.zeros(x.shape[0])
        if self.family == "lognormal":
            return -np.log(x).sum(axis=1)
        if self.family == "lognormal_to_bound":
            distance = self.bound - x if self.higher_is_better else x - self.bound
            return -np.log(distance).sum(axis=1)
        if self.family == "gamma_to_bound":
            return np.zeros(x.shape[0])
        width = self.high - self.low
        n = x.shape[1]
        if self.family == "beta":
            return np.full(x.shape[0], -n * math.log(width))
        unit = (x - self.low) / width
        result: NDArray[np.float64] = -np.log(unit * (1.0 - unit)).sum(axis=1) - n * math.log(width)
        return result


@dataclass(frozen=True)
class FittedFamily:
    """A family fitted to one set of runs.

    Attributes
    ----------
    family : str
        The family.
    params : tuple of float
        Parameters on the scale of its base distribution: mean and SD of the normal (the SD with
        ``ddof``), shape and scale of the gamma, or the two shapes of the beta.
    ddof : int
        Delta degrees of freedom of the SD, for the families on a normal scale.
    log_likelihood : float
        Log-likelihood of the runs at the maximum-likelihood fit, on the scale of the metric.
    n_runs : int
        Runs fitted.
    """

    family: Family
    params: tuple[float, float]
    ddof: int
    log_likelihood: float
    n_runs: int
    lower: float | None
    upper: float | None
    higher_is_better: bool

    @property
    def aic(self) -> float:
        """Akaike's information criterion, ``4 - 2 log-likelihood`` for two parameters."""
        return 4.0 - 2.0 * self.log_likelihood

    def quantile(self, q: float) -> float:
        """Return the quantile of the metric at level ``q`` under the fit."""
        scale = self._scale()
        level = q if scale.increasing else 1.0 - q
        base = _base_ppf(_BASE_OF[self.family], self._params(), np.array([level]))
        return float(scale.backward(base)[0])

    def cdf(self, x: float) -> float:
        """Return the probability that a run is at or below ``x``."""
        scale = self._scale()
        low, high = scale.support
        if x <= low:
            return 0.0
        if x >= high:
            return 1.0
        y = scale.forward(np.array([float(x)]))
        below = float(_base_cdf(_BASE_OF[self.family], self._params(), y)[0])
        return below if scale.increasing else 1.0 - below

    def sample(self, generator: np.random.Generator, size: tuple[int, ...]) -> NDArray[np.float64]:
        """Draw runs from the fit."""
        base = _base_sample(_BASE_OF[self.family], self._params(), size, generator)
        return self._scale().backward(base)

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "family": self.family,
                "params": list(self.params),
                "ddof": self.ddof,
                "log_likelihood": self.log_likelihood,
                "aic": self.aic,
                "n_runs": self.n_runs,
            }
        )

    def _scale(self) -> _Scale:
        return _Scale(self.family, self.lower, self.upper, self.higher_is_better)

    def _params(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return np.array([self.params[0]]), np.array([self.params[1]])


def support_problem(values: ArrayLike, family: str, metric: Metric | None = None) -> str | None:
    """Return why ``family`` cannot be fitted to the runs, or None when it can.

    Parameters
    ----------
    values : array_like
        The runs.
    family : str
        One of :data:`FAMILIES`.
    metric : Metric, optional
        Needed by the families defined from the bounds of the metric.

    Returns
    -------
    str or None
    """
    array = np.asarray(values, dtype=np.float64)
    if family not in FAMILIES:
        return f"family must be one of {FAMILIES}, got {family!r}"
    if family == "normal":
        return None
    if family in ("lognormal", "gamma"):
        return None if np.all(array > 0) else f"the {family} family needs strictly positive values"
    if metric is None:
        return f"the {family} family is defined from the bounds of a metric; pass one"
    lower, upper = metric.bounds
    if family in ("lognormal_to_bound", "gamma_to_bound"):
        bound = upper if metric.higher_is_better else lower
        if bound is None:
            return f"the {family} family needs the bound in the direction of improvement"
        distance = bound - array if metric.higher_is_better else array - bound
        if np.any(distance <= 0):
            return f"the {family} family needs every run strictly short of the bound {bound}"
        return None
    if lower is None or upper is None:
        return f"the {family} family needs a metric with both bounds"
    if np.any(array <= lower) or np.any(array >= upper):
        return f"the {family} family needs every run strictly inside the bounds"
    return None


def candidates(values: ArrayLike, metric: Metric) -> tuple[Family, ...]:
    """Return the families that suit the runs and the bounds of the metric.

    The normal always; the lognormal and the gamma for positive runs; the families to the bound
    when the bound in the direction of improvement is known and no run reaches it, unless they
    coincide with the lognormal and the gamma (an error bounded below by zero); the logit-normal
    and the beta when both bounds are known and every run lies strictly inside them.

    Parameters
    ----------
    values : array_like
        The runs, pooled over conditions if there are several.
    metric : Metric
        The metric, with its orientation and bounds.

    Returns
    -------
    tuple of str
    """
    array = metric.check_runs(values)
    chosen = [f for f in FAMILIES if support_problem(array, f, metric) is None]
    lower = metric.bounds[0]
    if not metric.higher_is_better and lower == 0.0:
        chosen = [f for f in chosen if f not in ("lognormal_to_bound", "gamma_to_bound")]
    return tuple(chosen)


def fit(
    values: ArrayLike,
    family: Family,
    *,
    metric: Metric | None = None,
    ddof: int = defaults.DDOF,
) -> FittedFamily:
    """Fit a family to the runs.

    Parameters
    ----------
    values : array_like
        The runs, at least 2, with some spread.
    family : str
        One of :data:`FAMILIES`.
    metric : Metric, optional
        Needed by the families defined from the bounds of the metric; it also checks the runs.
    ddof : int, default 1
        Delta degrees of freedom of the SD of the families on a normal scale.

    Returns
    -------
    FittedFamily

    Raises
    ------
    ValueError
        If the family is unknown or does not suit the runs, or the runs are too few or constant.

    Examples
    --------
    >>> from tetera import Metric
    >>> acc = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> fitted = fit([0.95, 0.96, 0.97, 0.94, 0.96], "lognormal_to_bound", metric=acc)
    >>> round(fitted.quantile(0.9), 4)
    0.9694
    """
    array = metric.check_runs(values) if metric is not None else as_runs(values)
    problem = support_problem(array, family, metric)
    if problem is not None:
        raise ValueError(problem)
    if array.size < 2 or np.ptp(array) == 0:
        msg = "a family needs at least 2 runs with some spread"
        raise ValueError(msg)
    if not 0 <= ddof < array.size:
        msg = f"ddof must be between 0 and n_runs - 1 = {array.size - 1}, got {ddof}"
        raise ValueError(msg)
    rows = array[None, :]
    first, second = _fit_rows(rows, family, metric, ddof)
    return FittedFamily(
        family=family,
        params=(float(first[0]), float(second[0])),
        ddof=ddof,
        log_likelihood=float(_log_likelihood_rows(rows, family, metric)[0]),
        n_runs=int(array.size),
        lower=None if metric is None else metric.bounds[0],
        upper=None if metric is None else metric.bounds[1],
        higher_is_better=True if metric is None else metric.higher_is_better,
    )


def _fit_rows(
    rows: NDArray[np.float64], family: Family, metric: Metric | None, ddof: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit ``family`` to each row; the rows must suit the family."""
    y = _scale_of(family, metric).forward(rows)
    base = _BASE_OF[family]
    if base == "normal":
        return y.mean(axis=1), y.std(axis=1, ddof=ddof)
    if base == "gamma":
        return _gamma_mle(y)
    return _beta_mle(y)


def _log_likelihood_rows(
    rows: NDArray[np.float64], family: Family, metric: Metric | None
) -> NDArray[np.float64]:
    """Return the maximized log-likelihood of each row; ``-inf`` where the family cannot apply."""
    scale = _scale_of(family, metric)
    low, high = scale.support
    valid = np.all((rows > low) & (rows < high), axis=1)
    result = np.full(rows.shape[0], -np.inf)
    if not np.any(valid):
        return result
    x = rows[valid]
    y = scale.forward(x)
    n = x.shape[1]
    base = _BASE_OF[family]
    if base == "normal":
        sd = y.std(axis=1)
        with np.errstate(divide="ignore"):
            core = -0.5 * n * (math.log(2.0 * math.pi) + 2.0 * np.log(sd) + 1.0)
    elif base == "gamma":
        shape, theta = _gamma_mle(y)
        core = (
            (shape - 1.0) * np.log(y).sum(axis=1)
            - y.sum(axis=1) / theta
            - n * (special.gammaln(shape) + shape * np.log(theta))
        )
    else:
        a, b = _beta_mle(y)
        core = (
            (a - 1.0) * np.log(y).sum(axis=1)
            + (b - 1.0) * np.log1p(-y).sum(axis=1)
            - n * special.betaln(a, b)
        )
    result[valid] = core + scale.log_jacobian(x)
    return result


def _quantile_rows(
    params: tuple[NDArray[np.float64], NDArray[np.float64]],
    family: Family,
    metric: Metric | None,
    q: float,
) -> NDArray[np.float64]:
    """Return the quantile of the metric at level ``q`` for each fitted row."""
    scale = _scale_of(family, metric)
    level = q if scale.increasing else 1.0 - q
    base = _base_ppf(_BASE_OF[family], params, np.full(params[0].shape, level))
    return scale.backward(base)


def _fitted_quantile_rows(
    rows: NDArray[np.float64], family: Family, metric: Metric | None, q: float, ddof: int
) -> NDArray[np.float64]:
    """Fit ``family`` to each row and return its quantile; a row without spread is its value."""
    if family in ("normal", "lognormal"):
        return _quantile_rows(_fit_rows(rows, family, metric, ddof), family, metric, q)
    values: NDArray[np.float64] = np.array(rows[:, 0], dtype=np.float64)
    spread = np.ptp(rows, axis=1) > 0
    if np.any(spread):
        params = _fit_rows(rows[spread], family, metric, ddof)
        values[spread] = _quantile_rows(params, family, metric, q)
    return values


def _scale_of(family: Family, metric: Metric | None) -> _Scale:
    if metric is None:
        return _Scale(family, None, None, True)
    return _Scale(family, metric.bounds[0], metric.bounds[1], metric.higher_is_better)


def _base_ppf(
    base: _Base, params: tuple[NDArray[np.float64], NDArray[np.float64]], p: NDArray[np.float64]
) -> NDArray[np.float64]:
    first, second = params
    if base == "normal":
        result: NDArray[np.float64] = first + second * special.ndtri(p)
        return result
    if base == "gamma":
        return np.asarray(stats.gamma.ppf(p, first, scale=second), dtype=np.float64)
    return np.asarray(stats.beta.ppf(p, first, second), dtype=np.float64)


def _base_cdf(
    base: _Base, params: tuple[NDArray[np.float64], NDArray[np.float64]], y: NDArray[np.float64]
) -> NDArray[np.float64]:
    first, second = params
    if base == "normal":
        return np.asarray(special.ndtr((y - first) / second), dtype=np.float64)
    if base == "gamma":
        return np.asarray(stats.gamma.cdf(y, first, scale=second), dtype=np.float64)
    return np.asarray(stats.beta.cdf(y, first, second), dtype=np.float64)


def _base_sample(
    base: _Base,
    params: tuple[NDArray[np.float64], NDArray[np.float64]],
    size: tuple[int, ...],
    generator: np.random.Generator,
) -> NDArray[np.float64]:
    first, second = float(params[0][0]), float(params[1][0])
    if base == "normal":
        return generator.normal(first, second, size)
    if base == "gamma":
        return generator.gamma(first, second, size)
    return generator.beta(first, second, size)


def _gamma_mle(y: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Maximum-likelihood shape and scale of a gamma with location zero, for each row.

    The shape solves ``log a - digamma(a) = log(mean) - mean(log)`` by Newton's method on
    ``log a``, from the approximation of Minka (2002).
    """
    mean = y.mean(axis=1)
    s = np.maximum(np.log(mean) - np.log(y).mean(axis=1), 1e-300)
    log_a = np.log((3.0 - s + np.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s))
    for _ in range(_NEWTON_STEPS):
        a = np.exp(log_a)
        residual = np.log(a) - special.digamma(a) - s
        slope = (1.0 / a - special.polygamma(1, a)) * a
        step = np.clip(residual / slope, -1.0, 1.0)
        log_a = log_a - step
        if np.all(np.abs(step) < _NEWTON_TOLERANCE):
            break
    shape = np.exp(log_a)
    return shape, mean / shape


def _beta_mle(y: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Maximum-likelihood shapes of a beta on ``[0, 1]``, for each row.

    Newton's method on the logarithms of the shapes solves the two likelihood equations
    ``digamma(a) - digamma(a + b) = mean(log y)`` and ``digamma(b) - digamma(a + b) =
    mean(log(1 - y))``, from the method-of-moments estimate.
    """
    g1, g2 = np.log(y).mean(axis=1), np.log1p(-y).mean(axis=1)
    mean, var = y.mean(axis=1), y.var(axis=1)
    common = np.where(var > 0, mean * (1.0 - mean) / np.where(var > 0, var, 1.0) - 1.0, 1.0)
    common = np.where(common > 0, common, 1.0)
    log_a, log_b = np.log(mean * common), np.log((1.0 - mean) * common)
    for _ in range(_NEWTON_STEPS):
        a, b = np.exp(log_a), np.exp(log_b)
        total = special.polygamma(1, a + b)
        f1 = special.digamma(a) - special.digamma(a + b) - g1
        f2 = special.digamma(b) - special.digamma(a + b) - g2
        j11, j22, j12 = special.polygamma(1, a) - total, special.polygamma(1, b) - total, -total
        j11, j12a, j12b, j22 = j11 * a, j12 * b, j12 * a, j22 * b
        det = j11 * j22 - j12a * j12b
        step_a = np.clip((f1 * j22 - f2 * j12a) / det, -1.0, 1.0)
        step_b = np.clip((f2 * j11 - f1 * j12b) / det, -1.0, 1.0)
        log_a, log_b = log_a - step_a, log_b - step_b
        if np.all(np.abs(step_a) < _NEWTON_TOLERANCE) and np.all(
            np.abs(step_b) < _NEWTON_TOLERANCE
        ):
            break
    return np.exp(log_a), np.exp(log_b)


def _as_family(family: str, *, allowed: Sequence[str] = FAMILIES) -> Family:
    """Return ``family`` as a :data:`Family`, or raise when it is not one of ``allowed``."""
    if family not in allowed:
        msg = f"family must be one of {tuple(allowed)}, got {family!r}"
        raise ValueError(msg)
    chosen: Family = family  # type: ignore[assignment]
    return chosen

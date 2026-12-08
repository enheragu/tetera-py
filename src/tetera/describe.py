"""How to summarize a set of runs.

The runs of one condition are a sample from the distribution of outcomes that the training
randomness produces. This module reports that sample: its centre and spread, its best run, and a
quantile of a distribution fitted to it, which uses every run instead of only the extreme ones.

References
----------
.. [1] Heredia-Aguado, E. et al. The Impact of Performance Variability on Neural Network
   Evaluation and its Implications for Model Design. Manuscript submitted for publication (2026).
   The P90 of a fitted normal as the reference statistic.
.. [2] Heredia-Aguado, E. et al. Training Variability as a Threat to Conclusion Validity: A
   Variance-Aware Evaluation Methodology Illustrated on the CPC18 Choice Prediction Benchmark.
   Manuscript submitted for publication (2026). The P10 of a fitted lognormal for a zero-bounded
   error, and its fit check.
"""

import functools
import inspect
import logging
import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from tetera import defaults
from tetera import families as fam
from tetera._serialize import plain_dict
from tetera._validation import as_level, as_runs, check_alpha, check_ddof, check_resamples
from tetera.exceptions import SmallSampleWarning, TeteraWarning
from tetera.families import FAMILIES, Family
from tetera.metric import Metric

logger = logging.getLogger(__name__)

__all__ = [
    "FamilyDiscrimination",
    "FamilyFit",
    "FamilyFitTest",
    "FamilyReport",
    "FittedQuantile",
    "Interval",
    "PooledSD",
    "Summary",
    "TailRate",
    "empirical_quantile",
    "expected_coverage",
    "family_check",
    "family_discrimination",
    "family_fit_test",
    "fitted_quantile",
    "fitted_quantiles",
    "pool_sds",
    "pooled_sd",
    "quantile_ci",
    "sd_ci",
    "shapiro_p_without_ties",
    "summarize",
    "tail_rate",
]

CandidateFamily = Family
"""Kept for readability in the signatures of the family checks: any family of :mod:`tetera.families`."""


@dataclass(frozen=True)
class FittedQuantile:
    """A quantile of a distribution fitted to the runs.

    Attributes
    ----------
    q : float
        Level of the quantile, for example 0.9.
    value : float
        The quantile, clipped to the bounds of the metric when ``clipped`` is true.
    family : str
        Distribution family of the fit, one of :data:`tetera.families.FAMILIES`.
    ddof : int
        Delta degrees of freedom of the fitted scale.
    n_runs : int
        Number of runs the fit used.
    clipped : bool
        Whether the fitted value fell outside the bounds and was clipped.
    """

    q: float
    value: float
    family: Family
    ddof: int
    n_runs: int
    clipped: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class Summary:
    """Summary of the runs of one condition.

    Attributes
    ----------
    metric_name : str
        Name of the metric.
    higher_is_better : bool
        Orientation of the metric.
    n_runs : int
        Number of runs.
    mean : float
        Mean of the runs.
    sd : float
        Sample standard deviation of the runs (``ddof=1``), whatever the ``ddof`` of the fit.
    median : float
        Median of the runs.
    best : float
        Best run, according to the orientation of the metric.
    worst : float
        Worst run, according to the orientation of the metric.
    quantile : FittedQuantile
        The reported quantile: the P90 when higher is better, the P10 otherwise, by default.
    share_at_or_beyond : float
        Fraction of runs at the fitted quantile or better than it. For a well-fitted P90 or P10
        it is close to 0.1; this is the fit check of the CPC18 study.
    """

    metric_name: str
    higher_is_better: bool
    n_runs: int
    mean: float
    sd: float
    median: float
    best: float
    worst: float
    quantile: FittedQuantile
    share_at_or_beyond: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


def empirical_quantile(values: ArrayLike, q: float) -> float:
    """Return the empirical quantile of the runs (linear interpolation).

    With few runs the empirical quantile of an upper or lower tail is set almost entirely by the
    most extreme run; :func:`fitted_quantile` uses every run instead.

    Parameters
    ----------
    values : array_like
        One value of the metric per run.
    q : float
        Level of the quantile, strictly between 0 and 1.

    Returns
    -------
    float
        The quantile, as computed by :func:`numpy.quantile` with its default linear method.
    """
    array = as_runs(values)
    return float(np.quantile(array, as_level(q)))


def fitted_quantile(
    values: ArrayLike,
    q: float,
    *,
    family: Family = "normal",
    metric: Metric | None = None,
    ddof: int = defaults.DDOF,
    clip: bool = True,
) -> FittedQuantile:
    """Return a quantile of a distribution fitted to the runs.

    For the normal family the quantile is ``mean + z_q * sd``. For the lognormal family it is
    ``exp(mean(log x) + z_q * sd(log x))``, which suits an error bounded below by zero whose spread
    is not small compared with its distance to the bound [2]_. The scale uses ``ddof`` delta
    degrees of freedom. The other families of :mod:`tetera.families` take the quantile of their
    fit; those defined from the bounds of the metric, such as the lognormal of the distance to the
    bound in the direction of improvement, need ``metric``.

    Parameters
    ----------
    values : array_like
        One value of the metric per run.
    q : float
        Level of the quantile, strictly between 0 and 1.
    family : str, default "normal"
        Distribution family of the fit, one of :data:`tetera.families.FAMILIES`. The lognormal
        needs strictly positive values.
    metric : Metric, optional
        When given, the runs are checked against its bounds, and the quantile is clipped to them
        if ``clip`` is true.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale. The CPC18 study used 0, the
        maximum-likelihood fit of the lognormal.
    clip : bool, default True
        Whether to clip the quantile to the bounds of ``metric``.

    Returns
    -------
    FittedQuantile
        The quantile and how it was obtained.

    Raises
    ------
    ValueError
        If there are fewer than two runs, ``ddof`` leaves no degrees of freedom, ``family`` is not
        known, or the lognormal receives a value that is not strictly positive.

    Warns
    -----
    SmallSampleWarning
        With fewer than three runs, where a fitted quantile is too unstable to compare conditions.

    Examples
    --------
    >>> round(fitted_quantile([0.70, 0.72, 0.71, 0.73, 0.69], 0.9).value, 4)
    0.7303
    """
    array = metric.check_runs(values) if metric is not None else as_runs(values)
    level = as_level(q)
    n_runs = int(array.size)
    _check_quantile_fit(n_runs, family, ddof)
    if family in ("normal", "lognormal"):
        value = _fitted_value(array, float(stats.norm.ppf(level)), family, ddof)
    else:
        value = fam.fit(array, family, metric=metric, ddof=ddof).quantile(level)
    clipped = False
    if metric is not None and clip:
        fitted = value
        value, clipped = metric.clip(value)
        if clipped:
            logger.info(
                "fitted %s quantile at level %.3g, %.6g, clipped to the bounds of %s: %.6g",
                family,
                level,
                fitted,
                metric.name,
                value,
            )
    return FittedQuantile(
        q=level, value=value, family=family, ddof=ddof, n_runs=n_runs, clipped=clipped
    )


def fitted_quantiles(
    runs: ArrayLike,
    q: float,
    *,
    family: Family = "normal",
    metric: Metric | None = None,
    ddof: int = defaults.DDOF,
    clip: bool = True,
) -> NDArray[np.float64]:
    """Return the fitted quantile of each row of a matrix of runs.

    It is :func:`fitted_quantile` for many sets of runs at once: the resamples of a Bootstrap, or
    the points of a curve measured in every run, such as the P90 of the precision at each recall.
    In a curve the quantile is taken point by point, so the result is not the curve of any run.

    Parameters
    ----------
    runs : array_like
        A (sets, runs) matrix, with one set of runs per row and the same number of runs in all.
        Curves stored with one run per row are passed transposed.
    q : float
        Level of the quantile, strictly between 0 and 1.
    family : str, default "normal"
        Distribution family of the fits, as in :func:`fitted_quantile`.
    metric : Metric, optional
        When given, the runs are checked against its bounds, and the quantiles are clipped to them
        if ``clip`` is true. The families defined from the bounds need it.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.
    clip : bool, default True
        Whether to clip the quantiles to the bounds of ``metric``.

    Returns
    -------
    numpy.ndarray
        One quantile per row. A row whose runs are all equal, as a resample of few runs can be,
        gives their value with every family.

    Raises
    ------
    ValueError
        If ``runs`` is not a matrix with at least two runs per row, a run is not finite, ``ddof``
        leaves no degrees of freedom, or ``family`` is not known or does not suit the runs.

    Warns
    -----
    SmallSampleWarning
        With fewer than three runs per row, as in :func:`fitted_quantile`.

    Examples
    --------
    >>> runs = [[0.70, 0.72, 0.71, 0.73, 0.69], [0.60, 0.63, 0.61, 0.62, 0.64]]
    >>> fitted_quantiles(runs, 0.9).round(4).tolist()
    [0.7303, 0.6403]
    """
    matrix = np.asarray(runs, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1:
        msg = f"runs must be a (sets, runs) matrix with at least one set, got shape {matrix.shape}"
        raise ValueError(msg)
    level = as_level(q)
    n_sets, n_runs = matrix.shape
    _check_quantile_fit(n_runs, family, ddof)
    flat = matrix.ravel()
    flat = (
        metric.check_runs(flat, name="runs") if metric is not None else as_runs(flat, name="runs")
    )
    problem = fam.support_problem(flat, family, metric)
    if problem is not None:
        raise ValueError(problem)
    fitted = fam._fitted_quantile_rows(flat.reshape(matrix.shape), family, metric, level, ddof)
    values = metric.clip_array(fitted) if metric is not None and clip else fitted
    logger.info(
        "fitted %s quantile at level %.3g of %d sets of %d runs; %d clipped to the bounds",
        family,
        level,
        n_sets,
        n_runs,
        np.count_nonzero(values != fitted),
    )
    return values


def _check_quantile_fit(n_runs: int, family: str, ddof: int) -> None:
    """Check the settings of a fitted quantile; warn the caller of the public function if unstable."""
    if n_runs < 2:
        msg = f"a fitted quantile needs at least 2 runs, got {n_runs}"
        raise ValueError(msg)
    if not 0 <= ddof < n_runs:
        msg = f"ddof must be between 0 and n_runs - 1 = {n_runs - 1}, got {ddof}"
        raise ValueError(msg)
    if family not in FAMILIES:
        msg = f"family must be one of {FAMILIES}, got {family!r}"
        raise ValueError(msg)
    if n_runs < defaults.MIN_RUNS_FITTED_QUANTILE:
        warnings.warn(
            f"a fitted quantile from {n_runs} runs is unstable; "
            f"{defaults.MIN_RUNS_FITTED_QUANTILE} or more are advised",
            SmallSampleWarning,
            stacklevel=3,
        )


def _fitted_value(array: NDArray[np.float64], z: float, family: Family, ddof: int) -> float:
    """Return the quantile at standard-normal score ``z`` of the fitted family."""
    if family == "normal":
        return float(array.mean() + z * array.std(ddof=ddof))
    if np.any(array <= 0.0):
        msg = "the lognormal family needs strictly positive values"
        raise ValueError(msg)
    logs = np.log(array)
    return float(np.exp(logs.mean() + z * logs.std(ddof=ddof)))


_NORMAL_SCALE: tuple[Family, ...] = tuple(f for f in FAMILIES if fam._BASE_OF[f] == "normal")
"""The families fitted as a normal on their own scale, by mean and SD."""


def expected_coverage(
    n_runs: int,
    metric: Metric,
    *,
    q: float | None = None,
    family: CandidateFamily = "normal",
    ddof: int = defaults.DDOF,
    leave_one_out: bool = False,
) -> float:
    """Return the share of runs expected at the fitted quantile or better, given the runs.

    A quantile fitted to few runs follows those runs, so the share of runs at it or better is not
    the nominal ``1 - q`` of a P90, or ``q`` of a P10. Counted on the runs it was fitted to, the
    share is lower: a P90 fitted to 5 normal runs leaves 8.7 % of them at it or above on average,
    and with 3 runs none at all. A run compared with the quantile fitted to the other runs of its
    condition lands beyond it more often: 16.7 % of the time with 5 runs. Both shares approach the
    nominal one as the runs grow (9.6 % and 12.9 % with 10 runs, 9.8 % and 11.4 % with 20). They
    are the expectations for the ``coverage`` and ``coverage_loo`` of :func:`family_check`.

    Parameters
    ----------
    n_runs : int
        Runs of the condition, counting the one left out with ``leave_one_out``.
    metric : Metric
        The metric, for its orientation and its reported level.
    q : float, optional
        Level of the quantile; by default :meth:`Metric.reported_level`.
    family : str, default "normal"
        A family fitted as a normal on its own scale: ``"normal"``, ``"lognormal"``,
        ``"lognormal_to_bound"`` or ``"logit_normal"``. The four give the same share.
    ddof : int, default 1
        Delta degrees of freedom of the fitted SD.
    leave_one_out : bool, default False
        Whether each run is compared with the quantile fitted to the other runs.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``n_runs`` is below 2 (3 with ``leave_one_out``), ``ddof`` leaves the fitted SD
        without degrees of freedom, or ``family`` is fitted by maximum likelihood (the gamma and
        beta families), for which the share has no closed form.

    Notes
    -----
    For ``n`` runs from a normal, ``T = (x_i - mean) / s`` (``s`` with ``ddof=1``) lies within
    ``±(n - 1) / sqrt(n)``, and ``n T^2 / (n - 1)^2`` follows a beta distribution with parameters
    ``1/2`` and ``(n - 2) / 2`` [1]_. A run left out of the ``m = n - 1`` others gives
    ``(x_i - mean) / (s sqrt(1 + 1/m))``, a Student t with ``m - 1`` degrees of freedom, with the
    mean and ``s`` of those others. The fitted quantile ``mean + z_q s_ddof`` is a threshold on
    either. The share is that of runs drawn from the family; the clipping of the quantile to the
    bounds of the metric is not part of it.

    References
    ----------
    .. [1] Thompson, W. R. (1935). On a criterion for the rejection of observations and the
       distribution of the ratio of deviation to sample standard deviation. The Annals of
       Mathematical Statistics, 6(4), 214-219.

    Examples
    --------
    >>> accuracy = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> round(expected_coverage(5, accuracy), 4), round(expected_coverage(3, accuracy), 4)
    (0.0867, 0.0)
    >>> round(expected_coverage(5, accuracy, leave_one_out=True), 4)
    0.1674
    """
    given: object = n_runs
    minimum = 3 if leave_one_out else 2
    if isinstance(given, bool) or not isinstance(given, numbers.Integral) or given < minimum:
        msg = f"n_runs must be an integer of at least {minimum}, got {n_runs!r}"
        raise ValueError(msg)
    level = metric.reported_level() if q is None else as_level(q)
    chosen = fam._as_family(family)
    if chosen not in _NORMAL_SCALE:
        msg = (
            f"the {chosen} family is fitted by maximum likelihood, and its expected coverage has "
            f"no closed form; the families fitted as a normal have one: {_NORMAL_SCALE}"
        )
        raise ValueError(msg)
    fitted = int(n_runs) - 1 if leave_one_out else int(n_runs)
    check_ddof(ddof, fitted)
    return _expected_share(
        fitted, _coverage_threshold(level, metric), ddof, leave_one_out=leave_one_out
    )


def _coverage_threshold(level: float, metric: Metric) -> float:
    """Return the standard score beyond which a run is at the fitted quantile or better."""
    z = float(stats.norm.ppf(level))
    return z if metric.higher_is_better else -z


@functools.lru_cache(maxsize=256)
def _expected_share(n_fitted: int, threshold: float, ddof: int, *, leave_one_out: bool) -> float:
    """Return the chance that a normal run lies beyond ``mean + threshold * sd_ddof``.

    The mean and SD are those of ``n_fitted`` runs: the run is one of them, or a new one with
    ``leave_one_out``.
    """
    score = threshold * math.sqrt((n_fitted - 1) / (n_fitted - ddof))
    if leave_one_out:
        return float(stats.t.sf(score / math.sqrt(1.0 + 1.0 / n_fitted), n_fitted - 1))
    return _studentized_sf(score, n_fitted)


def _studentized_sf(score: float, n_runs: int) -> float:
    """Return ``P(T >= score)`` for ``T = (x_i - mean) / s`` of ``n_runs`` normal runs."""
    if score < 0:
        return 1.0 - _studentized_sf(-score, n_runs)
    if n_runs == 2:
        return 0.5 if score <= math.sqrt(0.5) else 0.0
    unit = score * score * n_runs / (n_runs - 1) ** 2
    return 0.5 * float(stats.beta.sf(unit, 0.5, (n_runs - 2) / 2))


def summarize(
    values: ArrayLike,
    metric: Metric,
    *,
    family: Family = "normal",
    q: float | None = None,
    ddof: int = defaults.DDOF,
    clip: bool = True,
) -> Summary:
    """Summarize the runs of one condition.

    Parameters
    ----------
    values : array_like
        One value of the metric per run, at least two.
    metric : Metric
        The metric, with its orientation and bounds.
    family : str, default "normal"
        Distribution family of the reported quantile.
    q : float, optional
        Level of the reported quantile. By default the P90 if higher is better and the P10
        otherwise (:meth:`Metric.reported_level`).
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale. It does not change ``Summary.sd``, which is
        always the sample standard deviation.
    clip : bool, default True
        Whether to clip the quantile to the bounds of the metric.

    Returns
    -------
    Summary
        Mean, sample standard deviation, median, best and worst run, the fitted quantile, and the
        fraction of runs at that quantile or better.

    See Also
    --------
    fitted_quantile : the fitted quantile alone, with the same options.

    Examples
    --------
    >>> accuracy = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> summary = summarize([0.70, 0.72, 0.71, 0.73, 0.69], accuracy)
    >>> summary.best, round(summary.quantile.value, 4)
    (0.73, 0.7303)
    """
    array = metric.check_runs(values)
    level = metric.reported_level() if q is None else as_level(q)
    quantile = fitted_quantile(array, level, family=family, metric=metric, ddof=ddof, clip=clip)
    return Summary(
        metric_name=metric.name,
        higher_is_better=metric.higher_is_better,
        n_runs=int(array.size),
        mean=float(array.mean()),
        sd=float(array.std(ddof=1)),
        median=float(np.median(array)),
        best=metric.best(array),
        worst=metric.worst(array),
        quantile=quantile,
        share_at_or_beyond=float(metric.at_or_better(array, quantile.value).mean()),
    )


@dataclass(frozen=True)
class FamilyFit:
    """How one distribution family fits the runs.

    Attributes
    ----------
    family : str
        The family, one of :data:`tetera.families.FAMILIES`.
    coverage : float or None
        Share of runs at the fitted reported quantile or better, pooled over groups. With many
        runs per group it approaches ``1 - q`` for a P90 and ``q`` for a P10; with few it is
        lower, and ``expected_coverage`` gives the value to compare it with.
    coverage_loo : float or None
        The same, with each run compared with the quantile fitted to the other runs of its group.
        With few runs it is higher than the nominal share (``expected_coverage_loo``).
    n_runs : int
        Runs in ``coverage``.
    n_loo : int
        Runs in ``coverage_loo``.
    n_degenerate : int
        Runs of groups without spread, left out: in them every run ties with the quantile.
    log_likelihood : float or None
        Log-likelihood at the maximum-likelihood fit (two parameters), summed over groups.
    aic : float or None
        Akaike's criterion, ``2 k - 2 log-likelihood`` with two parameters per group. Every family
        has two parameters, so the AIC and the log-likelihood rank them alike.
    n_skipped : int
        Runs of groups that the family cannot describe, such as non-positive runs for the
        lognormal or runs at the bound for the families to the bound.
    expected_coverage, expected_coverage_loo : float or None
        Shares expected in ``coverage`` and ``coverage_loo`` for runs drawn from the family, with
        the runs that each group has (:func:`expected_coverage`, weighted by the runs counted in
        each group). ``None`` for the gamma and beta families, which have no closed form; the
        nominal ``FamilyReport.expected_share`` is then the reference.
    """

    family: CandidateFamily
    coverage: float | None
    coverage_loo: float | None
    n_runs: int
    n_loo: int
    n_degenerate: int
    log_likelihood: float | None
    aic: float | None = None
    n_skipped: int = 0
    expected_coverage: float | None = None
    expected_coverage_loo: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class FamilyReport:
    """Evidence for choosing the distribution family of the reported quantile.

    It reports and does not decide.

    Attributes
    ----------
    metric_name : str
        Name of the metric.
    q : float
        Level of the reported quantile.
    expected_share : float
        Nominal share of runs at the quantile or better, ``1 - q`` for a P90 and ``q`` for a P10,
        which the coverage approaches with many runs per group. With few runs, compare the
        coverage with ``FamilyFit.expected_coverage`` instead.
    n_groups : int
        Groups (conditions) pooled.
    fits : tuple of FamilyFit
        One per candidate family.
    skewness, excess_kurtosis : float
        Shape of the runs (one group) or of the pooled within-group standardized residuals.
        Residuals standardized by the SD of their own group are bounded, so with groups of ``n``
        normal runs their excess kurtosis is about ``-6 / (n + 1)``, not zero.
    skewness_log : float or None
        The same skewness on the logarithm of the runs, the scale on which a lognormal is normal;
        ``None`` when some run is not strictly positive.
    shapiro_w, shapiro_p : float
        Shapiro-Wilk test of normality of the same values. With one group it is the usual test.
        With several groups the statistic is that of the pooled residuals, and its p-value is the
        share of ``n_resamples`` simulated sets of normal groups of the same sizes, standardized
        in the same way, whose statistic is at least as low. The tabulated p-value does not hold
        there: the residuals are not normal even when the runs are, and with 20 groups of 5
        normal runs it would reject 9 times in 10 at the 5 % level.
    shapiro_p_without_ties : float
        Median Shapiro-Wilk p-value after adding uniform noise of half the resolution, for metrics
        that take discrete values, where the ties alone can make the test reject. Equal to
        ``shapiro_p`` when there are no ties.
    n_resamples : int
        Simulated sets of that null; 0 with one group, where the p-value is the tabulated one.
    n_jitter : int
        Noise draws behind ``shapiro_p_without_ties``. With 200 it changes by about 0.01 between
        seeds.
    spread_to_bound : float or None
        Median over groups of the SD over the distance from the mean to the nearest bound of the
        metric, the quantity of the rule of the CPC18 study (a skewed family when the spread is not
        small compared with that distance); ``None`` for an unbounded metric. It is reported, not
        used to decide: the published choices of the MNIST and CPC18 studies overlap on it.
    """

    metric_name: str
    q: float
    expected_share: float
    n_groups: int
    fits: tuple[FamilyFit, ...]
    skewness: float
    excess_kurtosis: float
    shapiro_w: float
    shapiro_p: float
    shapiro_p_without_ties: float
    spread_to_bound: float | None
    n_resamples: int = 0
    n_jitter: int = 0
    skewness_log: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["fits"] = [asdict(fit) for fit in self.fits]
        return plain_dict(data)


@dataclass(frozen=True)
class Interval:
    """An estimate with a confidence interval.

    Attributes
    ----------
    estimate : float
        The estimate.
    ci : tuple of float
        Limits of the interval, ``(low, high)``.
    level : float
        Confidence level, ``1 - alpha``.
    method : str
        How the interval was obtained.
    n_resamples : int or None
        Bootstrap resamples of the interval; None when it is analytical.
    """

    estimate: float
    ci: tuple[float, float]
    level: float
    method: str
    n_resamples: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class PooledSD:
    """Standard deviation pooled within groups.

    Attributes
    ----------
    sd : float
        ``sqrt(sum df_g s_g^2 / sum df_g)``.
    df : int
        Its degrees of freedom, ``sum df_g``.
    """

    sd: float
    df: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class TailRate:
    """Share of runs worse than a threshold, such as runs stuck on a plateau.

    Attributes
    ----------
    threshold : float
        The threshold.
    n_runs : int
        Runs examined.
    n_beyond : int
        Runs strictly worse than the threshold.
    rate : float
        ``n_beyond / n_runs``. A heavy tail is better reported as a rate than through moments.
    """

    threshold: float
    n_runs: int
    n_beyond: int
    rate: float

    def prob_absent(self, n_runs: int) -> float:
        """Return the probability that ``n_runs`` new runs show no run of this tail."""
        if n_runs < 1:
            msg = f"n_runs must be at least 1, got {n_runs}"
            raise ValueError(msg)
        return float((1.0 - self.rate) ** n_runs)

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


def family_check(
    runs: ArrayLike | Mapping[str, ArrayLike],
    metric: Metric,
    *,
    families: Sequence[CandidateFamily] | Literal["auto"] = "auto",
    q: float | None = None,
    ddof: int = defaults.DDOF,
    min_runs_loo: int = defaults.MIN_RUNS_LEAVE_ONE_OUT,
    bias: bool = False,
    n_jitter: int = defaults.N_JITTER,
    n_resamples: int = defaults.N_RESAMPLES_FIT_TEST,
    rng: np.random.Generator | int | None = None,
) -> FamilyReport:
    """Report how well each distribution family fits the runs.

    It serves two uses. To explore, ``families="auto"`` fits every family that suits the runs and
    the bounds of the metric (:func:`tetera.families.candidates`): the coverage and the AIC show
    which ones describe the runs, and :func:`family_discrimination` shows which of them the runs
    can tell apart. To confirm a family stated beforehand, pass it, alone or with its
    alternatives, and read its coverage, its fit test (:func:`family_fit_test`) and whether the
    runs could tell it from the alternatives. The report never chooses.

    Parameters
    ----------
    runs : array_like or mapping of str to array_like
        Runs of one condition, or of several conditions by name, pooled in the report.
    metric : Metric
        The metric, with its orientation and bounds.
    families : sequence of str or "auto", default "auto"
        Candidate families of :data:`tetera.families.FAMILIES`, or ``"auto"`` for those that suit
        the pooled runs and the metric. A family is skipped for the groups it cannot describe.
    q : float, optional
        Level of the reported quantile; by default :meth:`Metric.reported_level`.
    ddof : int, default 1
        Delta degrees of freedom of the families on a normal scale in the coverage. The
        log-likelihoods always use the maximum-likelihood fit, and so do the gamma and beta
        families in the coverage, which have no such correction. With few runs that difference
        of estimator alone moves the quantiles of the families apart; ``ddof=0`` compares them
        all with the same one, maximum likelihood.
    min_runs_loo : int, default 4
        Smallest group with a leave-one-out coverage.
    bias : bool, default False
        Whether skewness and kurtosis are the biased (moment) estimates. The MNIST study used them.
    n_jitter : int, default 200
        Noise draws for ``shapiro_p_without_ties``.
    n_resamples : int, default 999
        Simulated sets of normal groups for the null of the Shapiro-Wilk test of several groups.
        Not used with one group.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the noise and of that null (SPEC 7). The MNIST study used 0.

    Returns
    -------
    FamilyReport
    """
    groups = _as_groups(runs, metric)
    level = metric.reported_level() if q is None else as_level(q)
    fitted = [int(values.size) for values in groups.values() if values.size >= 2]
    check_ddof(ddof, min(fitted, default=2))
    if min_runs_loo < 3:
        msg = f"min_runs_loo must be at least 3, got {min_runs_loo}"
        raise ValueError(msg)
    chosen = _chosen_families(families, groups, metric)
    logger.info(
        "family check of %d runs in %d groups at level %.3g: families %s",
        sum(int(values.size) for values in groups.values()),
        len(groups),
        level,
        list(chosen),
    )
    fits = tuple(
        _family_fit(groups, metric, family, level, ddof, min_runs_loo) for family in chosen
    )
    values = _pooled_shape_values(groups)
    if values.size < 3:
        msg = f"family_check needs at least 3 runs with spread, got {values.size}"
        raise ValueError(msg)
    with_spread = [g for g in groups.values() if g.size >= 2 and np.ptp(g) > 0]
    if len(groups) > 1 and len(with_spread) > 1:
        shapiro_w, shapiro_p, without_ties = _grouped_shapiro(
            with_spread, n_jitter, n_resamples, rng
        )
        n_null = n_resamples
    else:
        shapiro_w, shapiro_p = _shapiro(values, warn=True)
        without_ties = _p_without_ties(values, n_jitter, rng, warn=False)
        n_null = 0
    skewness_log = None
    if all(np.all(g > 0) for g in groups.values()):
        logs = _pooled_shape_values({name: np.log(g) for name, g in groups.items()})
        skewness_log = float(stats.skew(logs, bias=bias))
    return FamilyReport(
        metric_name=metric.name,
        q=level,
        expected_share=1.0 - level if metric.higher_is_better else level,
        n_groups=len(groups),
        fits=fits,
        skewness=float(stats.skew(values, bias=bias)),
        excess_kurtosis=float(stats.kurtosis(values, fisher=True, bias=bias)),
        shapiro_w=float(shapiro_w),
        shapiro_p=float(shapiro_p),
        shapiro_p_without_ties=without_ties,
        spread_to_bound=_spread_to_bound(groups, metric),
        n_resamples=n_null,
        n_jitter=n_jitter,
        skewness_log=skewness_log,
    )


@dataclass(frozen=True)
class FamilyDiscrimination:
    """Which candidate families the runs can tell apart with this number of runs.

    Attributes
    ----------
    families : tuple of str
        The candidate families compared.
    n_runs : int
        Runs of the condition.
    log_likelihood : dict of str to float
        Log-likelihood of the runs at the maximum-likelihood fit of each family.
    observed_choice : str
        The family with the highest likelihood for these runs (two parameters each, so also the
        lowest AIC).
    correct : dict of str to float
        For each family, how often the likelihood chooses it when the runs come from its fit.
    min_correct : float
        The smallest of them: the chance of choosing right, whichever candidate is the true one.
    confusion : dict of str to dict of str to float
        For each generating family, the share of samples assigned to each family.
    groups : tuple of tuple of str
        Families that the runs cannot tell apart: two families fall in one group when, choosing
        only between them, the chance of choosing right stays below ``threshold`` for either.
        Families of one shape group of :mod:`tetera.families` usually stay together.
    group_correct : dict of str to float
        For each family, how often the chosen family falls in its group when the runs come from
        its fit: the chance of telling the shape, rather than the family.
    compatibility : dict of str to float
        For each family, the share of samples drawn from its fit that favor it over the best other
        candidate by no more than the runs do. Near zero, the runs look unlike samples from that
        family; away from zero, they are compatible with it. Several families can be compatible.
    q : float
        Level of the quantile below.
    quantile : dict of str to float
        Fitted quantile of the runs under each family.
    quantile_sd : dict of str to float
        Standard deviation of that fitted quantile over the samples drawn from the same family:
        its sampling error with this number of runs.
    threshold : float
        Chance of choosing right from which two families count as told apart.
    reading : {"resolvable", "partly_resolvable", "not_resolvable"}
        ``"not_resolvable"`` when all the candidates form one group, ``"resolvable"`` when each
        family is a group of its own, and ``"partly_resolvable"`` otherwise: the runs tell some
        shapes apart, but not every family within them.
    n_resamples : int
        Simulated samples per family.
    simulation_se : float
        Binomial standard error of ``min_correct`` from the simulation.
    """

    families: tuple[str, ...]
    n_runs: int
    log_likelihood: dict[str, float]
    observed_choice: str
    correct: dict[str, float]
    min_correct: float
    confusion: dict[str, dict[str, float]]
    groups: tuple[tuple[str, ...], ...]
    group_correct: dict[str, float]
    compatibility: dict[str, float]
    q: float
    quantile: dict[str, float]
    quantile_sd: dict[str, float]
    threshold: float
    reading: Literal["resolvable", "partly_resolvable", "not_resolvable"]
    n_resamples: int
    simulation_se: float

    @property
    def quantile_gap(self) -> float:
        """Range of the fitted quantiles over the candidate families.

        It holds what the shapes of the families make and, with ``ddof`` above zero, what their
        estimators make too: the gamma and beta families are fitted by maximum likelihood.
        """
        return max(self.quantile.values()) - min(self.quantile.values())

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["families"] = list(self.families)
        data["groups"] = [list(group) for group in self.groups]
        data["quantile_gap"] = self.quantile_gap
        return plain_dict(data)


def family_discrimination(
    values: ArrayLike,
    metric: Metric,
    *,
    families: Sequence[CandidateFamily] | Literal["auto"] = "auto",
    q: float | None = None,
    ddof: int = defaults.DDOF,
    threshold: float = defaults.MIN_CORRECT_SELECTION,
    n_resamples: int = defaults.N_RESAMPLES_DISCRIMINATION,
    rng: np.random.Generator | int | None = None,
) -> FamilyDiscrimination:
    """Estimate how reliably the runs can tell the candidate families apart.

    Every candidate family is fitted to the runs by maximum likelihood. From each fit,
    ``n_resamples`` samples of the same number of runs are drawn, every candidate is fitted again
    to every sample, and the one with the highest likelihood is chosen; all have two parameters,
    so this is also the choice by AIC. A candidate that cannot describe a sample, such as the
    lognormal for a sample with a negative value, is not chosen for it. The result is how often
    the choice is right when each family generates the runs, which families the runs cannot tell
    apart, and how compatible the runs are with each family. This is the data-informed parametric
    bootstrap of Wagenmakers et al. [1]_, and the probability of correct selection of the
    discrimination literature [2]_.

    It answers how much the data say about the family, not which family is true: the reading only
    concerns these runs and these candidates [1]_. With few runs, or with the small spread of an
    accuracy, the families are nearly the same distribution and the choice is close to chance.
    The family then matters only through the reported quantile, and ``quantile`` with
    ``quantile_sd`` show whether the fits move it by more than its own sampling error.

    Parameters
    ----------
    values : array_like
        The runs of one condition, at least 3, with some spread.
    metric : Metric
        The metric, with its orientation and bounds.
    families : sequence of str or "auto", default "auto"
        Candidate families of :data:`tetera.families.FAMILIES`, at least two, or ``"auto"`` for
        those that suit the runs and the metric (:func:`tetera.families.candidates`).
    q : float, optional
        Level of the reported quantile; by default the one of the metric (P90 or P10).
    ddof : int, default 1
        Delta degrees of freedom of the reported quantiles of the families on a normal scale; the
        gamma and beta families are fitted by maximum likelihood and have none. The choice itself
        uses maximum likelihood. With ``ddof=0`` every family uses the same estimator, and
        ``quantile_gap`` is then the difference that their shapes make: with the default and five
        runs, most of it comes from the estimators.
    threshold : float, default 0.8
        Chance of choosing right between two families, whichever is true, from which they count as
        told apart. It is a convention to state, like a target power.
    n_resamples : int, default 2000
        Simulated samples per family.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the simulation (SPEC 7).

    Returns
    -------
    FamilyDiscrimination

    Raises
    ------
    ValueError
        If there are fewer than 3 runs, the runs have no spread, fewer than two candidates suit
        them, or an option is out of range.

    References
    ----------
    .. [1] Wagenmakers, E.-J., Ratcliff, R., Gomez, P. and Iverson, G. J. (2004). Assessing model
       mimicry using the parametric bootstrap. Journal of Mathematical Psychology, 48(1), 28-50.
    .. [2] Marshall, A. W., Meza, J. C. and Olkin, I. (2001). Can data recognize its parent
       distribution? Journal of Computational and Graphical Statistics, 10(3), 555-580.

    Examples
    --------
    >>> acc = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> runs = np.random.default_rng(0).normal(0.92, 0.01, 10)
    >>> result = family_discrimination(
    ...     runs, acc, families=("normal", "lognormal"), n_resamples=2000, rng=1
    ... )
    >>> result.reading
    'not_resolvable'
    """
    array = metric.check_runs(values)
    check_ddof(ddof, int(array.size))
    if array.size < 3:
        msg = f"family_discrimination needs at least 3 runs, got {array.size}"
        raise ValueError(msg)
    if np.ptp(array) == 0:
        msg = "the runs have no spread, so no family can be fitted"
        raise ValueError(msg)
    if not 0.5 <= threshold < 1.0:
        msg = f"threshold must be in [0.5, 1), got {threshold}"
        raise ValueError(msg)
    if n_resamples < 2:
        msg = f"n_resamples must be at least 2, got {n_resamples}"
        raise ValueError(msg)
    chosen = _chosen_families(families, {"": array}, metric)
    problems = {f: fam.support_problem(array, f, metric) for f in chosen}
    if any(problems.values()):
        msg = "; ".join(p for p in problems.values() if p)
        raise ValueError(msg)
    if len(chosen) < 2:
        msg = f"family_discrimination needs at least two candidate families, got {chosen}"
        raise ValueError(msg)
    level = metric.reported_level() if q is None else as_level(q)
    n, k = int(array.size), len(chosen)
    logger.info(
        "can %d runs tell %s apart: %d simulated samples from the fit of each family",
        n,
        list(chosen),
        n_resamples,
    )
    fits = {f: fam.fit(array, f, metric=metric, ddof=0) for f in chosen}
    observed = np.array([fits[f].log_likelihood for f in chosen])
    observed_margin = _margins(observed[None, :])[0]
    generator = np.random.default_rng(rng)
    block = max(1, defaults.CHUNK_DRAWS // (n * k))
    counts = np.zeros((k, k))
    pairwise = np.zeros((k, k))
    compatibility: dict[str, float] = {}
    quantile_sd: dict[str, float] = {}
    for g, family in enumerate(chosen):
        below = 0
        quantiles = np.empty(n_resamples)
        for start in range(0, n_resamples, block):
            size = min(block, n_resamples - start)
            samples = fits[family].sample(generator, (size, n))
            likelihoods = np.column_stack(
                [fam._log_likelihood_rows(samples, f, metric) for f in chosen]
            )
            winners = np.argmax(likelihoods, axis=1)
            counts[g] += np.bincount(winners, minlength=k)
            pairwise[g] += (likelihoods[:, [g]] > likelihoods).sum(axis=0)
            below += int(np.count_nonzero(_margins(likelihoods)[:, g] <= observed_margin[g]))
            quantiles[start : start + size] = _candidate_quantiles(
                samples, family, level, ddof, metric
            )
        compatibility[family] = below / n_resamples
        quantile_sd[family] = float(quantiles.std(ddof=1))
    shares = counts / n_resamples
    names: tuple[str, ...] = tuple(chosen)
    confusion = {
        f: {h: float(shares[i, j]) for j, h in enumerate(names)} for i, f in enumerate(names)
    }
    correct = {f: float(shares[i, i]) for i, f in enumerate(names)}
    min_correct = min(correct.values())
    groups = _indistinguishable(names, pairwise / n_resamples, threshold)
    group_of = {f: group for group in groups for f in group}
    group_correct = {
        f: float(sum(shares[i, j] for j, h in enumerate(names) if h in group_of[f]))
        for i, f in enumerate(names)
    }
    reading: Literal["resolvable", "partly_resolvable", "not_resolvable"] = (
        "not_resolvable"
        if len(groups) == 1
        else ("resolvable" if len(groups) == len(names) else "partly_resolvable")
    )
    return FamilyDiscrimination(
        families=chosen,
        n_runs=n,
        log_likelihood={f: float(v) for f, v in zip(chosen, observed, strict=True)},
        observed_choice=chosen[int(np.argmax(observed))],
        correct=correct,
        min_correct=min_correct,
        confusion=confusion,
        groups=groups,
        group_correct=group_correct,
        compatibility=compatibility,
        q=level,
        quantile={
            f: fitted_quantile(array, level, family=f, metric=metric, ddof=ddof).value
            for f in chosen
        },
        quantile_sd=quantile_sd,
        threshold=threshold,
        reading=reading,
        n_resamples=n_resamples,
        simulation_se=float(np.sqrt(min_correct * (1.0 - min_correct) / n_resamples)),
    )


def _margins(likelihoods: NDArray[np.float64]) -> NDArray[np.float64]:
    """For each row and family, its log-likelihood minus the best of the other families."""
    k = likelihoods.shape[1]
    margins = np.empty_like(likelihoods)
    for j in range(k):
        others = np.delete(likelihoods, j, axis=1)
        with np.errstate(invalid="ignore"):
            margins[:, j] = likelihoods[:, j] - others.max(axis=1)
    cleaned: NDArray[np.float64] = np.nan_to_num(margins, nan=-np.inf)
    return cleaned


def _indistinguishable(
    families: tuple[str, ...], wins: NDArray[np.float64], threshold: float
) -> tuple[tuple[str, ...], ...]:
    """Group families whose pairwise chance of choosing right stays below ``threshold``."""
    k = len(families)
    parent = list(range(k))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(k):
        for j in range(i + 1, k):
            if min(wins[i, j], wins[j, i]) < threshold:
                parent[root(j)] = root(i)
    groups: dict[int, list[str]] = {}
    for i, family in enumerate(families):
        groups.setdefault(root(i), []).append(family)
    return tuple(tuple(group) for group in groups.values())


@dataclass(frozen=True)
class FamilyFitTest:
    """A goodness-of-fit test of one family, with its parameters estimated from the runs.

    Attributes
    ----------
    family : str
        The family tested.
    statistic : {"ad", "ks", "cvm", "filliben"}
        The test statistic: Anderson-Darling, Kolmogorov-Smirnov, Cramer-von Mises or Filliben.
    value : float
        Its value on the runs.
    p_value : float
        Share of samples drawn from the fit, and refitted, with a statistic at least as extreme.
    n_runs : int
        Runs tested.
    n_resamples : int
        Samples of the Monte Carlo null.
    ties_broken : bool
        Whether tied runs were spread by uniform noise of half the smallest step between values.
    n_jitter : int
        Noise draws over which ``value`` and ``p_value`` are medians; 0 without ties.
    """

    family: str
    statistic: Literal["ad", "ks", "cvm", "filliben"]
    value: float
    p_value: float
    n_runs: int
    n_resamples: int
    ties_broken: bool
    n_jitter: int = 0

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


def family_fit_test(
    values: ArrayLike,
    metric: Metric,
    family: CandidateFamily,
    *,
    statistic: Literal["ad", "ks", "cvm", "filliben"] = "ad",
    n_resamples: int = defaults.N_RESAMPLES_FIT_TEST,
    n_jitter: int = defaults.N_JITTER_FIT_TEST,
    rng: np.random.Generator | int | None = None,
) -> FamilyFitTest:
    """Test whether the runs could come from a family stated beforehand.

    It is the confirmatory side of :func:`family_check`: the family is fixed before looking, and
    the test asks whether the runs contradict it. It runs :func:`scipy.stats.goodness_of_fit`,
    a Monte Carlo test that refits the family to every simulated sample [1]_, on the scale where
    the family is a normal, gamma or beta. The statistics are functions of the empirical
    distribution, which a monotone change of scale leaves unchanged. A small p-value says that the
    runs look unlike the family; a large one is not evidence for it, least of all with few runs,
    where :func:`family_discrimination` shows how little the runs can tell. With hundreds of runs
    the test detects departures too small to move the reported quantile, so the coverage of
    :func:`family_check` is then the more useful check. Ties, frequent in a metric such as an
    accuracy over a fixed test set, would reject every continuous family; uniform noise of half
    the smallest step spreads them, and the statistic and the p-value are the medians over
    ``n_jitter`` draws of that noise, as in :func:`shapiro_p_without_ties`: with a single draw the
    p-value would depend on it more than on the runs. The noise is narrower when a run is closer
    than that to a bound of the family, so that no run leaves its support.

    Parameters
    ----------
    values : array_like
        The runs, at least 3, with some spread.
    metric : Metric
        The metric, with its orientation and bounds.
    family : str
        The family of :data:`tetera.families.FAMILIES` to test.
    statistic : {"ad", "ks", "cvm", "filliben"}, default "ad"
        The test statistic.
    n_resamples : int, default 999
        Samples of the Monte Carlo null.
    n_jitter : int, default 25
        Noise draws when the runs have ties; each one runs the whole test, so the time grows with
        it. Not used without ties.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the null and of the noise (SPEC 7).

    Returns
    -------
    FamilyFitTest

    Raises
    ------
    ValueError
        If the family does not suit the runs, or there are too few runs or too few samples.

    References
    ----------
    .. [1] Stute, W., Gonzalez Manteiga, W. and Presedo Quindimil, M. (1993). Bootstrap based
       goodness-of-fit-tests. Metrika, 40, 243-256.
    """
    array = metric.check_runs(values)
    chosen = fam._as_family(family)
    problem = fam.support_problem(array, chosen, metric)
    if problem is not None:
        raise ValueError(problem)
    if array.size < 3 or np.ptp(array) == 0:
        msg = "a fit test needs at least 3 runs with some spread"
        raise ValueError(msg)
    if n_resamples < 2:
        msg = f"n_resamples must be at least 2, got {n_resamples}"
        raise ValueError(msg)
    generator = np.random.default_rng(rng)
    scale = fam._scale_of(chosen, metric)
    dist, known = {
        "normal": (stats.norm, None),
        "gamma": (stats.gamma, {"loc": 0.0}),
        "beta": (stats.beta, {"loc": 0.0, "scale": 1.0}),
    }[fam._BASE_OF[chosen]]
    # SciPy before 1.15 names the generator random_state.
    named = (
        "rng" if "rng" in inspect.signature(stats.goodness_of_fit).parameters else "random_state"
    )
    seeded: dict[str, Any] = {named: generator}

    def test(runs: NDArray[np.float64]) -> tuple[float, float]:
        result = stats.goodness_of_fit(
            dist,
            scale.forward(runs[None, :])[0],
            known_params=known,
            statistic=statistic,
            n_mc_samples=n_resamples,
            **seeded,
        )
        return float(result.statistic), float(result.pvalue)

    unique = np.unique(array)
    ties = unique.size < array.size
    logger.info(
        "fit test of the %s family on %d runs: statistic %s, %d samples of its null%s",
        chosen,
        array.size,
        statistic,
        n_resamples,
        f", ties broken with {n_jitter} draws of noise" if ties else "",
    )
    if ties:
        check_resamples(n_jitter, name="n_jitter")
        # The noise breaks the ties without moving a run past its neighbours, and without taking
        # it out of the support of the family: a run pushed onto a bound would be an extreme
        # outlier on the scale where the family is fitted.
        low, high = scale.support
        room = float(np.min(np.minimum(array - low, high - array)))
        half_step = min(float(np.min(np.diff(unique))), room) / 2.0
        draws = [
            test(array + generator.uniform(-half_step, half_step, array.size))
            for _ in range(n_jitter)
        ]
        value = float(np.median([draw[0] for draw in draws]))
        p_value = _median_of_draws([draw[1] for draw in draws], f"fit test of {chosen}", 3)
    else:
        value, p_value = test(array)
    return FamilyFitTest(
        family=chosen,
        statistic=statistic,
        value=value,
        p_value=p_value,
        n_runs=int(array.size),
        n_resamples=n_resamples,
        ties_broken=ties,
        n_jitter=n_jitter if ties else 0,
    )


def shapiro_p_without_ties(
    values: ArrayLike,
    *,
    n_jitter: int = defaults.N_JITTER,
    rng: np.random.Generator | int | None = None,
) -> float:
    """Return the Shapiro-Wilk p-value of discrete values with their ties broken by noise.

    Metrics such as an accuracy over a fixed test set move in steps, and the ties alone can make
    the test reject. Uniform noise of half the smallest step is added ``n_jitter`` times and the
    median p-value is returned. Without ties it is the plain p-value.

    The median is a simulated value. With the default 200 draws it changes by about 0.01 from one
    seed to another, so it supports one decimal, or two at most; 20,000 draws support two.

    Parameters
    ----------
    values : array_like
        The runs, at least 3.
    n_jitter : int, default 200
        Noise draws.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the noise (SPEC 7).

    Returns
    -------
    float
    """
    return _p_without_ties(as_runs(values, min_runs=3), n_jitter, rng, warn=True)


def _p_without_ties(
    array: NDArray[np.float64], n_jitter: int, rng: np.random.Generator | int | None, *, warn: bool
) -> float:
    """Compute :func:`shapiro_p_without_ties`; ``warn`` lets a caller that already warned skip it."""
    if n_jitter < 1:
        msg = f"n_jitter must be at least 1, got {n_jitter}"
        raise ValueError(msg)
    unique = np.unique(array)
    if unique.size == 1:
        msg = "the runs have no spread, so normality cannot be tested"
        raise ValueError(msg)
    if unique.size == array.size:
        return _shapiro(array, warn=warn)[1]
    half_step = float(np.min(np.diff(unique))) / 2.0
    logger.info(
        "normality with ties: %d runs take %d values; noise of half the smallest step, %.3g, "
        "in %d draws",
        array.size,
        unique.size,
        half_step,
        n_jitter,
    )
    generator = np.random.default_rng(rng)
    p_values = [
        _shapiro(
            array + generator.uniform(-half_step, half_step, array.size), warn=warn and i == 0
        )[1]
        for i in range(n_jitter)
    ]
    return _median_of_draws(p_values, "normality", 4)


def _median_of_draws(p_values: Sequence[float], what: str, stacklevel: int) -> float:
    """Return the median p-value over the noise draws, warning when they do not settle it.

    The median is a simulated value, and another seed moves it. Its 95 % interval comes from the
    order statistics of the draws: the ranks ``n / 2 -+ 0.98 sqrt(n)``. When that interval holds
    the conventional level of the tests, more draws are needed to say on which side the p-value
    is; with too few draws for an interval nothing is said.
    """
    ordered = np.sort(np.asarray(p_values, dtype=np.float64))
    n = int(ordered.size)
    median = float(np.median(ordered))
    half = 0.98 * math.sqrt(n)
    low_rank, high_rank = math.floor(n / 2 - half) - 1, math.ceil(n / 2 + half)
    if low_rank < 0 or high_rank >= n:
        logger.info("%s: median p-value %.4g over %d noise draws", what, median, n)
        return median
    low, high = float(ordered[low_rank]), float(ordered[high_rank])
    logger.info(
        "%s: median p-value %.4g over %d noise draws; 95 %% interval of that median %.4g to %.4g",
        what,
        median,
        n,
        low,
        high,
    )
    if low < defaults.ALPHA < high:
        warnings.warn(
            f"the p-value without ties ({what}), {median:.3g}, is not settled by its {n} noise "
            f"draws: its median lies between {low:.3g} and {high:.3g}, on both sides of "
            f"{defaults.ALPHA}; raise n_jitter",
            TeteraWarning,
            stacklevel=stacklevel,
        )
    return median


def _shapiro(values: NDArray[np.float64], *, warn: bool) -> tuple[float, float]:
    """Shapiro-Wilk W and p-value, with one warning of the library beyond 5,000 runs.

    SciPy warns that its p-value may be inaccurate beyond 5,000 values; that warning is replaced
    by one of the library, emitted once per call instead of once per jitter draw.
    """
    if values.size > defaults.SHAPIRO_EXACT_MAX:
        if warn:
            warnings.warn(
                f"the Shapiro-Wilk p-value is approximate beyond {defaults.SHAPIRO_EXACT_MAX} runs "
                f"(got {values.size}); read the skewness and the family fits instead",
                TeteraWarning,
                stacklevel=3,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w, p_value = stats.shapiro(values)
    else:
        w, p_value = stats.shapiro(values)
    return float(w), float(p_value)


def _grouped_shapiro(
    groups: list[NDArray[np.float64]],
    n_jitter: int,
    n_resamples: int,
    rng: np.random.Generator | int | None,
) -> tuple[float, float, float]:
    """Shapiro-Wilk W of the pooled standardized residuals of several groups, with its p-values.

    The residuals of a group standardized by its own mean and SD are bounded and lighter-tailed
    than a normal, so the tabulated p-value of W does not hold for them. The p-value is taken
    from the null of the same statistic: normal groups of the same sizes, standardized and pooled
    in the same way. With ties, each group gets uniform noise of half the smallest step between
    distinct values of any group, the resolution of the metric, and the p-value is the median
    over the draws.
    """
    check_resamples(n_resamples)
    check_resamples(n_jitter, name="n_jitter")
    generator = np.random.default_rng(rng)
    sizes = np.array([values.size for values in groups])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])

    def statistics(rows: NDArray[np.float64]) -> NDArray[np.float64]:
        """W of each row, a set of groups laid end to end, after standardizing each group."""
        centred = rows - np.repeat(np.add.reduceat(rows, starts, axis=1) / sizes, sizes, axis=1)
        sds = np.sqrt(np.add.reduceat(centred**2, starts, axis=1) / (sizes - 1))
        pooled = centred / np.repeat(sds, sizes, axis=1)
        return np.array([_shapiro(row, warn=False)[0] for row in pooled])

    total = int(sizes.sum())
    block = max(1, defaults.CHUNK_DRAWS // total)
    null = np.concatenate(
        [
            statistics(generator.normal(size=(min(block, n_resamples - done), total)))
            for done in range(0, n_resamples, block)
        ]
    )

    def p_value(w: float) -> float:
        return float((1 + np.count_nonzero(null <= w)) / (n_resamples + 1))

    runs = np.concatenate(groups)[None, :]
    observed = float(statistics(runs)[0])
    p_observed = p_value(observed)
    logger.info(
        "normality of %d groups with %d runs: p-value from %d simulated sets of normal groups "
        "of the same sizes",
        len(groups),
        total,
        n_resamples,
    )
    if all(np.unique(values).size == values.size for values in groups):
        return observed, p_observed, p_observed
    half_step = min(float(np.min(np.diff(np.unique(values)))) for values in groups) / 2.0
    noisy = runs + generator.uniform(-half_step, half_step, (n_jitter, total))
    without_ties = _median_of_draws([p_value(w) for w in statistics(noisy)], "normality", 4)
    return observed, p_observed, without_ties


def tail_rate(values: ArrayLike, metric: Metric, threshold: float) -> TailRate:
    """Return the share of runs strictly worse than ``threshold``.

    Parameters
    ----------
    values : array_like
        The runs.
    metric : Metric
        The metric, with its orientation.
    threshold : float
        For example the antimode between the bulk of the runs and a tail of runs stuck on a
        plateau.

    Returns
    -------
    TailRate
    """
    array = metric.check_runs(values)
    worse = array < threshold if metric.higher_is_better else array > threshold
    count = int(np.count_nonzero(worse))
    return TailRate(float(threshold), int(array.size), count, count / array.size)


def quantile_ci(
    values: ArrayLike,
    metric: Metric,
    *,
    q: float | None = None,
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    method: Literal["bootstrap", "analytical"] = "bootstrap",
    alpha: float = defaults.ALPHA,
    n_resamples: int = defaults.N_RESAMPLES_INTERVAL,
    rng: np.random.Generator | int | None = None,
) -> Interval:
    """Return a confidence interval of a fitted quantile.

    Parameters
    ----------
    values : array_like
        The runs.
    metric : Metric
        The metric, with its orientation and bounds.
    q : float, optional
        Level of the quantile; by default the one the metric reports (0.9, or 0.1 when lower is
        better).
    family : str, default "normal"
        Family of the fit.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.
    method : {"bootstrap", "analytical"}, default "bootstrap"
        Percentiles of the fitted quantile over resamples of the runs, or the estimate plus and
        minus the normal quantile times its standard error ``sd / sqrt(n) * sqrt(1 + z_q^2 / 2)``
        (normal family only).
    alpha : float, default 0.05
        One minus the confidence level.
    n_resamples : int, default 5000
        Resamples of the Bootstrap.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the Bootstrap (SPEC 7).

    Returns
    -------
    Interval
    """
    array = metric.check_runs(values)
    level = metric.reported_level() if q is None else as_level(q)
    check_alpha(alpha)
    estimate = fitted_quantile(array, level, family=family, metric=metric, ddof=ddof).value
    if method == "analytical":
        if family != "normal":
            msg = "the analytical interval is only available for the normal family"
            raise ValueError(msg)
        z = float(stats.norm.ppf(level))
        se = float(array.std(ddof=ddof)) / np.sqrt(array.size) * np.sqrt(1.0 + z**2 / 2.0)
        half = float(stats.norm.ppf(1 - alpha / 2)) * se
        # The interval is built around the quantile of the fit and clipped afterwards, like the
        # Bootstrap one; around the clipped estimate it would reach too far inside the bounds.
        centre = fitted_quantile(
            array, level, family=family, metric=metric, ddof=ddof, clip=False
        ).value
        low, high = metric.clip(centre - half)[0], metric.clip(centre + half)[0]
        return Interval(estimate, (low, high), 1.0 - alpha, "analytical")
    choice: str = method
    if choice != "bootstrap":
        msg = f"method must be 'bootstrap' or 'analytical', got {method!r}"
        raise ValueError(msg)
    check_resamples(n_resamples, minimum=2)
    logger.info(
        "Bootstrap interval of the %s quantile at level %.3g: %d resamples of %d runs",
        family,
        level,
        n_resamples,
        array.size,
    )
    generator = np.random.default_rng(rng)
    draws = np.empty(n_resamples)
    block = max(1, defaults.CHUNK_DRAWS // array.size)
    for start in range(0, n_resamples, block):
        size = min(block, n_resamples - start)
        samples = array[generator.integers(0, array.size, (size, array.size))]
        draws[start : start + size] = _candidate_quantiles(samples, family, level, ddof, metric)
    low, high = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(estimate, (float(low), float(high)), 1.0 - alpha, "bootstrap", n_resamples)


def sd_ci(sd: float, df: int, *, alpha: float = defaults.ALPHA) -> Interval:
    """Return the chi-square confidence interval of a standard deviation.

    The limits are ``sd * sqrt(df / chi2_{1-alpha/2})`` and ``sd * sqrt(df / chi2_{alpha/2})``,
    which assume normal runs.

    Parameters
    ----------
    sd : float
        A sample or pooled standard deviation.
    df : int
        Its degrees of freedom: ``n - 1`` for one group, the pooled ones for several.
    alpha : float, default 0.05
        One minus the confidence level.

    Returns
    -------
    Interval

    Examples
    --------
    >>> interval = sd_ci(1.0, 4, alpha=0.1)
    >>> tuple(round(limit, 2) for limit in interval.ci)
    (0.65, 2.37)
    """
    sd = float(sd)
    if not (math.isfinite(sd) and sd >= 0) or df < 1:
        msg = f"need a finite sd >= 0 and df >= 1, got {sd} and {df}"
        raise ValueError(msg)
    check_alpha(alpha)
    low = sd * float(np.sqrt(df / stats.chi2.ppf(1 - alpha / 2, df)))
    high = sd * float(np.sqrt(df / stats.chi2.ppf(alpha / 2, df)))
    return Interval(float(sd), (low, high), 1.0 - alpha, "chi-square")


def pooled_sd(groups: Sequence[ArrayLike]) -> PooledSD:
    """Return the standard deviation pooled within groups of runs.

    Groups with a single run contribute no degrees of freedom and are skipped.

    Parameters
    ----------
    groups : sequence of array_like
        The runs of each group, for example the seeds of each condition or of each unit.

    Returns
    -------
    PooledSD
    """
    arrays = [as_runs(group, name="group") for group in groups]
    sizes = [a.size - 1 for a in arrays if a.size > 1]
    if not sizes:
        msg = "pooled_sd needs at least one group with 2 runs"
        raise ValueError(msg)
    squares = sum(float(np.sum((a - a.mean()) ** 2)) for a in arrays if a.size > 1)
    df = int(sum(sizes))
    return PooledSD(float(np.sqrt(squares / df)), df)


def pool_sds(sds: ArrayLike, dfs: ArrayLike) -> PooledSD:
    """Return the pooled standard deviation of groups given by their SDs and degrees of freedom.

    Parameters
    ----------
    sds : array_like
        Standard deviation of each group.
    dfs : array_like
        Degrees of freedom of each group, positive.

    Returns
    -------
    PooledSD
    """
    s, d = as_runs(sds, name="sds"), as_runs(dfs, name="dfs")
    if s.size != d.size or np.any(d < 1) or np.any(s < 0) or np.any(d != np.round(d)):
        msg = "sds and dfs need the same length, with sds >= 0 and whole dfs >= 1"
        raise ValueError(msg)
    df = int(d.sum())
    return PooledSD(float(np.sqrt(float(np.sum(d * s**2)) / df)), df)


def _as_groups(
    runs: ArrayLike | Mapping[str, ArrayLike], metric: Metric
) -> dict[str, NDArray[np.float64]]:
    """Return the runs as a dict of checked arrays, by condition name."""
    if isinstance(runs, Mapping):
        if not runs:
            msg = "runs needs at least one condition"
            raise ValueError(msg)
        return {str(k): metric.check_runs(v, name=f"runs[{k!r}]") for k, v in runs.items()}
    return {"": metric.check_runs(runs, name="runs")}


def _chosen_families(
    families: Sequence[CandidateFamily] | Literal["auto"],
    groups: dict[str, NDArray[np.float64]],
    metric: Metric,
) -> tuple[CandidateFamily, ...]:
    """Return the candidate families, checked, or those that suit the runs with ``"auto"``."""
    given: object = families
    if isinstance(given, str):
        if given != "auto":
            msg = f"families must be a sequence of families or 'auto', got {families!r}"
            raise ValueError(msg)
        return fam.candidates(np.concatenate(list(groups.values())), metric)
    return tuple(fam._as_family(family) for family in families)


def _family_fit(
    groups: dict[str, NDArray[np.float64]],
    metric: Metric,
    family: CandidateFamily,
    level: float,
    ddof: int,
    min_runs_loo: int,
) -> FamilyFit:
    """Return the coverage and log-likelihood of one family over the groups."""
    hits = n_runs = loo_hits = n_loo = degenerate = skipped = n_groups = 0
    log_likelihood = expected = expected_loo = 0.0
    closed_form = family in _NORMAL_SCALE
    threshold = _coverage_threshold(level, metric)
    for values in groups.values():
        if fam.support_problem(values, family, metric) is not None:
            skipped += int(values.size)
            continue
        if values.size < 2 or np.ptp(values) == 0:
            degenerate += int(values.size)
            continue
        n_groups += 1
        quantile = _candidate_quantiles(values[None, :], family, level, ddof, metric)[0]
        hits += int(np.count_nonzero(metric.at_or_better(values, quantile)))
        n_runs += int(values.size)
        if closed_form:
            share = _expected_share(int(values.size), threshold, ddof, leave_one_out=False)
            expected += values.size * share
        log_likelihood += float(fam._log_likelihood_rows(values[None, :], family, metric)[0])
        if values.size >= min_runs_loo and values.size - 1 > ddof:
            others = np.array([np.delete(values, i) for i in range(values.size)])
            usable = np.ptp(others, axis=1) > 0
            left_out = _candidate_quantiles(others[usable], family, level, ddof, metric)
            loo_hits += int(np.count_nonzero(metric.at_or_better(values[usable], left_out)))
            n_usable = int(np.count_nonzero(usable))
            n_loo += n_usable
            if closed_form:
                share = _expected_share(int(values.size) - 1, threshold, ddof, leave_one_out=True)
                expected_loo += n_usable * share
    logger.debug(
        "family %s: %d runs fitted in %d groups, %d left out for its support and %d without "
        "spread; %d fits leaving one run out",
        family,
        n_runs,
        n_groups,
        skipped,
        degenerate,
        n_loo,
    )
    return FamilyFit(
        family=family,
        coverage=hits / n_runs if n_runs else None,
        coverage_loo=loo_hits / n_loo if n_loo else None,
        n_runs=n_runs,
        n_loo=n_loo,
        n_degenerate=degenerate,
        log_likelihood=log_likelihood if n_groups else None,
        aic=4.0 * n_groups - 2.0 * log_likelihood if n_groups else None,
        n_skipped=skipped,
        expected_coverage=expected / n_runs if closed_form and n_runs else None,
        expected_coverage_loo=expected_loo / n_loo if closed_form and n_loo else None,
    )


def _candidate_quantiles(
    rows: NDArray[np.float64],
    family: CandidateFamily,
    level: float,
    ddof: int,
    metric: Metric,
) -> NDArray[np.float64]:
    """Return the reported quantile of each row under ``family``, clipped to the metric bounds."""
    return metric.clip_array(fam._fitted_quantile_rows(rows, family, metric, level, ddof))


def _spread_to_bound(groups: dict[str, NDArray[np.float64]], metric: Metric) -> float | None:
    """Return the median over groups of SD over the distance from the mean to the nearest bound."""
    lower, upper = metric.bounds
    if lower is None and upper is None:
        return None
    ratios = []
    for values in groups.values():
        if values.size < 2:
            continue
        mean = float(values.mean())
        distance = min(
            mean - lower if lower is not None else np.inf,
            upper - mean if upper is not None else np.inf,
        )
        if distance > 0:
            ratios.append(float(values.std(ddof=1)) / distance)
    return float(np.median(ratios)) if ratios else None


def _pooled_shape_values(groups: dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
    """Return the values of one group, or the pooled within-group standardized residuals."""
    if len(groups) == 1:
        values = next(iter(groups.values()))
        return values if np.ptp(values) > 0 else np.empty(0)
    residuals = [
        (values - values.mean()) / values.std(ddof=1)
        for values in groups.values()
        if values.size >= 2 and values.std(ddof=1) > 0
    ]
    return np.concatenate(residuals) if residuals else np.empty(0)

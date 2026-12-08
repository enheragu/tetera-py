"""Planning: how many runs an experiment needs, and what it can detect with them.

Three kinds of question:

- **Power and resolution.** How many runs per condition detect a difference, what difference a
  number of runs can resolve, and the same for contrasts, ANOVA effects and designs with
  evaluation units (:func:`n_runs_for_difference`, :func:`min_detectable_difference`,
  :func:`min_detectable_effect`, :func:`min_detectable_eta2`, :func:`unit_power`).
- **Reaching a target.** How likely a run is to reach a target, how many runs it takes, and the
  expected best of N runs (:func:`exceedance_probability`, :func:`runs_to_target`,
  :func:`prob_at_least_one`, :func:`expected_best_of_n`).
- **Precision of an estimate.** How the sampling error of a statistic falls with the number of
  runs, analytically or by simulation, and how any estimate behaves on subsamples of the runs
  (:func:`sampling_error`, :func:`subsample_study`); and how large a test set has to be for the
  order of two conditions to hold (:func:`item_subset_misranking`).

Where the same question has an analytical answer and a simulated one, ``method=`` chooses, and the
result records which was used.

References
----------
.. [1] Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.).
   Lawrence Erlbaum. Power of t and F tests from the noncentral distributions.
.. [2] Bland, J. M. and Altman, D. G. (1999). Measuring agreement in method comparison studies.
   Statistical Methods in Medical Research, 8, 135-160. Standard error of a fitted percentile.
.. [3] Dodge, J. et al. (2019). Show your work: improved reporting of experimental results.
   Proceedings of EMNLP-IJCNLP, 2185-2194. Expected best result of N runs.
"""

import logging
import math
import numbers
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, special, stats

from tetera import defaults
from tetera import families as fam
from tetera._serialize import plain_dict
from tetera._validation import as_level, as_runs, check_alpha, check_ddof, check_resamples
from tetera.compare import _missing_labels
from tetera.families import Family
from tetera.metric import Metric

logger = logging.getLogger(__name__)

__all__ = [
    "FactorialEffects",
    "ItemSubsetMisranking",
    "RunsForDifference",
    "RunsToTarget",
    "SamplingError",
    "SimulatedPower",
    "SubsampleRow",
    "SubsampleStudy",
    "contrast_power",
    "crossover_budget",
    "exceedance_probability",
    "expected_best_of_n",
    "factorial_mde",
    "item_subset_misranking",
    "min_detectable_difference",
    "min_detectable_effect",
    "min_detectable_eta2",
    "n_runs_for_difference",
    "power_by_simulation",
    "prob_at_least_one",
    "runs_to_target",
    "sampling_error",
    "subsample_study",
    "two_sample_power",
    "unit_equivalence_probability",
    "unit_min_detectable",
    "unit_power",
]

PowerMethod = Literal["normal", "t"]
RNG = np.random.Generator | int | None


@dataclass(frozen=True)
class RunsForDifference:
    """Runs per condition needed to detect a difference.

    Attributes
    ----------
    n_runs : int
        Runs per condition, rounded up.
    n_runs_unrounded : float
        The value before rounding (with ``method="t"``, equal to ``n_runs``).
    power : float
        Power achieved with ``n_runs`` runs.
    method : {"normal", "t"}
        Normal approximation or exact noncentral t.
    """

    n_runs: int
    n_runs_unrounded: float
    power: float
    method: PowerMethod

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class SimulatedPower:
    """Power and false-positive rate of a test, by resampling observed runs.

    Attributes
    ----------
    power : float
        Share of resampled comparisons that reject when ``delta`` is added to ``b``.
    false_positive_rate : float
        Share that reject without the shift. It is a false-positive rate when ``a`` and ``b``
        have the same mean, as when the same runs are passed as both; otherwise it is the power
        for the difference they already have.
    n_runs : int
        Runs per condition in each resampled comparison.
    n_resamples : int
        Resampled comparisons for each rate.
    """

    power: float
    false_positive_rate: float
    n_runs: int
    n_resamples: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class FactorialEffects:
    """Minimum detectable effects of a balanced two-by-two design, in residual SDs.

    Attributes
    ----------
    main : float
        Difference between the two levels of a factor.
    interaction : float
        Difference of differences.
    df_resid : int
        Residual degrees of freedom, ``4 (n - 1)``.
    """

    main: float
    interaction: float
    df_resid: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class RunsToTarget:
    """Number of runs until one reaches a target, when each does with probability ``p``.

    Attributes
    ----------
    p : float
        Probability that one run reaches the target.
    expected_runs_until_success : float
        ``1 / p``: runs trained, the successful one included (the count of the CPC18 study).
    expected_failures_before_success : float
        ``(1 - p) / p``: runs before the first success (the count of the MNIST study).
    sd : float
        Standard deviation of both counts, ``sqrt(1 - p) / p``.
    """

    p: float
    expected_runs_until_success: float
    expected_failures_before_success: float
    sd: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class SamplingError:
    """Standard error of a statistic as a function of the number of runs.

    Attributes
    ----------
    statistic : {"mean", "sd", "quantile"}
        The statistic.
    n_runs : tuple of int
        Numbers of runs.
    se : tuple of float
        Standard error at each number of runs.
    method : {"analytical", "bootstrap", "montecarlo"}
        How it was obtained.
    q : float or None
        Level of the quantile statistic; None for the mean and the SD.
    family : str or None
        Family of the Monte Carlo draws, or of the analytical form (normal); None for Bootstrap.
    n_resamples : int or None
        Simulated sets per number of runs; None for the analytical form.
    """

    statistic: Literal["mean", "sd", "quantile"]
    n_runs: tuple[int, ...]
    se: tuple[float, ...]
    method: Literal["analytical", "bootstrap", "montecarlo"]
    q: float | None = None
    family: Family | None = None
    n_resamples: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "statistic": self.statistic,
                "n_runs": list(self.n_runs),
                "se": list(self.se),
                "method": self.method,
                "q": self.q,
                "family": self.family,
                "n_resamples": self.n_resamples,
            }
        )


@dataclass(frozen=True)
class SubsampleRow:
    """Behaviour of an estimate at one number of runs.

    Attributes
    ----------
    n_runs : int
        Runs per subsample.
    mean : float
        Mean of the estimate over the subsamples.
    sd : float
        Its standard deviation: the sampling error at this number of runs.
    bias : float
        ``mean - reference``.
    rmse : float
        Root mean squared difference from the reference.
    ci : tuple of float
        Percentiles ``alpha/2`` and ``1 - alpha/2`` of the estimate: the range where it falls
        with probability ``1 - alpha`` at this number of runs.
    """

    n_runs: int
    mean: float
    sd: float
    bias: float
    rmse: float
    ci: tuple[float, float]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class SubsampleStudy:
    """How an estimate depends on the number of runs.

    Attributes
    ----------
    reference : float
        The estimate from all the runs.
    rows : tuple of SubsampleRow
        One row per number of runs.
    replace : bool
        Whether subsamples were drawn with replacement (Bootstrap) or without it.
    n_resamples : int
        Subsamples per number of runs.
    paired : bool
        Whether the same positions (seeds) were drawn in every condition.
    """

    reference: float
    rows: tuple[SubsampleRow, ...]
    replace: bool
    n_resamples: int
    paired: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "reference": self.reference,
                "rows": [row.to_dict() for row in self.rows],
                "replace": self.replace,
                "n_resamples": self.n_resamples,
                "paired": self.paired,
            }
        )


def two_sample_power(
    sd: float,
    delta: float,
    n_runs: int,
    *,
    alpha: float = defaults.ALPHA,
    method: PowerMethod = "t",
) -> float:
    """Return the power of a two-sided two-sample comparison of means with ``n_runs`` per side.

    Parameters
    ----------
    sd : float
        Standard deviation of the runs of each condition, positive.
    delta : float
        True difference of means.
    n_runs : int
        Runs per condition, at least 2.
    alpha : float, default 0.05
        Significance level.
    method : {"normal", "t"}, default "t"
        The normal approximation, or the exact noncentral t of the pooled two-sample test [1]_.

    Returns
    -------
    float
    """
    _check_positive(sd, "sd")
    if n_runs < 2:
        msg = f"n_runs must be at least 2, got {n_runs}"
        raise ValueError(msg)
    if n_runs != int(n_runs):
        msg = f"n_runs must be a whole number, got {n_runs}"
        raise ValueError(msg)
    if not math.isfinite(delta):
        msg = f"delta must be finite, got {delta}"
        raise ValueError(msg)
    noncentrality = abs(delta) / (sd * math.sqrt(2.0 / n_runs))
    return _two_sided_power(noncentrality, 2 * n_runs - 2, alpha, method)


def n_runs_for_difference(
    sd: float,
    delta: float,
    *,
    alpha: float = defaults.ALPHA,
    power: float = defaults.POWER,
    method: PowerMethod = "normal",
) -> RunsForDifference:
    """Return the runs per condition that detect a difference ``delta`` with the given power.

    With ``method="normal"`` it is ``2 sd^2 (z_{1-alpha/2} + z_power)^2 / delta^2``, about
    ``15.7 sd^2 / delta^2`` at 5 % and power 0.8, the rule of the MNIST and CPC18 studies. With
    ``method="t"`` it is the smallest number of runs whose exact two-sample t power reaches the
    target, which matters with few runs.

    Parameters
    ----------
    sd : float
        Standard deviation of the runs of each condition, positive.
    delta : float
        Difference to detect, nonzero.
    alpha : float, default 0.05
        Significance level of the two-sided test.
    power : float, default 0.8
        Target power.
    method : {"normal", "t"}, default "normal"
        Normal approximation or exact noncentral t.

    Returns
    -------
    RunsForDifference

    Examples
    --------
    >>> n_runs_for_difference(1.0, 1.0).n_runs
    16
    >>> n_runs_for_difference(1.0, 1.0, method="t").n_runs
    17
    """
    _check_positive(sd, "sd")
    if delta == 0 or math.isnan(delta):
        msg = f"delta must be nonzero, got {delta}"
        raise ValueError(msg)
    _check_power(power, alpha)
    z = float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
    unrounded = 2.0 * sd**2 * z**2 / delta**2
    if method == "normal":
        n_runs = max(2, math.ceil(unrounded))
        achieved = two_sample_power(sd, delta, n_runs, alpha=alpha, method="normal")
        return RunsForDifference(n_runs, unrounded, achieved, "normal")
    choice: str = method
    if choice != "t":
        msg = f"method must be 'normal' or 't', got {method!r}"
        raise ValueError(msg)
    n_runs = max(2, math.floor(unrounded))
    logger.debug(
        "searching the runs per condition for an exact t power of %.3g: start at %d, from the "
        "normal approximation %.4g",
        power,
        n_runs,
        unrounded,
    )
    while two_sample_power(sd, delta, n_runs, alpha=alpha, method="t") < power:
        logger.debug("exact t power below %.3g with %d runs per condition", power, n_runs)
        n_runs += 1
    while n_runs > 2 and two_sample_power(sd, delta, n_runs - 1, alpha=alpha, method="t") >= power:
        logger.debug("exact t power of %.3g reached with %d runs per condition", power, n_runs - 1)
        n_runs -= 1
    achieved = two_sample_power(sd, delta, n_runs, alpha=alpha, method="t")
    logger.debug(
        "search ends at %d runs per condition, with an exact t power of %.4g", n_runs, achieved
    )
    return RunsForDifference(n_runs, float(n_runs), achieved, "t")


def min_detectable_difference(
    sd: float,
    n_runs: int,
    *,
    alpha: float = defaults.ALPHA,
    power: float = defaults.POWER,
    method: PowerMethod = "normal",
) -> float:
    """Return the smallest difference of means that ``n_runs`` runs per condition detect.

    Parameters
    ----------
    sd : float
        Standard deviation of the runs of each condition, positive.
    n_runs : int
        Runs per condition, at least 2.
    alpha : float, default 0.05
        Significance level of the two-sided test.
    power : float, default 0.8
        Target power.
    method : {"normal", "t"}, default "normal"
        ``sd * sqrt(2 (z_{1-alpha/2} + z_power)^2 / n_runs)``, or the exact noncentral t.

    Returns
    -------
    float
        In the units of ``sd``.

    Examples
    --------
    >>> round(min_detectable_difference(1.0, 400), 2)
    0.2
    """
    _check_positive(sd, "sd")
    if n_runs < 2:
        msg = f"n_runs must be at least 2, got {n_runs}"
        raise ValueError(msg)
    _check_power(power, alpha)
    if method == "normal":
        z = float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
        return sd * math.sqrt(2.0 * z**2 / n_runs)

    def gap(delta: float) -> float:
        return two_sample_power(sd, delta, n_runs, alpha=alpha, method=method) - power

    return _root_from_zero(gap, 100.0 * sd)


def power_by_simulation(
    a: ArrayLike,
    b: ArrayLike,
    delta: float,
    n_runs: int,
    *,
    alpha: float = defaults.ALPHA,
    equal_var: bool = False,
    n_resamples: int = defaults.N_RESAMPLES_POWER,
    rng: RNG = None,
) -> SimulatedPower:
    """Return the power of a two-sample t test by resampling observed runs.

    Each resampled comparison draws ``n_runs`` runs from ``a`` and ``n_runs`` from ``b`` with
    replacement, adds ``delta`` to those of ``b`` and tests the difference. The same comparison
    without the shift gives the false-positive rate. Unlike the formulas, it keeps the shape of
    the observed distributions, tails included. Pass the same runs as ``a`` and ``b`` to plan
    a comparison against a condition like the observed one, as the CPC18 study did.

    Parameters
    ----------
    a, b : array_like
        Observed runs to resample.
    delta : float
        Shift added to the runs of ``b``.
    n_runs : int
        Runs per condition, at least 2.
    alpha : float, default 0.05
        Significance level.
    equal_var : bool, default False
        Student's test if true, Welch's otherwise.
    n_resamples : int, default 20000
        Resampled comparisons for each rate.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    SimulatedPower
    """
    array_a, array_b = as_runs(a, name="a"), as_runs(b, name="b")
    if n_runs < 2 or n_resamples < 1:
        msg = f"need n_runs >= 2 and n_resamples >= 1, got {n_runs} and {n_resamples}"
        raise ValueError(msg)
    check_alpha(alpha)
    if not math.isfinite(delta):
        msg = f"delta must be finite, got {delta}"
        raise ValueError(msg)
    generator = np.random.default_rng(rng)

    def rejection_rate(shift: float) -> tuple[float, int]:
        """Return the share of rejections and the number of comparisons left without a test."""
        draws_a = array_a[generator.integers(0, array_a.size, (n_resamples, n_runs))]
        draws_b = array_b[generator.integers(0, array_b.size, (n_resamples, n_runs))] + shift
        with warnings.catch_warnings():
            # SciPy warns of resamples that repeat one run; those are settled below.
            warnings.simplefilter("ignore", RuntimeWarning)
            result = stats.ttest_ind(draws_a, draws_b, axis=1, equal_var=equal_var)
        p_values = np.asarray(result.pvalue, dtype=np.float64)
        # Both resamples without spread leave no test: equal means are no evidence of a
        # difference, and different ones are a difference with no noise around it.
        untested = np.isnan(p_values)
        certain = untested & (draws_a[:, 0] != draws_b[:, 0])
        return float(np.mean((p_values < alpha) | certain)), int(np.count_nonzero(untested))

    power, untested_shifted = rejection_rate(delta)
    false_positive_rate, untested_null = rejection_rate(0.0)
    logger.info(
        "power of the %s t test by resampling: %d comparisons of %d runs per condition from %d "
        "and %d observed runs, with and without a shift of %g; %d and %d of them without spread "
        "in both conditions, settled without the test",
        "Student" if equal_var else "Welch",
        n_resamples,
        n_runs,
        array_a.size,
        array_b.size,
        delta,
        untested_shifted,
        untested_null,
    )
    return SimulatedPower(power, false_positive_rate, n_runs, n_resamples)


def contrast_power(
    effect: float, df_resid: int, var_factor: float, *, alpha: float = defaults.ALPHA
) -> float:
    """Return the power of the two-sided test of a one-degree-of-freedom contrast.

    The contrast is tested with ``F(1, df_resid)``. Its true value is ``effect`` residual SDs and
    the variance of its estimate is ``var_factor`` times the residual variance, so the
    noncentrality is ``effect^2 / var_factor`` [1]_.

    Parameters
    ----------
    effect : float
        True contrast, in residual SDs.
    df_resid : int
        Residual degrees of freedom.
    var_factor : float
        ``1 / n`` for a main effect of a balanced two-by-two design with ``n`` runs per cell,
        ``4 / n`` for its interaction, ``2 / n`` for the difference of two groups of ``n``.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    float
    """
    _check_positive(var_factor, "var_factor")
    if df_resid < 1:
        msg = f"df_resid must be at least 1, got {df_resid}"
        raise ValueError(msg)
    if not math.isfinite(effect):
        msg = f"effect must be finite, got {effect}"
        raise ValueError(msg)
    return _two_sided_power(abs(effect) / math.sqrt(var_factor), df_resid, alpha, "t")


def min_detectable_effect(
    df_resid: int,
    var_factor: float,
    *,
    alpha: float = defaults.ALPHA,
    power: float = defaults.POWER,
) -> float:
    """Return the smallest contrast, in residual SDs, detected with the given power.

    It solves :func:`contrast_power` for the effect.

    Parameters
    ----------
    df_resid : int
        Residual degrees of freedom.
    var_factor : float
        As in :func:`contrast_power`.
    alpha : float, default 0.05
        Significance level.
    power : float, default 0.8
        Target power.

    Returns
    -------
    float

    Examples
    --------
    >>> round(min_detectable_effect(8, 2 / 5), 2)
    2.02
    """
    _check_power(power, alpha)

    def gap(effect: float) -> float:
        return contrast_power(effect, df_resid, var_factor, alpha=alpha) - power

    return _root_from_zero(gap, 10.0 * math.sqrt(var_factor))


def factorial_mde(
    n_per_cell: int, *, alpha: float = defaults.ALPHA, power: float = defaults.POWER
) -> FactorialEffects:
    """Return the minimum detectable effects of a balanced two-by-two design.

    Parameters
    ----------
    n_per_cell : int
        Runs per cell, at least 2.
    alpha : float, default 0.05
        Significance level.
    power : float, default 0.8
        Target power.

    Returns
    -------
    FactorialEffects
    """
    if n_per_cell < 2:
        msg = f"n_per_cell must be at least 2, got {n_per_cell}"
        raise ValueError(msg)
    df_resid = 4 * (n_per_cell - 1)
    return FactorialEffects(
        main=min_detectable_effect(df_resid, 1 / n_per_cell, alpha=alpha, power=power),
        interaction=min_detectable_effect(df_resid, 4 / n_per_cell, alpha=alpha, power=power),
        df_resid=df_resid,
    )


def min_detectable_eta2(
    df_effect: int, df_resid: int, *, alpha: float = defaults.ALPHA, power: float = defaults.POWER
) -> float:
    """Return the smallest partial eta squared that a fixed-effects ANOVA term detects.

    The partial eta squared of a term is its sum of squares over that sum plus the residual one.
    With ``f^2 = eta^2 / (1 - eta^2)``, the noncentrality is
    ``f^2 (df_effect + df_resid + 1)`` [1]_. That total is exact for a one-factor ANOVA; in a
    factorial design the other terms add degrees of freedom, the noncentrality is larger and the
    detectable eta squared somewhat smaller than this value, which is then conservative.

    Parameters
    ----------
    df_effect : int
        Degrees of freedom of the term.
    df_resid : int
        Residual degrees of freedom.
    alpha : float, default 0.05
        Significance level.
    power : float, default 0.8
        Target power.

    Returns
    -------
    float

    Examples
    --------
    >>> round(min_detectable_eta2(2, 7191), 4)
    0.0013
    """
    if df_effect < 1 or df_resid < 1:
        msg = f"degrees of freedom must be at least 1, got {df_effect} and {df_resid}"
        raise ValueError(msg)
    _check_power(power, alpha)
    critical = float(stats.f.ppf(1 - alpha, df_effect, df_resid))

    def gap(noncentrality: float) -> float:
        if noncentrality == 0.0:
            return alpha - power
        return _noncentral_f_sf(critical, df_effect, df_resid, noncentrality) - power

    noncentrality = _root_from_zero(gap, 100.0)
    f2 = noncentrality / (df_effect + df_resid + 1)
    return f2 / (1 + f2)


def unit_power(
    *,
    delta: float,
    tau: float,
    sigma_w: float,
    n_seeds: int,
    n_units: int,
    alpha: float = defaults.ALPHA,
) -> float:
    """Return the power of the t over evaluation units with ``n_seeds`` paired seeds each.

    The effect in unit ``s`` is ``N(delta, tau^2)``, and its estimate adds seed noise of variance
    ``sigma_w^2 / n_seeds``; the test is the two-sided t over the ``n_units`` unit means, as the
    random-effects estimand of :func:`tetera.compare.unit_contrast`.

    Parameters
    ----------
    delta : float
        True mean effect.
    tau : float
        Standard deviation of the true effect across units.
    sigma_w : float
        Per-seed standard deviation of the paired difference.
    n_seeds : int
        Seeds per unit.
    n_units : int
        Evaluation units, at least 2.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    float
    """
    if n_seeds < 1 or n_units < 2:
        msg = f"need n_seeds >= 1 and n_units >= 2, got {n_seeds} and {n_units}"
        raise ValueError(msg)
    if not (tau >= 0 and sigma_w >= 0 and math.isfinite(delta)):
        msg = f"need tau >= 0, sigma_w >= 0 and a finite delta, got {tau}, {sigma_w} and {delta}"
        raise ValueError(msg)
    se = math.sqrt((tau**2 + sigma_w**2 / n_seeds) / n_units)
    _check_positive(se, "the standard error implied by tau and sigma_w")
    return _two_sided_power(abs(delta) / se, n_units - 1, alpha, "t")


def unit_min_detectable(
    se: float, n_units: int, *, alpha: float = defaults.ALPHA, power: float = defaults.POWER
) -> float:
    """Return the smallest true effect the t over ``n_units`` units detects at an observed SE.

    Parameters
    ----------
    se : float
        Observed standard error of the mean over units.
    n_units : int
        Evaluation units, at least 2.
    alpha : float, default 0.05
        Significance level.
    power : float, default 0.8
        Target power (0.8 gives the usual MDE80).

    Returns
    -------
    float
        Zero when ``se`` is zero.
    """
    if not se >= 0 or n_units < 2:
        msg = f"need se >= 0 and n_units >= 2, got {se} and {n_units}"
        raise ValueError(msg)
    if not math.isfinite(se):
        msg = f"se must be finite, got {se}"
        raise ValueError(msg)
    _check_power(power, alpha)
    if se == 0:
        return 0.0

    def gap(ratio: float) -> float:
        return _two_sided_power(ratio, n_units - 1, alpha, "t") - power

    return se * _root_from_zero(gap, 100.0)


def unit_equivalence_probability(
    *,
    tau: float,
    sigma_w: float,
    n_seeds: int,
    n_units: int,
    margin: float,
    alpha: float = defaults.ALPHA,
    method: Literal["analytical", "montecarlo"] = "analytical",
    n_resamples: int = defaults.N_RESAMPLES_EQUIVALENCE,
    rng: RNG = None,
) -> float:
    """Return the probability of showing equivalence within ``margin`` when the true effect is 0.

    Equivalence is shown when the interval at level ``1 - 2 alpha`` of the t over units lies
    inside ``(-margin, margin)``.

    Parameters
    ----------
    tau, sigma_w, n_seeds, n_units, alpha
        As in :func:`unit_power`.
    margin : float
        Half-width of the equivalence region, positive.
    method : {"analytical", "montecarlo"}, default "analytical"
        Numerical integration over the chi-square distribution of the sample variance, or
        simulation of the mean and the variance.
    n_resamples : int, default 200000
        Simulations of the Monte Carlo method.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the Monte Carlo method (SPEC 7).

    Returns
    -------
    float
    """
    _check_positive(margin, "margin")
    check_alpha(alpha)
    if n_seeds < 1 or n_units < 2:
        msg = f"need n_seeds >= 1 and n_units >= 2, got {n_seeds} and {n_units}"
        raise ValueError(msg)
    variance = tau**2 + sigma_w**2 / n_seeds
    _check_positive(variance, "the variance implied by tau and sigma_w")
    df = n_units - 1
    q = float(stats.t.ppf(1 - alpha, df))
    sd_mean = math.sqrt(variance / n_units)
    if method == "montecarlo":
        check_resamples(n_resamples)
        logger.info(
            "probability of equivalence within %g with %d units of %d seeds: %d Monte Carlo "
            "draws of the mean and the variance",
            margin,
            n_units,
            n_seeds,
            n_resamples,
        )
        generator = np.random.default_rng(rng)
        means = generator.normal(0.0, sd_mean, n_resamples)
        sds = np.sqrt(variance * generator.chisquare(df, n_resamples) / df)
        return float(np.mean(np.abs(means) + q * sds / math.sqrt(n_units) < margin))
    choice: str = method
    if choice != "analytical":
        msg = f"method must be 'analytical' or 'montecarlo', got {method!r}"
        raise ValueError(msg)
    logger.info(
        "probability of equivalence within %g with %d units of %d seeds: integral over the "
        "chi-square distribution of the sample variance",
        margin,
        n_units,
        n_seeds,
    )

    def inside(level: float) -> float:
        chi2 = float(stats.chi2.ppf(level, df))
        half_width = max(0.0, margin - q * math.sqrt(variance * chi2 / df) / math.sqrt(n_units))
        return 2.0 * float(stats.norm.cdf(half_width / sd_mean)) - 1.0

    # Integrated over the probability scale of the chi-square, where the integrand is bounded
    # and decreasing; over the chi-square scale itself a wide range hides the whole mass.
    upper = float(stats.chi2.cdf(df * (margin * math.sqrt(n_units) / q) ** 2 / variance, df))
    value, _ = integrate.quad(inside, 0.0, upper, limit=200)
    return min(1.0, max(0.0, float(value)))


def exceedance_probability(
    values: ArrayLike,
    metric: Metric,
    threshold: float,
    *,
    method: Literal["empirical", "fitted"] = "empirical",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    strict: bool = False,
) -> float:
    """Return the probability that one run reaches ``threshold`` or does better.

    Parameters
    ----------
    values : array_like
        Observed runs.
    metric : Metric
        The metric, with its orientation.
    threshold : float
        The target.
    method : {"empirical", "fitted"}, default "empirical"
        Share of the observed runs, or probability under the fitted ``family``.
    family : str, default "normal"
        Family fitted with ``method="fitted"``.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.
    strict : bool, default False
        Count only runs strictly better than the threshold. The MNIST study counted
        strictly; the difference only matters for discrete metrics.

    Returns
    -------
    float
    """
    array = metric.check_runs(values)
    if math.isnan(threshold):
        msg = "threshold must be a number, got NaN"
        raise ValueError(msg)
    if method == "empirical":
        if metric.higher_is_better:
            hits = array > threshold if strict else array >= threshold
        else:
            hits = array < threshold if strict else array <= threshold
        return float(np.mean(hits))
    choice: str = method
    if choice != "fitted":
        msg = f"method must be 'empirical' or 'fitted', got {method!r}"
        raise ValueError(msg)
    if family not in ("normal", "lognormal"):
        fitted = fam.fit(array, fam._as_family(family), metric=metric, ddof=ddof)
        below = fitted.cdf(threshold)
        return 1.0 - below if metric.higher_is_better else below
    check_ddof(ddof, int(array.size))
    data = _fitted_scale(array, family)
    if family == "lognormal" and threshold <= 0:
        # A lognormal has no values at or below zero: every run is beyond such a threshold.
        return 1.0 if metric.higher_is_better else 0.0
    point = math.log(threshold) if family == "lognormal" else float(threshold)
    sd = float(data.std(ddof=ddof))
    _check_positive(sd, "the fitted standard deviation")
    z = (point - float(data.mean())) / sd
    return float(stats.norm.sf(z) if metric.higher_is_better else stats.norm.cdf(z))


def runs_to_target(p: float) -> RunsToTarget:
    """Return the expected number of runs until one reaches a target reached with probability ``p``.

    Runs are independent, so the count is geometric. Both conventions of the source studies are
    returned, under explicit names.

    Parameters
    ----------
    p : float
        Probability that one run reaches the target, for example from
        :func:`exceedance_probability`.

    Returns
    -------
    RunsToTarget

    Examples
    --------
    >>> result = runs_to_target(0.1)
    >>> result.expected_runs_until_success, round(result.expected_failures_before_success, 1)
    (10.0, 9.0)
    """
    if not 0 < p <= 1:
        msg = f"p must be in (0, 1], got {p}"
        raise ValueError(msg)
    return RunsToTarget(p, 1.0 / p, (1.0 - p) / p, math.sqrt(1.0 - p) / p)


@overload
def prob_at_least_one(p: float, n_runs: int | np.integer[Any]) -> float: ...


@overload
def prob_at_least_one(
    p: float, n_runs: Sequence[int] | NDArray[np.integer[Any]]
) -> tuple[float, ...]: ...


def prob_at_least_one(
    p: float, n_runs: int | np.integer[Any] | Sequence[int] | NDArray[np.integer[Any]]
) -> float | tuple[float, ...]:
    """Return the probability that at least one of ``n_runs`` runs reaches a target.

    It is ``1 - (1 - p)^N`` for independent runs. It is exact for runs resampled from the observed
    ones (with ``p`` their empirical share) and for runs drawn from a fitted family (with ``p``
    its probability), so no simulation is needed.

    Parameters
    ----------
    p : float
        Probability that one run reaches the target.
    n_runs : int or sequence of int
        One number of runs, or several for a curve; NumPy integers and arrays work.

    Returns
    -------
    float or tuple of float

    Examples
    --------
    >>> round(prob_at_least_one(0.05, 13), 2)
    0.49
    """
    if not 0 <= p <= 1:
        msg = f"p must be in [0, 1], got {p}"
        raise ValueError(msg)
    counts, scalar = _run_counts(n_runs, minimum=1)
    probabilities = tuple(1.0 - (1.0 - p) ** n for n in counts)
    return probabilities[0] if scalar else probabilities


def expected_best_of_n(
    values: ArrayLike,
    metric: Metric,
    n_runs: int,
    *,
    method: Literal["empirical", "fitted"] = "empirical",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
) -> float:
    """Return the expected best of ``n_runs`` runs [3]_.

    Parameters
    ----------
    values : array_like
        Observed runs.
    metric : Metric
        The metric, with its orientation.
    n_runs : int
        Runs in the budget, at least 1.
    method : {"empirical", "fitted"}, default "empirical"
        Exact order statistics of runs resampled from the observed ones, or the expected best of
        runs drawn from the fitted ``family``, by numerical integration.
    family : str, default "normal"
        Family fitted with ``method="fitted"``.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.

    Returns
    -------
    float
        With ``method="fitted"``, clipped to the bounds of the metric, as a fitted quantile is:
        a normal fitted to accuracies near 1 puts its best run above 1.
    """
    array = metric.check_runs(values)
    if n_runs < 1:
        msg = f"n_runs must be at least 1, got {n_runs}"
        raise ValueError(msg)
    if n_runs != int(n_runs):
        msg = f"n_runs must be a whole number, got {n_runs}"
        raise ValueError(msg)
    choice: str = method
    if choice == "empirical":
        oriented = array if metric.higher_is_better else -array
        ordered = np.sort(oriented)
        n = ordered.size
        cdf_upper = np.arange(1, n + 1) / n
        cdf_lower = np.arange(0, n) / n
        best = float(np.sum(ordered * (cdf_upper**n_runs - cdf_lower**n_runs)))
        return best if metric.higher_is_better else -best
    if choice != "fitted":
        msg = f"method must be 'empirical' or 'fitted', got {method!r}"
        raise ValueError(msg)
    if family not in ("normal", "lognormal"):
        fitted = fam.fit(array, fam._as_family(family), metric=metric, ddof=ddof)

        def weighted(u: float) -> float:
            weight = u ** (n_runs - 1) if metric.higher_is_better else (1.0 - u) ** (n_runs - 1)
            return fitted.quantile(u) * n_runs * weight

        expected, _ = integrate.quad(weighted, 0.0, 1.0, limit=200)
        return metric.clip(float(expected))[0]
    check_ddof(ddof, int(array.size))
    data = _fitted_scale(array, family)
    mean, sd = float(data.mean()), float(data.std(ddof=ddof))
    _check_positive(sd, "the fitted standard deviation")
    higher = metric.higher_is_better

    def integrand(z: float) -> float:
        value = mean + sd * z
        level = math.exp(value) if family == "lognormal" else value
        tail = special.ndtr(z) if higher else special.ndtr(-z)
        return float(level * n_runs * math.exp(-0.5 * z * z) / _SQRT_2PI * tail ** (n_runs - 1))

    best, _ = integrate.quad(integrand, -12.0, 12.0, limit=200)
    return metric.clip(float(best))[0]


def crossover_budget(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    *,
    n_max: int = defaults.MAX_BUDGET,
    method: Literal["empirical", "fitted"] = "empirical",
    family: Family = "normal",
) -> int | None:
    """Return the smallest budget at which the expected best of ``a`` beats that of ``b``.

    Parameters
    ----------
    a, b : array_like
        Observed runs of each condition.
    metric : Metric
        The metric, with its orientation.
    n_max : int, default 100
        Largest budget examined.
    method : {"empirical", "fitted"}, default "empirical"
        As in :func:`expected_best_of_n`.
    family : str, default "normal"
        As in :func:`expected_best_of_n`.

    Returns
    -------
    int or None
        ``None`` if ``a`` does not overtake ``b`` up to ``n_max`` runs.
    """
    for n in range(1, n_max + 1):
        best_a = expected_best_of_n(a, metric, n, method=method, family=family)
        best_b = expected_best_of_n(b, metric, n, method=method, family=family)
        if (best_a > best_b) == metric.higher_is_better and best_a != best_b:
            return n
    return None


def sampling_error(
    values: ArrayLike,
    statistic: Literal["mean", "sd", "quantile"],
    n_runs: int | np.integer[Any] | Sequence[int] | NDArray[np.integer[Any]],
    *,
    method: Literal["analytical", "bootstrap", "montecarlo"] = "analytical",
    q: float = defaults.UPPER_QUANTILE,
    family: Family = "normal",
    metric: Metric | None = None,
    ddof: int = defaults.DDOF,
    n_resamples: int = defaults.N_RESAMPLES,
    rng: RNG = None,
) -> SamplingError:
    """Return the standard error of a statistic of ``n_runs`` runs.

    Analytically, the standard error of the mean is ``sd / sqrt(n)``, that of the sample SD
    ``sd / sqrt(2 (n - 1))`` for normal runs, and that of a fitted quantile
    ``sd / sqrt(n) * sqrt(1 + z_q^2 / 2)`` [2]_. By simulation, it is the standard deviation of the
    statistic over resampled sets of ``n_runs`` runs (Bootstrap) or over sets drawn from the fitted
    family (Monte Carlo); the simulation keeps the shape of the observed distribution.

    Parameters
    ----------
    values : array_like
        Observed runs.
    statistic : {"mean", "sd", "quantile"}
        The statistic. The quantile is the one of a fitted normal at level ``q``.
    n_runs : int or sequence of int
        Numbers of runs, each at least 2; NumPy integers and arrays work.
    method : {"analytical", "bootstrap", "montecarlo"}, default "analytical"
        How the standard error is obtained.
    q : float, default 0.9
        Level of the quantile statistic.
    family : str, default "normal"
        Family of the Monte Carlo draws, one of :data:`tetera.families.FAMILIES`. The analytical
        forms are those of the normal family.
    metric : Metric, optional
        Needed by the families defined from the bounds of a metric.
    ddof : int, default 1
        Delta degrees of freedom of the SD.
    n_resamples : int, default 40000
        Simulated sets per number of runs.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the simulation (SPEC 7).

    Returns
    -------
    SamplingError

    Raises
    ------
    ValueError
        If a number of runs is below 2, ``family="lognormal"`` comes with the analytical method or
        with values that are not all positive, or an option is unknown.
    """
    array = as_runs(values, name="values", min_runs=2)
    counts, _ = _run_counts(n_runs, minimum=2)
    fam._as_family(family)
    if statistic not in ("mean", "sd", "quantile"):
        msg = f"statistic must be 'mean', 'sd' or 'quantile', got {statistic!r}"
        raise ValueError(msg)
    z = float(stats.norm.ppf(as_level(q)))
    level = q if statistic == "quantile" else None
    check_ddof(ddof, int(array.size))
    sd = float(array.std(ddof=ddof))
    if method == "analytical":
        if family != "normal":
            msg = "the analytical standard errors are those of the normal family; use montecarlo"
            raise ValueError(msg)
        factor = {"mean": 1.0, "quantile": math.sqrt(1.0 + z**2 / 2.0)}
        errors = [
            sd / math.sqrt(2.0 * (n - 1))
            if statistic == "sd"
            else sd * factor[statistic] / math.sqrt(n)
            for n in counts
        ]
        return SamplingError(statistic, tuple(counts), tuple(errors), "analytical", level, "normal")
    if method not in ("bootstrap", "montecarlo"):
        msg = f"method must be 'analytical', 'bootstrap' or 'montecarlo', got {method!r}"
        raise ValueError(msg)
    if method == "montecarlo" and family == "lognormal" and np.any(array <= 0.0):
        msg = "the lognormal family needs strictly positive values"
        raise ValueError(msg)
    check_resamples(n_resamples, minimum=2)
    fitted = (
        fam.fit(array, family, metric=metric, ddof=ddof)
        if method == "montecarlo" and family not in ("normal", "lognormal")
        else None
    )
    generator = np.random.default_rng(rng)
    logger.info(
        "standard error of the %s by %s from %d observed runs: %d sets of each of %s runs; "
        "family=%s, q=%s",
        statistic,
        "Bootstrap" if method == "bootstrap" else "Monte Carlo",
        array.size,
        n_resamples,
        counts,
        None if method == "bootstrap" else family,
        level,
    )
    errors = []
    logs = np.log(array) if method == "montecarlo" and family == "lognormal" else array
    for n in counts:
        estimates = np.empty(n_resamples)
        block = max(1, defaults.CHUNK_DRAWS // n)
        for start in range(0, n_resamples, block):
            size = min(block, n_resamples - start)
            logger.debug(
                "sets %d to %d of %d with %d runs", start + 1, start + size, n_resamples, n
            )
            if method == "bootstrap":
                sets = array[generator.integers(0, array.size, (size, n))]
            elif family == "normal":
                sets = generator.normal(array.mean(), sd, (size, n))
            elif fitted is not None:
                sets = fitted.sample(generator, (size, n))
            else:
                sets = np.exp(generator.normal(logs.mean(), logs.std(ddof=ddof), (size, n)))
            if statistic == "mean":
                chunk = sets.mean(axis=1)
            elif statistic == "sd":
                chunk = sets.std(axis=1, ddof=ddof)
            else:
                chunk = sets.mean(axis=1) + z * sets.std(axis=1, ddof=ddof)
            estimates[start : start + size] = chunk
        errors.append(float(estimates.std(ddof=1)))
    drawn_from = None if method == "bootstrap" else family
    return SamplingError(
        statistic, tuple(counts), tuple(errors), method, level, drawn_from, n_resamples
    )


def subsample_study(
    runs: ArrayLike | Mapping[str, ArrayLike],
    statistic: Callable[[Any], float],
    n_values: Sequence[int] | ArrayLike,
    *,
    replace: bool = False,
    paired: bool = False,
    n_resamples: int = defaults.N_RESAMPLES_SUBSAMPLE,
    alpha: float = defaults.ALPHA,
    rng: RNG = None,
) -> SubsampleStudy:
    """Study how an estimate depends on the number of runs it is computed from.

    For each number of runs it draws ``n_resamples`` subsamples of the observed runs and computes
    ``statistic`` on each, then compares the estimates with the one from all the runs. Any
    statistic works: a fitted quantile, a standard deviation, an effect size, or a misranking
    probability computed from several conditions.

    Parameters
    ----------
    runs : array_like or mapping of str to array_like
        Observed runs of one condition, or of several conditions by name. With several, each is
        subsampled to the same number of runs.
    statistic : callable
        Receives a NumPy array of runs, or a dict of them by condition, and returns a float. The
        estimate from all the runs receives the same kind of object.
    n_values : sequence of int
        Numbers of runs to study. Without replacement, each must not exceed the runs available.
    replace : bool, default False
        Draw with replacement (Bootstrap) instead of subsampling without it.
    paired : bool, default False
        Draw the same positions in every condition, which keeps the pairing when the runs of the
        conditions are aligned by seed (a paired comparison, an ICC, shared seeds). The
        conditions then need the same number of runs.
    n_resamples : int, default 2000
        Subsamples per number of runs.
    alpha : float, default 0.05
        The range of the estimate is between its percentiles ``alpha/2`` and ``1 - alpha/2``.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    SubsampleStudy

    Examples
    --------
    >>> runs = np.linspace(0.0, 1.0, 101)
    >>> study = subsample_study(runs, np.mean, [10, 50], n_resamples=500, rng=0)
    >>> [row.n_runs for row in study.rows], round(study.reference, 2)
    ([10, 50], 0.5)
    """
    if n_resamples < 2:
        msg = f"n_resamples must be at least 2, got {n_resamples}"
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be strictly between 0 and 1, got {alpha}"
        raise ValueError(msg)
    source: Mapping[str, ArrayLike] = runs if isinstance(runs, Mapping) else {"": runs}
    if not source:
        msg = "runs has no condition"
        raise ValueError(msg)
    groups = {name: as_runs(values, name=f"runs[{name!r}]") for name, values in source.items()}
    sizes = {name: values.size for name, values in groups.items()}
    if np.size(n_values) == 0:
        msg = "n_values must be a non-empty sequence of positive numbers of runs"
        raise ValueError(msg)
    counts, _ = _run_counts(n_values, minimum=1)
    if not replace and max(counts) > min(sizes.values()):
        msg = f"without replacement, n_values cannot exceed the runs available ({min(sizes.values())})"
        raise ValueError(msg)
    if paired and len(set(sizes.values())) > 1:
        msg = f"paired subsampling needs the same number of runs in every condition, got {sizes}"
        raise ValueError(msg)
    generator = np.random.default_rng(rng)
    reference = float(statistic(groups if isinstance(runs, Mapping) else groups[""]))
    logger.info(
        "subsample study: %d subsamples at each of %s runs, %s replacement%s, from %s observed "
        "runs; estimate from all of them %.6g",
        n_resamples,
        counts,
        "with" if replace else "without",
        ", paired by position" if paired else "",
        sizes if isinstance(runs, Mapping) else sizes[""],
        reference,
    )
    rows = []
    for n in counts:
        logger.debug("drawing %d subsamples of %d runs", n_resamples, n)
        estimates = np.empty(n_resamples)
        for i in range(n_resamples):
            if paired:
                index = generator.choice(min(sizes.values()), n, replace=replace)
                drawn = {name: values[index] for name, values in groups.items()}
            else:
                drawn = {
                    name: values[generator.choice(sizes[name], n, replace=replace)]
                    for name, values in groups.items()
                }
            subsample = drawn if isinstance(runs, Mapping) else drawn[""]
            estimates[i] = statistic(subsample)
        low, high = np.percentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append(
            SubsampleRow(
                n_runs=n,
                mean=float(estimates.mean()),
                sd=float(estimates.std(ddof=1)),
                bias=float(estimates.mean() - reference),
                rmse=float(np.sqrt(np.mean((estimates - reference) ** 2))),
                ci=(float(low), float(high)),
            )
        )
    return SubsampleStudy(reference, tuple(rows), replace, n_resamples, paired)


def _run_counts(n_runs: object, *, minimum: int) -> tuple[list[int], bool]:
    """Return the numbers of runs as Python integers, and whether a single one was given."""
    scalar = np.ndim(n_runs) == 0
    items = [n_runs] if scalar else list(np.asarray(n_runs).ravel())
    counts = []
    for item in items:
        if isinstance(item, bool | np.bool_) or not isinstance(item, numbers.Integral):
            msg = f"every number of runs must be an integer, got {item!r}"
            raise TypeError(msg)
        counts.append(int(item))
    if any(n < minimum for n in counts):
        msg = f"every number of runs must be at least {minimum}"
        raise ValueError(msg)
    return counts, scalar


def _check_power(power: float, alpha: float) -> None:
    """Raise unless the target power is a level above ``alpha``, which a zero effect already has."""
    check_alpha(alpha)
    as_level(power, name="power")
    if power <= alpha:
        msg = f"power must exceed alpha ({alpha}), the power of a zero effect; got {power}"
        raise ValueError(msg)


_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _fitted_scale(array: NDArray[np.float64], family: Family) -> NDArray[np.float64]:
    """Return the runs on the scale where the normal or lognormal family is a normal."""
    if family == "normal":
        return array
    if np.any(array <= 0):
        msg = "the lognormal family needs strictly positive values"
        raise ValueError(msg)
    return np.asarray(np.log(array), dtype=np.float64)


def _check_positive(value: float, name: str) -> None:
    """Raise if ``value`` is not strictly positive."""
    if not value > 0:
        msg = f"{name} must be positive, got {value}"
        raise ValueError(msg)


def _root_from_zero(gap: Callable[[float], float], upper: float) -> float:
    """Return the root of an increasing ``gap`` that is negative at zero, widening the bracket."""
    for _ in range(_BRACKET_DECADES):
        if gap(upper) >= 0:
            return float(optimize.brentq(gap, 0.0, upper, xtol=1e-12))
        logger.debug("the target power is not reached at %g: the root search widens tenfold", upper)
        upper *= 10.0
    msg = "no effect reaches the target power; lower the power or raise alpha"
    raise ValueError(msg)


_BRACKET_DECADES = 12
"""Times the search of a minimum detectable effect widens its upper limit tenfold."""


def _two_sided_power(noncentrality: float, df: int, alpha: float, method: PowerMethod) -> float:
    """Return the power of a two-sided test with the given noncentrality and degrees of freedom.

    The t power is the upper tail of the noncentral F with one numerator degree of freedom, the
    square of the noncentral t. It holds both tails in one term, and stays finite where the far
    tail of the noncentral t is not computable.
    """
    check_alpha(alpha)
    if noncentrality == 0.0:
        return alpha
    if method == "normal":
        z = float(stats.norm.ppf(1 - alpha / 2))
        return float(stats.norm.sf(z - noncentrality) + stats.norm.cdf(-z - noncentrality))
    choice: str = method
    if choice != "t":
        msg = f"method must be 'normal' or 't', got {method!r}"
        raise ValueError(msg)
    critical = float(stats.t.ppf(1 - alpha / 2, df))
    return _noncentral_f_sf(critical**2, 1, df, noncentrality**2)


def _noncentral_f_sf(x: float, df_effect: int, df_resid: int, noncentrality: float) -> float:
    """Return the upper tail of the noncentral F.

    SciPy 1.13 reports a division by zero inside its series for some arguments, with few
    residual degrees of freedom, and returns the right value; the report is not passed on.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return float(stats.ncf.sf(x, df_effect, df_resid, noncentrality))


@dataclass(frozen=True)
class ItemSubsetMisranking:
    """How often a smaller test set orders two conditions the other way from the full test set.

    Attributes
    ----------
    conditions : tuple of str
        The conditions, in the order given.
    sizes : tuple of int
        Sizes of the smaller test sets.
    p_switch : numpy.ndarray
        ``p_switch[s, i, j]`` is the probability that a test set of ``sizes[s]`` items puts the
        conditions ``i`` and ``j`` in the other order from the full test set. It is symmetric in
        ``i`` and ``j``, and NaN on the diagonal and for pairs tied on the full test set.
    p_tie : numpy.ndarray
        The same for a tie on the smaller test set, within the tie tolerance.
    full_means : tuple of float
        Mean score of each condition over the full test set.
    n_items : int
        Items of the full test set.
    replace : bool
        Whether the items of a smaller test set were drawn with replacement.
    n_resamples : int
        Smaller test sets drawn per size.
    """

    conditions: tuple[str, ...]
    sizes: tuple[int, ...]
    p_switch: NDArray[np.float64]
    p_tie: NDArray[np.float64]
    full_means: tuple[float, ...]
    n_items: int
    replace: bool
    n_resamples: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


def item_subset_misranking(
    per_item: Mapping[str, ArrayLike],
    sizes: int | Sequence[int],
    *,
    groups: ArrayLike | None = None,
    replace: bool = True,
    tie_tolerance: float = defaults.TIE_TOLERANCE,
    n_resamples: int = defaults.N_RESAMPLES_ITEM_SUBSETS,
    rng: RNG = None,
) -> ItemSubsetMisranking:
    """Estimate how often a smaller test set would order two conditions the other way.

    The full test set orders the conditions by their mean score over its items. A test set of
    fewer items, drawn like them, gives another order now and then; how often, for each pair and
    each size, says how large a test set has to be for its order to hold. The full test set
    stands for the source of the items, so this measures the sampling of the items alone, not the
    randomness of training, which :func:`tetera.ranking.misranking_probability` covers.

    The items of each smaller test set are shared out among their groups, such as the videos
    their frames come from, in proportion to the size of each group (largest remainders). Within
    a group they are drawn with replacement, as a new test set from the same source would be.
    ``replace=False`` draws them from the items at hand without replacement instead, which
    narrows the spread as the size approaches the full test set.

    Parameters
    ----------
    per_item : mapping of str to array_like
        One score per item for each condition, the same items in the same order, such as whether
        each frame was detected or its precision.
    sizes : int or sequence of int
        Sizes of the smaller test sets. Each size draws from the generator in turn.
    groups : array_like, optional
        The group of each item. Without groups, the items are drawn from all of them alike.
    replace : bool, default True
        Draw the items of a group with replacement.
    tie_tolerance : float, default 1e-9
        Mean scores closer than this, in the units of the scores, are tied.
    n_resamples : int, default 2000
        Smaller test sets drawn per size.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the draws (SPEC 7). The groups draw in the order in which they
        first appear.

    Returns
    -------
    ItemSubsetMisranking

    Raises
    ------
    ValueError
        If there are fewer than two conditions, they do not share their items, a size is below 1
        or above the full test set without replacement, or a group label is missing.

    Examples
    --------
    >>> detected = {"a": [1, 1, 0, 1, 0, 1, 1, 0], "b": [1, 0, 1, 1, 1, 0, 0, 0]}
    >>> result = item_subset_misranking(detected, [2, 8, 64], rng=0)
    >>> result.p_switch[:, 0, 1].round(2).tolist()
    [0.25, 0.22, 0.08]
    """
    names = list(per_item)
    if len(names) < 2:
        msg = f"per_item needs at least two conditions, got {len(names)}"
        raise ValueError(msg)
    columns = [as_runs(per_item[name], name=f"per_item[{name!r}]") for name in names]
    n_items = columns[0].size
    if any(column.size != n_items for column in columns):
        msg = "every condition of per_item needs a score for the same items"
        raise ValueError(msg)
    values = np.column_stack(columns)
    size_list: list[int] = []
    for size in np.atleast_1d(np.asarray(sizes, dtype=object)).tolist():
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or int(size) < 1:
            msg = f"every size must be an integer of at least 1, got {size!r}"
            raise ValueError(msg)
        if not replace and int(size) > n_items:
            msg = f"without replacement a size cannot exceed the {n_items} items, got {size}"
            raise ValueError(msg)
        size_list.append(int(size))
    if tie_tolerance < 0 or math.isnan(tie_tolerance):
        msg = f"tie_tolerance must be zero or positive, got {tie_tolerance}"
        raise ValueError(msg)
    check_resamples(n_resamples, minimum=1)
    group_positions = _group_positions(groups, n_items)
    generator = np.random.default_rng(rng)
    full = values.mean(axis=0)
    n_conditions = len(names)
    p_switch = np.full((len(size_list), n_conditions, n_conditions), np.nan)
    p_tie = np.full_like(p_switch, np.nan)
    for s, size in enumerate(size_list):
        subsets = _item_subsets(group_positions, int(size), n_resamples, generator, replace=replace)
        means = np.column_stack([values[subsets, j].mean(axis=1) for j in range(n_conditions)])
        for i in range(n_conditions):
            for j in range(n_conditions):
                gap = full[i] - full[j]
                if i == j or abs(gap) <= tie_tolerance:
                    continue
                kept = (means[:, i] - means[:, j]) * np.sign(gap)
                p_switch[s, i, j] = np.mean(kept < -tie_tolerance)
                p_tie[s, i, j] = np.mean(np.abs(kept) <= tie_tolerance)
    logger.info(
        "smaller test sets of %s items out of %d, in %d groups, %d per size, %s replacement",
        [int(size) for size in size_list],
        n_items,
        len(group_positions),
        n_resamples,
        "with" if replace else "without",
    )
    return ItemSubsetMisranking(
        conditions=tuple(names),
        sizes=tuple(int(size) for size in size_list),
        p_switch=p_switch,
        p_tie=p_tie,
        full_means=tuple(float(mean) for mean in full),
        n_items=n_items,
        replace=replace,
        n_resamples=int(n_resamples),
    )


def _group_positions(groups: ArrayLike | None, n_items: int) -> list[NDArray[np.intp]]:
    """Return the positions of the items of each group, in the order the groups first appear."""
    if groups is None:
        return [np.arange(n_items)]
    labels = np.asarray(groups)
    if labels.shape != (n_items,) or _missing_labels(labels):
        msg = f"groups needs one label for each of the {n_items} items"
        raise ValueError(msg)
    return [np.flatnonzero(labels == label) for label in dict.fromkeys(labels.tolist())]


def _item_subsets(
    groups: list[NDArray[np.intp]],
    size: int,
    n_draws: int,
    generator: np.random.Generator,
    *,
    replace: bool,
) -> NDArray[np.intp]:
    """Return ``n_draws`` test sets of ``size`` items shared out among the groups, as positions."""
    allocation = _proportional_allocation([g.size for g in groups], size, cap=not replace)
    drawn = []
    for positions, count in zip(groups, allocation, strict=True):
        if count == 0:
            continue
        if replace:
            drawn.append(positions[generator.integers(0, positions.size, size=(n_draws, count))])
        else:
            keys = generator.random((n_draws, positions.size))
            drawn.append(positions[np.argpartition(keys, count - 1, axis=1)[:, :count]])
    return np.concatenate(drawn, axis=1)


def _proportional_allocation(group_sizes: list[int], size: int, *, cap: bool) -> list[int]:
    """Share ``size`` draws out among groups in proportion to their sizes, by largest remainders.

    With ``cap`` no group receives more draws than it has items, as drawing without replacement
    needs.
    """
    total = sum(group_sizes)
    raw = [size * n / total for n in group_sizes]
    allocation = [
        min(math.floor(r), n) if cap else math.floor(r)
        for r, n in zip(raw, group_sizes, strict=True)
    ]
    order = sorted(range(len(group_sizes)), key=lambda g: raw[g] - math.floor(raw[g]), reverse=True)
    step = 0
    while sum(allocation) < size:
        g = order[step % len(order)]
        if not cap or allocation[g] < group_sizes[g]:
            allocation[g] += 1
        step += 1
    return allocation

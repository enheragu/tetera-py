"""Comparisons: is an improvement real or seed noise, and are two conditions equivalent.

A difference between two conditions trained a few times each has to be read against the spread of
their runs. This module provides the tests and intervals for one comparison:

- unpaired (Welch or Student) or paired by seed, with a label that says whether the data separate
  the two conditions (:func:`compare`);
- equivalence within a margin, by two one-sided tests (TOST), with a reading of the result
  (:func:`equivalence`);
- distribution-free checks on paired differences: Hodges-Lehmann, the sign-flip test and the
  wins per seed;
- contrasts over evaluation units with seeds nested in them, such as test subjects or folds,
  with the random- and fixed-effects estimands and the heterogeneity between units
  (:func:`unit_contrast`);
- item-level tests between two conditions evaluated on the same items (:func:`paired_items`).

A difference that the data do not resolve is *not separated*. It is called *equivalent* only when
an equivalence test supports it (Shadish, Cook and Campbell 2002, p. 44).

References
----------
.. [1] Welch, B. L. (1947). The generalization of Student's problem when several different
   population variances are involved. Biometrika, 34, 28-35.
.. [2] Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power
   approach for assessing the equivalence of average bioavailability. Journal of
   Pharmacokinetics and Biopharmaceutics, 15, 657-680.
.. [3] Hodges, J. L. and Lehmann, E. L. (1963). Estimates of location based on rank tests.
   The Annals of Mathematical Statistics, 34, 598-611.
.. [4] McNemar, Q. (1947). Note on the sampling error of the difference between correlated
   proportions or percentages. Psychometrika, 12, 153-157.
"""

import itertools
import logging
import math
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats

from tetera import defaults
from tetera._serialize import plain_dict
from tetera._validation import (
    as_resamples,
    as_runs,
    as_unit_matrix,
    check_alpha,
    check_resamples,
    has_spread,
)
from tetera.exceptions import SmallSampleWarning
from tetera.metric import Metric

logger = logging.getLogger(__name__)

__all__ = [
    "Comparison",
    "Equivalence",
    "Heterogeneity",
    "HodgesLehmann",
    "PairedItems",
    "SeedNoiseGain",
    "SeedWins",
    "SignFlip",
    "TSummary",
    "UnitContrast",
    "chance_bound",
    "compare",
    "equivalence",
    "equivalence_from_summary",
    "gain_vs_seed_noise",
    "heterogeneity_independent",
    "hodges_lehmann",
    "paired_items",
    "seed_wins",
    "sign_flip_test",
    "t_summary",
    "unit_contrast",
]

Test = Literal["welch", "student", "paired_t"]
Distribution = Literal["t", "z"]
Label = Literal["separated", "not_separated"]
Reading = Literal[
    "superior", "real_small", "equivalent", "inconclusive", "real_small_negative", "inferior"
]
RNG = np.random.Generator | int | None


@dataclass(frozen=True)
class TSummary:
    """A t statistic with its two-sided and TOST intervals.

    Attributes
    ----------
    estimate : float
        The estimated difference, ``a - b`` in the units of the metric.
    se : float
        Its standard error.
    df : float or None
        Degrees of freedom of Student's t, or ``None`` for the standard normal.
    t : float
        ``estimate / se``.
    p_value : float
        Two-sided p-value of ``estimate = 0``.
    ci : tuple of float
        Two-sided interval at level ``1 - alpha``.
    ci_tost : tuple of float
        Two-sided interval at level ``1 - 2 alpha``, the one of the equivalence test.
    alpha : float
        Significance level.
    """

    estimate: float
    se: float
    df: float | None
    t: float
    p_value: float
    ci: tuple[float, float]
    ci_tost: tuple[float, float]
    alpha: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"], data["ci_tost"] = list(self.ci), list(self.ci_tost)
        return plain_dict(data)


@dataclass(frozen=True)
class Comparison:
    """Result of comparing two conditions.

    Attributes
    ----------
    summary : TSummary
        The difference ``a - b`` with its test and intervals.
    test : {"welch", "student", "paired_t"}
        The test used.
    n_a, n_b : int
        Runs of each condition (equal when paired).
    effect_size : float or None
        Standardized difference: Cohen's d with the pooled SD when unpaired, d_z (mean over SD of
        the paired differences) when paired. ``None`` when the SD is zero.
    label : {"separated", "not_separated"}
        Whether the two-sided interval excludes zero.
    favored : {"a", "b"} or None
        The better condition when separated, according to the orientation of the metric.
    """

    summary: TSummary
    test: Test
    n_a: int
    n_b: int
    effect_size: float | None
    label: Label
    favored: Literal["a", "b"] | None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["summary"] = self.summary.to_dict()
        return plain_dict(data)


@dataclass(frozen=True)
class Equivalence:
    """Result of an equivalence test between two conditions.

    Attributes
    ----------
    summary : TSummary
        The difference ``a - b`` with its intervals.
    margin : float
        Half-width of the equivalence region, ``(-margin, margin)``.
    p_tost : float
        p-value of the two one-sided tests: the larger of both.
    equivalent : bool
        Whether ``p_tost < alpha``, which is the same as ``ci_tost`` lying inside the margin.
    reading : str
        Reading of ``a`` against ``b``, on the scale where higher is better, after Lakens,
        Scheel and Isager (2018): *superior* (the two-sided interval is above zero and the upper
        limit of the TOST interval reaches the margin, so the difference is separated and not
        shown to be negligible), *real_small* (above zero and inside the margin), *equivalent*,
        *inconclusive* (it holds zero but not inside the margin), and the mirrors
        *real_small_negative* and *inferior*.
    distribution : {"t", "z"}
        Reference distribution of the intervals: Student's t or the standard normal.
    """

    summary: TSummary
    margin: float
    p_tost: float
    equivalent: bool
    reading: Reading
    distribution: Distribution

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["summary"] = self.summary.to_dict()
        return plain_dict(data)


@dataclass(frozen=True)
class HodgesLehmann:
    """One-sample Hodges-Lehmann estimate of the centre of paired differences.

    Attributes
    ----------
    estimate : float
        Median of the Walsh averages ``(d_i + d_j) / 2``, ``i <= j``.
    ci : tuple of float
        Confidence interval.
    level : float
        Its achieved confidence level. With the exact signed-rank distribution it is the attainable
        level closest to and at least ``1 - alpha``; with too few differences to reach that
        level, the interval is the range of the Walsh averages and its confidence is lower (a
        ``SmallSampleWarning`` says so).
    method : {"exact", "normal", "bootstrap"}
        How the interval was obtained.
    """

    estimate: float
    ci: tuple[float, float]
    level: float
    method: Literal["exact", "normal", "bootstrap"]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class SignFlip:
    """Sign-flip (randomization) test of a zero mean of paired differences.

    Attributes
    ----------
    p_value : float
        Two-sided p-value. When sampled, it is ``(count + 1) / (n + 1)``, which keeps it valid.
    n_patterns : int
        Sign patterns used: all ``2 ** n`` when exact, otherwise the sampled number.
    exact : bool
        Whether every pattern was enumerated.
    """

    p_value: float
    n_patterns: int
    exact: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class SeedWins:
    """How often each condition wins on the seeds they share.

    Attributes
    ----------
    n_seeds : int
        Shared seeds.
    wins_a, wins_b, ties : int
        Seeds where ``a`` is strictly better, where ``b`` is, and where both are equal.
    share_a : float
        ``wins_a / n_seeds``, the win fraction of ``a``.
    """

    n_seeds: int
    wins_a: int
    wins_b: int
    ties: int
    share_a: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class Heterogeneity:
    """Spread of a contrast between evaluation units, beyond the seed noise.

    Attributes
    ----------
    tau : float
        Standard deviation of the true effect across units, by moments, clipped at zero.
    ci : tuple of float
        Its interval, from the chi-square interval of the variance of the unit means (it assumes
        the same seed noise in every unit), clipped at zero.
    var_unit_means : float
        Sample variance of the unit means.
    noise : float
        Mean seed-noise variance of a unit mean.
    sigma_w : float
        Per-seed standard deviation of the difference: the square root of the mean over units of
        their variances across seeds, each unit weighing the same whatever its number of seeds.
    """

    tau: float
    ci: tuple[float, float]
    var_unit_means: float
    noise: float
    sigma_w: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class UnitContrast:
    """A contrast over evaluation units with seeds nested in them.

    Attributes
    ----------
    n_units : int
        Units with at least one run.
    seeds_per_unit : tuple of int
        Runs of each kept unit.
    unit_means : tuple of float
        Mean difference of each kept unit.
    random : TSummary
        Random-effects estimand: the t over the unit means (``n_units - 1`` degrees of freedom).
        Its error holds the heterogeneity between units and the seed noise, and it is the one
        that generalizes beyond these units.
    fixed : TSummary or None
        Fixed-effects estimand ("these units"): only the seed noise counts. ``None`` when a unit
        has fewer than two seeds. Its standard error adds the variance of each unit, and its
        degrees of freedom, ``sum(n_i - 1)``, are those of a pooled variance; with very different
        variances between units they are optimistic.
    heterogeneity : Heterogeneity or None
        ``None`` when a unit has fewer than two seeds.
    """

    n_units: int
    seeds_per_unit: tuple[int, ...]
    unit_means: tuple[float, ...]
    random: TSummary
    fixed: TSummary | None
    heterogeneity: Heterogeneity | None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "n_units": self.n_units,
                "seeds_per_unit": list(self.seeds_per_unit),
                "unit_means": list(self.unit_means),
                "random": self.random.to_dict(),
                "fixed": None if self.fixed is None else self.fixed.to_dict(),
                "heterogeneity": None
                if self.heterogeneity is None
                else self.heterogeneity.to_dict(),
            }
        )


@dataclass(frozen=True)
class SeedNoiseGain:
    """How often two runs of the same condition differ by at least a given gain.

    Attributes
    ----------
    gains : tuple of float
        The gains read, in the order given.
    n_pairs : int
        Ordered pairs of distinct runs compared (within each unit, when there are units).
    sigma : float
        Per-run standard deviation used by the normal reference.
    two_sided : tuple of float
        ``P(|d| >= gain)`` among the pairs, aligned with ``gains``.
    one_sided : tuple of float
        ``P(d >= gain)`` among the pairs, aligned with ``gains``.
    normal_two_sided, normal_one_sided : tuple of float
        The same for a difference distributed as ``N(0, 2 sigma^2)``.
    """

    gains: tuple[float, ...]
    n_pairs: int
    sigma: float
    two_sided: tuple[float, ...]
    one_sided: tuple[float, ...]
    normal_two_sided: tuple[float, ...]
    normal_one_sided: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()
            }
        )


@dataclass(frozen=True)
class PairedItems:
    """Item-level comparison of two conditions evaluated on the same items.

    Attributes
    ----------
    n_items : int
        Items compared.
    mean_difference : float
        The statistic: mean of ``score_a - score_b``, or the mean of the stratum means when there
        are strata.
    sign_flip : SignFlip
        Sign-flip test over items, each item keeping its stratum.
    mcnemar_p : float or None
        Exact McNemar p-value when both scores are binary (one run per item), otherwise ``None``.
    discordant : tuple of int or None
        Items right only in ``a`` and right only in ``b`` when binary, otherwise ``None``.
    ci : tuple of float or None
        Percentile interval of the statistic over the item resamples given, ``None`` without them.
    level : float or None
        Level of ``ci``, ``1 - alpha``.
    """

    n_items: int
    mean_difference: float
    sign_flip: SignFlip
    mcnemar_p: float | None
    discordant: tuple[int, int] | None
    ci: tuple[float, float] | None = None
    level: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["sign_flip"] = self.sign_flip.to_dict()
        data["discordant"] = None if self.discordant is None else list(self.discordant)
        data["ci"] = None if self.ci is None else list(self.ci)
        return plain_dict(data)


def t_summary(
    estimate: float,
    se: float,
    df: float,
    *,
    alpha: float = defaults.ALPHA,
    distribution: Distribution = "t",
) -> TSummary:
    """Return the t statistic, p-value and intervals of an estimate with a known standard error.

    Parameters
    ----------
    estimate : float
        The estimate.
    se : float
        Its standard error. With zero, the intervals collapse on the estimate.
    df : float
        Degrees of freedom of Student's t. Ignored with ``distribution="z"``.
    alpha : float, default 0.05
        Significance level.
    distribution : {"t", "z"}, default "t"
        Student's t or the standard normal.

    Returns
    -------
    TSummary
    """
    if se < 0 or math.isnan(se):
        msg = f"se must be zero or positive, got {se}"
        raise ValueError(msg)
    if not math.isfinite(estimate):
        msg = f"estimate must be finite, got {estimate}"
        raise ValueError(msg)
    if not df > 0:
        msg = f"df must be positive, got {df}"
        raise ValueError(msg)
    check_alpha(alpha)
    if distribution not in ("t", "z"):
        msg = f"distribution must be 't' or 'z', got {distribution!r}"
        raise ValueError(msg)
    reference_df = None if distribution == "z" else float(df)
    if se > 0:
        t = estimate / se
        p_value = float(2.0 * _sf(abs(t), reference_df))
    else:
        t = 0.0 if estimate == 0 else math.copysign(math.inf, estimate)
        p_value = 1.0 if estimate == 0 else 0.0
    q_two = _ppf(1.0 - alpha / 2.0, reference_df)
    q_tost = _ppf(1.0 - alpha, reference_df)
    return TSummary(
        estimate=float(estimate),
        se=float(se),
        df=reference_df,
        t=float(t),
        p_value=p_value,
        ci=(estimate - q_two * se, estimate + q_two * se),
        ci_tost=(estimate - q_tost * se, estimate + q_tost * se),
        alpha=alpha,
    )


def compare(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    *,
    paired: bool = False,
    test: Test | None = None,
    alpha: float = defaults.ALPHA,
    distribution: Distribution = "t",
) -> Comparison:
    """Test whether the difference between two conditions is separated from zero.

    Parameters
    ----------
    a, b : array_like
        The runs of each condition. When ``paired``, aligned by seed, with the same length.
    metric : Metric
        The metric, with its orientation and bounds.
    paired : bool, default False
        Whether the runs are paired by seed.
    test : {"welch", "student", "paired_t"}, optional
        By default ``"paired_t"`` when paired and ``"welch"`` otherwise [1]_.
    alpha : float, default 0.05
        Significance level of the test and of the two-sided interval.
    distribution : {"t", "z"}, default "t"
        Reference distribution of the intervals.

    Returns
    -------
    Comparison

    Examples
    --------
    >>> acc = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> result = compare([0.91, 0.92, 0.93, 0.92], [0.88, 0.89, 0.90, 0.89], acc)
    >>> result.label, result.favored
    ('separated', 'a')
    """
    array_a, array_b = metric.check_runs(a, name="a"), metric.check_runs(b, name="b")
    chosen: str = test if test is not None else ("paired_t" if paired else "welch")
    if chosen not in ("welch", "student", "paired_t"):
        msg = f"test must be 'welch', 'student' or 'paired_t', got {chosen!r}"
        raise ValueError(msg)
    if (chosen == "paired_t") != paired:
        msg = f"test {chosen!r} does not match paired={paired}"
        raise ValueError(msg)
    selected: Test = (
        "paired_t" if chosen == "paired_t" else ("student" if chosen == "student" else "welch")
    )
    estimate, se, df, effect = _difference(array_a, array_b, selected)
    logger.info(
        "difference of %d and %d runs: %s test%s, %s distribution, standard error %g%s",
        array_a.size,
        array_b.size,
        selected,
        " (the default)" if test is None else "",
        distribution,
        se,
        "" if se > 0 else ": no spread, so the intervals collapse on the estimate",
    )
    summary = t_summary(estimate, se, df, alpha=alpha, distribution=distribution)
    separated = summary.ci[0] > 0 or summary.ci[1] < 0
    favored: Literal["a", "b"] | None = None
    if separated:
        a_higher = summary.estimate > 0
        favored = "a" if a_higher == metric.higher_is_better else "b"
    return Comparison(
        summary=summary,
        test=selected,
        n_a=int(array_a.size),
        n_b=int(array_b.size),
        effect_size=effect,
        label="separated" if separated else "not_separated",
        favored=favored,
    )


def equivalence(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    *,
    margin: float,
    paired: bool = False,
    alpha: float = defaults.ALPHA,
    distribution: Distribution = "t",
) -> Equivalence:
    """Test whether two conditions are equivalent within ``(-margin, margin)``.

    The two one-sided tests reject both ``a - b <= -margin`` and ``a - b >= margin`` at level
    ``alpha`` exactly when the interval at level ``1 - 2 alpha`` lies inside the margin [2]_.

    Parameters
    ----------
    a, b : array_like
        The runs of each condition, aligned by seed when ``paired``.
    metric : Metric
        The metric, with its orientation and bounds.
    margin : float
        Half-width of the equivalence region, in the units of the metric. It is a decision of the
        study, fixed before looking: the smallest difference of interest.
    paired : bool, default False
        Whether the runs are paired by seed (paired t; otherwise Welch).
    alpha : float, default 0.05
        Level of each one-sided test.
    distribution : {"t", "z"}, default "t"
        Reference distribution. The CPC18 study used ``"z"``.

    Returns
    -------
    Equivalence
    """
    comparison = compare(a, b, metric, paired=paired, alpha=alpha, distribution=distribution)
    return equivalence_from_summary(comparison.summary, metric, margin=margin)


def equivalence_from_summary(summary: TSummary, metric: Metric, *, margin: float) -> Equivalence:
    """Return the equivalence test and reading of an existing t summary.

    The reference distribution is that of ``summary``: the standard normal when its ``df`` is
    None, Student's t otherwise.

    Parameters
    ----------
    summary : TSummary
        A difference ``a - b`` with its standard error, for example the random-effects estimand
        of :func:`unit_contrast`.
    metric : Metric
        Gives the orientation for the reading.
    margin : float
        Half-width of the equivalence region, positive.

    Returns
    -------
    Equivalence

    Raises
    ------
    ValueError
        If ``margin`` is not positive.
    """
    used: Distribution = "z" if summary.df is None else "t"
    if not margin > 0:
        msg = f"margin must be positive, got {margin}"
        raise ValueError(msg)
    if summary.se == 0:
        p_tost = 0.0 if abs(summary.estimate) < margin else 1.0
    else:
        p_tost = float(
            max(
                _sf((summary.estimate + margin) / summary.se, summary.df),
                _sf((margin - summary.estimate) / summary.se, summary.df),
            )
        )
    return Equivalence(
        summary=summary,
        margin=float(margin),
        p_tost=p_tost,
        equivalent=p_tost < summary.alpha,
        reading=_reading(summary, margin, metric),
        distribution=used,
    )


def hodges_lehmann(
    differences: ArrayLike,
    *,
    alpha: float = defaults.ALPHA,
    method: Literal["exact", "bootstrap"] = "exact",
    n_resamples: int = defaults.N_RESAMPLES_HODGES_LEHMANN,
    rng: RNG = None,
) -> HodgesLehmann:
    """Return the Hodges-Lehmann estimate of paired differences and its interval [3]_.

    Parameters
    ----------
    differences : array_like
        Paired differences, one per seed or per unit.
    alpha : float, default 0.05
        One minus the confidence of the interval.
    method : {"exact", "bootstrap"}, default "exact"
        The exact interval inverts the signed-rank distribution; beyond 300 differences it uses
        its normal approximation, and the result says so in its ``method``. The
        Bootstrap one
        takes percentiles of the estimate over resamples of the differences.
    n_resamples : int, default 2000
        Resamples of the Bootstrap interval.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the Bootstrap interval (SPEC 7).

    Returns
    -------
    HodgesLehmann

    Examples
    --------
    >>> result = hodges_lehmann([0.4, 1.2, 0.8, -0.1, 0.9, 1.5, 0.3, 0.7, 1.1])
    >>> round(result.estimate, 2), round(result.level, 3)
    (0.75, 0.961)
    """
    d = as_runs(differences, name="differences", min_runs=2)
    check_alpha(alpha)
    estimate = float(np.median(_walsh_averages(d)))
    if method == "bootstrap":
        check_resamples(n_resamples, minimum=2)
        generator = np.random.default_rng(rng)
        resampled = [
            float(np.median(_walsh_averages(d[generator.integers(0, d.size, d.size)])))
            for _ in range(n_resamples)
        ]
        low, high = np.percentile(resampled, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        logger.info(
            "interval of the Hodges-Lehmann estimate of %d differences: bootstrap, %d resamples, "
            "level %g",
            d.size,
            n_resamples,
            1.0 - alpha,
        )
        return HodgesLehmann(estimate, (float(low), float(high)), 1.0 - alpha, "bootstrap")
    choice: str = method
    if choice != "exact":
        msg = f"method must be 'exact' or 'bootstrap', got {method!r}"
        raise ValueError(msg)
    walsh = np.sort(_walsh_averages(d))
    n = d.size
    if n <= defaults.HODGES_LEHMANN_EXACT_MAX:
        cdf = _signed_rank_cdf(n)
        below = np.flatnonzero(cdf <= alpha / 2)
        rank = int(below[-1]) + 1 if below.size else 1
        confidence = float(1.0 - 2.0 * cdf[rank - 1])
        used: Literal["exact", "normal"] = "exact"
        if confidence < 1.0 - alpha - 1e-12:
            warnings.warn(
                f"{n} differences cannot reach a confidence of {1.0 - alpha:g}; the interval is "
                f"the range of the Walsh averages, with confidence {confidence:.4g}",
                SmallSampleWarning,
                stacklevel=2,
            )
    else:
        mean = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        rank = max(1, math.floor(mean - float(stats.norm.ppf(1 - alpha / 2)) * sd + 0.5))
        confidence = float(1.0 - 2.0 * stats.norm.cdf((rank - 1 + 0.5 - mean) / sd))
        used = "normal"
    logger.info(
        "interval of the Hodges-Lehmann estimate of %d differences: %s signed-rank distribution "
        "(the limit of the exact one is %d differences), Walsh averages %d from each end, "
        "achieved level %.4g",
        n,
        "exact" if used == "exact" else "normal approximation of the",
        defaults.HODGES_LEHMANN_EXACT_MAX,
        rank,
        confidence,
    )
    return HodgesLehmann(
        estimate, (float(walsh[rank - 1]), float(walsh[walsh.size - rank])), confidence, used
    )


def sign_flip_test(
    differences: ArrayLike, *, n_resamples: int = defaults.N_RESAMPLES, rng: RNG = None
) -> SignFlip:
    """Test a zero mean of paired differences by flipping their signs.

    Under the null hypothesis each difference is as likely to be positive as negative. Up to 16
    differences every sign pattern is enumerated; beyond that ``n_resamples`` patterns are drawn.

    Parameters
    ----------
    differences : array_like
        Paired differences, one per seed or per unit.
    n_resamples : int, default 40000
        Sampled patterns when there are more than 16 differences.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed for the sampled patterns (SPEC 7).

    Returns
    -------
    SignFlip

    Examples
    --------
    >>> sign_flip_test([0.4, 1.2, 0.8, 0.1, 0.9]).p_value
    0.0625
    """
    d = as_runs(differences, name="differences")
    return _sign_flip(d, None, n_resamples, rng)


def seed_wins(a: ArrayLike, b: ArrayLike, metric: Metric) -> SeedWins:
    """Count on how many shared seeds each condition is better.

    Parameters
    ----------
    a, b : array_like
        The runs of each condition, aligned by seed.
    metric : Metric
        The metric, with its orientation.

    Returns
    -------
    SeedWins
    """
    array_a, array_b = _paired_arrays(a, b, metric)
    better_a = array_a > array_b if metric.higher_is_better else array_a < array_b
    better_b = array_b > array_a if metric.higher_is_better else array_b < array_a
    n = int(array_a.size)
    wins_a, wins_b = int(np.count_nonzero(better_a)), int(np.count_nonzero(better_b))
    return SeedWins(n, wins_a, wins_b, n - wins_a - wins_b, wins_a / n)


def unit_contrast(differences: ArrayLike, *, alpha: float = defaults.ALPHA) -> UnitContrast:
    """Contrast two conditions over evaluation units with seeds nested in them.

    Parameters
    ----------
    differences : array_like
        A (units, seeds) matrix of per-run differences ``a - b``, the same seed in both
        conditions, with NaN where a run is missing. A unit keeps the seeds it has.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    UnitContrast

    Raises
    ------
    ValueError
        If fewer than two units have runs.
    """
    matrix = as_unit_matrix(differences, name="differences")
    check_alpha(alpha)
    counts = np.sum(~np.isnan(matrix), axis=1)
    rows = [row[~np.isnan(row)] for row in matrix[counts > 0]]
    counts = counts[counts > 0]
    n_units = len(rows)
    if n_units < 2:
        msg = f"a unit contrast needs at least 2 units with runs, got {n_units}"
        raise ValueError(msg)
    means = np.array([row.mean() for row in rows])
    random = t_summary(
        float(means.mean()), float(means.std(ddof=1) / math.sqrt(n_units)), n_units - 1, alpha=alpha
    )
    fixed = heterogeneity = None
    if np.all(counts >= 2):
        variances = np.array([row.var(ddof=1) for row in rows])
        se_fixed = math.sqrt(float(np.sum(variances / counts))) / n_units
        fixed = t_summary(float(means.mean()), se_fixed, int(np.sum(counts - 1)), alpha=alpha)
        heterogeneity = _heterogeneity(means, variances / counts, variances, alpha)
    logger.info(
        "unit contrast over %d of %d units, with %d to %d seeds each; the fixed-effects "
        "estimand and the heterogeneity are %s (units with one seed: %d)",
        n_units,
        matrix.shape[0],
        int(counts.min()),
        int(counts.max()),
        "left out" if fixed is None else "computed",
        int(np.count_nonzero(counts < 2)),
    )
    return UnitContrast(
        n_units=n_units,
        seeds_per_unit=tuple(int(c) for c in counts),
        unit_means=tuple(float(m) for m in means),
        random=random,
        fixed=fixed,
        heterogeneity=heterogeneity,
    )


def heterogeneity_independent(
    a: ArrayLike, b: ArrayLike, *, alpha: float = defaults.ALPHA
) -> Heterogeneity:
    """Return the heterogeneity of ``a - b`` across units when the seeds are not shared.

    Parameters
    ----------
    a, b : array_like
        (units, seeds) matrices of complete runs of each condition, with the same units.
    alpha : float, default 0.05
        One minus the confidence of the interval.

    Returns
    -------
    Heterogeneity
    """
    matrix_a, matrix_b = as_unit_matrix(a, name="a"), as_unit_matrix(b, name="b")
    if np.any(np.isnan(matrix_a)) or np.any(np.isnan(matrix_b)):
        msg = "a and b must be complete; use unit_contrast for paired seeds with missing runs"
        raise ValueError(msg)
    if matrix_a.shape[0] != matrix_b.shape[0] or matrix_a.shape[0] < 2:
        msg = "a and b need the same units, at least 2"
        raise ValueError(msg)
    if matrix_a.shape[1] < 2 or matrix_b.shape[1] < 2:
        msg = "a and b need at least 2 seeds per unit"
        raise ValueError(msg)
    var_a, var_b = matrix_a.var(axis=1, ddof=1), matrix_b.var(axis=1, ddof=1)
    noise = var_a / matrix_a.shape[1] + var_b / matrix_b.shape[1]
    means = matrix_a.mean(axis=1) - matrix_b.mean(axis=1)
    return _heterogeneity(means, noise, var_a + var_b, alpha)


def gain_vs_seed_noise(baseline: ArrayLike, gains: ArrayLike) -> SeedNoiseGain:
    """Return how often two runs of one condition differ by at least each gain.

    A reported gain from a single run is read against the differences that two runs of the same
    condition show by the training randomness alone.

    Parameters
    ----------
    baseline : array_like
        Runs of one condition: one-dimensional, or a (units, seeds) matrix with NaN for missing
        runs, in which case only runs of the same unit are paired.
    gains : array_like
        Gains to read, positive, in the units of the metric.

    Returns
    -------
    SeedNoiseGain
    """
    values = np.array(baseline, dtype=np.float64)
    matrix = as_unit_matrix(values[None, :] if values.ndim == 1 else values, name="baseline")
    rows = [row[~np.isnan(row)] for row in matrix]
    rows = [row for row in rows if row.size > 1]
    if not rows:
        msg = "baseline needs at least one unit with 2 runs"
        raise ValueError(msg)
    n_pairs = sum(r.size * (r.size - 1) for r in rows)
    logger.info(
        "seed-noise gains from %d ordered pairs of runs in %d of %d units; units with fewer "
        "than 2 runs left out",
        n_pairs,
        len(rows),
        matrix.shape[0],
    )
    deviations = np.concatenate([r - r.mean() for r in rows])
    sigma = math.sqrt(float(np.sum(deviations**2)) / sum(r.size - 1 for r in rows))
    gain_values = as_runs(gains, name="gains")
    if np.any(gain_values <= 0):
        msg = "every gain must be positive"
        raise ValueError(msg)
    # A gap equal to the gain up to rounding counts as reaching it, whatever the units.
    tol = defaults.ROUNDING * max(float(np.max(np.abs(r))) for r in rows)
    ordered = [np.sort(r) for r in rows]
    one = tuple(_share_of_gaps_at_least(ordered, float(g) - tol, n_pairs) for g in gain_values)
    two = tuple(
        1.0 if float(g) - tol <= 0.0 else min(1.0, 2.0 * share)
        for g, share in zip(gain_values, one, strict=True)
    )
    z = gain_values / (math.sqrt(2.0) * sigma) if sigma > 0 else np.full(gain_values.size, np.inf)
    normal_two = tuple(float(2 * stats.norm.sf(v)) for v in z)
    normal_one = tuple(float(stats.norm.sf(v)) for v in z)
    return SeedNoiseGain(
        tuple(float(g) for g in gain_values), n_pairs, sigma, two, one, normal_two, normal_one
    )


def paired_items(
    score_a: ArrayLike,
    score_b: ArrayLike,
    *,
    strata: ArrayLike | None = None,
    n_resamples: int = defaults.N_RESAMPLES,
    resamples: ArrayLike | None = None,
    alpha: float = defaults.ALPHA,
    rng: RNG = None,
) -> PairedItems:
    """Compare two conditions evaluated on the same test items.

    The sign-flip and McNemar tests take the items as independent. Items that come in sequences,
    such as the frames of a video, are not: pass resamples that keep their dependence
    (:func:`tetera.components.block_resamples`) and read the interval of the statistic over them.

    Parameters
    ----------
    score_a, score_b : array_like
        One score per item and condition, for example whether the item was right (0 or 1), or the
        share of seeds that got it right.
    strata : array_like, optional
        A label per item, for example its fold. The statistic is then the mean of the stratum
        means, and each item keeps its stratum when its sign is flipped.
    n_resamples : int, default 40000
        Sampled sign patterns when there are more than 16 items.
    resamples : array_like, optional
        Resamples of the items, as positions, one resample per row, such as those of
        :func:`tetera.components.block_resamples`. The statistic is computed on each, and its
        percentiles give ``ci``.
    alpha : float, default 0.05
        One minus the level of ``ci``.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the sampled patterns (SPEC 7).

    Returns
    -------
    PairedItems
        With the exact McNemar test [4]_ when both scores are binary.
    """
    a = as_runs(score_a, name="score_a")
    b = as_runs(score_b, name="score_b")
    if a.size != b.size:
        msg = f"score_a and score_b need one score per item each, got {a.size} and {b.size}"
        raise ValueError(msg)
    labels = None
    if strata is not None:
        labels = np.asarray(strata)
        if _missing_labels(labels):
            msg = "strata needs a label for every item; some are missing"
            raise ValueError(msg)
        if labels.shape != a.shape:
            msg = f"strata needs one label per item, got shape {labels.shape}"
            raise ValueError(msg)
    d = a - b
    statistic = float(_stratified_mean(d, labels))
    flip = _sign_flip(d, labels, n_resamples, rng)
    n_strata = 1 if labels is None else int(np.unique(labels).size)
    mcnemar_p = discordant = None
    if np.all(np.isin(a, (0.0, 1.0))) and np.all(np.isin(b, (0.0, 1.0))):
        only_a, only_b = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
        discordant = (only_a, only_b)
        total = only_a + only_b
        mcnemar_p = 1.0 if total == 0 else float(stats.binomtest(only_a, total, 0.5).pvalue)
        logger.info(
            "item-level comparison of %d items (strata: %d), with the exact McNemar test on %d "
            "and %d discordant items",
            a.size,
            n_strata,
            only_a,
            only_b,
        )
    else:
        logger.info(
            "item-level comparison of %d items (strata: %d); the scores are not binary, so there "
            "is no McNemar test",
            a.size,
            n_strata,
        )
    ci = level = None
    if resamples is not None:
        check_alpha(alpha)
        resampled = _stratified_means(d, labels, as_resamples(resamples, a.size))
        low, high = np.percentile(resampled, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        ci, level = (float(low), float(high)), 1.0 - alpha
    return PairedItems(int(a.size), statistic, flip, mcnemar_p, discordant, ci, level)


def chance_bound(n_items: int, n_classes: int, *, q: float = defaults.CHANCE_QUANTILE) -> float:
    """Return the highest accuracy compatible with guessing among ``n_classes`` on ``n_items``.

    It is the quantile ``q`` of a binomial with success probability ``1 / n_classes``, divided by
    the number of items: an accuracy above it is unlikely to come from chance.

    Parameters
    ----------
    n_items : int
        Test items.
    n_classes : int
        Classes, at least 2.
    q : float, default 0.999
        Quantile of the binomial.

    Returns
    -------
    float
    """
    if n_items < 1 or n_classes < 2:
        msg = f"need n_items >= 1 and n_classes >= 2, got {n_items} and {n_classes}"
        raise ValueError(msg)
    if n_items != int(n_items) or n_classes != int(n_classes):
        msg = f"n_items and n_classes must be whole numbers, got {n_items} and {n_classes}"
        raise ValueError(msg)
    if not 0 < q < 1:
        msg = f"q must be strictly between 0 and 1, got {q}"
        raise ValueError(msg)
    return float(stats.binom.ppf(q, n_items, 1.0 / n_classes) / n_items)


def _share_of_gaps_at_least(
    ordered: Sequence[NDArray[np.float64]], threshold: float, n_pairs: int
) -> float:
    """Share of the ordered pairs of runs of the same unit whose difference is at least ``threshold``.

    Each unit is sorted, so the count takes O(n log n) instead of the n (n - 1) differences.
    """
    count = 0
    for values in ordered:
        below = np.searchsorted(values, values - threshold, side="right")
        count += int(below.sum()) - (values.size if threshold <= 0.0 else 0)
    return count / n_pairs


def _sf(x: float, df: float | None) -> float:
    """Survival function of Student's t, or of the standard normal when ``df`` is ``None``."""
    if df is None:
        return float(special.ndtr(-x))
    return float(special.stdtr(df, -x))


def _ppf(p: float, df: float | None) -> float:
    """Quantile of Student's t, or of the standard normal when ``df`` is ``None``."""
    if df is None:
        return float(stats.norm.ppf(p))
    return float(stats.t.ppf(p, df))


def _paired_arrays(
    a: ArrayLike, b: ArrayLike, metric: Metric
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return two arrays of paired runs, after checking that they have the same length."""
    array_a, array_b = metric.check_runs(a, name="a"), metric.check_runs(b, name="b")
    if array_a.size != array_b.size:
        msg = f"paired runs need the same length, got {array_a.size} and {array_b.size}"
        raise ValueError(msg)
    return array_a, array_b


def _difference(
    a: NDArray[np.float64], b: NDArray[np.float64], test: Test
) -> tuple[float, float, float, float | None]:
    """Return estimate, standard error, degrees of freedom and effect size of ``a - b``."""
    if test == "paired_t":
        if a.size != b.size or a.size < 2:
            msg = f"a paired test needs two equal-length sets of at least 2 runs, got {a.size}, {b.size}"
            raise ValueError(msg)
        d = a - b
        # Differences that are equal up to the rounding of the subtraction have no spread: the
        # range is compared with the size of the runs, of which the differences are computed.
        scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
        sd = float(d.std(ddof=1)) if float(np.ptp(d)) > defaults.ROUNDING * scale else 0.0
        effect = float(d.mean() / sd) if sd > 0 else None
        return float(d.mean()), sd / math.sqrt(d.size), float(d.size - 1), effect
    if a.size < 2 or b.size < 2:
        msg = f"an unpaired test needs at least 2 runs per condition, got {a.size} and {b.size}"
        raise ValueError(msg)
    # Equal runs have no variance; computed, it would be a rounding residue and not zero.
    var_a = float(a.var(ddof=1)) if has_spread(a) else 0.0
    var_b = float(b.var(ddof=1)) if has_spread(b) else 0.0
    n_a, n_b = a.size, b.size
    pooled = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    estimate = float(a.mean() - b.mean())
    effect = estimate / math.sqrt(pooled) if pooled > 0 else None
    if test == "student":
        return estimate, math.sqrt(pooled * (1 / n_a + 1 / n_b)), float(n_a + n_b - 2), effect
    se2_a, se2_b = var_a / n_a, var_b / n_b
    se = math.sqrt(se2_a + se2_b)
    if se == 0:
        return estimate, 0.0, float(n_a + n_b - 2), effect
    df = (se2_a + se2_b) ** 2 / (se2_a**2 / (n_a - 1) + se2_b**2 / (n_b - 1))
    return estimate, se, float(df), effect


def _reading(summary: TSummary, margin: float, metric: Metric) -> Reading:
    """Return the reading of ``a`` against ``b``, on the scale where higher is better."""
    (low, high), (low_t, high_t) = summary.ci, summary.ci_tost
    if not metric.higher_is_better:
        (low, high), (low_t, high_t) = (-high, -low), (-high_t, -low_t)
    if low > 0:
        return "superior" if high_t >= margin else "real_small"
    if high < 0:
        return "inferior" if low_t <= -margin else "real_small_negative"
    return "equivalent" if (low_t > -margin and high_t < margin) else "inconclusive"


def _walsh_averages(d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the Walsh averages ``(d_i + d_j) / 2`` for ``i <= j``."""
    rows, cols = np.triu_indices(d.size)
    return np.asarray((d[rows] + d[cols]) / 2.0, dtype=np.float64)


def _signed_rank_cdf(n: int) -> NDArray[np.float64]:
    """Return ``P(T+ <= t)`` for ``t = 0 ... n(n+1)/2`` of the signed-rank statistic, exactly."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for rank in range(1, n + 1):
        counts[rank:] = counts[rank:] + counts[:-rank].copy()
    return np.asarray(np.cumsum(counts) / 2.0**n, dtype=np.float64)


def _stratified_mean(d: NDArray[np.float64], labels: NDArray[np.generic] | None) -> float:
    """Return the mean of ``d``, or the mean of its stratum means when there are labels."""
    if labels is None:
        return float(d.mean())
    return float(np.mean([d[labels == label].mean() for label in np.unique(labels)]))


def _stratified_means(
    d: NDArray[np.float64], labels: NDArray[np.generic] | None, positions: NDArray[np.intp]
) -> NDArray[np.float64]:
    """Return the statistic of :func:`_stratified_mean` on each resample of the items.

    A stratum that a resample leaves out does not count in its mean of stratum means.
    """
    values = d[positions]
    if labels is None:
        result: NDArray[np.float64] = values.mean(axis=1)
        return result
    drawn = labels[positions]
    sums, counts = [], []
    for label in np.unique(labels):
        member = drawn == label
        sums.append(np.where(member, values, 0.0).sum(axis=1))
        counts.append(member.sum(axis=1))
    total, present = np.column_stack(sums), np.column_stack(counts)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = total / present
    stratified: NDArray[np.float64] = np.nanmean(np.where(present > 0, means, np.nan), axis=1)
    return stratified


def _sign_flip(
    d: NDArray[np.float64],
    labels: NDArray[np.generic] | None,
    n_resamples: int,
    rng: RNG,
) -> SignFlip:
    """Return the sign-flip test of a zero (stratified) mean of ``d``."""
    if n_resamples < 1:
        msg = f"n_resamples must be at least 1, got {n_resamples}"
        raise ValueError(msg)
    weights = np.ones(d.size) / d.size
    if labels is not None:
        groups = np.unique(labels)
        for label in groups:
            mask = labels == label
            weights[mask] = 1.0 / (np.count_nonzero(mask) * groups.size)
    weighted = d * weights
    observed = abs(float(weighted.sum()))
    # Rounding only, relative to the largest value the statistic can take, so that the test
    # does not depend on the units of the metric.
    tol = defaults.ROUNDING * float(np.abs(weighted).sum())
    if d.size <= defaults.SIGN_FLIP_EXACT_MAX:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=d.size)))
        p_value = float(np.mean(np.abs(signs @ weighted) >= observed - tol))
        logger.info(
            "sign-flip test of %d differences: all %d sign patterns", d.size, signs.shape[0]
        )
        return SignFlip(p_value, int(signs.shape[0]), exact=True)
    logger.info(
        "sign-flip test of %d differences: %d sampled sign patterns (all of them up to %d)",
        d.size,
        n_resamples,
        defaults.SIGN_FLIP_EXACT_MAX,
    )
    generator = np.random.default_rng(rng)
    count = 0
    chunk = max(1, defaults.CHUNK_DRAWS // d.size)
    done = 0
    while done < n_resamples:
        size = min(chunk, n_resamples - done)
        logger.debug("sign patterns %d to %d of %d", done + 1, done + size, n_resamples)
        signs = generator.choice((1.0, -1.0), size=(size, d.size))
        count += int(np.count_nonzero(np.abs(signs @ weighted) >= observed - tol))
        done += size
    return SignFlip((count + 1) / (n_resamples + 1), n_resamples, exact=False)


def _heterogeneity(
    means: NDArray[np.float64],
    noise: NDArray[np.float64],
    seed_variances: NDArray[np.float64],
    alpha: float,
) -> Heterogeneity:
    """Return tau by moments from the unit means and their seed-noise variances."""
    n_units = means.size
    var_means, mean_noise = float(means.var(ddof=1)), float(np.mean(noise))
    low = (n_units - 1) * var_means / float(stats.chi2.ppf(1 - alpha / 2, n_units - 1))
    high = (n_units - 1) * var_means / float(stats.chi2.ppf(alpha / 2, n_units - 1))

    def clipped(variance: float) -> float:
        return math.sqrt(max(0.0, variance))

    return Heterogeneity(
        tau=clipped(var_means - mean_noise),
        ci=(clipped(low - mean_noise), clipped(high - mean_noise)),
        var_unit_means=var_means,
        noise=mean_noise,
        sigma_w=math.sqrt(float(np.mean(seed_variances))),
    )


def _missing_labels(labels: NDArray[Any]) -> bool:
    """Whether some label is missing: None, or NaN in a float or object array."""
    values: list[object] = labels.ravel().tolist()
    return any(
        value is None or (isinstance(value, float) and math.isnan(value)) for value in values
    )

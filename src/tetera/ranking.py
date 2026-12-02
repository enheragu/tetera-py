"""Misranking: which condition is best, and how sure that answer is.

When each condition is trained only a few times, two conditions can come out in the wrong order
because of the training randomness alone. This module estimates how often that happens when each
condition is summarized by the best, the mean or a fitted quantile of ``n_runs`` runs.

Two estimators are available, as in the studies the module comes from:

- **Monte Carlo** draws the runs from a distribution fitted to all the runs of each condition.
- **Bootstrap** resamples the observed runs with replacement.

Both compare each simulated order with a reference order, by default the order that the same
statistic gives over all the runs. A strict reversal and a tie are counted apart. With few runs the fitted family is the only estimate, and a disagreement between both
estimators with many runs is a warning about the fit [1]_ [2]_.

Orders can also be compared directly: the orders that two metrics give (:func:`rank_agreement`),
the orders of two disjoint halves of the runs (:func:`split_half_agreement`), or many orders at
once, such as those of a resampling study (:func:`rank_correlations`).

References
----------
.. [1] Heredia-Aguado, E. et al. The Impact of Performance Variability on Neural Network
   Evaluation and its Implications for Model Design. Manuscript submitted for publication (2026).
.. [2] Heredia-Aguado, E. et al. Training Variability as a Threat to Conclusion Validity: A
   Variance-Aware Evaluation Methodology Illustrated on the CPC18 Choice Prediction Benchmark.
   Manuscript submitted for publication (2026).
"""

import itertools
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, special, stats

from tetera import defaults
from tetera import families as fam
from tetera._serialize import plain_dict
from tetera._validation import as_level, check_resamples
from tetera.describe import fitted_quantile
from tetera.exceptions import SmallSampleWarning
from tetera.families import FAMILIES, Family
from tetera.metric import Metric

logger = logging.getLogger(__name__)

__all__ = [
    "Misranking",
    "MisrankingUncertainty",
    "RankAgreement",
    "RankChanges",
    "RankingStability",
    "SingleRunRankChanges",
    "SplitHalfAgreement",
    "WinMatrix",
    "misranking_exact",
    "misranking_probability",
    "misranking_uncertainty",
    "rank_agreement",
    "rank_changes",
    "rank_correlations",
    "rank_scores",
    "ranking_stability",
    "single_run_rank_changes",
    "split_half_agreement",
    "win_matrix",
]

Statistic = Literal["best", "mean", "quantile"]
Method = Literal["montecarlo", "bootstrap"]
Reference = Literal["statistic", "best", "mean", "quantile"]
STATISTICS: tuple[Statistic, ...] = ("best", "mean", "quantile")
METHODS: tuple[Method, ...] = ("montecarlo", "bootstrap")
REFERENCES: tuple[Reference, ...] = ("statistic", "best", "mean", "quantile")

RNG = np.random.Generator | int | None


@dataclass(frozen=True)
class Misranking:
    """Probability that two conditions come out in the wrong order.

    Attributes
    ----------
    p_switch : float
        Probability that the condition that is worse by the reference comes out strictly better.
    p_tie : float
        Probability that both come out tied, within the tie tolerance.
    better_by_reference : {"a", "b"}
        The condition that the reference order puts first.
    n_runs : int
        Runs per condition in each simulated comparison.
    statistic : {"best", "mean", "quantile"}
        How the runs of each condition are summarized.
    method : {"montecarlo", "bootstrap"}
        The estimator. For an exact result, the estimator whose limit was computed.
    family : str
        Family fitted for the Monte Carlo draws and for the quantile statistic.
    ddof : int
        Delta degrees of freedom of the fitted scale.
    q : float or None
        Level of the quantile statistic or of the quantile reference; ``None`` when neither is a
        quantile.
    reference : {"statistic", "best", "mean", "quantile"}
        Statistic that defines the reference order over all the runs.
    n_resamples : int or None
        Number of simulated comparisons, or ``None`` for an exact result.
    simulation_se : float
        Standard error of ``p_switch`` due to the simulation alone, ``sqrt(p (1 - p) / R)``.
        It is zero for an exact result. It does not include the sampling error of the runs.
    """

    p_switch: float
    p_tie: float
    better_by_reference: Literal["a", "b"]
    n_runs: int
    statistic: Statistic
    method: Method
    family: Family
    ddof: int
    q: float | None
    reference: Reference
    n_resamples: int | None
    simulation_se: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class RankingStability:
    """Probability that the order of several conditions changes.

    Attributes
    ----------
    p_order_changed : float
        Probability that at least two conditions, adjacent in the reference order, come out
        strictly reversed.
    p_tie_only : float
        Probability that nothing is reversed but at least two adjacent conditions are tied.
    reference_order : tuple of str
        The conditions in the reference order, best first.
    n_runs, statistic, method, family, ddof, q, reference, n_resamples, simulation_se
        As in :class:`Misranking`.
    """

    p_order_changed: float
    p_tie_only: float
    reference_order: tuple[str, ...]
    n_runs: int
    statistic: Statistic
    method: Method
    family: Family
    ddof: int
    q: float | None
    reference: Reference
    n_resamples: int
    simulation_se: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["reference_order"] = list(self.reference_order)
        return plain_dict(data)


def misranking_probability(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    n_runs: int,
    *,
    statistic: Statistic = "best",
    method: Method = "montecarlo",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    q: float | None = None,
    reference: Reference = "statistic",
    tie_tolerance: float = defaults.TIE_TOLERANCE,
    n_resamples: int = defaults.N_RESAMPLES,
    rng: RNG = None,
) -> Misranking:
    """Estimate how often two conditions trained ``n_runs`` times come out in the wrong order.

    Parameters
    ----------
    a, b : array_like
        All the observed runs of each condition.
    metric : Metric
        The metric, with its orientation and bounds.
    n_runs : int
        Runs per condition in each simulated comparison.
    statistic : {"best", "mean", "quantile"}, default "best"
        How the ``n_runs`` runs of each condition are summarized. ``"quantile"`` is the quantile of
        ``family`` fitted to them, at level ``q``, and needs at least two runs.
    method : {"montecarlo", "bootstrap"}, default "montecarlo"
        Draw the runs from ``family`` fitted to all the runs of each condition, or resample the
        observed runs with replacement.
    family : str, default "normal"
        Family of the Monte Carlo draws and of the quantile statistic, one of
        :data:`tetera.families.FAMILIES`. The draws of the best run and of the mean are not
        clipped to the bounds of the metric; the quantile is, as in
        :func:`tetera.describe.fitted_quantile`. The exact forms of :func:`misranking_exact`
        cover the normal and lognormal families only.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale. Study 06 used 0 for its draws.
    q : float, optional
        Level of the quantile statistic, or of the quantile reference; by default
        :meth:`Metric.reported_level`.
    reference : {"statistic", "best", "mean", "quantile"}, default "statistic"
        Statistic that defines the reference order over all the runs. By default the same one
        that summarizes the simulated runs. ``"quantile"`` orders the conditions by the quantile
        of ``family`` fitted to all their runs, at level ``q``: the order of a table of P90s, for
        example, while the simulated conditions are summarized by single runs. It needs at least
        two runs per condition.
    tie_tolerance : float, default 1e-9
        Statistics closer than this, in the units of the metric, are tied. It is
        absolute: it absorbs rounding for metrics of order one, and needs scaling for metrics on
        very small or very large scales.
    n_resamples : int, default 40000
        Number of simulated comparisons.
    rng : numpy.random.Generator, int or None, default None
        Random number generator or seed, normalized with :func:`numpy.random.default_rng`
        (SPEC 7). With ``None`` the result is not reproducible.

    Returns
    -------
    Misranking
        The probability of a strict reversal, the probability of a tie, and how they were obtained.

    Raises
    ------
    ValueError
        If an argument is not valid, or the reference order itself is a tie.

    Warns
    -----
    SmallSampleWarning
        If the quantile statistic is computed from fewer than three runs.

    See Also
    --------
    misranking_exact : the exact limit of both estimators, where it has a closed form.
    ranking_stability : the same question for more than two conditions.

    Examples
    --------
    >>> acc = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> result = misranking_probability(
    ...     [0.91, 0.92, 0.93], [0.90, 0.91, 0.92], acc, 1, method="bootstrap", rng=0
    ... )
    >>> result.better_by_reference, round(result.p_switch, 2), round(result.p_tie, 2)
    ('a', 0.11, 0.22)
    """
    stability = ranking_stability(
        {"a": a, "b": b},
        metric,
        n_runs,
        statistic=statistic,
        method=method,
        family=family,
        ddof=ddof,
        q=q,
        reference=reference,
        tie_tolerance=tie_tolerance,
        n_resamples=n_resamples,
        rng=rng,
    )
    better: Literal["a", "b"] = "a" if stability.reference_order[0] == "a" else "b"
    return Misranking(
        p_switch=stability.p_order_changed,
        p_tie=stability.p_tie_only,
        better_by_reference=better,
        n_runs=stability.n_runs,
        statistic=stability.statistic,
        method=stability.method,
        family=stability.family,
        ddof=stability.ddof,
        q=stability.q,
        reference=stability.reference,
        n_resamples=stability.n_resamples,
        simulation_se=stability.simulation_se,
    )


def ranking_stability(
    groups: Mapping[str, ArrayLike],
    metric: Metric,
    n_runs: int,
    *,
    statistic: Statistic = "best",
    method: Method = "montecarlo",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    q: float | None = None,
    reference: Reference = "statistic",
    tie_tolerance: float = defaults.TIE_TOLERANCE,
    n_resamples: int = defaults.N_RESAMPLES,
    rng: RNG = None,
) -> RankingStability:
    """Estimate how often the order of several conditions trained ``n_runs`` times changes.

    Parameters
    ----------
    groups : mapping of str to array_like
        All the observed runs of each condition, by name; at least two conditions.
    metric, n_runs, statistic, method, family, ddof, q, reference, tie_tolerance, n_resamples, rng
        As in :func:`misranking_probability`.

    Returns
    -------
    RankingStability
        The probability that the reference order is strictly broken, the probability of ties only,
        and the reference order.

    Raises
    ------
    ValueError
        If an argument is not valid, or two conditions are tied in the reference order.

    Examples
    --------
    >>> acc = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> runs = {"x": [0.90, 0.92], "y": [0.91, 0.93], "z": [0.95, 0.96]}
    >>> result = ranking_stability(runs, acc, 3, statistic="mean", rng=0)
    >>> result.reference_order
    ('z', 'y', 'x')
    """
    names = list(groups)
    if len(names) < 2:
        msg = f"groups needs at least two conditions, got {len(names)}"
        raise ValueError(msg)
    runs = [metric.check_runs(groups[name], name=f"groups[{name!r}]") for name in names]
    level = _check_settings(metric, n_runs, statistic, method, family, ddof, q, reference)
    if "quantile" in (statistic, reference):
        for name, values in zip(names, runs, strict=True):
            problem = fam.support_problem(values, family, metric)
            if problem is not None:
                msg = f"groups[{name!r}]: {problem}"
                raise ValueError(msg)
    if tie_tolerance < 0 or math.isnan(tie_tolerance):
        msg = f"tie_tolerance must be zero or positive, got {tie_tolerance}"
        raise ValueError(msg)
    if n_resamples < 1:
        msg = f"n_resamples must be at least 1, got {n_resamples}"
        raise ValueError(msg)

    order = _reference_order(runs, metric, statistic, family, ddof, level, reference, tie_tolerance)
    logger.info(
        "order of %d conditions with %d runs each: statistic=%s, method=%s, family=%s, "
        "%d resamples; reference order by %s: %s",
        len(names),
        n_runs,
        statistic,
        method,
        family,
        n_resamples,
        statistic if reference == "statistic" else reference,
        [names[i] for i in order],
    )
    generator = np.random.default_rng(rng)
    chunk = max(1, defaults.CHUNK_DRAWS // n_runs)
    changed = tied = 0
    done = 0
    while done < n_resamples:
        size = min(chunk, n_resamples - done)
        logger.debug("resamples %d to %d of %d", done + 1, done + size, n_resamples)
        summaries = np.column_stack(
            [
                _oriented_statistic(
                    _draw(values, n_runs, size, method, family, ddof, generator, metric),
                    metric,
                    statistic,
                    family,
                    ddof,
                    level,
                )
                for values in runs
            ]
        )[:, order]
        gaps = summaries[:, 1:] - summaries[:, :-1]
        inverted = np.any(gaps > tie_tolerance, axis=1)
        changed += int(np.count_nonzero(inverted))
        tied += int(np.count_nonzero(~inverted & np.any(np.abs(gaps) <= tie_tolerance, axis=1)))
        done += size

    p_changed = changed / n_resamples
    logger.info(
        "order changed in %d of %d resamples, and tied without changing in %d",
        changed,
        n_resamples,
        tied,
    )
    return RankingStability(
        p_order_changed=p_changed,
        p_tie_only=tied / n_resamples,
        reference_order=tuple(names[i] for i in order),
        n_runs=n_runs,
        statistic=statistic,
        method=method,
        family=family,
        ddof=ddof,
        q=level,
        reference=reference,
        n_resamples=n_resamples,
        simulation_se=math.sqrt(p_changed * (1.0 - p_changed) / n_resamples),
    )


def misranking_exact(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    n_runs: int,
    *,
    statistic: Statistic = "best",
    method: Method = "montecarlo",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    q: float | None = None,
    reference: Reference = "statistic",
    tie_tolerance: float = defaults.TIE_TOLERANCE,
) -> Misranking:
    """Return the exact value that :func:`misranking_probability` estimates, where it is known.

    The exact forms cover:

    - ``method="bootstrap"``: the best of ``n_runs`` resampled runs, from the order statistics of
      the observed runs; ties are exact equalities of observed values.
    - ``method="montecarlo"``, normal family: the mean of ``n_runs`` runs in closed form, and the
      best of ``n_runs`` runs by numerical integration.
    - ``method="montecarlo"``, lognormal family: the best of ``n_runs`` runs, by the same
      integration on the logarithmic scale.

    With a single run, the mean is the best run, so ``statistic="mean"`` is also exact for
    ``n_runs=1`` in every case. A fitted quantile has no exact form here.

    Parameters
    ----------
    a, b, metric, n_runs, statistic, method, family, ddof, q, reference, tie_tolerance
        As in :func:`misranking_probability`, with the same defaults. ``q`` only applies to the
        quantile reference, and ``tie_tolerance`` only to the reference order.

    Returns
    -------
    Misranking
        With ``n_resamples=None`` and ``simulation_se=0``.

    Raises
    ------
    ValueError
        If the combination has no exact form, an argument is not valid, or the reference order is
        a tie.

    Examples
    --------
    >>> acc = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
    >>> result = misranking_exact(
    ...     [0.91, 0.92, 0.93], [0.90, 0.91, 0.92], acc, 1, method="bootstrap"
    ... )
    >>> round(result.p_switch, 4), round(result.p_tie, 4)
    (0.1111, 0.2222)
    """
    runs = [metric.check_runs(a, name="a"), metric.check_runs(b, name="b")]
    _check_exact_form(statistic, method, family, n_runs)
    level = _check_settings(metric, n_runs, statistic, method, family, ddof, q, reference)
    if method == "montecarlo":
        for values in runs:
            _check_fit_size(values, ddof)
    order = _reference_order(runs, metric, statistic, family, ddof, level, reference, tie_tolerance)
    better, worse = (runs[i] for i in order)
    p_switch, p_tie = _exact_switch(better, worse, metric, n_runs, statistic, method, family, ddof)
    logger.info(
        "exact misranking of the %s of %d runs: %s",
        statistic,
        n_runs,
        _exact_form(statistic, method, family),
    )
    return Misranking(
        p_switch=float(p_switch),
        p_tie=float(p_tie),
        better_by_reference="a" if order[0] == 0 else "b",
        n_runs=n_runs,
        statistic=statistic,
        method=method,
        family=family,
        ddof=ddof,
        q=level,
        reference=reference,
        n_resamples=None,
        simulation_se=0.0,
    )


def _exact_form(statistic: Statistic, method: Method, family: Family) -> str:
    """Name the exact form that a combination uses, for the log."""
    if method == "bootstrap":
        return "order statistics of the observed runs"
    if family == "normal" and statistic == "mean":
        return "closed form of the difference of two normal means"
    return f"integration of the best run of the {family} fits"


def _check_exact_form(statistic: Statistic, method: Method, family: Family, n_runs: int) -> None:
    """Raise if the combination has no exact form."""
    single_run_mean = statistic == "mean" and n_runs == 1
    best_like = statistic == "best" or single_run_mean
    parametric = family in ("normal", "lognormal")
    if (method == "bootstrap" and best_like) or (
        method == "montecarlo"
        and parametric
        and (best_like or (family == "normal" and statistic == "mean"))
    ):
        return
    msg = (
        f"no exact form for statistic={statistic!r}, method={method!r}, family={family!r} "
        f"and n_runs={n_runs}; use misranking_probability"
    )
    raise ValueError(msg)


def _exact_switch(
    better: NDArray[np.float64],
    worse: NDArray[np.float64],
    metric: Metric,
    n_runs: int,
    statistic: Statistic,
    method: Method,
    family: Family,
    ddof: int,
) -> tuple[float, float]:
    """Return the exact P(switch) and P(tie) for a combination that has an exact form."""
    p_switch, p_tie = _exact_switch_rows(
        better[None, :], worse[None, :], metric, n_runs, statistic, method, family, ddof
    )
    return float(p_switch[0]), float(p_tie[0])


def _exact_switch_rows(
    better: NDArray[np.float64],
    worse: NDArray[np.float64],
    metric: Metric,
    n_runs: int,
    statistic: Statistic,
    method: Method,
    family: Family,
    ddof: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the exact P(switch) and P(tie) of each row, one pair of sets of runs per row.

    The double Bootstrap of :func:`misranking_uncertainty` needs thousands of pairs, and one call
    for all of them avoids a Python loop over the pairs.
    """
    if method == "bootstrap":
        return _exact_best_bootstrap(_orient(better, metric), _orient(worse, metric), n_runs)
    if family == "normal" and statistic == "mean":
        return _exact_mean_normal(better, worse, metric, n_runs, ddof)
    return _exact_best_parametric(better, worse, metric, n_runs, family, ddof)


def _check_settings(
    metric: Metric,
    n_runs: int,
    statistic: Statistic,
    method: Method,
    family: Family,
    ddof: int,
    q: float | None,
    reference: Reference,
) -> float | None:
    """Validate the shared settings and return the quantile level, or ``None``."""
    if n_runs < 1:
        msg = f"n_runs must be at least 1, got {n_runs}"
        raise ValueError(msg)
    for name, value, allowed in (
        ("statistic", statistic, STATISTICS),
        ("method", method, METHODS),
        ("family", family, FAMILIES),
        ("reference", reference, REFERENCES),
    ):
        if value not in allowed:
            msg = f"{name} must be one of {allowed}, got {value!r}"
            raise ValueError(msg)
    if ddof < 0:
        msg = f"ddof must be zero or positive, got {ddof}"
        raise ValueError(msg)
    if statistic != "quantile":
        if reference == "quantile":
            return metric.reported_level() if q is None else as_level(q)
        if q is not None:
            msg = (
                "q only applies to the quantile statistic or reference, got "
                f"statistic={statistic!r} and reference={reference!r}"
            )
            raise ValueError(msg)
        return None
    if n_runs < 2:
        msg = "the quantile statistic needs at least 2 runs per condition"
        raise ValueError(msg)
    if ddof >= n_runs:
        msg = f"ddof must be below n_runs = {n_runs} for the quantile statistic, got {ddof}"
        raise ValueError(msg)
    if n_runs < defaults.MIN_RUNS_FITTED_QUANTILE:
        warnings.warn(
            f"the quantile statistic from {n_runs} runs is unstable; "
            f"{defaults.MIN_RUNS_FITTED_QUANTILE} or more are advised",
            SmallSampleWarning,
            stacklevel=3,
        )
    return metric.reported_level() if q is None else as_level(q)


def _orient(values: NDArray[np.float64], metric: Metric) -> NDArray[np.float64]:
    """Return the values on a scale where higher is better."""
    return values if metric.higher_is_better else -values


def _reference_order(
    runs: list[NDArray[np.float64]],
    metric: Metric,
    statistic: Statistic,
    family: Family,
    ddof: int,
    level: float | None,
    reference: Reference,
    tie_tolerance: float,
) -> NDArray[np.intp]:
    """Return the indices of the conditions in the reference order, best first."""
    kind = statistic if reference == "statistic" else reference
    scores = []
    for values in runs:
        if kind == "best":
            score = metric.best(values)
        elif kind == "mean":
            score = float(values.mean())
        else:
            score = fitted_quantile(
                values, _level(level), family=family, metric=metric, ddof=ddof
            ).value
        scores.append(score if metric.higher_is_better else -score)
    oriented = np.asarray(scores)
    order = np.argsort(-oriented, kind="stable")
    if np.any(np.abs(np.diff(oriented[order])) <= tie_tolerance):
        msg = f"the reference order by {kind!r} has a tie; the order to compare with is undefined"
        raise ValueError(msg)
    return order


def _draw(
    values: NDArray[np.float64],
    n_runs: int,
    size: int,
    method: Method,
    family: Family,
    ddof: int,
    generator: np.random.Generator,
    metric: Metric | None = None,
) -> NDArray[np.float64]:
    """Return ``size`` simulated sets of ``n_runs`` runs of one condition, shape (size, n_runs).

    The normal and lognormal draws keep their own code, so that their streams do not change; the
    other families draw from their fit in :mod:`tetera.families`, which needs ``metric`` for the
    families defined from its bounds.
    """
    if method == "bootstrap":
        return values[generator.integers(0, values.size, size=(size, n_runs))]
    _check_fit_size(values, ddof)
    if family == "normal":
        return generator.normal(values.mean(), values.std(ddof=ddof), size=(size, n_runs))
    if family != "lognormal":
        fitted = fam.fit(values, family, metric=metric, ddof=ddof)
        return fitted.sample(generator, (size, n_runs))
    if np.any(values <= 0.0):
        msg = "the lognormal family needs strictly positive values"
        raise ValueError(msg)
    logs = np.log(values)
    return np.exp(generator.normal(logs.mean(), logs.std(ddof=ddof), size=(size, n_runs)))


def _level(level: float | None) -> float:
    """Return the level of the quantile statistic, which the settings always give with it."""
    if level is None:
        msg = "the quantile statistic needs its level"
        raise ValueError(msg)
    return level


def _check_fit_size(values: NDArray[np.float64], ddof: int) -> None:
    """Raise unless a condition has more runs than ``ddof``, which the fitted scale needs."""
    if values.size <= ddof:
        msg = f"a Monte Carlo fit needs more than ddof = {ddof} runs, got {values.size}"
        raise ValueError(msg)


def _oriented_statistic(
    samples: NDArray[np.float64],
    metric: Metric,
    statistic: Statistic,
    family: Family,
    ddof: int,
    level: float | None,
) -> NDArray[np.float64]:
    """Return the statistic of each simulated set, on a scale where higher is better."""
    if statistic == "best":
        values = samples.max(axis=1) if metric.higher_is_better else samples.min(axis=1)
    elif statistic == "mean":
        values = samples.mean(axis=1)
    else:
        z = float(stats.norm.ppf(_level(level)))
        if family == "normal":
            values = samples.mean(axis=1) + z * samples.std(axis=1, ddof=ddof)
        elif family == "lognormal":
            logs = np.log(samples)
            values = np.exp(logs.mean(axis=1) + z * logs.std(axis=1, ddof=ddof))
        else:
            values = samples[:, 0].copy()
            spread = np.ptp(samples, axis=1) > 0
            if np.any(spread):
                params = fam._fit_rows(samples[spread], family, metric, ddof)
                values[spread] = fam._quantile_rows(params, family, metric, _level(level))
        values = metric.clip_array(values)
    return _orient(np.asarray(values, dtype=np.float64), metric)


def _exact_best_bootstrap(
    better: NDArray[np.float64], worse: NDArray[np.float64], n_runs: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return P(worse wins) and P(tie) per row for the best of ``n_runs`` resampled runs, oriented.

    The support of each row is the set of its distinct values. The runs of both conditions are
    sorted together, and each distinct value is read at the last of its copies, where the counts
    of runs at or below it are complete.
    """
    n_better, n_worse = better.shape[1], worse.shape[1]
    values = np.concatenate([better, worse], axis=1)
    order = np.argsort(values, axis=1)
    ordered = np.take_along_axis(values, order, axis=1)
    from_better = order < n_better
    last = np.ones(values.shape, dtype=bool)
    last[:, :-1] = ordered[:, 1:] != ordered[:, :-1]
    counted = np.cumsum(from_better, axis=1, dtype=np.int32)
    upto_better = counted[last] / n_better
    upto_worse = (np.arange(1, values.shape[1] + 1) - counted)[last] / n_worse
    starts = np.zeros(values.shape[0], dtype=np.intp)
    starts[1:] = np.cumsum(np.count_nonzero(last, axis=1))[:-1]
    below_better, below_worse = np.empty_like(upto_better), np.empty_like(upto_worse)
    below_better[1:], below_worse[1:] = upto_better[:-1], upto_worse[:-1]
    below_better[starts] = below_worse[starts] = 0.0
    best_better_at = upto_better**n_runs - below_better**n_runs
    best_worse_at = upto_worse**n_runs - below_worse**n_runs
    p_worse_wins = np.add.reduceat(best_worse_at * below_better**n_runs, starts)
    p_tie = np.add.reduceat(best_better_at * best_worse_at, starts)
    return p_worse_wins, p_tie


def _exact_mean_normal(
    better: NDArray[np.float64],
    worse: NDArray[np.float64],
    metric: Metric,
    n_runs: int,
    ddof: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return P(worse wins) and P(tie) per row for the mean of ``n_runs`` runs of fitted normals.

    Without spread in either condition both means are fixed, and the result is certain.
    """
    gap = _orient(better, metric).mean(axis=1) - _orient(worse, metric).mean(axis=1)
    spread = np.sqrt((better.var(axis=1, ddof=ddof) + worse.var(axis=1, ddof=ddof)) / n_runs)
    p_switch, p_tie = _fixed_outcome(gap)
    varies = spread > 0.0
    p_switch[varies] = special.ndtr(-(gap[varies] / spread[varies]))
    return p_switch, p_tie


def _fixed_outcome(gap: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return P(worse wins) and P(tie) when both statistics are fixed, ``gap`` = better - worse."""
    return (gap < 0.0).astype(np.float64), (gap == 0.0).astype(np.float64)


def _exact_best_parametric(
    better: NDArray[np.float64],
    worse: NDArray[np.float64],
    metric: Metric,
    n_runs: int,
    family: Family,
    ddof: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return P(worse wins) and P(tie) per row for the best of ``n_runs`` runs of the fitted family.

    The logarithm is increasing, so for the lognormal the best run is computed on the logarithmic
    scale with a normal, where the orientation is the same as on the original scale. A condition
    without spread is a point mass: its best run is its value, and the other condition is compared
    with it in closed form. The best of several runs of two spread conditions needs a numerical
    integral, one row at a time.
    """
    if family == "lognormal":
        if np.any(better <= 0.0) or np.any(worse <= 0.0):
            msg = "the lognormal family needs strictly positive values"
            raise ValueError(msg)
        better, worse = np.log(better), np.log(worse)
    mean_b, mean_w = _orient(better, metric).mean(axis=1), _orient(worse, metric).mean(axis=1)
    sd_b, sd_w = better.std(axis=1, ddof=ddof), worse.std(axis=1, ddof=ddof)
    p_switch, p_tie = _fixed_outcome(mean_b - mean_w)
    fixed_b, fixed_w = sd_b == 0.0, sd_w == 0.0
    p_tie[~(fixed_b & fixed_w)] = 0.0
    rows = fixed_w & ~fixed_b
    p_switch[rows] = special.ndtr((mean_w[rows] - mean_b[rows]) / sd_b[rows]) ** n_runs
    rows = fixed_b & ~fixed_w
    p_switch[rows] = 1.0 - special.ndtr((mean_b[rows] - mean_w[rows]) / sd_w[rows]) ** n_runs
    rows = ~fixed_b & ~fixed_w
    if n_runs == 1:
        spread = np.hypot(sd_b[rows], sd_w[rows])
        p_switch[rows] = special.ndtr(-((mean_b[rows] - mean_w[rows]) / spread))
        return p_switch, p_tie
    for i in np.flatnonzero(rows):
        p_switch[i] = _best_of_n_integral(
            float(mean_b[i]), float(mean_w[i]), float(sd_b[i]), float(sd_w[i]), n_runs
        )
    return p_switch, p_tie


def _best_of_n_integral(
    mean_b: float, mean_w: float, sd_b: float, sd_w: float, n_runs: int
) -> float:
    """Return P(worse wins) for the best of ``n_runs`` normal runs of two spread conditions."""
    root_two_pi = math.sqrt(2.0 * math.pi)
    gap, ratio = (mean_b - mean_w) / sd_w, sd_w / sd_b

    def density_worse_wins(z: float) -> float:
        density = n_runs * math.exp(-0.5 * z * z) / root_two_pi
        worse_max_density = density * float(special.ndtr(z)) ** (n_runs - 1)
        return float(worse_max_density * float(special.ndtr((z - gap) * ratio)) ** n_runs)

    # The variable is the best run of the worse condition in its own standard deviations, so the
    # density always lies within the limits. The best run of the better condition is a step there
    # when its spread is the smaller one; the quadrature is told where the step is.
    step = gap + float(special.ndtri(0.5 ** (1.0 / n_runs))) / ratio
    points = sorted({point for point in (gap, step) if abs(point) < _EXACT_SPAN})
    value, _ = integrate.quad(
        density_worse_wins,
        -_EXACT_SPAN,
        _EXACT_SPAN,
        points=points or None,
        limit=200,
        epsabs=1e-12,
    )
    return min(1.0, max(0.0, float(value)))


_EXACT_SPAN = 12.0
"""Standard deviations of the worse condition that the exact best-of-N integral covers."""


@dataclass(frozen=True)
class MisrankingUncertainty:
    """Sampling uncertainty of an exact misranking probability.

    The runs of each condition are resampled with replacement, and the exact probability is
    recomputed with the reference order of the full sample held fixed. It measures how much the
    probability would change with another set of runs, not the simulation noise.

    Attributes
    ----------
    p_switch : float
        The exact probability on the observed runs.
    sd : float
        Standard deviation of the probability over the outer resamples.
    half_width : float
        ``z_{1-alpha/2} * sd``, the half-width reported by study 08.
    ci : tuple of float
        Percentiles ``alpha/2`` and ``1 - alpha/2`` of the outer resamples.
    rule_of_three : float or None
        ``3 / min(n_a, n_b)``, an approximate 95 % upper bound whatever ``alpha`` is, when the
        Bootstrap probability is zero because the runs do not overlap; ``None`` otherwise. It
        bounds the chance that a single resampled run of the worse condition beats the better
        one, so read it as an order of magnitude.
    n_outer : int
        Outer resamples.
    level : float
        ``1 - alpha``.
    """

    p_switch: float
    sd: float
    half_width: float
    ci: tuple[float, float]
    rule_of_three: float | None
    n_outer: int
    level: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class RankChanges:
    """How a ranking differs from a reference ranking of the same items.

    Attributes
    ----------
    n_changed : int
        Items whose rank changes.
    mean_abs_shift, max_abs_shift : float
        Mean and largest absolute change of rank.
    n_discordant : int
        Pairs of items whose order is strictly reversed.
    kendall_tau : float
        Kendall's tau-b between both rankings.
    leader_same : bool
        Whether the reference leader is first in the other ranking.
    """

    n_changed: int
    mean_abs_shift: float
    max_abs_shift: float
    n_discordant: int
    kendall_tau: float
    leader_same: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class SingleRunRankChanges:
    """Distribution of the rank changes when each item is represented by one run.

    Attributes
    ----------
    n_resamples : int
        Simulated single-run rankings.
    mean_n_changed, mean_abs_shift, mean_max_abs_shift, mean_n_discordant : float
        Means over the draws.
    discordant_distribution : tuple of float
        ``P(n_discordant = k)`` for ``k = 0 ... C(n_items, 2)``.
    mean_kendall_tau : float
        Mean over the draws of ``1 - 2 D / C(n_items, 2)``, with ``D`` the discordant pairs, so a
        tied pair counts as concordant; it is Kendall's tau-a when no pair is tied.
    p_leader_same : float
        Share of draws whose leader is the reference leader.
    """

    n_resamples: int
    mean_n_changed: float
    mean_abs_shift: float
    mean_max_abs_shift: float
    mean_n_discordant: float
    discordant_distribution: tuple[float, ...]
    mean_kendall_tau: float
    p_leader_same: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["discordant_distribution"] = list(self.discordant_distribution)
        return plain_dict(data)


@dataclass(frozen=True)
class RankAgreement:
    """Agreement between the rankings that two metrics give to the same items.

    Attributes
    ----------
    kendall_tau : float
        Kendall's tau-b between the two rankings.
    p_value : float
        Its two-sided p-value.
    n_items : int
        Items ranked.
    discordant : tuple of tuple of str
        Pairs of items ordered differently by the two metrics.
    """

    kendall_tau: float
    p_value: float
    n_items: int
    discordant: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["discordant"] = [list(pair) for pair in self.discordant]
        return plain_dict(data)


@dataclass(frozen=True)
class WinMatrix:
    """Share of shared seeds on which each condition beats each other one.

    Attributes
    ----------
    names : tuple of str
        The conditions, in the order of the rows and columns.
    shares : tuple of tuple of float or None
        ``shares[i][j]``: share of seeds on which ``names[i]`` is strictly better than
        ``names[j]``; ``None`` on the diagonal.
    n_seeds : int
        Shared seeds.
    """

    names: tuple[str, ...]
    shares: tuple[tuple[float | None, ...], ...]
    n_seeds: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "names": list(self.names),
                "shares": [list(row) for row in self.shares],
                "n_seeds": self.n_seeds,
            }
        )


def misranking_uncertainty(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    n_runs: int,
    *,
    statistic: Statistic = "best",
    method: Method = "montecarlo",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    q: float | None = None,
    reference: Reference = "statistic",
    alpha: float = defaults.ALPHA,
    n_outer: int = defaults.N_OUTER,
    tie_tolerance: float = defaults.TIE_TOLERANCE,
    rng: RNG = None,
) -> MisrankingUncertainty:
    """Return the sampling uncertainty of an exact misranking probability (double Bootstrap).

    Parameters
    ----------
    a, b, metric, n_runs, statistic, method, family, ddof, q, reference, tie_tolerance
        As in :func:`misranking_exact`; the combination must have an exact form.
    alpha : float, default 0.05
        One minus the level of the interval.
    n_outer : int, default 2000
        Outer resamples of the runs.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the outer resamples (SPEC 7).

    Returns
    -------
    MisrankingUncertainty
    """
    runs = [metric.check_runs(a, name="a"), metric.check_runs(b, name="b")]
    _check_exact_form(statistic, method, family, n_runs)
    level = _check_settings(metric, n_runs, statistic, method, family, ddof, q, reference)
    if n_outer < 2 or not 0.0 < alpha < 0.5:
        msg = f"need n_outer >= 2 and 0 < alpha < 0.5, got {n_outer} and {alpha}"
        raise ValueError(msg)
    if method == "montecarlo":
        for values in runs:
            _check_fit_size(values, ddof)
    order = _reference_order(runs, metric, statistic, family, ddof, level, reference, tie_tolerance)
    better, worse = (runs[i] for i in order)
    p_switch, _ = _exact_switch(better, worse, metric, n_runs, statistic, method, family, ddof)
    generator = np.random.default_rng(rng)
    logger.info(
        "uncertainty of the exact misranking: %d resamples of the %d and %d observed runs, "
        "with the reference order held",
        n_outer,
        better.size,
        worse.size,
    )
    # The resamples are drawn one pair at a time, alternating the conditions, so that a seed
    # always gives the same resamples; the probabilities are then computed in blocks of pairs.
    better_rows = np.empty((n_outer, better.size))
    worse_rows = np.empty((n_outer, worse.size))
    for i in range(n_outer):
        better_rows[i] = better[generator.integers(0, better.size, better.size)]
        worse_rows[i] = worse[generator.integers(0, worse.size, worse.size)]
    outer = np.empty(n_outer)
    block = max(1, defaults.CHUNK_DRAWS // (better.size + worse.size))
    for first in range(0, n_outer, block):
        rows = slice(first, first + block)
        outer[rows] = _exact_switch_rows(
            better_rows[rows], worse_rows[rows], metric, n_runs, statistic, method, family, ddof
        )[0]
    sd = float(outer.std(ddof=1))
    low, high = np.percentile(outer, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    no_overlap = method == "bootstrap" and p_switch == 0.0
    return MisrankingUncertainty(
        p_switch=float(p_switch),
        sd=sd,
        half_width=float(stats.norm.ppf(1 - alpha / 2)) * sd,
        ci=(float(low), float(high)),
        rule_of_three=min(1.0, 3.0 / min(better.size, worse.size)) if no_overlap else None,
        n_outer=n_outer,
        level=1.0 - alpha,
    )


def rank_scores(scores: ArrayLike, metric: Metric) -> NDArray[np.int_]:
    """Return the ranks of the items, 1 for the best; tied items share the lowest rank.

    Parameters
    ----------
    scores : array_like
        One summary per item, for example the P90 of each condition.
    metric : Metric
        The metric, with its orientation.

    Returns
    -------
    numpy.ndarray of int
    """
    array = np.array(scores, dtype=np.float64)
    if array.ndim != 1 or array.size < 1 or not np.all(np.isfinite(array)):
        msg = "scores must be a non-empty one-dimensional array of finite values"
        raise ValueError(msg)
    oriented = -array if metric.higher_is_better else array
    return np.asarray(stats.rankdata(oriented, method="min"), dtype=np.int_)


def rank_changes(reference_ranks: ArrayLike, ranks: ArrayLike) -> RankChanges:
    """Compare a ranking with a reference ranking of the same items.

    Parameters
    ----------
    reference_ranks, ranks : array_like
        Ranks of the same items, 1 for the best, for example from :func:`rank_scores`.

    Returns
    -------
    RankChanges
    """
    reference = np.asarray(reference_ranks)
    other = np.asarray(ranks)
    if reference.shape != other.shape or reference.ndim != 1 or reference.size < 2:
        msg = "both rankings need the same items, at least 2"
        raise ValueError(msg)
    shift = np.abs(other - reference)
    tau = float(stats.kendalltau(reference, other).statistic)
    return RankChanges(
        n_changed=int(np.count_nonzero(shift)),
        mean_abs_shift=float(shift.mean()),
        max_abs_shift=float(shift.max()),
        n_discordant=len(_discordant_pairs(reference, other)),
        kendall_tau=tau,
        leader_same=bool(other[int(np.argmin(reference))] == 1),
    )


def single_run_rank_changes(
    groups: Sequence[ArrayLike | Sequence[ArrayLike]],
    metric: Metric,
    reference_ranks: ArrayLike,
    *,
    method: Method = "bootstrap",
    ddof: int = defaults.DDOF,
    n_resamples: int = defaults.N_RESAMPLES,
    rng: RNG = None,
) -> SingleRunRankChanges:
    """Simulate the rankings a single-run study would publish, against a reference ranking.

    Each item is represented by one run. An item can hold several conditions, for example the
    configurations of one method; it then keeps the best of one run drawn per condition, as a
    single-run study that also picks the condition with that run.

    Parameters
    ----------
    groups : sequence
        One entry per item: its runs, or a sequence of the runs of each of its conditions.
    metric : Metric
        The metric, with its orientation.
    reference_ranks : array_like
        Reference ranks of the items, 1 for the best.
    method : {"bootstrap", "montecarlo"}, default "bootstrap"
        Draw an observed run, or a value from the normal fitted to the runs.
    ddof : int, default 1
        Delta degrees of freedom of the fitted normal.
    n_resamples : int, default 40000
        Simulated rankings.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    SingleRunRankChanges
    """
    given = np.asarray(reference_ranks, dtype=np.float64)
    if given.ndim != 1 or given.size != len(groups) or given.size < 2:
        msg = "reference_ranks needs one rank per item, at least 2 items"
        raise ValueError(msg)
    if not np.all(np.isfinite(given)) or np.any(given != np.round(given)):
        msg = "reference_ranks must be whole numbers"
        raise ValueError(msg)
    reference = given.astype(int)
    if method not in METHODS:
        msg = f"method must be one of {METHODS}, got {method!r}"
        raise ValueError(msg)
    if ddof < 0:
        msg = f"ddof must be zero or positive, got {ddof}"
        raise ValueError(msg)
    check_resamples(n_resamples)
    generator = np.random.default_rng(rng)
    columns = []
    for index, item in enumerate(groups):
        if np.size(item) == 0:
            msg = f"groups[{index}] has no runs"
            raise ValueError(msg)
        conditions = [item] if np.ndim(np.asarray(item, dtype=object)[0]) == 0 else list(item)  # type: ignore[arg-type]
        draws = []
        for condition in conditions:
            values = _orient(metric.check_runs(condition), metric)
            draws.append(_draw(values, 1, n_resamples, method, "normal", ddof, generator)[:, 0])
        columns.append(np.max(np.vstack(draws), axis=0))
    simulated = np.column_stack(columns)
    ranks = np.asarray(stats.rankdata(-simulated, axis=1, method="min"), dtype=int)
    shift = np.abs(ranks - reference[None, :])
    k = reference.size
    rows, cols = np.triu_indices(k, 1)
    n_pairs = k * (k - 1) // 2
    logger.info(
        "rankings of %d items from one run each: method=%s, %d resamples, %d pairs of items",
        k,
        method,
        n_resamples,
        n_pairs,
    )
    # The pairs of items grow with the square of their number; the rankings are compared with the
    # reference in blocks, so that the memory does not grow with them.
    order = (reference[rows] - reference[cols])[None, :]
    discordant = np.empty(n_resamples, dtype=np.intp)
    block = max(1, defaults.CHUNK_DRAWS // n_pairs)
    for start in range(0, n_resamples, block):
        part = ranks[start : start + block]
        discordant[start : start + block] = np.sum(
            order * (part[:, rows] - part[:, cols]) < 0, axis=1
        )
    counts = np.bincount(discordant, minlength=n_pairs + 1) / n_resamples
    leader = int(np.argmin(reference))
    return SingleRunRankChanges(
        n_resamples=n_resamples,
        mean_n_changed=float(np.mean(np.count_nonzero(shift, axis=1))),
        mean_abs_shift=float(shift.mean()),
        mean_max_abs_shift=float(shift.max(axis=1).mean()),
        mean_n_discordant=float(discordant.mean()),
        discordant_distribution=tuple(float(c) for c in counts),
        mean_kendall_tau=float(np.mean(1.0 - 2.0 * discordant / n_pairs)),
        p_leader_same=float(np.mean(ranks[:, leader] == 1)),
    )


def rank_agreement(
    scores_a: ArrayLike,
    metric_a: Metric,
    scores_b: ArrayLike,
    metric_b: Metric,
    *,
    names: Sequence[str] | None = None,
) -> RankAgreement:
    """Return how well two metrics agree on the ranking of the same items.

    Parameters
    ----------
    scores_a, scores_b : array_like
        One summary per item under each metric, for example the P90 of an accuracy and the P10 of an error.
    metric_a, metric_b : Metric
        The two metrics, which may have opposite orientations.
    names : sequence of str, optional
        Names of the items, used to list the discordant pairs; by default their positions.

    Returns
    -------
    RankAgreement
    """
    ranks_a, ranks_b = rank_scores(scores_a, metric_a), rank_scores(scores_b, metric_b)
    if ranks_a.size != ranks_b.size or ranks_a.size < 2:
        msg = "both metrics need the same items, at least 2"
        raise ValueError(msg)
    labels = [str(i) for i in range(ranks_a.size)] if names is None else list(names)
    if len(labels) != ranks_a.size:
        msg = "names needs one name per item"
        raise ValueError(msg)
    result = stats.kendalltau(ranks_a, ranks_b)
    pairs = tuple((labels[i], labels[j]) for i, j in _discordant_pairs(ranks_a, ranks_b))
    return RankAgreement(float(result.statistic), float(result.pvalue), int(ranks_a.size), pairs)


@dataclass(frozen=True)
class SplitHalfAgreement:
    """Agreement on the scores of the units between two disjoint halves of the runs.

    Attributes
    ----------
    correlations : tuple of float
        Rank correlation between the two halves, one per split; NaN where a half gives every
        unit the same score.
    mean, low, high : float
        Mean, lowest and highest correlation over the splits that have one; NaN if none has.
    k : int
        Runs in the first half of each split; the second half has the rest.
    n_runs : int
        Runs of each unit.
    n_units : int
        Units scored, conditions or test items.
    method : {"kendall", "spearman"}
        The rank correlation.
    """

    correlations: tuple[float, ...]
    mean: float
    low: float
    high: float
    k: int
    n_runs: int
    n_units: int
    method: Literal["kendall", "spearman"]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["correlations"] = list(self.correlations)
        return plain_dict(data)


def rank_correlations(
    x: ArrayLike, y: ArrayLike, *, method: Literal["kendall", "spearman"] = "kendall"
) -> NDArray[np.float64]:
    """Return the rank correlation of each row of ``x`` with the same row of ``y``.

    It serves the many orders of a resampling study at once, such as the order of the conditions
    in each of thousands of Bootstrap resamples against their order by another measure.
    Kendall's tau-b counts the pairs ordered alike, with ties as in :func:`scipy.stats.kendalltau`;
    Spearman's correlation is that of the ranks, with average ranks for ties, as in
    :func:`scipy.stats.spearmanr`. Kendall's tau compares every pair of columns, so it suits orders
    of a few dozen units; Spearman's correlation suits many.

    Parameters
    ----------
    x, y : array_like
        Two matrices of the same shape, one order per row, or two vectors for a single one.
    method : {"kendall", "spearman"}, default "kendall"
        The rank correlation.

    Returns
    -------
    numpy.ndarray
        One correlation per row: NaN where a row of either matrix is constant or holds a NaN.

    Raises
    ------
    ValueError
        If the shapes differ, the rows have fewer than two values, or ``method`` is unknown.

    Examples
    --------
    >>> rank_correlations([[1, 2, 3, 4], [1, 2, 3, 4]], [[1, 2, 3, 4], [4, 3, 2, 1]]).tolist()
    [1.0, -1.0]
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a, b = (a[None, :], b[None, :]) if a.ndim == 1 and b.ndim == 1 else (a, b)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] < 2:
        msg = f"x and y need the same shape, with at least 2 values per row, got {a.shape} and {b.shape}"
        raise ValueError(msg)
    methods: tuple[str, ...] = ("kendall", "spearman")
    if method not in methods:
        msg = f"method must be one of {methods}, got {method!r}"
        raise ValueError(msg)
    if method == "spearman":
        ranks_a = stats.rankdata(a, axis=1)
        ranks_b = stats.rankdata(b, axis=1)
        ranks_a -= ranks_a.mean(axis=1, keepdims=True)
        ranks_b -= ranks_b.mean(axis=1, keepdims=True)
        spread = np.sqrt((ranks_a * ranks_a).sum(axis=1) * (ranks_b * ranks_b).sum(axis=1))
        products = (ranks_a * ranks_b).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            spearman: NDArray[np.float64] = np.where(spread > 0, products / spread, np.nan)
        return spearman
    first, second = np.triu_indices(a.shape[1], 1)
    tau = np.empty(a.shape[0])
    block = max(1, defaults.CHUNK_DRAWS // first.size)
    for start in range(0, a.shape[0], block):
        rows = slice(start, start + block)
        sign_a = np.sign(a[rows][:, first] - a[rows][:, second])
        sign_b = np.sign(b[rows][:, first] - b[rows][:, second])
        pairs = np.sqrt((sign_a != 0).sum(axis=1) * (sign_b != 0).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            concordance = (sign_a * sign_b).sum(axis=1) / np.where(pairs > 0, pairs, 1)
        tau[rows] = np.where(pairs > 0, concordance, np.nan)
    return tau


def split_half_agreement(
    runs: Mapping[str, ArrayLike] | ArrayLike,
    *,
    k: int | None = None,
    method: Literal["kendall", "spearman"] = "kendall",
) -> SplitHalfAgreement:
    """Return how well two disjoint halves of the runs agree on the scores of the units.

    Each unit, a condition or a test item, has one value per run, and run ``i`` of every unit
    belongs with the others: the ``i``-th replication, or the same seed. For every split of the
    runs into ``k`` and the rest, each half scores the units by their mean over its runs, and the
    two scorings are rank-correlated. With few runs every split is used: 10 for 5 runs split
    2 + 3. A high agreement says that the runs already settle the order of the units; a low one,
    that another set of runs could order them otherwise. Kendall's tau suits the order of a few
    conditions, Spearman's correlation the scores of many test items.

    Parameters
    ----------
    runs : mapping of str to array_like, or array_like
        The runs of each condition by name, all with the same number of runs, or a (runs, units)
        matrix, such as per-item results by seed.
    k : int, optional
        Runs in one half, ``n_runs // 2`` by default. When the halves are equal, each split is
        counted once.
    method : {"kendall", "spearman"}, default "kendall"
        The rank correlation, as in :func:`rank_correlations`.

    Returns
    -------
    SplitHalfAgreement

    Raises
    ------
    ValueError
        If there are fewer than two runs or two units, a run is missing or not finite, or ``k``
        leaves a half empty.

    Examples
    --------
    >>> runs = {"a": [0.70, 0.72, 0.71, 0.73, 0.69], "b": [0.74, 0.75, 0.73, 0.76, 0.74],
    ...         "c": [0.60, 0.63, 0.61, 0.62, 0.64]}
    >>> result = split_half_agreement(runs)
    >>> result.n_runs, len(result.correlations), result.mean
    (5, 10, 1.0)
    """
    if isinstance(runs, Mapping):
        columns = [np.asarray(runs[name], dtype=np.float64) for name in runs]
        if len({column.shape for column in columns}) > 1:
            msg = "every condition needs the same number of runs"
            raise ValueError(msg)
        matrix = np.column_stack(columns) if columns else np.empty((0, 0))
    else:
        matrix = np.asarray(runs, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        msg = f"runs needs at least 2 runs of at least 2 units, got shape {matrix.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(matrix)):
        msg = "every unit needs every run, finite"
        raise ValueError(msg)
    n_runs = matrix.shape[0]
    half = n_runs // 2 if k is None else k
    if isinstance(half, bool) or not 1 <= half <= n_runs - 1:
        msg = f"k must be between 1 and n_runs - 1 = {n_runs - 1}, got {k!r}"
        raise ValueError(msg)
    splits = [
        first
        for first in itertools.combinations(range(n_runs), half)
        if 2 * half != n_runs or 0 in first
    ]
    rest = [[run for run in range(n_runs) if run not in first] for first in splits]
    first_means = np.vstack([matrix[list(first)].mean(axis=0) for first in splits])
    second_means = np.vstack([matrix[others].mean(axis=0) for others in rest])
    correlations = rank_correlations(first_means, second_means, method=method)
    valid = correlations[np.isfinite(correlations)]
    mean, low, high = (
        (float(np.mean(valid)), float(np.min(valid)), float(np.max(valid)))
        if valid.size
        else (math.nan, math.nan, math.nan)
    )
    logger.info(
        "split-half agreement of %d units over %d runs: %d splits of %d + %d, mean %s %.3f",
        matrix.shape[1],
        n_runs,
        len(splits),
        half,
        n_runs - half,
        method,
        mean,
    )
    return SplitHalfAgreement(
        correlations=tuple(float(value) for value in correlations),
        mean=mean,
        low=low,
        high=high,
        k=half,
        n_runs=n_runs,
        n_units=matrix.shape[1],
        method=method,
    )


def win_matrix(runs_by_seed: Mapping[str, ArrayLike], metric: Metric) -> WinMatrix:
    """Return, for each pair of conditions, the share of shared seeds the first one wins.

    Parameters
    ----------
    runs_by_seed : mapping of str to array_like
        The runs of each condition, aligned by seed (the same seed in the same position).
    metric : Metric
        The metric, with its orientation.

    Returns
    -------
    WinMatrix
    """
    names = list(runs_by_seed)
    arrays = [
        metric.check_runs(runs_by_seed[name], name=f"runs_by_seed[{name!r}]") for name in names
    ]
    if len(arrays) < 2 or len({a.size for a in arrays}) != 1:
        msg = "runs_by_seed needs at least 2 conditions with the same number of seeds"
        raise ValueError(msg)
    oriented = [_orient(a, metric) for a in arrays]
    shares = tuple(
        tuple(
            None if i == j else float(np.mean(oriented[i] > oriented[j])) for j in range(len(names))
        )
        for i in range(len(names))
    )
    return WinMatrix(tuple(names), shares, int(arrays[0].size))


def _discordant_pairs(
    ranks_a: NDArray[np.generic], ranks_b: NDArray[np.generic]
) -> list[tuple[int, int]]:
    """Return the index pairs ``i < j`` whose order differs strictly between two rankings."""
    a, b = np.asarray(ranks_a, dtype=float), np.asarray(ranks_b, dtype=float)
    return [
        (i, j)
        for i in range(a.size)
        for j in range(i + 1, a.size)
        if (a[i] - a[j]) * (b[i] - b[j]) < 0
    ]

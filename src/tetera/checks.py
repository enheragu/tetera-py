"""Checks: automated warnings for common protocol and reporting issues.

The checks turn the reporting checklist of the studies the library comes from into code. Each
check returns findings with a level and a suggestion; they report and suggest, and do not decide
whether a study is valid.

- ``error``: something the stated protocol contradicts, such as the test set guiding the choice
  of the epoch.
- ``warning``: something that weakens a conclusion, such as too few runs for the difference that
  is claimed.
- ``information``: something worth reporting, such as pairs that the runs do not separate.

:func:`run_checks` runs the checks that the given inputs allow and returns a :class:`CheckReport`.
"""

import itertools
import logging
import math
import numbers
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from tetera import defaults
from tetera._serialize import plain_dict
from tetera._text import count
from tetera._validation import has_spread
from tetera.compare import compare
from tetera.describe import (
    CandidateFamily,
    FamilyDiscrimination,
    FamilyReport,
    _as_groups,
    _pooled_shape_values,
    family_check,
    family_discrimination,
)
from tetera.families import _as_family, support_problem
from tetera.families import candidates as family_candidates
from tetera.metric import Metric
from tetera.planning import min_detectable_difference
from tetera.ranking import misranking_exact, misranking_probability
from tetera.seeding import duplicated_seeds

logger = logging.getLogger(__name__)

__all__ = [
    "CHECKLIST",
    "REPORTING_ITEMS",
    "REQUIRED_ENVIRONMENT",
    "CheckReport",
    "Finding",
    "check_duplicated_seeds",
    "check_environment",
    "check_family",
    "check_protocol_consistency",
    "check_reporting",
    "check_runs_for_difference",
    "check_seed_streams",
    "check_selection",
    "check_selection_rule",
    "check_unresolved_pairs",
    "check_variance_homogeneity",
    "run_checks",
]

Level = Literal["error", "warning", "information"]

CHECKLIST = {
    "summary": "Mean, SD, fitted quantile (P90 or P10) and best run, over N runs",
    "family": "Fitted distribution family stated, with its check",
    "n_fixed": "Number of runs fixed before comparing",
    "seeds": "Number of runs and seed protocol: what the seed controls, independent seeds",
    "selection": "Data that guide early stopping and the choice of the epoch",
    "plots": "Graphical summaries of the distribution of the runs",
    "environment": "Hardware, software versions and data splits",
    "ablation": "Ablations: ANOVA with effect sizes and misranking of the closest pair",
}
"""Items of the checklist of the MNIST and CPC18 studies that the findings refer to."""

REQUIRED_ENVIRONMENT = ("python", "packages", "hardware")
"""Keys that an environment record should hold."""

REPORTING_ITEMS = ("n_runs", "mean", "sd", "quantile", "family", "best", "distribution_plot")
"""What a variance-aware report should state for each condition."""

_CHECKS = (
    "duplicated_seeds",
    "seed_streams",
    "selection",
    "family",
    "unresolved_pairs",
    "variance_homogeneity",
    "runs_for_difference",
    "protocol_consistency",
    "selection_rule",
    "environment",
    "reporting",
)
"""The checks that :func:`run_checks` can run, in the order it runs them."""


@dataclass(frozen=True)
class Finding:
    """One finding of a check.

    Attributes
    ----------
    check : str
        Name of the check.
    level : {"error", "warning", "information"}
        How much it matters.
    message : str
        What was found and what is suggested.
    item : str
        The item of :data:`CHECKLIST` it refers to.
    details : dict of str to object
        Plain values behind the finding.
    """

    check: str
    level: Level
    message: str
    item: str
    details: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that the finding names an item of the checklist."""
        if self.item not in CHECKLIST:
            msg = f"item must be one of {sorted(CHECKLIST)}, got {self.item!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain values, with the text of the checklist item beside its key."""
        return plain_dict(
            {
                "check": self.check,
                "level": self.level,
                "message": self.message,
                "item": self.item,
                "item_text": CHECKLIST[self.item],
                "details": dict(self.details),
            }
        )


@dataclass(frozen=True)
class CheckReport:
    """The findings of a set of checks.

    Attributes
    ----------
    findings : tuple of Finding
        Every finding, errors first.
    passed : tuple of str
        Checks that ran without findings.
    """

    findings: tuple[Finding, ...]
    passed: tuple[str, ...]

    @property
    def has_errors(self) -> bool:
        """Whether any finding is an error."""
        return any(finding.level == "error" for finding in self.findings)

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "findings": [finding.to_dict() for finding in self.findings],
                "passed": list(self.passed),
            }
        )


def check_duplicated_seeds(
    seeds: Sequence[int], groups: Sequence[Hashable] | None = None
) -> list[Finding]:
    """Warn about seeds repeated within a condition.

    Parameters
    ----------
    seeds : sequence of int
        The seed of each run.
    groups : sequence of hashable, optional
        The condition of each run; without it every run belongs to one condition.

    Returns
    -------
    list of Finding
    """
    result = duplicated_seeds(seeds, groups)
    if not result.n_duplicated:
        return []
    return [
        Finding(
            "duplicated_seeds",
            "warning",
            f"{count(result.n_duplicated, 'run')} "
            f"{'repeats a seed of its' if result.n_duplicated == 1 else 'repeat a seed of their'} "
            "condition, and a "
            "repeated seed counts one draw of the training randomness twice. Consider drawing the "
            "seeds from a pool without repeats and replacing the repeated runs.",
            "seeds",
            {"duplicates": {k: list(v) for k, v in result.duplicates.items()}},
        )
    ]


def check_seed_streams(
    protocol: Mapping[str, object], *, attributes_variance: bool = False
) -> list[Finding]:
    """Check that the initialization and data-order streams are declared, and decoupled if needed.

    Parameters
    ----------
    protocol : mapping
        The protocol metadata. ``"streams_decoupled"`` (bool) states whether the initialization
        and the data order are seeded by separate streams.
    attributes_variance : bool, default False
        Whether the study attributes the seed variance to the initialization or the data order,
        which needs decoupled streams.

    Returns
    -------
    list of Finding
    """
    decoupled = protocol.get("streams_decoupled")
    if decoupled is not None and not isinstance(decoupled, bool | np.bool_):
        msg = f"streams_decoupled must be true, false or missing, got {decoupled!r}"
        raise ValueError(msg)
    if decoupled is None:
        return [
            Finding(
                "seed_streams",
                "warning",
                "The protocol does not say whether the data order has its own seed or comes from the "
                "global generator. Consider stating it, as it decides what the seed controls.",
                "seeds",
            )
        ]
    if attributes_variance and not decoupled:
        return [
            Finding(
                "seed_streams",
                "warning",
                "The variance is attributed to the initialization or the data order, but both come "
                "from one stream. Consider seeding the data loader with its own generator before "
                "attributing the variance.",
                "seeds",
            )
        ]
    return []


def check_selection(protocol: Mapping[str, object]) -> list[Finding]:
    """Check which data guide early stopping and the choice of the epoch or model.

    Parameters
    ----------
    protocol : mapping
        ``"selection_data"`` is ``"train"``, ``"validation"`` or ``"test"``, in any case.

    Returns
    -------
    list of Finding

    Raises
    ------
    ValueError
        If ``"selection_data"`` is anything else: a misspelt value must not pass as a selection
        on training or validation data.
    """
    data = protocol.get("selection_data")
    if data is not None and (
        not isinstance(data, str) or data.strip().lower() not in _SELECTION_DATA
    ):
        msg = f"selection_data must be one of {_SELECTION_DATA}, got {data!r}"
        raise ValueError(msg)
    if data is None:
        return [
            Finding(
                "selection",
                "warning",
                "The protocol does not say which data guide early stopping and the choice of the "
                "epoch. Consider stating it, with the stopping rule.",
                "selection",
            )
        ]
    if data.strip().lower() == "test":
        return [
            Finding(
                "selection",
                "error",
                "The test set guides the choice of the epoch or model, which makes the reported "
                "results optimistic. Consider selecting on training or validation data, and also "
                "reporting the results without that selection.",
                "selection",
            )
        ]
    return []


_SELECTION_DATA = ("train", "validation", "test")
"""Data that can guide early stopping and the choice of the epoch."""


def check_runs_for_difference(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    *,
    alpha: float = defaults.ALPHA,
    power: float = defaults.POWER,
) -> list[Finding]:
    """Flag a difference that the runs do not separate, with the difference they could resolve.

    The label follows :func:`tetera.compare.compare`, so this check never contradicts it. When the
    difference is not separated, the finding also gives the smallest difference that this number
    of runs resolves with the stated power, as a guide for planning the next experiment; it is
    not a power analysis of the result already obtained.

    Parameters
    ----------
    a, b : array_like
        The runs of the two conditions.
    metric : Metric
        The metric, with its orientation.
    alpha : float, default 0.05
        Significance level.
    power : float, default 0.8
        Power for the difference that the runs resolve.

    Returns
    -------
    list of Finding
    """
    array_a, array_b = metric.check_runs(a, name="a"), metric.check_runs(b, name="b")
    n_runs = min(array_a.size, array_b.size)
    if n_runs < 2:
        return _not_run(
            "runs_for_difference", "it needs 2 runs or more of each condition", "n_fixed"
        )
    if not (has_spread(array_a) or has_spread(array_b)):
        return _not_run(
            "runs_for_difference", "the runs of both conditions repeat one value", "n_fixed"
        )
    pooled = float(np.sqrt((array_a.var(ddof=1) + array_b.var(ddof=1)) / 2))
    if compare(array_a, array_b, metric, alpha=alpha).label == "separated":
        return []
    resolvable = min_detectable_difference(pooled, n_runs, alpha=alpha, power=power, method="t")
    observed = abs(float(array_a.mean() - array_b.mean()))
    return [
        Finding(
            "runs_for_difference",
            "warning",
            f"The difference of means ({observed:.4g}) is not separated with {n_runs} runs per "
            f"condition. With the pooled spread of both conditions, that number of runs resolves a "
            f"difference of {resolvable:.4g} with power {power}. Consider reporting it as not "
            "separated, and fixing a larger number of runs before comparing in the next experiment.",
            "n_fixed",
            {"observed": observed, "resolvable": resolvable, "n_runs": n_runs},
        )
    ]


def check_unresolved_pairs(
    groups: Mapping[str, ArrayLike],
    metric: Metric,
    *,
    n_runs: int = 1,
    threshold: float = 0.2,
    method: Literal["montecarlo", "bootstrap"] = "bootstrap",
    rng: np.random.Generator | int | None = None,
) -> list[Finding]:
    """List the adjacent pairs, by mean, that ``n_runs`` runs would misrank often.

    Parameters
    ----------
    groups : mapping of str to array_like
        The runs of each condition.
    metric : Metric
        The metric, with its orientation.
    n_runs : int, default 1
        Runs per condition of the comparison to assess.
    threshold : float, default 0.2
        Misranking probability above which a pair is listed.
    method : {"montecarlo", "bootstrap"}, default "bootstrap"
        Estimator of the misranking of the means.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the simulation (SPEC 7).

    Returns
    -------
    list of Finding
        Two conditions with the same mean form an unresolved pair by definition; they are listed
        with ``tied`` true and no misranking probability.
    """
    means = {
        name: float(metric.check_runs(groups[name], name=f"groups[{name!r}]").mean())
        for name in groups
    }
    if len(means) < 2:
        return _not_run("unresolved_pairs", "it needs two conditions or more", "ablation")
    single = sorted(name for name in groups if np.size(groups[name]) < 2)
    if single:
        return _not_run(
            "unresolved_pairs",
            f"it needs 2 runs or more of each condition, and {single} have one",
            "ablation",
        )
    names = sorted(means, key=lambda n: -means[n] if metric.higher_is_better else means[n])
    # One generator for all the pairs: each one draws its own numbers, and a seed still repeats
    # the whole check. A seed passed to each pair would give them the same numbers.
    generator = np.random.default_rng(rng)
    unresolved: list[dict[str, object]] = []
    for first, second in itertools.pairwise(names):
        if abs(means[first] - means[second]) <= defaults.TIE_TOLERANCE:
            unresolved.append({"pair": [first, second], "p_switch": None, "tied": True})
            continue
        if n_runs == 1:
            result = misranking_exact(
                groups[first], groups[second], metric, 1, statistic="mean", method=method
            )
        else:
            result = misranking_probability(
                groups[first],
                groups[second],
                metric,
                n_runs,
                statistic="mean",
                method=method,
                rng=generator,
            )
        if result.p_switch >= threshold:
            unresolved.append({"pair": [first, second], "p_switch": result.p_switch, "tied": False})
    if not unresolved:
        return []
    return [
        Finding(
            "unresolved_pairs",
            "information",
            f"{count(len(unresolved), 'adjacent pair')} would come out reversed in at least "
            f"{threshold:.0%} of comparisons with {count(n_runs, 'run')} per condition. Consider "
            f"reporting {'its' if len(unresolved) == 1 else 'their'} order as unresolved at that "
            "number of runs.",
            "summary",
            {"pairs": unresolved},
        )
    ]


def check_variance_homogeneity(
    groups: Mapping[str, ArrayLike], metric: Metric, *, alpha: float = defaults.ALPHA
) -> list[Finding]:
    """Flag conditions whose runs differ in spread, before Tukey's comparisons or a classical ANOVA.

    The Brown-Forsythe test [1]_ (Levene's test on the absolute deviations from each median)
    compares the spreads. When it detects a difference, the finding suggests the comparisons
    that do not assume a common spread. The test has little power with few runs: with five
    per condition it detects only large differences in spread, so passing it does not show
    that the spreads are equal. Conditions with fewer than three runs are left out.

    Parameters
    ----------
    groups : mapping of str to array_like
        The runs of each condition.
    metric : Metric
        The metric of the runs.
    alpha : float, default 0.05
        Significance level of the test.

    Returns
    -------
    list of Finding

    References
    ----------
    .. [1] Brown, M. B. and Forsythe, A. B. (1974). Robust tests for the equality of variances.
       Journal of the American Statistical Association, 69, 364-367.
    """
    arrays = {name: metric.check_runs(groups[name], name=f"groups[{name!r}]") for name in groups}
    usable = {name: values for name, values in arrays.items() if values.size >= 3}
    sds = {
        name: 0.0 if np.all(values == values[0]) else float(values.std(ddof=1))
        for name, values in usable.items()
    }
    if len(usable) < 2:
        return _not_run(
            "variance_homogeneity", "it needs two conditions with 3 runs or more", "ablation"
        )
    if max(sds.values()) <= 0.0:
        return _not_run("variance_homogeneity", "no condition has any spread", "ablation")
    with np.errstate(divide="ignore", invalid="ignore"):
        p_value = float(stats.levene(*usable.values(), center="median").pvalue)
    if math.isnan(p_value):
        # Runs that all lie at one distance from their median leave the test without a variance.
        return _not_run(
            "variance_homogeneity",
            "the distances of the runs to their medians do not vary within the conditions",
            "ablation",
        )
    logger.info(
        "spread of %d conditions by the Brown-Forsythe test, %d with fewer than 3 runs left "
        "out: p = %.3g",
        len(usable),
        len(arrays) - len(usable),
        p_value,
    )
    if not p_value < alpha:
        return []
    largest = max(sds, key=lambda name: sds[name])
    smallest = min(sds, key=lambda name: sds[name])
    ratio: float | None = None
    if sds[smallest] > 0.0:
        ratio = sds[largest] / sds[smallest]
        contrast = f"is {ratio:.3g} times the smallest, in {smallest!r}"
    else:
        contrast = f"while {smallest!r} has no spread"
    return [
        Finding(
            "variance_homogeneity",
            "warning",
            f"The spread of the runs differs between the conditions (Brown-Forsythe p = "
            f"{p_value:.3g}): the largest SD, in {largest!r}, {contrast}. Tukey's comparisons "
            "and the classical ANOVA assume a common spread. Consider Welch's ANOVA "
            "(one_way_anova) and the Games-Howell comparisons (games_howell), which do not, or "
            "analyzing the conditions of similar spread separately.",
            "ablation",
            {
                "p_value": p_value,
                "sd": sds,
                "ratio": ratio,
                "left_out": sorted(set(arrays) - set(usable)),
            },
        )
    ]


def check_family(
    runs: ArrayLike | Mapping[str, ArrayLike],
    metric: Metric,
    *,
    family: CandidateFamily = "normal",
    tolerance_se: float = 3.0,
    n_resamples: int = defaults.N_RESAMPLES_DISCRIMINATION_CHECK,
    rng: np.random.Generator | int | None = None,
) -> list[Finding]:
    """Check the coverage of the fitted quantile, and whether the runs can judge the family.

    The coverage is the share of runs at the fitted quantile of ``family`` or better. A coverage
    further than ``tolerance_se`` binomial standard errors from the share expected with the runs
    of each condition (:func:`tetera.describe.expected_coverage`) is a warning; with few runs that
    tolerance is wide, so a missing warning is weak evidence of a good fit.
    Then every family that suits the runs and the metric is compared with
    :func:`tetera.describe.family_discrimination`, for the group of runs that the families tell
    apart least. When the runs do not tell the families apart, the finding says so and whether the
    choice moves the fitted quantile by more than its sampling error. When they do tell some
    shapes apart and the runs look unlike samples from ``family``, the finding names the families
    they are compatible with.

    Parameters
    ----------
    runs : array_like or mapping of str to array_like
        The runs of one condition, or of several by name.
    metric : Metric
        The metric, with its orientation and bounds.
    family : str, default "normal"
        The family of the reported quantile, one of :data:`tetera.families.FAMILIES`.
    tolerance_se : float, default 3.0
        Binomial standard errors of coverage tolerated before a warning.
    n_resamples : int, default 1000
        Simulated samples per family of the comparison of families.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the simulations (SPEC 7). Pass a seed so that the same runs give the
        same report.

    Returns
    -------
    list of Finding

    Raises
    ------
    ValueError
        If ``family`` is not a family of :data:`tetera.families.FAMILIES`.

    Notes
    -----
    With few runs the coverage expected is below the nominal share, because the quantile is
    fitted to the same runs: 8.7 % instead of 10 % for a P90 fitted to 5 runs. The gamma and beta
    families have no closed form for it, and their coverage is compared with the nominal share.
    A single condition of fewer than 14 runs cannot depart from the expected share by
    ``tolerance_se`` binomial standard errors whatever its values: with few runs the informative
    part is whether they can tell the families apart at all.
    """
    declared = _as_family(family)
    groups = _as_groups(runs, metric)
    with_spread = _pooled_shape_values(groups)
    if with_spread.size < 3:
        return [
            Finding(
                "family",
                "information",
                "The runs have too little spread to check a family: fewer than 3 runs in groups "
                "that vary. Runs that are all identical need no family; otherwise, consider more runs.",
                "family",
                {"runs_with_spread": int(with_spread.size), "not_run": True},
            )
        ]
    generator = np.random.default_rng(rng)
    if max(values.size for values in groups.values()) < defaults.MIN_RUNS_FITTED_QUANTILE:
        return _not_run(
            "family",
            f"no condition has {defaults.MIN_RUNS_FITTED_QUANTILE} runs or more, the fewest that "
            "a fitted family can be checked on",
            "family",
        )
    report: FamilyReport = family_check(runs, metric, families=(declared,), rng=generator)
    chosen = report.fits[0]
    findings = []
    unsupported = {
        name: problem
        for name, values in groups.items()
        if (problem := support_problem(values, declared, metric)) is not None
    }
    if unsupported:
        reason = next(iter(unsupported.values()))
        findings.append(
            Finding(
                "family",
                "warning",
                f"The declared {declared} family cannot describe the runs of {len(unsupported)} "
                f"of {len(groups)} conditions: {reason}. Consider a family that suits the values "
                "and the bounds of the metric.",
                "family",
                {"unsupported": sorted(unsupported)},
            )
        )
    if chosen.coverage is not None and chosen.n_runs:
        nominal = report.expected_share
        expected = nominal if chosen.expected_coverage is None else chosen.expected_coverage
        se = float(np.sqrt(expected * (1 - expected) / chosen.n_runs))
        if abs(chosen.coverage - expected) > tolerance_se * se:
            reference = (
                f"{nominal:.0%} expected"
                if chosen.expected_coverage is None
                else f"{expected:.1%} expected with these runs ({nominal:.0%} with many)"
            )
            findings.append(
                Finding(
                    "family",
                    "warning",
                    f"The fitted {declared} quantile covers {chosen.coverage:.1%} of the runs, "
                    f"compared with {reference}. Consider another family, or reporting the "
                    "empirical quantile with the number of runs.",
                    "family",
                    {"coverage": chosen.coverage, "expected": expected, "nominal": nominal},
                )
            )
    findings.extend(
        _family_resolution(runs, metric, declared, n_resamples=n_resamples, rng=generator)
    )
    return findings


def _family_resolution(
    runs: ArrayLike | Mapping[str, ArrayLike],
    metric: Metric,
    declared: CandidateFamily,
    *,
    n_resamples: int,
    rng: np.random.Generator | int | None,
) -> list[Finding]:
    """Say what the runs of each group can tell about the family.

    A group whose runs tell some shapes apart and look unlike samples from the declared family
    gets its own finding; the groups whose runs cannot tell the families apart share one.
    """
    generator = np.random.default_rng(rng)
    results: dict[str, FamilyDiscrimination] = {}
    for name, values in _as_groups(runs, metric).items():
        if values.size < 3 or np.ptp(values) == 0:
            continue
        candidates = family_candidates(values, metric)
        if declared not in candidates or len(candidates) < 2:
            continue
        results[name] = family_discrimination(
            values, metric, families=candidates, n_resamples=n_resamples, rng=generator
        )
    findings = []
    for name, result in results.items():
        compatible = [f for f in result.families if result.compatibility[f] >= defaults.ALPHA]
        if (
            result.reading == "not_resolvable"
            or result.compatibility[declared] >= defaults.ALPHA
            or not compatible
        ):
            continue
        noise = max(result.quantile_sd.values())
        moves = result.quantile_gap > noise
        where = f" of {name}" if name else ""
        findings.append(
            Finding(
                "family_resolution",
                "warning" if moves else "information",
                f"With {count(result.n_runs, 'run')}{where}, the likelihood tells apart the shapes "
                f"{' | '.join(', '.join(g) for g in result.groups)}. The runs look unlike samples "
                f"from the {declared} family and like samples from {', '.join(compatible)}. The "
                f"fits move the fitted quantile by {result.quantile_gap:.3g}, "
                f"{'more' if moves else 'less'} than its sampling error of {noise:.3g}; consider "
                "one of those families.",
                "family",
                _resolution_details({name: result}),
            )
        )
    unresolved = {n: r for n, r in results.items() if r.reading == "not_resolvable"}
    if unresolved:
        sizes = sorted(r.n_runs for r in unresolved.values())
        span = (
            count(sizes[0], "run") if sizes[0] == sizes[-1] else f"{sizes[0]} to {sizes[-1]} runs"
        )
        named = [n for n in unresolved if n]
        where = f" ({', '.join(named)})" if named else ""
        ratio = max(r.quantile_gap / max(r.quantile_sd.values()) for r in unresolved.values())
        single = len(unresolved) == 1
        effect = (
            f"{'The' if single else 'In each, the'} fits move the fitted quantile by less than its "
            "sampling error, so the choice matters little; consider stating it as a convention."
            if ratio <= 1.0
            else f"{'The' if single else 'In some, the'} fits move the fitted quantile by more "
            "than its sampling error; consider reporting the quantiles of the shapes that differ, "
            "or the empirical one."
        )
        families = next(iter(unresolved.values())).families
        findings.append(
            Finding(
                "family_resolution",
                "information",
                f"With {span}, the likelihood cannot tell the candidate families apart "
                f"({', '.join(families)}) in {count(len(unresolved), 'condition')}{where}, so "
                f"{'its' if single else 'their'} runs do not settle the family. {effect}",
                "family",
                _resolution_details(unresolved),
            )
        )
    return findings


def _resolution_details(results: Mapping[str, FamilyDiscrimination]) -> dict[str, object]:
    """Plain values behind a family-resolution finding, by group."""
    return {
        name: {
            "n_runs": r.n_runs,
            "families": list(r.families),
            "groups": [list(g) for g in r.groups],
            "compatibility": r.compatibility,
            "quantile_gap": r.quantile_gap,
            "quantile_sd": max(r.quantile_sd.values()),
            "n_resamples": r.n_resamples,
        }
        for name, r in results.items()
    }


def check_protocol_consistency(
    protocols: Sequence[Mapping[str, object]], keys: Collection[str]
) -> list[Finding]:
    """Check that every run shares the same value of each protocol key.

    Values are compared as values: 100 equals 100.0, a NumPy scalar equals its Python number, and
    a list equals a tuple with the same items.

    Parameters
    ----------
    protocols : sequence of mapping
        The protocol metadata of each run.
    keys : collection of str
        The keys that every run must share, such as the learning rate or the stopping rule.

    Returns
    -------
    list of Finding
        An error for the keys in which the runs differ, and a warning for the keys that no run
        records, which cannot be checked.

    Raises
    ------
    TypeError
        If ``keys`` is one string instead of a collection of keys.
    """
    if isinstance(keys, str):
        msg = f"keys must be a collection of protocol keys, not one string, got {keys!r}"
        raise TypeError(msg)
    differing, absent = {}, []
    for key in keys:
        if not any(key in protocol for protocol in protocols):
            absent.append(key)
            continue
        distinct: dict[object, str] = {}
        for protocol in protocols:
            value = protocol.get(key)
            distinct.setdefault(_comparable(value), repr(value))
        if len(distinct) > 1:
            differing[key] = sorted(distinct.values())
    findings = []
    if differing:
        findings.append(
            Finding(
                "protocol_consistency",
                "error",
                f"The runs differ in {', '.join(sorted(differing))}. Runs of different protocols "
                "should not be pooled into one condition.",
                "seeds",
                {"differing": differing},
            )
        )
    if absent:
        findings.append(
            Finding(
                "protocol_consistency",
                "warning",
                f"No run records {', '.join(sorted(absent))}, so their consistency cannot be "
                "checked. Consider recording them with each run.",
                "seeds",
                {"absent": sorted(absent)},
            )
        )
    return findings


def _comparable(value: object) -> object:
    """Return a hashable form of a protocol value that compares by value, not by type."""
    if isinstance(value, np.generic):
        return _comparable(value.item())
    if isinstance(value, np.ndarray):
        return _comparable(value.tolist())
    if isinstance(value, Mapping):
        return frozenset((str(key), _comparable(item)) for key, item in value.items())
    if isinstance(value, list | tuple):
        return tuple(_comparable(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(_comparable(item) for item in value)
    return value


def check_environment(record: Mapping[str, object]) -> list[Finding]:
    """Check that the environment record holds the software and hardware of the runs.

    Parameters
    ----------
    record : mapping
        The record of the environment, as :func:`tetera.environment.record` returns it.

    Returns
    -------
    list of Finding
    """
    missing = [key for key in REQUIRED_ENVIRONMENT if not record.get(key)]
    if not missing:
        return []
    return [
        Finding(
            "environment",
            "warning",
            f"The environment record lacks {', '.join(missing)}. Consider recording them from the "
            "real environment, for example with `environment.record()`.",
            "environment",
            {"missing": missing},
        )
    ]


def check_reporting(reported: Collection[str]) -> list[Finding]:
    """Check that the report states each item of a variance-aware summary.

    Parameters
    ----------
    reported : collection of str
        The items that the report states, among :data:`REPORTING_ITEMS`.

    Returns
    -------
    list of Finding

    Raises
    ------
    TypeError
        If ``reported`` is one string instead of a collection of items.
    """
    if isinstance(reported, str):
        msg = f"reported must be a collection of items, not one string, got {reported!r}"
        raise TypeError(msg)
    missing = [item for item in REPORTING_ITEMS if item not in reported]
    if not missing:
        return []
    item = "summary"
    if missing == ["distribution_plot"]:
        item = "plots"
    elif missing == ["family"]:
        item = "family"
    return [
        Finding(
            "reporting",
            "warning",
            f"The report does not state {', '.join(missing)}. Consider adding them for each condition.",
            item,
            {"missing": missing},
        )
    ]


def check_selection_rule(
    timestamps: Mapping[str, Sequence[float]],
    selected: Mapping[str, Sequence[int]],
    n_runs: int,
) -> list[Finding]:
    """Check that each condition keeps its first ``n_runs`` runs in training order.

    Choosing which runs to keep by their results biases every summary; keeping the first ones
    by time is blind to them.

    Parameters
    ----------
    timestamps : mapping of str to sequence of float
        The training time of every run of each condition.
    selected : mapping of str to sequence of int
        The positions of the runs kept in each condition.
    n_runs : int
        The number of runs fixed for each condition, at least 1.

    Returns
    -------
    list of Finding
        An error naming the conditions that keep other runs, repeat one, or have fewer than
        ``n_runs``. Runs with the same time are interchangeable.

    Raises
    ------
    ValueError
        If ``n_runs`` is below 1, or ``selected`` names a condition without timestamps.
    """
    given: object = n_runs
    if isinstance(given, bool) or not isinstance(given, numbers.Integral) or given < 1:
        msg = f"n_runs must be an integer of at least 1, got {n_runs!r}"
        raise ValueError(msg)
    unknown = sorted(set(selected) - set(timestamps))
    if unknown:
        msg = f"selected names conditions without timestamps: {unknown}"
        raise ValueError(msg)
    broken = []
    for name, times in timestamps.items():
        order = np.asarray(times, dtype=float)
        kept = [int(position) for position in selected.get(name, ())]
        positions = sorted(set(kept))
        # The first runs by time: no run left out is earlier than one kept. Runs with the same
        # time are interchangeable, so any of them may be the last one kept.
        valid = (
            len(kept) == len(positions) == n_runs
            and 0 <= positions[0] <= positions[-1] < order.size
        )
        if valid:
            left_out = np.delete(order, positions)
            valid = left_out.size == 0 or float(order[positions].max()) <= float(left_out.min())
        if not valid:
            broken.append(name)
    if not broken:
        return []
    return [
        Finding(
            "selection_rule",
            "error",
            f"{count(len(broken), 'condition')} {'does' if len(broken) == 1 else 'do'} not keep "
            f"{'its' if len(broken) == 1 else 'their'} first {n_runs} runs in training order. "
            "Consider keeping the first runs in training order, a choice that does not depend on "
            "their results.",
            "n_fixed",
            {"conditions": broken},
        )
    ]


def run_checks(
    *,
    metric: Metric | None = None,
    groups: Mapping[str, ArrayLike] | None = None,
    seeds: Sequence[int] | None = None,
    seed_groups: Sequence[Hashable] | None = None,
    protocol: Mapping[str, object] | None = None,
    attributes_variance: bool = False,
    environment: Mapping[str, object] | None = None,
    reported: Collection[str] | None = None,
    pair: tuple[str, str] | None = None,
    protocols: Sequence[Mapping[str, object]] | None = None,
    protocol_keys: Collection[str] | None = None,
    timestamps: Mapping[str, Sequence[float]] | None = None,
    selected: Mapping[str, Sequence[int]] | None = None,
    n_fixed: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> CheckReport:
    """Run every check that the given inputs allow.

    Parameters
    ----------
    metric : Metric, optional
        Needed with ``groups``.
    groups : mapping of str to array_like, optional
        The runs of each condition: family and unresolved-pair checks, and with three conditions
        or more, the variance-homogeneity check.
    seeds, seed_groups : sequence, optional
        The seed and condition of each run: duplicated-seed check.
    protocol : mapping, optional
        Protocol metadata: seed streams and selection checks.
    attributes_variance : bool, default False
        Whether the study attributes the seed variance to its sources.
    environment : mapping, optional
        Environment record: environment check.
    reported : collection of str, optional
        What the report states: reporting check.
    pair : tuple of str, optional
        Two conditions of ``groups`` whose difference is reported: runs-for-difference check.
    protocols, protocol_keys : optional
        The protocol of each run and the keys that must agree: protocol-consistency check.
    timestamps, selected, n_fixed : optional
        Training times and kept positions of the runs of each condition, and the number of runs
        fixed per condition: selection-rule check. The three go together.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the checks that simulate (SPEC 7). Pass a seed so that the same
        inputs give the same report; without it a finding close to its threshold can come and go.

    Returns
    -------
    CheckReport

    Raises
    ------
    ValueError
        If an input comes without the ones it needs, such as ``groups`` without ``metric``.
    """
    for given, needed, present in (
        ("seed_groups", "seeds", seed_groups is None or seeds is not None),
        ("attributes_variance", "protocol", not attributes_variance or protocol is not None),
        ("metric", "groups", metric is None or groups is not None),
    ):
        if not present:
            msg = f"{given} needs {needed}"
            raise ValueError(msg)
    generator = np.random.default_rng(rng)
    results: dict[str, list[Finding]] = {}
    if seeds is not None:
        results["duplicated_seeds"] = check_duplicated_seeds(seeds, seed_groups)
    if protocol is not None:
        results["seed_streams"] = check_seed_streams(
            protocol, attributes_variance=attributes_variance
        )
        results["selection"] = check_selection(protocol)
    if groups is not None:
        if metric is None:
            msg = "groups needs a metric"
            raise ValueError(msg)
        results["family"] = check_family(groups, metric, rng=generator)
        if len(groups) >= 2:
            results["unresolved_pairs"] = check_unresolved_pairs(groups, metric, rng=generator)
        if len(groups) >= 3:
            results["variance_homogeneity"] = check_variance_homogeneity(groups, metric)
    if pair is not None:
        if groups is None or metric is None or not set(pair) <= set(groups):
            msg = "pair needs groups with both conditions, and a metric"
            raise ValueError(msg)
        named: object = pair
        names = tuple(pair)
        if isinstance(named, str) or len(names) != 2 or names[0] == names[1]:
            msg = f"pair must name two different conditions, got {pair!r}"
            raise ValueError(msg)
        results["runs_for_difference"] = check_runs_for_difference(
            groups[pair[0]], groups[pair[1]], metric
        )
    if protocols is not None or protocol_keys is not None:
        if protocols is None or protocol_keys is None:
            msg = "protocols and protocol_keys go together"
            raise ValueError(msg)
        results["protocol_consistency"] = check_protocol_consistency(protocols, protocol_keys)
    selection_inputs = (timestamps, selected, n_fixed)
    if any(value is not None for value in selection_inputs):
        if timestamps is None or selected is None or n_fixed is None:
            msg = "timestamps, selected and n_fixed go together"
            raise ValueError(msg)
        results["selection_rule"] = check_selection_rule(timestamps, selected, n_fixed)
    if environment is not None:
        results["environment"] = check_environment(environment)
    if reported is not None:
        results["reporting"] = check_reporting(reported)
    order = {"error": 0, "warning": 1, "information": 2}
    findings = sorted((f for fs in results.values() for f in fs), key=lambda f: order[f.level])
    passed = tuple(name for name, fs in results.items() if not fs)
    levels = [finding.level for finding in findings]
    logger.info(
        "ran %d checks %s, left out %s for lack of inputs; findings by level: error %d, "
        "warning %d, information %d, of which %d say a check could not run on the data",
        len(results),
        list(results),
        [name for name in _CHECKS if name not in results],
        levels.count("error"),
        levels.count("warning"),
        levels.count("information"),
        sum(1 for finding in findings if finding.details.get("not_run")),
    )
    return CheckReport(tuple(findings), passed)


def _not_run(check: str, reason: str, item: str) -> list[Finding]:
    """Return the finding of a check that had nothing to look at.

    A check without a finding counts as passed, so one that could not run must not be silent.
    """
    message = f"This check could not run: {reason}. It says nothing about the runs."
    return [Finding(check, "information", message, item, {"not_run": True})]

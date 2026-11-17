"""Reproducibility: whether a result carries over to another machine.

The same seeds trained on other hardware or software can give other runs, because floating-point
arithmetic differs between machines. What should carry over is the distribution of the runs, not
each run. This module compares machines on the same seeds:

- the range of each statistic between machines against the range that resampling the pooled
  runs alone would give (:func:`compare_machines`);
- how well the order of the seeds is kept, and the agreement between upper halves
  (:func:`compare_machines`, :func:`upper_half_agreement`);
- paired shifts between two machines, with an equivalence margin (:func:`machine_shift`);
- the shift of a fitted quantile against its own sampling noise (:func:`quantile_shift_floor`);
- bit-for-bit identity of the trained weights (:func:`bit_identity`).
"""

import itertools
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from tetera import defaults
from tetera._serialize import plain_dict
from tetera._validation import check_resamples, has_spread
from tetera.compare import Equivalence, compare, equivalence
from tetera.describe import fitted_quantile, quantile_ci
from tetera.families import Family
from tetera.metric import Metric

logger = logging.getLogger(__name__)

__all__ = [
    "BitIdentity",
    "MachineComparison",
    "MachineShift",
    "QuantileFloor",
    "bit_identity",
    "compare_machines",
    "machine_shift",
    "quantile_shift_floor",
    "upper_half_agreement",
]

RNG = np.random.Generator | int | None
RowStatistic = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class MachineComparison:
    """Comparison of the runs of the same seeds on several machines.

    Attributes
    ----------
    machines : tuple of str
        The machines (cells).
    n_seeds : int
        Seeds shared by every machine.
    seed_sd : float
        Mean over machines of the SD across seeds.
    ranges : dict of str to float
        Range between machines of each statistic.
    transfer_p : dict of str to float
        For each statistic, the probability that resampling every machine from the pooled runs
        gives a range at least as large as the observed one. A high value means the machines
        cannot be told apart from seed sampling for that statistic. The null draws each machine
        independently from the pool, so it ignores the pairing by seed: it compares the machines
        with the noise of another set of seeds, not with a paired test of the same ones.
    spearman_median, spearman_min, spearman_max : float
        Median, smallest and largest Spearman correlation of the seeds between pairs of machines.
        A machine whose runs are all equal orders nothing, so its pairs are left out; NaN when no
        pair is left.
    inverted_share : float
        Median over pairs of machines of the share of seed pairs whose order is reversed.
    upper_half_agreement : float
        Probability, under a bivariate normal with the median Spearman correlation, that a seed in
        the upper half on one machine is in the upper half on another.
    n_resamples : int
        Replicates of the resampling null.
    """

    machines: tuple[str, ...]
    n_seeds: int
    seed_sd: float
    ranges: dict[str, float]
    transfer_p: dict[str, float]
    spearman_median: float
    spearman_min: float
    spearman_max: float
    inverted_share: float
    upper_half_agreement: float
    n_resamples: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["machines"] = list(self.machines)
        return plain_dict(data)


@dataclass(frozen=True)
class MachineShift:
    """Paired shift of the same seeds between two machines.

    Attributes
    ----------
    mean_shift : float
        Mean of ``b - a`` over the seeds.
    shift_in_seed_sd : float
        ``mean_shift`` over the SD of the runs of ``a``.
    paired_t_p, wilcoxon_p : float
        Two-sided p-values of the paired t test and of the Wilcoxon signed-rank test.
    ks_p, mannwhitney_p, levene_p : float
        Two-sided p-values of the unpaired Kolmogorov-Smirnov, Mann-Whitney and Levene tests,
        which compare the two distributions without the pairing.
    equivalence : Equivalence or None
        TOST of the paired shift within ``margin``, if one was given. Its estimate and its reading
        are those of machine ``b`` against machine ``a``: ``"superior"`` says that ``b`` is the
        better one by more than the margin.
    """

    mean_shift: float
    shift_in_seed_sd: float
    paired_t_p: float
    wilcoxon_p: float
    ks_p: float
    mannwhitney_p: float
    levene_p: float
    equivalence: Equivalence | None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = {k: v for k, v in asdict(self).items() if k != "equivalence"}
        data["equivalence"] = None if self.equivalence is None else self.equivalence.to_dict()
        return plain_dict(data)


@dataclass(frozen=True)
class QuantileFloor:
    """Largest shift of a fitted quantile between machines against its own sampling noise.

    Attributes
    ----------
    quantiles : dict of str to float
        The fitted quantile on each machine.
    max_shift : float
        Largest difference between two machines.
    floor : float
        Half-width of the Bootstrap interval of the quantile on the reference machine.
    within_floor : bool
        Whether ``max_shift`` is below ``floor``: the machines move the quantile less than another
        set of runs on one machine would. The shift is a difference of two estimates, with about
        ``sqrt(2)`` times the error of one, while the floor is the half-width of the interval of
        one machine, so the rule is lenient toward declaring the machines alike.
    """

    quantiles: dict[str, float]
    max_shift: float
    floor: float
    within_floor: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class BitIdentity:
    """Bit-for-bit identity of the trained weights between machines.

    Attributes
    ----------
    pairs : dict of str to tuple of int
        For each pair of machines, ``"a | b"``, the runs with equal hashes and the runs compared.
    all_identical : bool
        Whether every compared run is identical on every pair.
    """

    pairs: dict[str, tuple[int, int]]
    all_identical: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "pairs": {k: list(v) for k, v in self.pairs.items()},
                "all_identical": self.all_identical,
            }
        )


def upper_half_agreement(rho: float) -> float:
    """Return the probability that a seed in the upper half on one machine is in it on another.

    The Spearman correlation is turned into a Pearson correlation of a bivariate normal,
    ``2 sin(pi rho / 6)``, and the orthant probability of that normal gives
    ``1/2 + arcsin(r) / pi``.

    Parameters
    ----------
    rho : float
        Spearman correlation of the seeds between two machines.

    Returns
    -------
    float

    Examples
    --------
    >>> upper_half_agreement(0.0)
    0.5
    """
    if not -1.0 <= rho <= 1.0:
        msg = f"rho must be in [-1, 1], got {rho}"
        raise ValueError(msg)
    if abs(rho) == 1.0:
        # The sine reaches one half only up to rounding there, where the arcsine is steepest:
        # computed, a perfect agreement would come out as 0.999999995.
        return 1.0 if rho > 0 else 0.0
    return 0.5 + math.asin(2.0 * math.sin(math.pi * rho / 6.0)) / math.pi


def compare_machines(
    runs_by_machine: Mapping[str, ArrayLike],
    metric: Metric,
    *,
    statistics: Sequence[str] = ("mean", "median", "q90", "best"),
    n_resamples: int = defaults.N_RESAMPLES,
    rng: RNG = None,
) -> MachineComparison:
    """Compare the runs of the same seeds trained on several machines.

    Parameters
    ----------
    runs_by_machine : mapping of str to array_like
        The runs of each machine, aligned by seed (the same seed in the same position).
    metric : Metric
        The metric, with its orientation.
    statistics : sequence of str, default ("mean", "median", "q90", "best")
        Statistics whose transfer is tested: ``"mean"``, ``"median"``, ``"best"``, or an empirical
        percentile such as ``"q90"``. The ``q`` marks an empirical percentile of the runs, to
        tell it from the fitted P90 of :func:`tetera.describe.summarize`. The statistics share one
        generator in turn, so the
        ``transfer_p`` of one depends on which others are asked for and in what order.
    n_resamples : int, default 40000
        Replicates of the resampling null.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    MachineComparison
    """
    names = list(runs_by_machine)
    rows = [metric.check_runs(runs_by_machine[n], name=f"runs_by_machine[{n!r}]") for n in names]
    if len(rows) < 2 or len({row.size for row in rows}) != 1 or rows[0].size < 3:
        msg = "runs_by_machine needs at least 2 machines with the same seeds, at least 3"
        raise ValueError(msg)
    check_resamples(n_resamples)
    matrix = np.vstack(rows)
    functions = {name: _statistic(name, metric) for name in statistics}
    rounding = defaults.ROUNDING * float(np.max(np.abs(matrix)))
    k, n = matrix.shape
    pooled = matrix.ravel()
    generator = np.random.default_rng(rng)
    ranges, transfer = {}, {}
    for name, function in functions.items():
        per_machine = function(matrix)
        observed = float(np.max(per_machine) - np.min(per_machine))
        exceed = done = 0
        chunk = max(1, defaults.CHUNK_DRAWS // (k * n))
        while done < n_resamples:
            size = min(chunk, n_resamples - done)
            logger.debug("%s: resamples %d to %d of %d", name, done + 1, done + size, n_resamples)
            sample = pooled[generator.integers(0, pooled.size, size=(size, k, n))]
            null = function(sample.reshape(size * k, n)).reshape(size, k)
            exceed += int(
                np.count_nonzero(null.max(axis=1) - null.min(axis=1) >= observed - rounding)
            )
            done += size
        ranges[name], transfer[name] = observed, exceed / n_resamples
    rhos, inverted = [], []
    for a, b in itertools.combinations(range(k), 2):
        u, w = matrix[a], matrix[b]
        rhos.append(
            float(stats.spearmanr(u, w).statistic) if has_spread(u) and has_spread(w) else np.nan
        )
        du, dw = np.sign(u[:, None] - u[None, :]), np.sign(w[:, None] - w[None, :])
        valid = (du != 0) & (dw != 0)
        if np.any(valid):  # a machine without spread orders no pair of seeds
            inverted.append(float(np.sum((du != dw) & valid) / np.sum(valid)))
    ranked = np.asarray(rhos, dtype=float)
    ranked = ranked[~np.isnan(ranked)]
    if ranked.size:
        median_rho = float(np.median(ranked))
        spearman = (median_rho, float(np.min(ranked)), float(np.max(ranked)))
        agreement = upper_half_agreement(max(-1.0, min(1.0, median_rho)))
    else:
        spearman, agreement = (math.nan, math.nan, math.nan), math.nan
    logger.info(
        "comparison of machines %s on %d seeds: statistics %s against %d resamples of the pooled "
        "runs; %d of %d pairs of machines left out of the seed order, for a machine without spread",
        names,
        n,
        list(functions),
        n_resamples,
        len(rhos) - ranked.size,
        len(rhos),
    )
    return MachineComparison(
        machines=tuple(names),
        n_seeds=int(n),
        seed_sd=float(matrix.std(axis=1, ddof=1).mean()),
        ranges=ranges,
        transfer_p=transfer,
        spearman_median=spearman[0],
        spearman_min=spearman[1],
        spearman_max=spearman[2],
        inverted_share=float(np.median(inverted)) if inverted else math.nan,
        upper_half_agreement=agreement,
        n_resamples=n_resamples,
    )


def machine_shift(
    a: ArrayLike,
    b: ArrayLike,
    metric: Metric,
    *,
    margin: float | None = None,
    alpha: float = defaults.ALPHA,
) -> MachineShift:
    """Test the paired shift of the same seeds from machine ``a`` to machine ``b``.

    Parameters
    ----------
    a, b : array_like
        The runs of the same seeds on each machine, aligned.
    metric : Metric
        The metric, with its bounds.
    margin : float, optional
        Equivalence margin of the paired shift, for a TOST.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    MachineShift
    """
    array_a, array_b = metric.check_runs(a, name="a"), metric.check_runs(b, name="b")
    if array_a.size != array_b.size or array_a.size < 3:
        msg = "a and b need the same seeds, at least 3"
        raise ValueError(msg)
    paired = compare(array_b, array_a, metric, paired=True, alpha=alpha)
    differences = array_b - array_a
    nonzero = np.count_nonzero(differences)
    # The zero differences are left out here, as the Wilcoxon method does: handed to SciPy, they
    # make its versions before 1.15 give up the exact distribution, with a warning.
    wilcoxon_p = (
        1.0
        if nonzero == 0
        else float(
            stats.wilcoxon(
                differences[differences != 0],
                method="exact" if nonzero <= defaults.WILCOXON_EXACT_MAX else "approx",
            ).pvalue
        )
    )
    logger.info(
        "paired shift of %d seeds between two machines: Wilcoxon signed-rank test (%s) on %d "
        "nonzero differences, %d zero differences left out",
        array_a.size,
        (
            "not run, p-value 1"
            if nonzero == 0
            else ("exact" if nonzero <= defaults.WILCOXON_EXACT_MAX else "normal approximation")
        ),
        nonzero,
        array_a.size - nonzero,
    )
    sd = float(array_a.std(ddof=1)) if has_spread(array_a) else 0.0
    tost = (
        equivalence(array_b, array_a, metric, margin=margin, paired=True, alpha=alpha)
        if margin is not None
        else None
    )
    return MachineShift(
        mean_shift=float(differences.mean()),
        shift_in_seed_sd=float(differences.mean() / sd) if sd > 0 else math.nan,
        paired_t_p=paired.summary.p_value,
        wilcoxon_p=wilcoxon_p,
        ks_p=float(stats.ks_2samp(array_a, array_b).pvalue),
        mannwhitney_p=float(stats.mannwhitneyu(array_a, array_b).pvalue),
        # Without spread on either machine there is no spread to compare, and SciPy would warn.
        levene_p=float(stats.levene(array_a, array_b).pvalue)
        if has_spread(array_a) or has_spread(array_b)
        else math.nan,
        equivalence=tost,
    )


def quantile_shift_floor(
    runs_by_machine: Mapping[str, ArrayLike],
    metric: Metric,
    *,
    reference: str | None = None,
    q: float | None = None,
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    alpha: float = defaults.ALPHA,
    n_resamples: int = defaults.N_RESAMPLES_INTERVAL,
    rng: RNG = None,
) -> QuantileFloor:
    """Compare the shift of a fitted quantile between machines with its sampling noise.

    Parameters
    ----------
    runs_by_machine : mapping of str to array_like
        The runs of each machine.
    metric : Metric
        The metric, with its orientation and bounds.
    reference : str, optional
        Machine whose Bootstrap interval sets the floor; by default the first one.
    q : float, optional
        Level of the quantile; by default :meth:`Metric.reported_level`.
    family : str, default "normal"
        Family of the fit.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.
    alpha : float, default 0.05
        One minus the level of the interval.
    n_resamples : int, default 5000
        Bootstrap resamples.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    QuantileFloor
    """
    names = list(runs_by_machine)
    if len(names) < 2:
        msg = "runs_by_machine needs at least 2 machines"
        raise ValueError(msg)
    base = names[0] if reference is None else reference
    if base not in runs_by_machine:
        msg = f"reference {base!r} is not one of the machines"
        raise ValueError(msg)
    level = metric.reported_level() if q is None else q
    quantiles = {
        name: fitted_quantile(
            runs_by_machine[name], level, family=family, metric=metric, ddof=ddof
        ).value
        for name in names
    }
    interval = quantile_ci(
        runs_by_machine[base],
        metric,
        q=level,
        family=family,
        ddof=ddof,
        alpha=alpha,
        n_resamples=n_resamples,
        rng=rng,
    )
    floor = (interval.ci[1] - interval.ci[0]) / 2.0
    shift = max(quantiles.values()) - min(quantiles.values())
    logger.info(
        "shift of the %s quantile at level %.3g across %d machines: %.6g, against a floor of "
        "%.6g, the half-width of the Bootstrap interval on %r%s",
        family,
        level,
        len(names),
        shift,
        floor,
        base,
        ", the first machine" if reference is None else "",
    )
    # Machines whose quantiles coincide are within any floor, also one of zero width.
    return QuantileFloor(quantiles, float(shift), float(floor), bool(shift < floor or shift == 0))


def bit_identity(hashes_by_machine: Mapping[str, Mapping[Any, str]]) -> BitIdentity:
    """Count the runs whose trained weights are bit-for-bit identical between machines.

    Parameters
    ----------
    hashes_by_machine : mapping of str to mapping of run key to str
        For each machine, the hash of the final weights of each run, keyed for example by
        ``(model, seed)``; only the keys present on both machines of a pair are compared.

    Returns
    -------
    BitIdentity
    """
    names = list(hashes_by_machine)
    if len(names) < 2:
        msg = "hashes_by_machine needs at least 2 machines"
        raise ValueError(msg)
    if any(" | " in str(name) for name in names):
        msg = "a machine name holds ' | ', which separates the two machines of a pair in the result"
        raise ValueError(msg)
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        common = set(hashes_by_machine[a]) & set(hashes_by_machine[b])
        if not common:
            msg = f"machines {a!r} and {b!r} share no key, so nothing can be compared"
            raise ValueError(msg)
        missing = [
            key for key in common if None in (hashes_by_machine[a][key], hashes_by_machine[b][key])
        ]
        if missing:
            msg = f"machines {a!r} and {b!r} have no hash for {sorted(map(str, missing))[:5]}"
            raise ValueError(msg)
        same = sum(hashes_by_machine[a][key] == hashes_by_machine[b][key] for key in common)
        pairs[f"{a} | {b}"] = (int(same), len(common))
    return BitIdentity(pairs, all(same == total for same, total in pairs.values()))


def _statistic(name: str, metric: Metric) -> RowStatistic:
    """Return a function that computes a statistic along the rows of a matrix."""
    if name == "mean":
        return lambda m: np.asarray(m.mean(axis=1))
    if name == "median":
        return lambda m: np.asarray(np.median(m, axis=1))
    if name == "best":
        return lambda m: np.asarray(m.max(axis=1) if metric.higher_is_better else m.min(axis=1))
    if name.startswith("q") and name[1:].replace(".", "", 1).isdigit():
        level = float(name[1:])
        if not 0 < level < 100:
            msg = f"percentile statistic out of range: {name!r}"
            raise ValueError(msg)
        return lambda m: np.asarray(np.percentile(m, level, axis=1))
    msg = f"unknown statistic {name!r}; use 'mean', 'median', 'best' or 'qNN'"
    raise ValueError(msg)

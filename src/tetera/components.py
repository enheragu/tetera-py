"""Variance components: where the variance of the runs comes from.

The spread of the runs has several sources, and each answers a different question:

- **Initialization and data order.** A factorial grid of initialization seeds by data-order seeds,
  with a deterministic pipeline, separates the two and their interaction
  (:func:`seed_factorial`, :func:`factorial_screening`); the same estimator serves any two-way
  layout, such as seeds by machines (:func:`two_way_components`).
- **Training seed against test items.** The test set is a sample of items, and its sampling
  error can be compared with the seed spread (:func:`item_sampling_error`, :func:`seed_vs_test`);
  the seed variance is often concentrated on a few items (:func:`item_concentration`). Items that
  come in sequences, such as the frames of a video, are resampled in blocks
  (:func:`block_length`, :func:`block_resamples`). One interval covers both sources at once, for
  any statistic that can be computed on a resample of the items (:func:`runs_items_ci`).
- **The spread itself.** Whether the standard deviation differs between conditions
  (:func:`log_sd_anova`, :func:`log_sd_ratio`).

References
----------
.. [1] Searle, S. R., Casella, G. and McCulloch, C. E. (1992). Variance Components. Wiley.
   Components from expected mean squares.
.. [2] Bartlett, M. S. and Kendall, D. G. (1946). The statistical analysis of variance-heterogeneity
   and the logarithmic transformation. Journal of the Royal Statistical Society Supplement, 8,
   128-138.
.. [3] Obuchowski, N. A. and Rockette, H. E. (1995). Hypothesis testing of diagnostic accuracy for
   multiple readers and multiple tests: an ANOVA approach with dependent observations.
   Communications in Statistics - Simulation and Computation, 24(2), 285-308.
.. [4] Hillis, S. L. (2007). A comparison of denominator degrees of freedom methods for multiple
   observer ROC analysis. Statistics in Medicine, 26(3), 596-619.
"""

import logging
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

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
from tetera.ablation import AnovaTable, main_effects_anova
from tetera.compare import TSummary, _missing_labels, t_summary

logger = logging.getLogger(__name__)

__all__ = [
    "ItemConcentration",
    "LogSdAnova",
    "LogSdRatio",
    "RunsItemsCI",
    "ScreeningRange",
    "SeedFactorial",
    "SeedVsTest",
    "Slicing",
    "VarianceComponents",
    "block_length",
    "block_resamples",
    "factorial_screening",
    "item_concentration",
    "item_sampling_error",
    "log_sd_anova",
    "log_sd_ratio",
    "runs_items_ci",
    "seed_factorial",
    "seed_vs_test",
    "two_way_components",
]

RNG = np.random.Generator | int | None


@dataclass(frozen=True)
class VarianceComponents:
    """Variance components of a two-way layout with one value per cell.

    With one value per cell the interaction cannot be told apart from the residual, so the
    decomposition is descriptive: no F statistics or p-values are given.

    Attributes
    ----------
    row_name, column_name : str
        Names of the two factors, for example ``"init"`` and ``"order"``.
    row, column, interaction : float
        Components from expected mean squares, each truncated at zero.
    total : float
        Their sum.
    row_share, column_share, interaction_share : float
        Each component over the total.
    ss_shares : tuple of float
        Shares of the sum of squares of the observed grid (rows, columns, residual), a
        descriptive check of the components.
    ci : dict of str to tuple of float, or None
        Bootstrap intervals of the three shares, resampling rows and columns; ``None`` without
        resamples. Resampling rows and columns at once overstates the variability of the
        components (McCullagh, 2000), so the intervals are descriptive.
    n_rows, n_columns : int
        Size of the grid.
    n_resamples : int
        Bootstrap resamples drawn for ``ci``.
    n_degenerate : int
        Resamples without spread, which have no shares and are left out of ``ci``; frequent in
        small grids.
    """

    row_name: str
    column_name: str
    row: float
    column: float
    interaction: float
    total: float
    row_share: float
    column_share: float
    interaction_share: float
    ss_shares: tuple[float, float, float]
    ci: dict[str, tuple[float, float]] | None
    n_rows: int
    n_columns: int
    n_resamples: int = 0
    n_degenerate: int = 0

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ss_shares"] = list(self.ss_shares)
        data["ci"] = None if self.ci is None else {k: list(v) for k, v in self.ci.items()}
        return plain_dict(data)


@dataclass(frozen=True)
class Slicing:
    """Spread of the grid when only some seeds vary.

    Attributes
    ----------
    rows_only_mean : float
        SD across rows with the column fixed, averaged over columns (for example the spread of
        the initialization with the data order held fixed).
    rows_only_range : tuple of float
        Smallest and largest of those SDs.
    columns_only_mean : float
        SD across columns with the row fixed, averaged over rows.
    columns_only_range : tuple of float
        Smallest and largest of those SDs.
    row_means_sd, column_means_sd : float
        SD of the row means and of the column means.
    diagonal_sd : float or None
        SD of the diagonal (the i-th row paired with the i-th column), for a square grid.
    full_sd : float
        SD of every cell.
    """

    rows_only_mean: float
    rows_only_range: tuple[float, float]
    columns_only_mean: float
    columns_only_range: tuple[float, float]
    row_means_sd: float
    column_means_sd: float
    diagonal_sd: float | None
    full_sd: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["rows_only_range"], data["columns_only_range"] = (
            list(self.rows_only_range),
            list(self.columns_only_range),
        )
        return plain_dict(data)


@dataclass(frozen=True)
class SeedFactorial:
    """Decomposition of a factorial grid of initialization by data-order seeds.

    Attributes
    ----------
    components : VarianceComponents
        Initialization, data order and interaction.
    slicing : Slicing
        Spreads with only one kind of seed varying.
    """

    components: VarianceComponents
    slicing: Slicing

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {"components": self.components.to_dict(), "slicing": self.slicing.to_dict()}
        )


@dataclass(frozen=True)
class ScreeningRange:
    """Range of the shares when the grid is smaller.

    Attributes
    ----------
    size : int
        Rows and columns of each subgrid.
    row_share, column_share, interaction_share : tuple of float
        Percentiles ``alpha/2`` and ``1 - alpha/2`` of each share over the subgrids.
    n_resamples : int
        Subgrids drawn.
    """

    size: int
    row_share: tuple[float, float]
    column_share: tuple[float, float]
    interaction_share: tuple[float, float]
    n_resamples: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}
        )


@dataclass(frozen=True)
class SeedVsTest:
    """The training-seed spread against the sampling error of the test items.

    Attributes
    ----------
    sigma_seed : float
        SD of the aggregate metric across seeds, on the fixed test set.
    sigma_test : float
        SD of the aggregate metric over resamples of the test items, from the seed-averaged
        per-item results.
    ratio : float
        ``sigma_test / sigma_seed``.
    dominant : {"test_sampling", "training_seed"}
        The larger source.
    method : {"analytical", "bootstrap"}
        How ``sigma_test`` was obtained.
    """

    sigma_seed: float
    sigma_test: float
    ratio: float
    dominant: str
    method: str

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class RunsItemsCI:
    """The mean of some runs, or a difference of means, over new runs and new test items.

    Attributes
    ----------
    summary : TSummary
        The estimate with its standard error, degrees of freedom, test and intervals. For a
        difference, :func:`tetera.compare.equivalence_from_summary` reads it against a margin.
    se_runs : float
        The part of the standard error due to the runs, on the test items at hand.
    se_items : float
        The part due to the test items, common to all the runs. The two add in squares to
        ``summary.se``.
    n_runs : int
        Runs of the condition.
    n_reference : int or None
        Runs of the reference, ``None`` without one.
    n_resamples : int
        Resamples of the items.
    """

    summary: TSummary
    se_runs: float
    se_items: float
    n_runs: int
    n_reference: int | None
    n_resamples: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict({**asdict(self), "summary": self.summary.to_dict()})


@dataclass(frozen=True)
class ItemConcentration:
    """How much of the seed variance is carried by the most variable items.

    Attributes
    ----------
    share_of_summed_variance : dict of int to float
        For each ``k``, the share of the summed across-seed variance of the items carried by the
        ``k`` most variable ones.
    share_of_aggregate_variance : dict of int to float
        For each ``k``, the share of the variance of the aggregate metric attributed to those
        items, which also counts how the errors of different items vary together.
    spearman_variance_mean : float
        Spearman correlation between the across-seed variance of an item and its mean error; NaN
        when either is the same for every item.
    most_variable : tuple of int
        Positions of the items, most variable first.
    n_seeds, n_items : int
        Size of the per-item matrix.
    """

    share_of_summed_variance: dict[int, float]
    share_of_aggregate_variance: dict[int, float]
    spearman_variance_mean: float
    most_variable: tuple[int, ...]
    n_seeds: int
    n_items: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "share_of_summed_variance": {
                    str(k): v for k, v in self.share_of_summed_variance.items()
                },
                "share_of_aggregate_variance": {
                    str(k): v for k, v in self.share_of_aggregate_variance.items()
                },
                "spearman_variance_mean": self.spearman_variance_mean,
                "most_variable": list(self.most_variable),
                "n_seeds": self.n_seeds,
                "n_items": self.n_items,
            }
        )


@dataclass(frozen=True)
class LogSdAnova:
    """Analysis of the log standard deviations of several conditions.

    Attributes
    ----------
    table : AnovaTable
        Main effects of the factors on the log SD (type II).
    geometric_means : dict of str to dict of str to float
        Geometric-mean SD of each level of each factor.
    """

    table: AnovaTable
    geometric_means: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict({"table": self.table.to_dict(), "geometric_means": self.geometric_means})


@dataclass(frozen=True)
class LogSdRatio:
    """Whether the seed spread of one condition differs from that of another, over units.

    Attributes
    ----------
    log_ratios : tuple of float
        ``log(SD_a / SD_b)`` of each unit with at least two seeds in both.
    summary : TSummary or None
        The t over the units, ``None`` with fewer than two units.
    problem : str or None
        Why the ratio is undefined, if a SD is zero.
    """

    log_ratios: tuple[float, ...]
    summary: TSummary | None
    problem: str | None

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "log_ratios": list(self.log_ratios),
                "summary": None if self.summary is None else self.summary.to_dict(),
                "problem": self.problem,
            }
        )


def two_way_components(
    matrix: ArrayLike,
    *,
    row_name: str = "rows",
    column_name: str = "columns",
    n_resamples: int = 0,
    alpha: float = defaults.ALPHA,
    rng: RNG = None,
) -> VarianceComponents:
    """Return the variance components of a complete two-way layout with one value per cell.

    The row component is ``(MS_rows - MS_residual) / n_columns``, the column one is
    ``(MS_columns - MS_residual) / n_rows``, and the interaction is ``MS_residual``; the first two
    are truncated at zero [1]_.

    Parameters
    ----------
    matrix : array_like
        One row per level of the first factor and one column per level of the second, complete.
    row_name, column_name : str
        Names of the factors, used in the result.
    n_resamples : int, default 0
        Bootstrap resamples of rows and columns for the intervals of the shares; none by default.
    alpha : float, default 0.05
        One minus the level of the intervals.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the Bootstrap (SPEC 7).

    Returns
    -------
    VarianceComponents
    """
    if len({row_name, column_name, "interaction"}) < 3:
        msg = "row_name and column_name must differ from each other and from 'interaction'"
        raise ValueError(msg)
    grid = _grid(matrix)
    if not has_spread(grid):
        msg = "the grid has no spread"
        raise ValueError(msg)
    check_resamples(n_resamples, minimum=0)
    row, column, interaction = _ems_components(grid)
    total = row + column + interaction
    ci = None
    n_degenerate = 0
    if n_resamples > 0:
        check_alpha(alpha)
        generator = np.random.default_rng(rng)
        n_rows, n_columns = grid.shape
        shares = np.empty((n_resamples, 3))
        for i in range(n_resamples):
            rows = np.asarray(generator.integers(0, n_rows, size=n_rows), dtype=np.intp)
            columns = np.asarray(generator.integers(0, n_columns, size=n_columns), dtype=np.intp)
            sub = grid[np.ix_(rows, columns)]
            shares[i] = _shares(sub)
        valid = ~np.isnan(shares).any(axis=1)
        n_degenerate = int(n_resamples - np.count_nonzero(valid))
        logger.info(
            "components of a %d by %d grid: %d Bootstrap resamples of rows and columns, "
            "%d of them without spread and left out of the intervals",
            n_rows,
            n_columns,
            n_resamples,
            n_degenerate,
        )
        if n_degenerate == n_resamples:
            msg = "every Bootstrap resample of the grid lacks spread; the grid is too small"
            raise ValueError(msg)
        low, high = np.percentile(shares[valid], [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
        ci = {
            name: (float(lo), float(hi))
            for name, lo, hi in zip((row_name, column_name, "interaction"), low, high, strict=True)
        }
    return VarianceComponents(
        row_name=row_name,
        column_name=column_name,
        row=row,
        column=column,
        interaction=interaction,
        total=total,
        row_share=row / total,
        column_share=column / total,
        interaction_share=interaction / total,
        ss_shares=_ss_shares(grid),
        ci=ci,
        n_rows=int(grid.shape[0]),
        n_columns=int(grid.shape[1]),
        n_resamples=n_resamples,
        n_degenerate=n_degenerate,
    )


def seed_factorial(
    grid: ArrayLike,
    *,
    n_resamples: int = defaults.N_RESAMPLES_COMPONENTS,
    alpha: float = defaults.ALPHA,
    rng: RNG = None,
) -> SeedFactorial:
    """Decompose a grid of initialization by data-order seeds.

    The rows are initialization seeds and the columns data-order seeds, with a pipeline that is
    deterministic given both, so that the residual is the interaction of the two. It needs the two
    random streams to be decoupled in the training code.

    Parameters
    ----------
    grid : array_like
        A complete (initialization, order) matrix of one metric.
    n_resamples : int, default 20000
        Bootstrap resamples of rows and columns for the intervals; 0 for none.
    alpha : float, default 0.05
        One minus the level of the intervals.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the Bootstrap (SPEC 7).

    Returns
    -------
    SeedFactorial
    """
    matrix = _grid(grid)
    components = two_way_components(
        matrix, row_name="init", column_name="order", n_resamples=n_resamples, alpha=alpha, rng=rng
    )
    across_rows = matrix.std(axis=0, ddof=1)
    across_columns = matrix.std(axis=1, ddof=1)
    square = matrix.shape[0] == matrix.shape[1]
    slicing = Slicing(
        rows_only_mean=float(across_rows.mean()),
        rows_only_range=(float(np.min(across_rows)), float(np.max(across_rows))),
        columns_only_mean=float(across_columns.mean()),
        columns_only_range=(float(np.min(across_columns)), float(np.max(across_columns))),
        row_means_sd=float(matrix.mean(axis=1).std(ddof=1)),
        column_means_sd=float(matrix.mean(axis=0).std(ddof=1)),
        diagonal_sd=float(np.diag(matrix).std(ddof=1)) if square else None,
        full_sd=float(matrix.std(ddof=1)),
    )
    return SeedFactorial(components, slicing)


def factorial_screening(
    grid: ArrayLike,
    size: int,
    *,
    n_resamples: int = defaults.N_RESAMPLES_SCREENING,
    alpha: float = defaults.ALPHA,
    rng: RNG = None,
) -> ScreeningRange:
    """Return how the shares of a factorial grid vary when it is ``size`` by ``size``.

    Random subsets of ``size`` rows and ``size`` columns, without replacement, show what a smaller
    and cheaper grid would have estimated.

    Parameters
    ----------
    grid : array_like
        A complete two-way matrix, at least ``size`` by ``size``.
    size : int
        Rows and columns of each subgrid, at least 2.
    n_resamples : int, default 4000
        Subgrids drawn.
    alpha : float, default 0.05
        One minus the level of the ranges.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    ScreeningRange
    """
    matrix = _grid(grid)
    if size < 2 or size > min(matrix.shape):
        msg = f"size must be between 2 and {min(matrix.shape)}, got {size}"
        raise ValueError(msg)
    check_resamples(n_resamples)
    check_alpha(alpha)
    generator = np.random.default_rng(rng)
    shares = np.empty((n_resamples, 3))
    for i in range(n_resamples):
        rows = generator.permutation(matrix.shape[0])[:size]
        columns = generator.permutation(matrix.shape[1])[:size]
        shares[i] = _shares(matrix[np.ix_(rows, columns)])
    valid = ~np.isnan(shares).any(axis=1)
    logger.info(
        "screening with %d subgrids of %d by %d from a %d by %d grid; %d without spread left out",
        n_resamples,
        size,
        size,
        matrix.shape[0],
        matrix.shape[1],
        int(n_resamples - np.count_nonzero(valid)),
    )
    if not valid.any():
        msg = "every subgrid lacks spread; use a larger size"
        raise ValueError(msg)
    low, high = np.percentile(shares[valid], [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return ScreeningRange(
        size=size,
        row_share=(float(low[0]), float(high[0])),
        column_share=(float(low[1]), float(high[1])),
        interaction_share=(float(low[2]), float(high[2])),
        n_resamples=n_resamples,
    )


def item_sampling_error(
    per_item: ArrayLike,
    *,
    method: str = "analytical",
    n_resamples: int = defaults.N_RESAMPLES_COMPONENTS,
    resamples: ArrayLike | None = None,
    rng: RNG = None,
) -> float:
    """Return the sampling error of the aggregate metric due to the choice of test items.

    The per-item results are first averaged over the seeds, and the mean of that profile over the
    items is the aggregate metric; its standard error over resamples of the items is
    ``sqrt(var(profile) / n_items)`` analytically, or the SD of the mean over Bootstrap resamples.
    The variance is the one of the items at hand, with divisor ``n_items``, which is what the
    Bootstrap of those items reproduces; it is below the usual standard error of a mean by the
    factor ``sqrt((n_items - 1) / n_items)``, which matters with a handful of items.

    Both assume independent items. Items that come in sequences, such as the frames of a video,
    need resamples that keep their dependence (:func:`block_resamples`), passed as ``resamples``.

    Parameters
    ----------
    per_item : array_like
        A (seeds, items) matrix of per-item results, such as per-problem errors, complete.
    method : {"analytical", "bootstrap"}, default "analytical"
        Closed form or resampling of the items.
    n_resamples : int, default 20000
        Bootstrap resamples.
    resamples : array_like, optional
        Resamples of the items given by the caller, as positions, one resample per row, such as
        those of :func:`block_resamples`. They replace the independent Bootstrap, and need
        ``method="bootstrap"``.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the Bootstrap (SPEC 7).

    Returns
    -------
    float
    """
    matrix = as_unit_matrix(per_item, name="per_item")
    if np.any(np.isnan(matrix)) or matrix.shape[1] < 2:
        msg = "per_item must be complete, with at least 2 items"
        raise ValueError(msg)
    profile = matrix.mean(axis=0)
    if resamples is not None:
        if method != "bootstrap":
            msg = f"resamples need method='bootstrap', got {method!r}"
            raise ValueError(msg)
        positions = as_resamples(resamples, profile.size)
        return float(profile[positions].mean(axis=1).std(ddof=1))
    if method == "analytical":
        return float(np.sqrt(np.var(profile) / profile.size))
    if method != "bootstrap":
        msg = f"method must be 'analytical' or 'bootstrap', got {method!r}"
        raise ValueError(msg)
    if n_resamples < 2:
        msg = f"n_resamples must be at least 2, got {n_resamples}"
        raise ValueError(msg)
    generator = np.random.default_rng(rng)
    means = np.empty(n_resamples)
    block = max(1, defaults.CHUNK_DRAWS // profile.size)
    for start in range(0, n_resamples, block):
        size = min(block, n_resamples - start)
        drawn = profile[generator.integers(0, profile.size, (size, profile.size))]
        means[start : start + size] = drawn.mean(axis=1)
    return float(means.std(ddof=1))


def block_length(
    series: ArrayLike,
    *,
    threshold: float = defaults.BLOCK_ACF_THRESHOLD,
    max_fraction: float = defaults.BLOCK_MAX_FRACTION,
) -> int:
    """Return a block length for test items that come in a sequence, from their autocorrelation.

    Consecutive items of a sequence, such as the frames of a video, are not independent, and a
    Bootstrap that draws them one by one understates the sampling error. Drawn in blocks of
    consecutive items (:func:`block_resamples`), they keep their dependence when the blocks are
    longer than it lasts. The length returned is the first lag at which the autocorrelation,
    averaged over the series given, falls below ``threshold``, and at most ``max_fraction`` of
    the sequence. It is a convention, not an optimal choice: read the result again with half and
    twice the length, and report how much it moves.

    Parameters
    ----------
    series : array_like
        The per-item values of one sequence, in order, or several series of the same length, one
        per row, such as the score of each frame of a video under several conditions.
    threshold : float, default 0.1
        Autocorrelation below which items count as independent.
    max_fraction : float, default 0.25
        Longest block, as a fraction of the sequence.

    Returns
    -------
    int
        The block length, at least 1. Series without variation give the longest block.

    Raises
    ------
    ValueError
        If ``series`` is empty, has more than two dimensions or values that are not finite, or the
        settings are outside ``0 < threshold < 1`` and ``0 < max_fraction <= 1``.

    Examples
    --------
    >>> frames = np.repeat([0.2, 0.3, 0.8, 0.7, 0.1, 0.6], 4)  # each value held for four frames
    >>> block_length(frames)
    4
    """
    array = np.asarray(series, dtype=np.float64)
    array = array[None, :] if array.ndim == 1 else array
    if array.ndim != 2 or array.size == 0:
        msg = (
            f"series must be one sequence or a (series, items) matrix, got shape {np.shape(series)}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = "series must be finite"
        raise ValueError(msg)
    if not 0.0 < threshold < 1.0 or not 0.0 < max_fraction <= 1.0:
        msg = (
            f"need 0 < threshold < 1 and 0 < max_fraction <= 1, got {threshold} and {max_fraction}"
        )
        raise ValueError(msg)
    n_items = array.shape[1]
    if n_items < 2:
        return 1
    max_lag = max(1, int(n_items * max_fraction))
    rows = []
    for values in array:
        centred = values - values.mean()
        energy = float(np.dot(centred, centred))
        if energy > 0.0:
            lags = range(1, max_lag + 1)
            rows.append([np.dot(centred[:-lag], centred[lag:]) / energy for lag in lags])
    if not rows:
        return max_lag
    below = np.flatnonzero(np.vstack(rows).mean(axis=0) < threshold)
    return int(below[0] + 1) if below.size else max_lag


def block_resamples(
    groups: ArrayLike,
    block_length: int | Mapping[Hashable, int],
    *,
    n_resamples: int = defaults.N_RESAMPLES_COMPONENTS,
    rng: RNG = None,
) -> NDArray[np.intp]:
    """Return Bootstrap resamples of test items that come in sequences, drawn by moving blocks.

    Within each group, such as the frames of one video, a resample joins blocks of
    ``block_length`` consecutive items with uniform starts and cuts them to the size of the group
    [1]_: every group keeps its size, and no block crosses two groups. A block length of 1 is the
    usual Bootstrap within each group. The resamples go to :func:`item_sampling_error` or
    :func:`tetera.compare.paired_items`, or index any per-item values of the caller.

    Parameters
    ----------
    groups : array_like
        The group of each item, in the order of the items; within a group, the items are taken in
        that order as its sequence.
    block_length : int or mapping
        Length of the blocks, the same for every group or by group label, as from
        :func:`block_length`. A block longer than its group takes the whole group.
    n_resamples : int, default 20000
        Resamples.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed of the block starts (SPEC 7). The groups draw in the order in which
        they first appear.

    Returns
    -------
    numpy.ndarray
        A (n_resamples, n_items) matrix of positions into the items, group after group:
        ``values[positions]`` holds one resample of ``values`` per row.

    Raises
    ------
    ValueError
        If a group label is missing, a block length is below 1 or missing for a group, or
        ``n_resamples`` is below 1.

    References
    ----------
    .. [1] Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary
       observations. The Annals of Statistics, 17(3), 1217-1241.

    Examples
    --------
    >>> videos = ["a"] * 4 + ["b"] * 3
    >>> block_resamples(videos, 2, n_resamples=3, rng=0).shape
    (3, 7)
    """
    labels = np.asarray(groups)
    if labels.ndim != 1 or labels.size == 0 or _missing_labels(labels):
        msg = "groups needs one label for every item"
        raise ValueError(msg)
    check_resamples(n_resamples, minimum=1)
    generator = np.random.default_rng(rng)
    resampled = []
    for label in dict.fromkeys(labels.tolist()):
        positions = np.flatnonzero(labels == label)
        length = _group_block_length(block_length, label)
        length = min(length, positions.size)
        n_blocks = -(-positions.size // length)
        starts = generator.integers(0, positions.size - length + 1, size=(n_resamples, n_blocks))
        offsets = starts[:, :, None] + np.arange(length)[None, None, :]
        resampled.append(
            positions[offsets.reshape(n_resamples, n_blocks * length)[:, : positions.size]]
        )
    logger.debug(
        "block resamples of %d items in %d groups: %d resamples",
        labels.size,
        len(resampled),
        n_resamples,
    )
    return np.concatenate(resampled, axis=1)


def _group_block_length(block_length: int | Mapping[Hashable, int], label: Hashable) -> int:
    """Return the block length of one group, checked."""
    if isinstance(block_length, Mapping):
        if label not in block_length:
            msg = f"block_length has no length for group {label!r}"
            raise ValueError(msg)
        value: object = block_length[label]
    else:
        value = block_length
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        msg = f"a block length must be an integer of at least 1, got {value!r} for group {label!r}"
        raise ValueError(msg)
    return int(value)


def runs_items_ci(
    runs: ArrayLike,
    resampled: ArrayLike,
    *,
    reference: ArrayLike | None = None,
    reference_resampled: ArrayLike | None = None,
    alpha: float = defaults.ALPHA,
) -> RunsItemsCI:
    """Return the interval of a mean over runs that covers both new runs and new test items.

    The spread of the runs says how the mean would move with other trainings on the same test
    set, and a Bootstrap of the items, how it would move with other items and the same trained
    models. An interval from only one of them is too narrow for a claim about both. Here the
    runs are the readers and the test items the cases of the Obuchowski-Rockette model [3]_: the
    squared standard error is the variance of the runs over their number, plus the covariance
    between runs over the resamples of the items, which is the sampling error that the runs
    share. A negative covariance counts as zero. The degrees of freedom and the interval are those of
    Hillis [4]_ (Section 5.3, Equation 25).

    The statistic needs no per-item values, only a value on any set of items, so it also covers
    those that are not a mean over items, such as the mAP or the F1. Its sampling distribution is
    taken as symmetric. In simulations with 3 to 10 runs and 300 independent items, for F1, average
    precision and a threshold crossing, the 95 % interval covered the true value 90 to 96 % of the
    times, the lowest for statistics skewed by a large spread of the runs. Items in sequences
    resampled one by one lowered it to 82 %, and blocks brought it back to 91 or 92 %.

    Two conditions are compared in one of two ways:

    - **The same runs in both,** such as the same models evaluated in two settings: pass the
      differences of each run as ``runs`` and ``resampled`` (Equation 22 of [4]_).
    - **Different runs:** pass the second condition as the reference. The same error is then built
      from both, and each condition keeps its own variance of the runs, as in Welch's test.

    In both, the two conditions must share the resamples of the items, so that what the items do
    to both cancels out.

    Parameters
    ----------
    runs : array_like
        The statistic of each run on the whole test set, at least 2 runs.
    resampled : array_like
        A (resamples, runs) matrix with the statistic of each run on each resample of the items,
        the same resamples for every run. :func:`block_resamples` draws them, also for independent
        items, with a block length of 1.
    reference, reference_resampled : array_like, optional
        The same for a reference condition with other runs, on the same resamples. The estimate is
        then the mean of ``runs`` minus the mean of ``reference``.
    alpha : float, default 0.05
        One minus the level of the interval.

    Returns
    -------
    RunsItemsCI

    Raises
    ------
    ValueError
        If there are fewer than 2 runs or 2 resamples, the matrix does not have one column per
        run, only one of the two reference arguments is given, the conditions have different
        numbers of resamples, or a value is not finite. A statistic that is undefined in some
        resamples has no standard error; the percentiles of its mean over the runs still describe
        the sampling of the items.

    Examples
    --------
    >>> correct = np.random.default_rng(0).random((5, 200)) < 0.8  # 5 runs, 200 test items
    >>> positions = block_resamples(np.zeros(200), 1, n_resamples=1000, rng=1)
    >>> resampled = np.stack([run[positions].mean(axis=1) for run in correct], axis=1)
    >>> result = runs_items_ci(correct.mean(axis=1), resampled)
    >>> result.n_runs, result.n_resamples
    (5, 1000)
    """
    if (reference is None) != (reference_resampled is None):
        msg = "reference and reference_resampled go together: give both or neither"
        raise ValueError(msg)
    values, centred = _resampled_runs(runs, resampled, "runs", "resampled")
    n_resamples = centred.shape[0]
    estimate, squared_se = float(values.mean()), [_squared_se_of_mean(values)]
    shared, sizes = _covariance_between_runs(centred), [values.size]
    if reference is not None and reference_resampled is not None:
        others, centred_others = _resampled_runs(
            reference, reference_resampled, "reference", "reference_resampled"
        )
        if centred_others.shape[0] != n_resamples:
            msg = (
                "both conditions need the same resamples of the items, got "
                f"{n_resamples} and {centred_others.shape[0]}"
            )
            raise ValueError(msg)
        estimate -= float(others.mean())
        squared_se.append(_squared_se_of_mean(others))
        sizes.append(others.size)
        between = np.dot(centred.mean(axis=1), centred_others.mean(axis=1)) / (n_resamples - 1)
        shared += _covariance_between_runs(centred_others) - 2.0 * float(between)
    of_runs, of_items = sum(squared_se), max(shared, 0.0)
    spread = sum(part**2 / (size - 1) for part, size in zip(squared_se, sizes, strict=True))
    summary = t_summary(
        estimate,
        math.sqrt(of_runs + of_items),
        (of_runs + of_items) ** 2 / spread if spread > 0 else math.inf,
        alpha=alpha,
        distribution="t" if spread > 0 else "z",
    )
    logger.info(
        "interval over runs and items: %s runs, %d resamples, standard error %g from the runs and "
        "%g from the items%s",
        " and ".join(map(str, sizes)),
        n_resamples,
        math.sqrt(of_runs),
        math.sqrt(of_items),
        "" if shared >= 0 else " (negative covariance between runs, taken as zero)",
    )
    return RunsItemsCI(
        summary=summary,
        se_runs=math.sqrt(of_runs),
        se_items=math.sqrt(of_items),
        n_runs=sizes[0],
        n_reference=sizes[1] if len(sizes) > 1 else None,
        n_resamples=n_resamples,
    )


def seed_vs_test(
    runs: ArrayLike,
    per_item: ArrayLike,
    *,
    method: str = "analytical",
    n_resamples: int = defaults.N_RESAMPLES_COMPONENTS,
    rng: RNG = None,
) -> SeedVsTest:
    """Compare the spread due to the training seed with the sampling error of the test items.

    The seed spread answers whether a result on the fixed test set can be reproduced; the test
    sampling, how far the result carries to other items.

    Parameters
    ----------
    runs : array_like
        The aggregate metric of each run on the fixed test set.
    per_item : array_like
        A (seeds, items) matrix of per-item results of some of those runs.
    method, n_resamples, rng
        As in :func:`item_sampling_error`.

    Returns
    -------
    SeedVsTest
    """
    values = as_runs(runs, name="runs", min_runs=2)
    if not has_spread(values):
        msg = "runs have no spread"
        raise ValueError(msg)
    sigma_seed = float(values.std(ddof=1))
    sigma_test = item_sampling_error(per_item, method=method, n_resamples=n_resamples, rng=rng)
    return SeedVsTest(
        sigma_seed=sigma_seed,
        sigma_test=sigma_test,
        ratio=sigma_test / sigma_seed,
        dominant="test_sampling" if sigma_test > sigma_seed else "training_seed",
        method=method,
    )


def item_concentration(
    per_item: ArrayLike, *, top: Sequence[int] | None = None
) -> ItemConcentration:
    """Return how much of the across-seed variance the most variable items carry.

    Parameters
    ----------
    per_item : array_like
        A complete (seeds, items) matrix of per-item results.
    top : sequence of int, optional
        Numbers of most variable items to report; by default 5 and 10, or as many items as there
        are when there are fewer.

    Returns
    -------
    ItemConcentration

    Raises
    ------
    ValueError
        If the matrix is incomplete or too small, a value of ``top`` is out of range, or the
        items have no spread across seeds.
    """
    matrix = as_unit_matrix(per_item, name="per_item")
    n_seeds, n_items = matrix.shape
    if np.any(np.isnan(matrix)) or n_seeds < 3 or n_items < 2:
        msg = "per_item must be complete, with at least 3 seeds and 2 items"
        raise ValueError(msg)
    if top is None:
        top = tuple(dict.fromkeys(min(k, n_items) for k in (5, 10)))
    if any(k < 1 or k > n_items for k in top):
        msg = f"every value of top must be between 1 and {n_items}"
        raise ValueError(msg)
    aggregate = matrix.mean(axis=1)
    scale = float(np.max(np.abs(matrix)))
    if float(np.ptp(aggregate)) <= defaults.ROUNDING * scale:
        msg = "the per-item results have no spread across seeds"
        raise ValueError(msg)
    spread = np.ptp(matrix, axis=0) > 0
    variances: NDArray[np.float64] = np.where(spread, matrix.var(axis=0, ddof=1), 0.0)
    order = np.argsort(-variances, kind="stable")
    centred = matrix - matrix.mean(axis=0)
    covariances = (centred * (aggregate - aggregate.mean())[:, None]).sum(axis=0) / (n_seeds - 1)
    attributed = covariances / n_items / aggregate.var(ddof=1)
    item_means = matrix.mean(axis=0)
    rho = (
        float(stats.spearmanr(variances, item_means).statistic)
        if np.ptp(variances) > 0 and np.ptp(item_means) > 0
        else math.nan
    )
    return ItemConcentration(
        share_of_summed_variance={
            k: float(variances[order[:k]].sum() / variances.sum()) for k in top
        },
        share_of_aggregate_variance={k: float(attributed[order[:k]].sum()) for k in top},
        spearman_variance_mean=rho,
        most_variable=tuple(int(i) for i in order),
        n_seeds=int(n_seeds),
        n_items=int(n_items),
    )


def log_sd_anova(sds: ArrayLike, factors: Mapping[str, Sequence[Hashable]]) -> LogSdAnova:
    """Analyse which factors change the spread of the runs, on the log scale of the SD.

    The logarithm makes the variance of a sample SD nearly independent of its size, so an ordinary
    analysis of variance of the log SDs of conditions with the same number of runs tests whether
    the factors change the spread [2]_.

    Parameters
    ----------
    sds : array_like
        One SD per condition, positive.
    factors : mapping of str to sequence
        The level of each factor for each condition (main effects only).

    Returns
    -------
    LogSdAnova
    """
    values = as_runs(sds, name="sds", min_runs=3)
    if np.any(values <= 0):
        msg = "every SD must be positive"
        raise ValueError(msg)
    logs = np.log(values)
    for name, labels in factors.items():
        if _missing_labels(np.asarray(list(labels), dtype=object)):
            msg = f"factor {name!r} has a missing level; every SD needs one"
            raise ValueError(msg)
    table = main_effects_anova(logs, factors)
    means: dict[str, dict[str, float]] = {}
    for name, labels in factors.items():
        levels = list(labels)
        means[name] = {
            str(level): float(
                math.exp(np.mean([v for v, lab in zip(logs, levels, strict=True) if lab == level]))
            )
            for level in dict.fromkeys(levels)
        }
    return LogSdAnova(table, means)


def log_sd_ratio(a: ArrayLike, b: ArrayLike, *, alpha: float = defaults.ALPHA) -> LogSdRatio:
    """Test whether condition ``a`` has a different seed spread from ``b``, over evaluation units.

    For each unit, the ratio of the between-seed SDs of both conditions on the paired seeds is
    taken on the log scale, and the t over the units tests whether its mean is zero.

    Parameters
    ----------
    a, b : array_like
        (units, seeds) matrices of the runs of each condition, with NaN for missing runs.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    LogSdRatio
    """
    matrix_a, matrix_b = as_unit_matrix(a, name="a"), as_unit_matrix(b, name="b")
    if matrix_a.shape[0] != matrix_b.shape[0]:
        msg = "a and b need the same units"
        raise ValueError(msg)
    if matrix_a.shape != matrix_b.shape:
        msg = "a and b need the same units and seeds, aligned"
        raise ValueError(msg)
    paired = ~np.isnan(matrix_a) & ~np.isnan(matrix_b)
    sds_a = _row_sds(np.where(paired, matrix_a, np.nan))
    sds_b = _row_sds(np.where(paired, matrix_b, np.nan))
    keep = ~(np.isnan(sds_a) | np.isnan(sds_b))
    logger.info(
        "log ratio of seed SDs: %d of %d units have two or more seeds in both conditions; "
        "%d of %d runs are paired",
        int(np.count_nonzero(keep)),
        matrix_a.shape[0],
        int(np.count_nonzero(paired)),
        int(np.count_nonzero(~np.isnan(matrix_a) | ~np.isnan(matrix_b))),
    )
    if np.count_nonzero(keep) < 2:
        return LogSdRatio((), None, "fewer than two units have two or more paired seeds")
    if np.any(sds_a[keep] == 0) or np.any(sds_b[keep] == 0):
        return LogSdRatio((), None, "a between-seed SD is 0: the log ratio is undefined")
    ratios = np.log(sds_a[keep] / sds_b[keep])
    summary = t_summary(
        float(ratios.mean()),
        float(ratios.std(ddof=1) / math.sqrt(ratios.size)),
        ratios.size - 1,
        alpha=alpha,
    )
    return LogSdRatio(tuple(float(r) for r in ratios), summary, None)


def _resampled_runs(
    runs: ArrayLike, resampled: ArrayLike, name: str, name_resampled: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the runs and their (resamples, runs) matrix, checked and centred by run."""
    values = as_runs(runs, name=name, min_runs=2)
    matrix = np.asarray(resampled, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] != values.size:
        msg = (
            f"{name_resampled} must be a (resamples, runs) matrix with at least 2 resamples and "
            f"one column for each of the {values.size} runs, got shape {matrix.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(matrix)):
        msg = f"{name_resampled} contains values that are not finite (NaN or infinity)"
        raise ValueError(msg)
    return values, matrix - matrix.mean(axis=0)


def _squared_se_of_mean(values: NDArray[np.float64]) -> float:
    """Return the variance of the runs over their number, zero for equal runs."""
    return float(values.var(ddof=1)) / values.size if has_spread(values) else 0.0


def _covariance_between_runs(centred: NDArray[np.float64]) -> float:
    """Return the mean covariance of two different runs over the resamples (rows) of the items."""
    n_resamples, n_runs = centred.shape
    of_sum = float(np.sum(centred.sum(axis=1) ** 2))
    of_each = float(np.sum(centred**2))
    return float((of_sum - of_each) / ((n_resamples - 1) * n_runs * (n_runs - 1)))


def _grid(matrix: ArrayLike) -> NDArray[np.float64]:
    """Return a complete two-way matrix of at least 2 by 2."""
    grid = np.array(matrix, dtype=np.float64)
    if grid.ndim != 2 or min(grid.shape) < 2 or not np.all(np.isfinite(grid)):
        msg = "the grid must be a complete two-way matrix of at least 2 by 2"
        raise ValueError(msg)
    return grid


def _sums_of_squares(grid: NDArray[np.float64]) -> tuple[float, float, float]:
    """Return the sums of squares of rows, columns and residual of a grid with some spread.

    The residual is the sum of its squares, never a difference of sums, so it is not negative;
    and a sum within rounding of the total is zero, as equal rows or an additive grid leave it.
    """
    n_rows, n_columns = grid.shape
    grand = grid.mean()
    row_means, column_means = grid.mean(axis=1), grid.mean(axis=0)
    residual = grid - row_means[:, None] - column_means[None, :] + grand
    sums = np.array(
        [
            n_columns * float(np.sum((row_means - grand) ** 2)),
            n_rows * float(np.sum((column_means - grand) ** 2)),
            float(np.sum(residual**2)),
        ]
    )
    sums[sums <= defaults.ROUNDING * sums.sum()] = 0.0
    return float(sums[0]), float(sums[1]), float(sums[2])


def _ems_components(grid: NDArray[np.float64]) -> tuple[float, float, float]:
    """Return the row, column and interaction components from the expected mean squares."""
    n_rows, n_columns = grid.shape
    ss_rows, ss_columns, ss_residual = _sums_of_squares(grid)
    ms_rows, ms_columns = ss_rows / (n_rows - 1), ss_columns / (n_columns - 1)
    ms_residual = ss_residual / ((n_rows - 1) * (n_columns - 1))
    return (
        max((ms_rows - ms_residual) / n_columns, 0.0),
        max((ms_columns - ms_residual) / n_rows, 0.0),
        ms_residual,
    )


def _shares(grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the three component shares of a grid, NaN when the grid has no spread."""
    if not has_spread(grid):
        return np.full(3, np.nan)
    components = np.array(_ems_components(grid))
    return np.asarray(components / components.sum(), dtype=np.float64)


def _ss_shares(grid: NDArray[np.float64]) -> tuple[float, float, float]:
    """Return the shares of the total sum of squares of rows, columns and residual."""
    ss_rows, ss_columns, ss_residual = _sums_of_squares(grid)
    total = ss_rows + ss_columns + ss_residual
    return ss_rows / total, ss_columns / total, ss_residual / total


def _row_sds(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the SD of each row over its present values: NaN with fewer than two, 0 if equal."""
    sds = []
    for row in matrix:
        present = row[~np.isnan(row)]
        if present.size < 2:
            sds.append(np.nan)
        else:
            sds.append(float(np.std(present, ddof=1)) if has_spread(present) else 0.0)
    return np.array(sds)

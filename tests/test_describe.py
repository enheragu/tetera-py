import json
import math

import numpy as np
import pytest
from scipy import stats

from tetera import Metric
from tetera.describe import (
    empirical_quantile,
    family_check,
    fitted_quantile,
    fitted_quantiles,
    pool_sds,
    pooled_sd,
    quantile_ci,
    sd_ci,
    shapiro_p_without_ties,
    summarize,
    tail_rate,
)
from tetera.exceptions import SmallSampleWarning
from tetera.families import FAMILIES, Family

MAP50 = Metric("mAP50", higher_is_better=True, bounds=(0.0, 1.0))
MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))
RUNS = np.array([0.70, 0.72, 0.71, 0.73, 0.69])
Z90 = float(stats.norm.ppf(0.9))


def test_empirical_quantile_is_the_linear_numpy_quantile() -> None:
    assert empirical_quantile(RUNS, 0.9) == pytest.approx(np.quantile(RUNS, 0.9))


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_quantile_level_must_be_strictly_inside_zero_one(q: float) -> None:
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        empirical_quantile(RUNS, q)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        fitted_quantile(RUNS, q)


@pytest.mark.parametrize("ddof", [0, 1])
def test_normal_quantile_is_mean_plus_z_sd(ddof: int) -> None:
    result = fitted_quantile(RUNS, 0.9, ddof=ddof)
    assert result.value == pytest.approx(RUNS.mean() + Z90 * RUNS.std(ddof=ddof))
    assert (result.family, result.ddof, result.n_runs, result.clipped) == ("normal", ddof, 5, False)


def test_normal_median_is_the_mean() -> None:
    assert fitted_quantile(RUNS, 0.5).value == pytest.approx(RUNS.mean())


@pytest.mark.parametrize("ddof", [0, 1])
def test_lognormal_quantile_is_fitted_on_the_log_scale(ddof: int) -> None:
    logs = np.log(RUNS)
    expected = math.exp(logs.mean() - Z90 * logs.std(ddof=ddof))
    assert fitted_quantile(RUNS, 0.1, family="lognormal", ddof=ddof).value == pytest.approx(
        expected
    )


def test_lognormal_matches_scipy_maximum_likelihood_fit() -> None:
    shape, _, scale = stats.lognorm.fit(RUNS, floc=0)
    expected = float(stats.lognorm.ppf(0.1, shape, loc=0, scale=scale))
    assert fitted_quantile(RUNS, 0.1, family="lognormal", ddof=0).value == pytest.approx(expected)


@pytest.mark.parametrize("value", [0.0, -0.5])
def test_lognormal_needs_positive_values(value: float) -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        fitted_quantile([value, 0.5, 0.6], 0.1, family="lognormal")


def test_unknown_family_is_rejected() -> None:
    with pytest.raises(ValueError, match="family must be one of"):
        fitted_quantile(RUNS, 0.9, family="weibull")  # type: ignore[arg-type]


def test_one_run_is_not_enough() -> None:
    with pytest.raises(ValueError, match="at least 2 runs"):
        fitted_quantile([0.7], 0.9)


@pytest.mark.parametrize("ddof", [-1, 2, 3])
def test_ddof_must_leave_degrees_of_freedom(ddof: int) -> None:
    with pytest.raises(ValueError, match="ddof must be between"):
        fitted_quantile([0.7, 0.71], 0.9, ddof=ddof)


def test_two_runs_warn() -> None:
    with pytest.warns(SmallSampleWarning, match="from 2 runs is unstable"):
        fitted_quantile([0.7, 0.71], 0.9)


def test_identical_runs_give_their_value() -> None:
    assert fitted_quantile([0.7, 0.7, 0.7], 0.9).value == pytest.approx(0.7)


def test_quantile_is_clipped_to_the_bounds() -> None:
    runs = [0.90, 0.99, 1.0, 0.95]
    clipped = fitted_quantile(runs, 0.9, metric=MAP50)
    unclipped = fitted_quantile(runs, 0.9, metric=MAP50, clip=False)
    assert (clipped.value, clipped.clipped) == (1.0, True)
    assert unclipped.value > 1.0
    assert not unclipped.clipped


def test_runs_outside_the_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match="above the upper bound"):
        fitted_quantile([70.0, 72.0, 71.0], 0.9, metric=MAP50)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("ddof", [0, 1])
def test_fitted_quantiles_are_the_fitted_quantile_of_each_row(family: Family, ddof: int) -> None:
    runs = np.random.default_rng(0).normal(0.9, 0.03, size=(40, 5)).clip(0.01, 0.99)
    for clip in (True, False):
        rows = fitted_quantiles(runs, 0.95, family=family, metric=MAP50, ddof=ddof, clip=clip)
        expected = [
            fitted_quantile(row, 0.95, family=family, metric=MAP50, ddof=ddof, clip=clip).value
            for row in runs
        ]
        assert rows == pytest.approx(expected, rel=1e-12)


def test_fitted_quantiles_of_resamples_give_the_bootstrap_interval() -> None:
    resamples = RUNS[np.random.default_rng(3).integers(0, RUNS.size, (2000, RUNS.size))]
    low, high = np.percentile(fitted_quantiles(resamples, 0.9, metric=MAP50), [2.5, 97.5])
    interval = quantile_ci(RUNS, MAP50, n_resamples=2000, rng=3)
    assert (low, high) == pytest.approx(interval.ci, rel=1e-12)


def test_fitted_quantiles_of_curves_stored_by_run() -> None:
    curves = np.array([[0.9, 0.8, 0.5], [0.9, 0.7, 0.4], [0.9, 0.6, 0.6]])  # (runs, points)
    expected = curves.mean(axis=0) + Z90 * curves.std(axis=0, ddof=1)
    assert fitted_quantiles(curves.T, 0.9) == pytest.approx(expected)


def test_fitted_quantiles_are_clipped_and_leave_the_runs_as_they_were() -> None:
    runs = np.array([[0.90, 0.99, 1.0, 0.95], [0.50, 0.52, 0.51, 0.53]])
    before = runs.copy()
    clipped = fitted_quantiles(runs, 0.9, metric=MAP50)
    free = fitted_quantiles(runs, 0.9, metric=MAP50, clip=False)
    assert clipped[0] == 1.0 < free[0]
    assert clipped[1] == free[1]
    assert np.array_equal(runs, before)


@pytest.mark.parametrize("runs", [RUNS, np.empty((0, 5)), np.ones((2, 2, 3)), 0.7])
def test_fitted_quantiles_need_a_matrix(runs: object) -> None:
    with pytest.raises(ValueError, match=r"\(sets, runs\) matrix"):
        fitted_quantiles(runs, 0.9)


def test_fitted_quantiles_check_their_input_as_fitted_quantile_does() -> None:
    runs = [[0.7, 0.8, 0.9], [0.6, 0.7, 0.0]]
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        fitted_quantiles(runs, 1.0)
    with pytest.raises(ValueError, match="at least 2 runs"):
        fitted_quantiles([[0.7], [0.8]], 0.9)
    with pytest.raises(ValueError, match="ddof must be between"):
        fitted_quantiles(runs, 0.9, ddof=3)
    with pytest.raises(ValueError, match="family must be one of"):
        fitted_quantiles(runs, 0.9, family="weibull")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly positive"):
        fitted_quantiles(runs, 0.9, family="lognormal")
    with pytest.raises(ValueError, match="pass one"):
        fitted_quantiles(runs, 0.9, family="beta")
    with pytest.raises(ValueError, match="runs contains values that are not finite"):
        fitted_quantiles([[0.7, np.nan, 0.8]], 0.9)
    with pytest.raises(ValueError, match="runs has values above the upper bound"):
        fitted_quantiles([[70.0, 72.0, 71.0]], 0.9, metric=MAP50)
    with pytest.warns(SmallSampleWarning, match="from 2 runs is unstable") as caught:
        fitted_quantiles([[0.7, 0.71]], 0.9)
    assert caught[0].filename == __file__


def test_summary_of_a_higher_is_better_metric() -> None:
    summary = summarize(RUNS, MAP50)
    assert summary.quantile.q == 0.9
    assert (summary.best, summary.worst) == (0.73, 0.69)
    assert summary.mean == pytest.approx(0.71)
    assert summary.median == pytest.approx(0.71)
    assert summary.sd == pytest.approx(RUNS.std(ddof=1))
    assert summary.share_at_or_beyond == 0.0


def test_summary_of_a_lower_is_better_metric() -> None:
    summary = summarize(RUNS, MSE)
    assert summary.quantile.q == 0.1
    assert (summary.best, summary.worst) == (0.69, 0.73)


def test_summary_sd_is_the_sample_sd_whatever_the_fit() -> None:
    summary = summarize(RUNS, MSE, family="lognormal", ddof=0)
    assert summary.sd == pytest.approx(RUNS.std(ddof=1))
    assert summary.quantile.ddof == 0


def test_share_at_or_beyond_counts_ties() -> None:
    runs = [1.0, 1.0, 1.0, 2.0, 3.0]
    summary = summarize(runs, MSE, q=0.5)
    assert summary.share_at_or_beyond == pytest.approx(0.6)


def test_summary_is_json_serializable() -> None:
    data = summarize(RUNS, MAP50).to_dict()
    restored = json.loads(json.dumps(data))
    assert restored["quantile"]["family"] == "normal"
    assert restored["n_runs"] == 5


def test_fitted_quantile_is_json_serializable() -> None:
    data = fitted_quantile(RUNS, 0.9, metric=MAP50).to_dict()
    assert json.loads(json.dumps(data)) == data
    assert set(data) == {"q", "value", "family", "ddof", "n_runs", "clipped"}


NORMAL_RUNS = np.random.default_rng(21).normal(0.7, 0.02, 300)


def test_family_check_coverage_of_a_normal_sample() -> None:
    report = family_check(NORMAL_RUNS, MAP50, rng=0)
    normal = report.fits[0]
    assert report.expected_share == pytest.approx(0.1)
    assert normal.coverage == pytest.approx(0.1, abs=0.04)
    assert normal.coverage_loo == pytest.approx(0.1, abs=0.04)
    assert (normal.n_runs, normal.n_loo) == (300, 300)


def test_family_check_pools_groups_and_skips_degenerate_ones() -> None:
    groups = {"a": NORMAL_RUNS[:100], "b": NORMAL_RUNS[100:200] + 0.05, "c": [0.5, 0.5, 0.5]}
    report = family_check(groups, MAP50, rng=0)
    assert report.n_groups == 3
    assert report.fits[0].n_degenerate == 3
    assert report.fits[0].n_runs == 200


def test_family_check_skips_nonpositive_groups_for_skewed_families() -> None:
    groups = {"a": NORMAL_RUNS[:50], "b": [0.0, 0.1, 0.2, 0.3]}
    report = family_check(groups, MAP50, families=("normal", "lognormal", "gamma"), rng=0)
    normal, lognormal, gamma = report.fits
    assert normal.n_runs == 54
    assert lognormal.n_runs == gamma.n_runs == 50


def test_family_check_ranks_the_generating_family_first() -> None:
    skewed = np.random.default_rng(2).lognormal(0.0, 0.5, 2000)
    report = family_check(skewed, MSE, families=("normal", "lognormal"), rng=0)
    normal, lognormal = report.fits
    assert normal.log_likelihood is not None
    assert lognormal.log_likelihood is not None
    assert lognormal.log_likelihood > normal.log_likelihood


def test_family_check_checks_its_input() -> None:
    with pytest.raises(ValueError, match="family must be"):
        family_check(NORMAL_RUNS, MAP50, families=("weibull",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one condition"):
        family_check({}, MAP50)
    with pytest.raises(ValueError, match="at least 3 runs with spread"):
        family_check({"a": [0.5, 0.5], "b": [0.6, 0.6]}, MAP50)


def test_family_report_is_json_serializable() -> None:
    data = family_check(NORMAL_RUNS, MAP50, rng=0).to_dict()
    assert json.loads(json.dumps(data)) == data


def test_shapiro_without_ties_equals_the_plain_test_without_ties() -> None:
    assert shapiro_p_without_ties(NORMAL_RUNS) == pytest.approx(stats.shapiro(NORMAL_RUNS).pvalue)


def test_shapiro_without_ties_raises_the_p_value_of_rounded_data() -> None:
    rounded = np.round(NORMAL_RUNS, 2)
    assert shapiro_p_without_ties(rounded, rng=0) > stats.shapiro(rounded).pvalue


def test_tail_rate_counts_strictly_worse_runs() -> None:
    errors = [0.9, 1.0, 1.5, 2.0, 3.0]
    tail = tail_rate(errors, MSE, 1.5)
    assert (tail.n_beyond, tail.rate) == (2, 0.4)
    assert tail.prob_absent(3) == pytest.approx(0.6**3)
    assert tail_rate(errors, Metric("score", higher_is_better=True), 1.5).n_beyond == 2
    with pytest.raises(ValueError, match="n_runs must be at least 1"):
        tail.prob_absent(0)
    assert json.loads(json.dumps(tail.to_dict())) == tail.to_dict()


@pytest.mark.parametrize("method", ["bootstrap", "analytical"])
def test_quantile_interval_contains_the_estimate(method: str) -> None:
    interval = quantile_ci(NORMAL_RUNS, MAP50, q=0.9, method=method, rng=0)  # type: ignore[arg-type]
    assert interval.ci[0] < interval.estimate < interval.ci[1]
    assert interval.level == pytest.approx(0.95)


def test_bootstrap_and_analytical_quantile_intervals_agree_for_normal_runs() -> None:
    boot = quantile_ci(NORMAL_RUNS, MAP50, q=0.9, rng=0)
    analytical = quantile_ci(NORMAL_RUNS, MAP50, q=0.9, method="analytical")
    assert boot.ci[1] - boot.ci[0] == pytest.approx(analytical.ci[1] - analytical.ci[0], rel=0.15)


def test_lognormal_quantile_interval() -> None:
    errors = 1.0 - NORMAL_RUNS
    interval = quantile_ci(errors, MSE, q=0.1, family="lognormal", rng=0)
    assert interval.ci[0] < interval.estimate < interval.ci[1]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"method": "jackknife"}, "method must be"),
        ({"family": "lognormal", "method": "analytical"}, "only available for the normal family"),
        ({"alpha": 0.7}, "alpha must be strictly between"),
    ],
)
def test_quantile_interval_checks_its_input(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        quantile_ci(NORMAL_RUNS, MAP50, q=0.9, **kwargs)  # type: ignore[arg-type]


def test_lognormal_quantile_interval_needs_positive_runs() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        quantile_ci([0.0, 0.1, 0.2], MSE, q=0.1, family="lognormal")


def test_sd_interval_factors_with_five_runs() -> None:
    # At 90 % with five runs, the chi-square interval of a normal SD has the factors 0.65 and 2.37.
    interval = sd_ci(2.0, 4, alpha=0.1)
    assert (round(interval.ci[0] / 2.0, 2), round(interval.ci[1] / 2.0, 2)) == (0.65, 2.37)
    with pytest.raises(ValueError, match="sd >= 0 and df >= 1"):
        sd_ci(1.0, 0)
    with pytest.raises(ValueError, match="alpha must be strictly between"):
        sd_ci(1.0, 4, alpha=0.0)


def test_pooled_sd_of_groups_and_of_summaries() -> None:
    groups = [[1.0, 2.0, 3.0], [2.0, 4.0], [5.0]]
    from_groups = pooled_sd(groups)
    from_summaries = pool_sds([1.0, np.sqrt(2.0)], [2, 1])
    assert from_groups.sd == pytest.approx(math.sqrt(4 / 3))
    assert from_summaries.sd == pytest.approx(math.sqrt(4 / 3))
    assert from_groups.df == from_summaries.df == 3
    with pytest.raises(ValueError, match="at least one group with 2 runs"):
        pooled_sd([[1.0], [2.0]])
    with pytest.raises(ValueError, match="same length"):
        pool_sds([1.0], [2, 3])
    assert json.loads(json.dumps(from_groups.to_dict())) == from_groups.to_dict()


def test_leave_one_out_skips_folds_without_spread() -> None:
    fit = family_check({"a": [0.5, 0.5, 0.5, 0.6]}, MAP50, rng=0).fits[0]
    assert (fit.n_runs, fit.n_loo) == (4, 3)


def test_interval_is_json_serializable() -> None:
    data = quantile_ci(NORMAL_RUNS, MAP50, q=0.9, method="analytical").to_dict()
    assert json.loads(json.dumps(data)) == data


def test_spread_to_bound() -> None:
    report = family_check({"a": NORMAL_RUNS, "b": [0.5]}, MAP50, rng=0)
    mean, sd = NORMAL_RUNS.mean(), NORMAL_RUNS.std(ddof=1)
    assert report.spread_to_bound == pytest.approx(sd / min(mean, 1.0 - mean))
    unbounded = family_check(NORMAL_RUNS, Metric("x", higher_is_better=True), rng=0)
    assert unbounded.spread_to_bound is None

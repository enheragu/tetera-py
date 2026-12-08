"""One interval for new runs and new test items."""

import json
import logging

import numpy as np
import pytest
from scipy import stats

from tetera import compare, components
from tetera.metric import Metric

ACCURACY = Metric("accuracy", higher_is_better=True)


def runs_with(mean: float, variance: float, n_runs: int) -> np.ndarray:
    """Runs with exactly that mean and variance."""
    values = np.random.default_rng(n_runs).normal(size=n_runs)
    return np.asarray(mean + (values - values.mean()) / values.std(ddof=1) * np.sqrt(variance))


def resamples_with(covariance: np.ndarray, n_resamples: int = 300) -> np.ndarray:
    """A (resamples, runs) matrix with exactly that covariance between its columns."""
    draws = np.random.default_rng(0).normal(size=(n_resamples, covariance.shape[0]))
    draws -= draws.mean(axis=0)
    whitened = draws @ np.linalg.inv(np.linalg.cholesky(np.cov(draws.T))).T
    return np.asarray(whitened @ np.linalg.cholesky(covariance).T)


def exchangeable(variance: float, covariance: float, n_runs: int) -> np.ndarray:
    """The covariance matrix of runs that share ``covariance`` through the items."""
    return np.full((n_runs, n_runs), covariance) + np.eye(n_runs) * (variance - covariance)


@pytest.mark.parametrize(
    ("estimate", "ms_runs", "covariance", "se", "df", "ci"),
    [
        # VanDyke data, empirical AUC, DeLong covariances, the example of Hillis (2007), with the
        # digits of the user guide of the R package MRMCaov 0.3.1: each treatment, and their difference, whose mean square and covariance are
        # twice MS(T:R) and Cov2 - Cov3.
        (0.8970370, 0.003082629, 0.0004775239, 0.03307642, 12.59597, (0.8253461, 0.9687280)),
        (0.9408374, 0.001304602, 0.0002015292, 0.02150464, 12.56530, (0.8942155, 0.9874592)),
        (
            -0.04380032,
            2 * 0.0005510306,
            2 * (0.0003395265 - 0.0002358497),
            0.0206825,
            15.06611,
            (-0.0878671960, 0.0002665519),
        ),
    ],
)
def test_published_multireader_analysis(
    estimate: float,
    ms_runs: float,
    covariance: float,
    se: float,
    df: float,
    ci: tuple[float, float],
) -> None:
    resampled = resamples_with(exchangeable(0.001, covariance, 5))
    result = components.runs_items_ci(runs_with(estimate, ms_runs, 5), resampled)
    assert result.summary.se == pytest.approx(se, rel=1e-6)
    assert result.summary.df == pytest.approx(df, rel=1e-5)
    assert result.summary.ci == pytest.approx(ci, abs=2e-7)
    assert result.se_runs**2 == pytest.approx(ms_runs / 5)
    assert result.se_items**2 == pytest.approx(covariance)
    assert (result.n_runs, result.n_reference, result.n_resamples) == (5, None, 300)


def test_other_runs_as_reference_follow_the_nested_design() -> None:
    # With as many runs in both, the squared error is 2 / r * (MS[R(T)] + r (Cov2 - Cov3)).
    covariance = np.full((10, 10), 0.2)
    covariance[:5, :5] = covariance[5:, 5:] = 0.5
    np.fill_diagonal(covariance, 1.0)
    both = resamples_with(covariance)
    a, b = runs_with(3.0, 2.0, 5), runs_with(1.0, 4.0, 5)
    result = components.runs_items_ci(a, both[:, :5], reference=b, reference_resampled=both[:, 5:])
    assert result.summary.estimate == pytest.approx(2.0)
    assert result.summary.se**2 == pytest.approx(2 / 5 * (3.0 + 5 * (0.5 - 0.2)))
    assert result.summary.df == pytest.approx(1.8**2 / ((0.4**2 + 0.8**2) / 4))
    assert result.n_reference == 5
    swapped = components.runs_items_ci(b, both[:, 5:], reference=a, reference_resampled=both[:, :5])
    assert swapped.summary.ci == pytest.approx(tuple(-x for x in reversed(result.summary.ci)))


def test_without_shared_items_it_is_the_usual_t_interval() -> None:
    a, b = runs_with(0.8, 0.01, 4), runs_with(0.7, 0.03, 7)
    covariance = exchangeable(1.0, -0.05, 11)  # negative: counts as zero
    both = resamples_with(covariance)
    one = components.runs_items_ci(a, both[:, :4])
    assert one.se_items == 0.0
    expected = stats.t.interval(0.95, 3, loc=a.mean(), scale=stats.sem(a))
    assert one.summary.ci == pytest.approx(expected)
    independent = np.hstack([both[:, :4], -both[:, 4:]])
    two = components.runs_items_ci(
        a, independent[:, :4], reference=b, reference_resampled=independent[:, 4:]
    )
    welch = compare.compare(a, b, ACCURACY).summary
    assert two.se_items == 0.0
    assert (two.summary.se, two.summary.df) == pytest.approx((welch.se, welch.df))
    assert two.summary.ci == pytest.approx(welch.ci)
    assert two.summary.p_value == pytest.approx(welch.p_value)


def test_equal_runs_leave_only_the_items() -> None:
    profile = np.random.default_rng(3).normal(size=80)
    positions = components.block_resamples(np.zeros(80), 1, n_resamples=4000, rng=4)
    resampled = np.repeat(profile[positions].mean(axis=1)[:, None], 3, axis=1)
    result = components.runs_items_ci(np.full(3, profile.mean()), resampled)
    assert result.se_runs == 0.0
    assert result.summary.df is None
    assert result.se_items == pytest.approx(
        components.item_sampling_error(
            np.tile(profile, (3, 1)), method="bootstrap", resamples=positions
        )
    )
    constant = components.runs_items_ci(np.ones(3), np.ones((10, 3)))
    assert constant.summary.ci == (1.0, 1.0)


def test_what_the_items_do_to_both_conditions_cancels_out() -> None:
    rng = np.random.default_rng(5)
    items = rng.normal(size=(500, 1))
    a, b = rng.normal(1.0, 0.1, 5), rng.normal(0.0, 0.1, 5)
    apart = components.runs_items_ci(a, a + items)
    together = components.runs_items_ci(a, a + items, reference=b, reference_resampled=b + items)
    assert apart.se_items == pytest.approx(items.std(ddof=1))
    assert together.se_items == pytest.approx(0.0, abs=1e-7)


def test_coverage_for_new_runs_and_new_items() -> None:
    # The F1 is not a mean over items. The interval of the items alone misses the runs.
    rng = np.random.default_rng(6)
    n_runs, n_items, sd_run = 5, 200, 0.2

    def f1(hits: np.ndarray, alarms: np.ndarray) -> np.ndarray:
        return np.asarray(2 * hits / (hits + alarms + 1))

    def sample(runs: int, items: int) -> tuple[np.ndarray, np.ndarray]:
        noise = rng.normal(size=(2, runs, items)) + rng.normal(0, sd_run, (2, runs, 1))
        hit, alarm = noise + rng.normal(size=(2, 1, items))
        return (hit > -1.5).astype(float), (alarm > 1.5).astype(float)

    truth = float(np.mean([f1(*(x.mean(axis=1) for x in sample(200, 2000))) for _ in range(40)]))
    covered = covered_items = 0
    for _ in range(400):
        hit, alarm = sample(n_runs, n_items)
        weights = rng.multinomial(n_items, np.full(n_items, 1 / n_items), 300) / n_items
        resampled = f1(weights @ hit.T, weights @ alarm.T)
        low, high = components.runs_items_ci(
            f1(hit.mean(axis=1), alarm.mean(axis=1)), resampled
        ).summary.ci
        covered += low <= truth <= high
        low, high = np.percentile(resampled.mean(axis=1), [2.5, 97.5])
        covered_items += low <= truth <= high
    assert 0.92 <= covered / 400 <= 0.98
    assert covered_items / 400 < 0.88


def test_result_is_plain_data_and_feeds_the_equivalence_test(
    caplog: pytest.LogCaptureFixture,
) -> None:
    resampled = resamples_with(exchangeable(1e-4, -1e-5, 4))
    with caplog.at_level(logging.INFO, logger="tetera"):
        result = components.runs_items_ci(runs_with(0.001, 1e-6, 4), resampled, alpha=0.1)
    assert "4 runs, 300 resamples" in caplog.text
    assert "negative covariance" in caplog.text
    data = json.loads(json.dumps(result.to_dict()))
    assert data["summary"]["alpha"] == 0.1
    assert data["n_reference"] is None
    reading = compare.equivalence_from_summary(result.summary, ACCURACY, margin=0.01)
    assert reading.equivalent


def test_rejects_what_it_cannot_read() -> None:
    runs, resampled = np.array([0.1, 0.2, 0.3]), np.random.default_rng(7).random((20, 3))
    with pytest.raises(ValueError, match="runs needs at least 2 runs"):
        components.runs_items_ci([0.1], resampled[:, :1])
    for bad in (resampled.T, resampled[:1], resampled[:, 0]):
        with pytest.raises(ValueError, match="resampled must be a"):
            components.runs_items_ci(runs, bad)
    unreached = resampled.copy()
    unreached[0, 0] = np.inf
    with pytest.raises(ValueError, match="resampled contains values that are not finite"):
        components.runs_items_ci(runs, unreached)
    for half in ({"reference": runs}, {"reference_resampled": resampled}):
        with pytest.raises(ValueError, match="give both or neither"):
            components.runs_items_ci(runs, resampled, **half)
    with pytest.raises(ValueError, match="the same resamples of the items, got 20 and 19"):
        components.runs_items_ci(runs, resampled, reference=runs, reference_resampled=resampled[1:])
    with pytest.raises(ValueError, match="alpha"):
        components.runs_items_ci(runs, resampled, alpha=1.5)

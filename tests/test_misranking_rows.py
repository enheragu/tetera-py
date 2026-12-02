"""The exact misranking forms computed for many pairs at once, and the quantile reference order."""

import itertools

import numpy as np
import pytest

from tetera import Metric, ranking
from tetera.families import Family
from tetera.ranking import Method, Statistic

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
LAMR = Metric("LAMR", higher_is_better=False, bounds=(0.0, 1.0))
A = [0.703, 0.708, 0.703, 0.687, 0.709]
B = [0.709, 0.7, 0.711, 0.709, 0.708, 0.705]
EXACT_FORMS: list[tuple[Method, Family, Statistic]] = [
    ("bootstrap", "normal", "best"),
    ("montecarlo", "normal", "mean"),
    ("montecarlo", "normal", "best"),
    ("montecarlo", "lognormal", "best"),
]

# misranking_uncertainty(A, B, metric, n_runs, ..., n_outer=500, rng=7) computed one pair at a
# time: p_switch, sd and the limits of the interval.
ONE_PAIR_AT_A_TIME: dict[tuple[str, Method, Family, Statistic, int], tuple[float, ...]] = {
    ("accuracy", "bootstrap", "normal", "best", 1): (
        0.2333333333333333,
        0.1478978506101318,
        0.0,
        0.5508333333333326,
    ),
    ("accuracy", "bootstrap", "normal", "best", 3): (
        0.07292592592592591,
        0.1375285751263116,
        0.0,
        0.5113574074074071,
    ),
    ("accuracy", "montecarlo", "normal", "mean", 3): (
        0.1853551667522001,
        0.17990140451098988,
        0.005986580334369522,
        0.6624973609383923,
    ),
    ("accuracy", "montecarlo", "normal", "best", 1): (
        0.3026439126766218,
        0.13549234448266714,
        0.07291603668447698,
        0.5956402773928852,
    ),
    ("accuracy", "montecarlo", "normal", "best", 3): (
        0.4421387905908995,
        0.1526362431711859,
        0.060940571835632465,
        0.6438935664571783,
    ),
    ("accuracy", "montecarlo", "lognormal", "best", 1): (
        0.3028429379854425,
        0.13535397372453814,
        0.07397718624702079,
        0.5961878510297864,
    ),
    ("LAMR", "bootstrap", "normal", "best", 3): (
        0.23514814814814822,
        0.2215164838639986,
        0.0,
        0.7597037037037037,
    ),
    ("LAMR", "montecarlo", "normal", "mean", 1): (
        0.3026439126766218,
        0.12852313263648296,
        0.09916435659931223,
        0.5883091996951597,
    ),
    ("LAMR", "montecarlo", "lognormal", "best", 3): (
        0.09867268203917932,
        0.21726632367240914,
        0.0036665006222115493,
        0.7540646367091864,
    ),
}


@pytest.mark.parametrize("case", sorted(ONE_PAIR_AT_A_TIME), ids=str)
def test_uncertainty_keeps_the_resamples_of_a_seed(
    case: tuple[str, Method, Family, Statistic, int],
) -> None:
    name, method, family, statistic, n_runs = case
    metric = ACC if name == "accuracy" else LAMR
    result = ranking.misranking_uncertainty(
        A, B, metric, n_runs, statistic=statistic, method=method, family=family, n_outer=500, rng=7
    )
    observed = (result.p_switch, result.sd, *result.ci)
    assert observed == pytest.approx(ONE_PAIR_AT_A_TIME[case], rel=1e-12, abs=1e-15)


def stacked_pairs(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rows of pairs with ties, with conditions without spread, and with both constant."""
    better = np.round(rng.normal(0.70, 0.01, (40, 5)), 2)
    worse = np.round(rng.normal(0.70, 0.01, (40, 4)), 2)
    better[0], worse[0] = 0.70, 0.69
    better[1], worse[1] = 0.70, 0.70
    better[2] = 0.71
    worse[3] = 0.72
    worse[4] = better[4, :4]
    return better, worse


@pytest.mark.parametrize("metric", [ACC, LAMR], ids=["higher", "lower"])
@pytest.mark.parametrize("n_runs", [1, 2, 3])
@pytest.mark.parametrize("form", EXACT_FORMS, ids="-".join)
def test_rows_agree_with_one_pair_at_a_time(
    form: tuple[Method, Family, Statistic], n_runs: int, metric: Metric
) -> None:
    method, family, statistic = form
    better, worse = stacked_pairs(np.random.default_rng(n_runs))
    p_switch, p_tie = ranking._exact_switch_rows(
        better, worse, metric, n_runs, statistic, method, family, 1
    )
    one_at_a_time = [
        ranking._exact_switch(b, w, metric, n_runs, statistic, method, family, 1)
        for b, w in zip(better, worse, strict=True)
    ]
    assert p_switch == pytest.approx([p for p, _ in one_at_a_time], rel=1e-12, abs=1e-15)
    assert p_tie == pytest.approx([t for _, t in one_at_a_time], rel=1e-12, abs=1e-15)


def enumerated_bootstrap(better: np.ndarray, worse: np.ndarray, n_runs: int) -> tuple[float, float]:
    """P(worse wins) and P(tie) of the best resampled run, by listing every resample."""
    wins = ties = 0
    draws_b = list(itertools.product(better, repeat=n_runs))
    draws_w = list(itertools.product(worse, repeat=n_runs))
    for draw_b in draws_b:
        for draw_w in draws_w:
            wins += max(draw_w) > max(draw_b)
            ties += max(draw_w) == max(draw_b)
    total = len(draws_b) * len(draws_w)
    return wins / total, ties / total


def test_bootstrap_rows_match_the_enumeration_of_every_resample() -> None:
    better = np.array([[0.3, 0.5, 0.5, 0.9], [0.1, 0.2, 0.2, 0.2], [0.4, 0.4, 0.4, 0.4]])
    worse = np.array([[0.5, 0.6, 0.2], [0.2, 0.2, 0.3], [0.1, 0.4, 0.6]])
    for n_runs in (1, 2, 3):
        p_switch, p_tie = ranking._exact_best_bootstrap(better, worse, n_runs)
        for row in range(better.shape[0]):
            expected = enumerated_bootstrap(better[row], worse[row], n_runs)
            assert (p_switch[row], p_tie[row]) == pytest.approx(expected, abs=1e-12)


# By the mean, NARROW is ahead; by the fitted P90, WIDE is, thanks to its spread.
NARROW = [0.800, 0.801, 0.802, 0.803, 0.804]
WIDE = [0.780, 0.790, 0.800, 0.810, 0.820]


@pytest.mark.parametrize("method", ["montecarlo", "bootstrap"])
def test_quantile_reference_orders_by_the_fitted_quantile(method: Method) -> None:
    by_mean = ranking.misranking_exact(NARROW, WIDE, ACC, 1, method=method, reference="mean")
    by_p90 = ranking.misranking_exact(NARROW, WIDE, ACC, 1, method=method, reference="quantile")
    assert (by_mean.better_by_reference, by_p90.better_by_reference) == ("a", "b")
    assert by_p90.p_switch == pytest.approx(1.0 - by_mean.p_switch - by_mean.p_tie)
    assert by_p90.p_tie == pytest.approx(by_mean.p_tie)
    assert by_mean.q is None
    assert by_p90.q == pytest.approx(0.9)
    at_median = ranking.misranking_exact(
        NARROW, WIDE, ACC, 1, method=method, q=0.5, reference="quantile"
    )
    assert at_median.better_by_reference == "a"
    uncertainty = ranking.misranking_uncertainty(
        NARROW, WIDE, ACC, 1, method=method, reference="quantile", n_outer=50, rng=0
    )
    assert uncertainty.p_switch == pytest.approx(by_p90.p_switch)


def test_quantile_reference_of_a_lower_is_better_metric_is_the_p10() -> None:
    by_p10 = ranking.misranking_exact(NARROW, WIDE, LAMR, 1, reference="quantile")
    assert by_p10.q == pytest.approx(0.1)
    assert by_p10.better_by_reference == "b"
    simulated = ranking.misranking_probability(
        NARROW, WIDE, LAMR, 1, reference="quantile", n_resamples=20_000, rng=0
    )
    assert simulated.better_by_reference == "b"
    assert simulated.p_switch == pytest.approx(by_p10.p_switch, abs=0.02)


def test_quantile_reference_rejects_what_it_cannot_fit() -> None:
    with pytest.raises(ValueError, match="q only applies to the quantile statistic or reference"):
        ranking.misranking_exact(NARROW, WIDE, ACC, 1, q=0.9, reference="mean")
    with pytest.raises(ValueError, match="lognormal family needs"):
        ranking.misranking_probability(
            [0.0, 0.1, 0.2], WIDE, ACC, 1, family="lognormal", reference="quantile", rng=0
        )
    with pytest.raises(ValueError, match="at least 2 runs"):
        ranking.misranking_exact([0.8], [0.7], ACC, 1, method="bootstrap", reference="quantile")

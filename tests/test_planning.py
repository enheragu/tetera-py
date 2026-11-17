import json
import math
from typing import Protocol

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from tetera import Metric
from tetera import planning as pl

SCORE = Metric("score", higher_is_better=True)
ERROR = Metric("error", higher_is_better=False, bounds=(0.0, None))
RUNS = np.random.default_rng(11).normal(10.0, 2.0, 200)


def test_normal_power_is_the_textbook_formula() -> None:
    z = stats.norm.ppf(0.975)
    nc = 1.0 / math.sqrt(2 / 16)
    expected = stats.norm.sf(z - nc) + stats.norm.cdf(-z - nc)
    assert pl.two_sample_power(1.0, 1.0, 16, method="normal") == pytest.approx(expected)


def test_exact_power_is_below_the_normal_approximation_with_few_runs() -> None:
    assert pl.two_sample_power(1.0, 1.0, 5) < pl.two_sample_power(1.0, 1.0, 5, method="normal")


def test_power_grows_with_the_number_of_runs() -> None:
    powers = [pl.two_sample_power(1.0, 0.5, n) for n in (5, 10, 20, 40)]
    assert powers == sorted(powers)


@pytest.mark.parametrize("method", ["normal", "t"])
def test_runs_for_difference_reach_the_target_power(method: str) -> None:
    result = pl.n_runs_for_difference(1.0, 0.7, method=method)  # type: ignore[arg-type]
    assert result.power >= 0.8 - 0.005
    assert result.method == method


def test_exact_runs_are_the_smallest_that_reach_the_power() -> None:
    result = pl.n_runs_for_difference(1.0, 1.0, method="t")
    assert pl.two_sample_power(1.0, 1.0, result.n_runs) >= 0.8
    assert pl.two_sample_power(1.0, 1.0, result.n_runs - 1) < 0.8


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sd": 0.0, "delta": 1.0}, "sd must be positive"),
        ({"sd": 1.0, "delta": 0.0}, "delta must be nonzero"),
        ({"sd": 1.0, "delta": 1.0, "power": 1.0}, "power must be strictly between"),
        ({"sd": 1.0, "delta": 1.0, "method": "z"}, "method must be 'normal' or 't'"),
    ],
)
def test_runs_for_difference_check_their_input(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pl.n_runs_for_difference(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["normal", "t"])
def test_min_detectable_difference_inverts_the_power(method: str) -> None:
    delta = pl.min_detectable_difference(2.0, 12, method=method)  # type: ignore[arg-type]
    assert pl.two_sample_power(2.0, delta, 12, method=method) == pytest.approx(0.8, abs=1e-6)  # type: ignore[arg-type]


def test_power_functions_check_the_number_of_runs() -> None:
    with pytest.raises(ValueError, match="n_runs must be at least 2"):
        pl.two_sample_power(1.0, 1.0, 1)
    with pytest.raises(ValueError, match="n_runs must be at least 2"):
        pl.min_detectable_difference(1.0, 1)
    with pytest.raises(ValueError, match="alpha must be strictly between"):
        pl.two_sample_power(1.0, 1.0, 5, alpha=0.7)
    with pytest.raises(ValueError, match="method must be 'normal' or 't'"):
        pl.two_sample_power(1.0, 1.0, 5, method="z")  # type: ignore[arg-type]


def test_simulated_power_of_normal_runs_matches_the_formula() -> None:
    result = pl.power_by_simulation(RUNS, RUNS, 2.0, 10, n_resamples=20_000, rng=1)
    expected = pl.two_sample_power(float(RUNS.std()), 2.0, 10)
    assert result.power == pytest.approx(expected, abs=0.03)
    assert result.false_positive_rate == pytest.approx(0.05, abs=0.01)


def test_simulated_power_checks_its_input() -> None:
    with pytest.raises(ValueError, match="need n_runs >= 2"):
        pl.power_by_simulation(RUNS, RUNS, 1.0, 1)


def test_contrast_power_without_effect_is_alpha() -> None:
    assert pl.contrast_power(0.0, 16, 1 / 5) == pytest.approx(0.05)


def test_min_detectable_effect_inverts_the_contrast_power() -> None:
    effect = pl.min_detectable_effect(16, 4 / 5)
    assert pl.contrast_power(effect, 16, 4 / 5) == pytest.approx(0.8, abs=1e-9)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: pl.contrast_power(1.0, 0, 0.2), "df_resid must be at least 1"),
        (lambda: pl.contrast_power(1.0, 5, 0.0), "var_factor must be positive"),
        (lambda: pl.factorial_mde(1), "n_per_cell must be at least 2"),
        (lambda: pl.min_detectable_eta2(0, 10), "degrees of freedom must be at least 1"),
    ],
)
def test_effect_functions_check_their_input(call: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


# Cross-check with two earlier, independent implementations of these calculations, computed on
# 15 Nov 2026: the library gave identical values.
def test_contrast_effects_match_earlier_implementations() -> None:
    assert pl.contrast_power(1.5, 8, 2 / 5) == pytest.approx(0.5493855977623965, abs=1e-12)
    effects = pl.factorial_mde(5)
    assert (effects.main, effects.interaction) == pytest.approx(
        (1.3347282724360392, 2.669456544872079), abs=1e-9
    )
    assert pl.min_detectable_effect(8, 2 / 5) == pytest.approx(2.024439339384542, abs=1e-9)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((2.0, 1.0, 4.5, 5, 9), 0.6490695699584501),
        ((2.68, 2.0, 3.0, 5, 9), 0.8314936979706007),
        ((3.0, 4.0, 4.5, 10, 9), 0.4622128589317366),
    ],
)
def test_unit_power_matches_an_earlier_implementation(
    args: tuple[float, ...], expected: float
) -> None:
    delta, tau, sigma_w, k, n_units = args
    assert pl.unit_power(
        delta=delta, tau=tau, sigma_w=sigma_w, n_seeds=int(k), n_units=int(n_units)
    ) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("se", "expected"), [(0.5, 1.6004598243254426), (1.3, 4.161195543246151)])
def test_unit_mde80_matches_an_earlier_implementation(se: float, expected: float) -> None:
    assert pl.unit_min_detectable(se, 9) == pytest.approx(expected, abs=1e-9)


def test_unit_equivalence_monte_carlo_matches_an_earlier_implementation() -> None:
    value = pl.unit_equivalence_probability(
        tau=0.0, sigma_w=4.5, n_seeds=10, n_units=9, margin=2.68, method="montecarlo", rng=0
    )
    assert value == pytest.approx(0.999485)


@pytest.mark.parametrize(("tau", "margin"), [(0.0, 2.68), (2.0, 5.35), (3.0, 4.0), (1.0, 2.0)])
def test_unit_equivalence_analytical_agrees_with_monte_carlo(tau: float, margin: float) -> None:
    exact = pl.unit_equivalence_probability(
        tau=tau, sigma_w=4.5, n_seeds=5, n_units=9, margin=margin
    )
    simulated = pl.unit_equivalence_probability(
        tau=tau,
        sigma_w=4.5,
        n_seeds=5,
        n_units=9,
        margin=margin,
        method="montecarlo",
        n_resamples=400_000,
        rng=1,
    )
    se = math.sqrt(max(exact * (1 - exact), 1e-6) / 400_000)
    assert abs(simulated - exact) <= 4 * se + 1e-6


def test_unit_functions_check_their_input() -> None:
    with pytest.raises(ValueError, match="need n_seeds >= 1 and n_units >= 2"):
        pl.unit_power(delta=1.0, tau=1.0, sigma_w=1.0, n_seeds=5, n_units=1)
    with pytest.raises(ValueError, match="must be positive"):
        pl.unit_power(delta=1.0, tau=0.0, sigma_w=0.0, n_seeds=5, n_units=9)
    with pytest.raises(ValueError, match="need se >= 0"):
        pl.unit_min_detectable(-1.0, 9)
    assert pl.unit_min_detectable(0.0, 9) == 0.0
    with pytest.raises(ValueError, match="margin must be positive"):
        pl.unit_equivalence_probability(tau=1.0, sigma_w=1.0, n_seeds=5, n_units=9, margin=0.0)
    with pytest.raises(ValueError, match="method must be 'analytical' or 'montecarlo'"):
        pl.unit_equivalence_probability(
            tau=1.0,
            sigma_w=1.0,
            n_seeds=5,
            n_units=9,
            margin=1.0,
            method="exact",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="need n_seeds >= 1 and n_units >= 2"):
        pl.unit_equivalence_probability(tau=1.0, sigma_w=1.0, n_seeds=5, n_units=1, margin=1.0)


def test_empirical_exceedance_is_inclusive_by_default() -> None:
    values = [1.0, 2.0, 2.0, 3.0]
    assert pl.exceedance_probability(values, SCORE, 2.0) == 0.75
    assert pl.exceedance_probability(values, SCORE, 2.0, strict=True) == 0.25
    assert pl.exceedance_probability(values, ERROR, 2.0) == 0.75


def test_fitted_exceedance_follows_the_orientation() -> None:
    threshold = 12.0
    z = (threshold - RUNS.mean()) / RUNS.std(ddof=1)
    assert pl.exceedance_probability(RUNS, SCORE, threshold, method="fitted") == pytest.approx(
        stats.norm.sf(z)
    )
    assert pl.exceedance_probability(RUNS, ERROR, threshold, method="fitted") == pytest.approx(
        stats.norm.cdf(z)
    )
    logs = np.log(RUNS)
    zl = (math.log(threshold) - logs.mean()) / logs.std(ddof=1)
    assert pl.exceedance_probability(
        RUNS, ERROR, threshold, method="fitted", family="lognormal"
    ) == pytest.approx(stats.norm.cdf(zl))


def test_exceedance_checks_its_input() -> None:
    with pytest.raises(ValueError, match="method must be"):
        pl.exceedance_probability(RUNS, SCORE, 1.0, method="gamma")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly positive"):
        pl.exceedance_probability([0.0, *RUNS], SCORE, 1.0, method="fitted", family="lognormal")
    with pytest.raises(ValueError, match="fitted standard deviation must be positive"):
        pl.exceedance_probability([1.0, 1.0], SCORE, 1.0, method="fitted")


def test_runs_to_target_gives_both_conventions() -> None:
    result = pl.runs_to_target(0.25)
    assert (result.expected_runs_until_success, result.expected_failures_before_success) == (
        4.0,
        3.0,
    )
    assert result.sd == pytest.approx(math.sqrt(0.75) / 0.25)
    with pytest.raises(ValueError, match="p must be in"):
        pl.runs_to_target(0.0)


def test_prob_at_least_one_gives_a_curve() -> None:
    curve = pl.prob_at_least_one(0.1, [1, 5, 10])
    assert curve == pytest.approx((0.1, 1 - 0.9**5, 1 - 0.9**10))
    with pytest.raises(ValueError, match="p must be in"):
        pl.prob_at_least_one(1.5, 3)
    with pytest.raises(ValueError, match="at least 1"):
        pl.prob_at_least_one(0.1, [0, 2])


def test_expected_best_of_one_run_is_the_mean() -> None:
    assert pl.expected_best_of_n(RUNS, SCORE, 1) == pytest.approx(RUNS.mean())
    assert pl.expected_best_of_n(RUNS, SCORE, 1, method="fitted") == pytest.approx(RUNS.mean())


def test_expected_best_of_n_matches_brute_force_resampling() -> None:
    values = np.array([1.0, 3.0, 4.0, 8.0])
    drawn = values[np.array(np.meshgrid(*[range(4)] * 3)).reshape(3, -1).T]
    assert pl.expected_best_of_n(values, SCORE, 3) == pytest.approx(drawn.max(axis=1).mean())
    assert pl.expected_best_of_n(values, ERROR, 3) == pytest.approx(drawn.min(axis=1).mean())


def test_expected_best_of_two_normal_runs() -> None:
    expected = RUNS.mean() + RUNS.std(ddof=1) / math.sqrt(math.pi)
    assert pl.expected_best_of_n(RUNS, SCORE, 2, method="fitted") == pytest.approx(expected)
    lower = RUNS.mean() - RUNS.std(ddof=1) / math.sqrt(math.pi)
    assert pl.expected_best_of_n(RUNS, ERROR, 2, method="fitted") == pytest.approx(lower)


def test_expected_best_checks_its_input() -> None:
    with pytest.raises(ValueError, match="n_runs must be at least 1"):
        pl.expected_best_of_n(RUNS, SCORE, 0)
    with pytest.raises(ValueError, match="method must be 'empirical' or 'fitted'"):
        pl.expected_best_of_n(RUNS, SCORE, 2, method="gumbel")  # type: ignore[arg-type]


def test_crossover_budget() -> None:
    steady, spread = np.full(50, 10.0) + np.linspace(-0.1, 0.1, 50), np.linspace(5.0, 14.0, 50)
    assert pl.crossover_budget(spread, steady, SCORE) == 2
    assert pl.crossover_budget(steady - 5, steady, SCORE, n_max=30) is None


def test_analytical_sampling_errors() -> None:
    sd = RUNS.std(ddof=1)
    z = stats.norm.ppf(0.9)
    assert pl.sampling_error(RUNS, "mean", 5).se == pytest.approx((sd / math.sqrt(5),))
    assert pl.sampling_error(RUNS, "sd", [5]).se == pytest.approx((sd / math.sqrt(8),))
    quantile = pl.sampling_error(RUNS, "quantile", [5, 10]).se
    assert quantile == pytest.approx(
        (sd / math.sqrt(5) * math.sqrt(1 + z**2 / 2), sd / math.sqrt(10) * math.sqrt(1 + z**2 / 2))
    )


@pytest.mark.parametrize(
    ("method", "statistic"),
    [("bootstrap", "mean"), ("montecarlo", "quantile"), ("montecarlo", "sd")],
)
def test_simulated_sampling_errors_agree_with_the_formulas(method: str, statistic: str) -> None:
    simulated = pl.sampling_error(RUNS, statistic, 20, method=method, rng=0).se[0]  # type: ignore[arg-type]
    formula = pl.sampling_error(RUNS, statistic, 20).se[0]  # type: ignore[arg-type]
    assert simulated == pytest.approx(formula, rel=0.06)


def test_lognormal_sampling_error_runs() -> None:
    result = pl.sampling_error(
        RUNS, "mean", [5, 10], method="montecarlo", family="lognormal", rng=0
    )
    assert result.se[0] > result.se[1] > 0


def test_sampling_error_checks_its_input() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        pl.sampling_error(RUNS, "mean", 1)
    with pytest.raises(ValueError, match="statistic must be"):
        pl.sampling_error(RUNS, "median", 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method must be"):
        pl.sampling_error(RUNS, "mean", 5, method="jackknife")  # type: ignore[arg-type]


def test_subsampled_mean_has_the_finite_population_error() -> None:
    population = np.linspace(0.0, 1.0, 101)
    study = pl.subsample_study(population, np.mean, [10, 50], n_resamples=4000, rng=0)
    sigma = population.std()
    for row in study.rows:
        n = row.n_runs
        expected = sigma / math.sqrt(n) * math.sqrt((101 - n) / 100)
        assert row.sd == pytest.approx(expected, rel=0.06)
        assert abs(row.bias) < 3 * expected / math.sqrt(4000) + 1e-3
        assert row.ci[0] < study.reference < row.ci[1]


def test_subsample_study_of_several_conditions() -> None:
    groups: dict[str, NDArray[np.float64]] = {"a": RUNS + 1.0, "b": RUNS}

    def gap(runs: dict[str, NDArray[np.float64]]) -> float:
        return float(runs["a"].mean() - runs["b"].mean())

    study = pl.subsample_study(groups, gap, [5, 20], replace=True, n_resamples=500, rng=0)
    assert study.reference == pytest.approx(1.0)
    assert study.rows[0].sd > study.rows[1].sd


def test_subsample_study_checks_its_input() -> None:
    with pytest.raises(ValueError, match="cannot exceed the runs available"):
        pl.subsample_study(RUNS[:5], np.mean, [10])
    with pytest.raises(ValueError, match="n_resamples must be at least 2"):
        pl.subsample_study(RUNS, np.mean, [5], n_resamples=1)
    with pytest.raises(ValueError, match="non-empty sequence"):
        pl.subsample_study(RUNS, np.mean, [])


class _Serializable(Protocol):
    def to_dict(self) -> dict[str, object]: ...


def test_results_are_json_serializable() -> None:
    results: list[_Serializable] = [
        pl.n_runs_for_difference(1.0, 1.0),
        pl.power_by_simulation(RUNS, RUNS, 1.0, 5, n_resamples=100, rng=0),
        pl.factorial_mde(5),
        pl.runs_to_target(0.2),
        pl.sampling_error(RUNS, "mean", [5, 10]),
        pl.subsample_study(RUNS, np.mean, [5], n_resamples=10, rng=0),
    ]
    for result in results:
        data = result.to_dict()
        assert json.loads(json.dumps(data)) == data

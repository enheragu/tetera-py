import json
import math
from typing import Protocol

import numpy as np
import pytest
from scipy import stats

from tetera import Metric, defaults
from tetera.exceptions import SmallSampleWarning
from tetera.ranking import (
    Method,
    misranking_exact,
    misranking_probability,
    misranking_uncertainty,
    rank_agreement,
    rank_changes,
    rank_scores,
    ranking_stability,
    single_run_rank_changes,
    win_matrix,
)

SCORE = Metric("score", higher_is_better=True)
ERROR = Metric("error", higher_is_better=False, bounds=(0.0, None))
ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))

_GENERATOR = np.random.default_rng(12345)
A = _GENERATOR.normal(0.80, 0.020, 30)
B = _GENERATOR.normal(0.79, 0.025, 30)
R = 200_000


def agrees(simulated: float, exact: float, se: float, z: float = 4.0) -> bool:
    """Whether a simulation agrees with the exact value within ``z`` simulation errors."""
    return abs(simulated - exact) <= z * se + 1e-12


@pytest.mark.parametrize("n_runs", [1, 3, 10])
def test_bootstrap_converges_to_the_exact_best_of_n(n_runs: int) -> None:
    simulated = misranking_probability(A, B, ACC, n_runs, method="bootstrap", n_resamples=R, rng=1)
    exact = misranking_exact(A, B, ACC, n_runs, method="bootstrap")
    assert agrees(simulated.p_switch, exact.p_switch, simulated.simulation_se)
    assert simulated.p_tie == exact.p_tie == 0.0


@pytest.mark.parametrize("n_runs", [1, 5])
def test_montecarlo_converges_to_the_exact_normal_mean(n_runs: int) -> None:
    simulated = misranking_probability(A, B, ACC, n_runs, statistic="mean", n_resamples=R, rng=2)
    exact = misranking_exact(A, B, ACC, n_runs, statistic="mean", method="montecarlo")
    assert agrees(simulated.p_switch, exact.p_switch, simulated.simulation_se)


@pytest.mark.parametrize("n_runs", [1, 3, 10])
def test_montecarlo_converges_to_the_exact_normal_best(n_runs: int) -> None:
    simulated = misranking_probability(A, B, ACC, n_runs, n_resamples=R, rng=3)
    exact = misranking_exact(A, B, ACC, n_runs, method="montecarlo")
    assert agrees(simulated.p_switch, exact.p_switch, simulated.simulation_se)


@pytest.mark.parametrize("n_runs", [1, 4])
def test_montecarlo_converges_to_the_exact_lognormal_best(n_runs: int) -> None:
    errors_a, errors_b = 1.0 - A, 1.0 - B
    simulated = misranking_probability(
        errors_a, errors_b, ERROR, n_runs, family="lognormal", n_resamples=R, rng=4
    )
    exact = misranking_exact(
        errors_a, errors_b, ERROR, n_runs, method="montecarlo", family="lognormal"
    )
    assert agrees(simulated.p_switch, exact.p_switch, simulated.simulation_se)


def test_exact_bootstrap_counts_ties_apart() -> None:
    exact = misranking_exact([0.91, 0.92, 0.93], [0.90, 0.91, 0.92], ACC, 1, method="bootstrap")
    assert exact.better_by_reference == "a"
    assert exact.p_switch == pytest.approx(1 / 9)
    assert exact.p_tie == pytest.approx(2 / 9)


def test_simulated_ties_agree_with_the_exact_ones() -> None:
    a, b = [0.91, 0.92, 0.93, 0.93], [0.90, 0.91, 0.92, 0.92]
    simulated = misranking_probability(a, b, ACC, 2, method="bootstrap", n_resamples=R, rng=5)
    exact = misranking_exact(a, b, ACC, 2, method="bootstrap")
    assert agrees(simulated.p_switch, exact.p_switch, simulated.simulation_se)
    tie_se = math.sqrt(exact.p_tie * (1 - exact.p_tie) / R)
    assert agrees(simulated.p_tie, exact.p_tie, tie_se)


def test_separated_runs_never_switch() -> None:
    assert misranking_exact([3.0, 4.0], [1.0, 2.0], SCORE, 3, method="bootstrap").p_switch == 0.0
    simulated = misranking_probability([3.0, 4.0], [1.0, 2.0], SCORE, 3, method="bootstrap", rng=0)
    assert simulated.p_switch == 0.0


def test_exact_value_does_not_depend_on_the_order_of_the_arguments() -> None:
    forward = misranking_exact(A, B, ACC, 3, method="bootstrap")
    backward = misranking_exact(B, A, ACC, 3, method="bootstrap")
    assert forward.p_switch == pytest.approx(backward.p_switch)
    assert (forward.better_by_reference, backward.better_by_reference) == ("a", "b")


def test_orientation_is_a_mirror() -> None:
    higher = misranking_probability(A, B, SCORE, 3, method="bootstrap", rng=7)
    lower = misranking_probability(
        -A, -B, Metric("x", higher_is_better=False), 3, method="bootstrap", rng=7
    )
    assert (higher.p_switch, higher.p_tie) == (lower.p_switch, lower.p_tie)


def test_same_seed_gives_the_same_result() -> None:
    first = misranking_probability(A, B, ACC, 3, rng=11)
    second = misranking_probability(A, B, ACC, 3, rng=np.random.default_rng(11))
    assert first == second


def test_two_groups_give_the_same_as_a_pair() -> None:
    pair = misranking_probability(A, B, ACC, 3, statistic="mean", rng=13)
    groups = ranking_stability({"a": A, "b": B}, ACC, 3, statistic="mean", rng=13)
    assert (pair.p_switch, pair.p_tie) == (groups.p_order_changed, groups.p_tie_only)


def test_ranking_stability_orders_best_first() -> None:
    runs = {"low": A - 0.5, "high": A + 0.5, "mid": A}
    result = ranking_stability(runs, SCORE, 2, statistic="mean", method="bootstrap", rng=0)
    assert result.reference_order == ("high", "mid", "low")
    assert result.p_order_changed == 0.0


def test_reference_can_differ_from_the_statistic() -> None:
    a, b = [0.5, 0.6, 0.7], [0.3, 0.4, 0.8]
    by_mean = misranking_probability(a, b, ACC, 2, statistic="mean", method="bootstrap", rng=0)
    by_best = misranking_probability(
        a, b, ACC, 2, statistic="mean", method="bootstrap", reference="best", rng=0
    )
    assert (by_mean.better_by_reference, by_best.better_by_reference) == ("a", "b")
    assert by_mean.p_tie == by_best.p_tie
    assert by_mean.p_switch + by_best.p_switch + by_mean.p_tie == pytest.approx(1.0)


def test_a_tie_in_the_reference_order_is_an_error() -> None:
    with pytest.raises(ValueError, match="reference order by 'mean' has a tie"):
        misranking_probability([0.5, 0.6], [0.6, 0.5], ACC, 1, statistic="mean")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_runs": 0}, "n_runs must be at least 1"),
        ({"statistic": "median"}, "statistic must be one of"),
        ({"method": "jackknife"}, "method must be one of"),
        ({"family": "weibull"}, "family must be one of"),
        ({"reference": "median"}, "reference must be one of"),
        ({"ddof": -1}, "ddof must be zero or positive"),
        ({"n_resamples": 0}, "n_resamples must be at least 1"),
        ({"tie_tolerance": -1.0}, "tie_tolerance must be zero or positive"),
        ({"statistic": "quantile", "n_runs": 1}, "needs at least 2 runs"),
        ({"statistic": "quantile", "n_runs": 3, "ddof": 3}, "ddof must be below n_runs"),
    ],
)
def test_invalid_settings(options: dict[str, object], message: str) -> None:
    settings: dict[str, object] = {"n_runs": 3, **options}
    with pytest.raises(ValueError, match=message):
        misranking_probability(A, B, ACC, **settings)  # type: ignore[arg-type]


def test_at_least_two_groups() -> None:
    with pytest.raises(ValueError, match="at least two conditions"):
        ranking_stability({"a": A}, ACC, 3)


def test_runs_outside_the_bounds_name_the_group() -> None:
    with pytest.raises(ValueError, match=r"groups\['b'\] has values above"):
        ranking_stability({"a": A, "b": B + 1.0}, ACC, 3)


def test_quantile_statistic_from_two_runs_warns() -> None:
    with pytest.warns(SmallSampleWarning, match="from 2 runs is unstable"):
        misranking_probability(A, B, ACC, 2, statistic="quantile", n_resamples=1000, rng=0)


def test_quantile_statistic_runs_with_both_methods() -> None:
    for method in ("montecarlo", "bootstrap"):
        result = misranking_probability(
            A, B, ACC, 5, statistic="quantile", method=method, n_resamples=2000, rng=0
        )
        assert result.q == 0.9
        assert 0.0 <= result.p_switch <= 1.0


def test_lognormal_draws_need_positive_runs() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        misranking_probability([0.0, 0.1, 0.2], [0.3, 0.4, 0.5], ERROR, 2, family="lognormal")


def test_a_monte_carlo_fit_needs_more_runs_than_ddof() -> None:
    with pytest.raises(ValueError, match="needs more than ddof"):
        misranking_probability([0.5], [0.7, 0.8], ACC, 2)


@pytest.mark.parametrize(
    "options",
    [
        {"statistic": "quantile", "n_runs": 3},
        {"statistic": "mean", "n_runs": 3, "method": "bootstrap"},
        {"statistic": "mean", "n_runs": 3, "method": "montecarlo", "family": "lognormal"},
    ],
)
def test_no_exact_form(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="no exact form"):
        misranking_exact(A, B, ACC, **options)  # type: ignore[arg-type]


def test_exact_best_of_n_with_a_constant_condition_is_its_point_mass() -> None:
    worse = np.array([0.4, 0.45, 0.42])
    result = misranking_exact([0.5, 0.5, 0.5], worse, ACC, 3, method="montecarlo")
    z = (0.5 - worse.mean()) / worse.std(ddof=1)
    assert result.p_switch == pytest.approx(1.0 - float(stats.norm.cdf(z)) ** 3, rel=1e-6)
    assert result.p_tie == 0.0


def test_small_blocks_give_valid_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defaults, "CHUNK_DRAWS", 7)
    result = misranking_probability(A, B, ACC, 3, n_resamples=1001, rng=0)
    assert result.n_resamples == 1001
    assert 0.0 <= result.p_switch + result.p_tie <= 1.0


def test_simulation_se_is_the_binomial_error() -> None:
    result = misranking_probability(A, B, ACC, 3, n_resamples=10_000, rng=0)
    p = result.p_switch
    assert result.simulation_se == pytest.approx(math.sqrt(p * (1 - p) / 10_000))


def test_results_are_json_serializable() -> None:
    pair = misranking_probability(A, B, ACC, 3, rng=0).to_dict()
    groups = ranking_stability({"a": A, "b": B, "c": A + 0.05}, ACC, 3, rng=0).to_dict()
    exact = misranking_exact(A, B, ACC, 3, method="bootstrap").to_dict()
    for data in (pair, groups, exact):
        assert json.loads(json.dumps(data)) == data
    assert groups["reference_order"] == ["c", "a", "b"]
    assert exact["n_resamples"] is None


def test_exact_normal_mean_without_spread() -> None:
    exact = misranking_exact(
        [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], ACC, 3, statistic="mean", method="montecarlo"
    )
    assert exact.p_switch == 0.0


def test_exact_lognormal_needs_positive_runs() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        misranking_exact(
            [0.0, 0.1, 0.2], [0.3, 0.4, 0.5], ERROR, 2, method="montecarlo", family="lognormal"
        )


# Cross-check with an earlier, independent implementation, computed on 15 Nov 2026 with the same
# synthetic items and seed: single_run_rank_changes and rank_changes gave identical values.
def _items() -> list[object]:
    generator = np.random.default_rng(5)
    items: list[object] = [
        generator.normal(m, 0.02, 5).clip(0, 1) for m in (0.70, 0.71, 0.72, 0.69, 0.75)
    ]
    items[2] = [
        generator.normal(0.72, 0.02, 5).clip(0, 1),
        generator.normal(0.715, 0.02, 5).clip(0, 1),
    ]
    return items


REFERENCE_RANK_CHANGES: list[tuple[Method, tuple[float, ...]]] = [
    ("bootstrap", (1.9458, 1.17325, 0.7653499999999999, 0.8878)),
    ("montecarlo", (2.0185, 1.26385, 0.74723, 0.88115)),
]


@pytest.mark.parametrize(("method", "expected"), REFERENCE_RANK_CHANGES)
def test_single_run_rank_changes_match_the_reference(
    method: Method, expected: tuple[float, ...]
) -> None:
    result = single_run_rank_changes(
        _items(),
        ACC,
        [4, 3, 2, 5, 1],
        method=method,
        rng=9,
        n_resamples=20000,
    )
    computed = (
        result.mean_n_changed,
        result.mean_n_discordant,
        result.mean_kendall_tau,
        result.p_leader_same,
    )
    assert computed == pytest.approx(expected, abs=1e-12)
    assert sum(result.discordant_distribution) == pytest.approx(1.0)


def test_rank_changes_match_the_reference() -> None:
    result = rank_changes([4, 3, 2, 5, 1], [4, 2, 3, 5, 1])
    assert (result.n_changed, result.n_discordant, result.leader_same) == (2, 1, True)
    assert (result.mean_abs_shift, result.max_abs_shift) == (0.4, 1.0)
    assert result.kendall_tau == pytest.approx(0.8)


def test_rank_scores_follow_the_orientation_and_share_ties() -> None:
    assert rank_scores([0.7, 0.9, 0.7, 0.5], ACC).tolist() == [2, 1, 2, 4]
    assert rank_scores([0.7, 0.9, 0.7, 0.5], ERROR).tolist() == [2, 4, 2, 1]
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        rank_scores([], ACC)


def test_rank_changes_check_their_input() -> None:
    with pytest.raises(ValueError, match="same items, at least 2"):
        rank_changes([1, 2], [1, 2, 3])


def test_single_run_rank_changes_check_their_input() -> None:
    with pytest.raises(ValueError, match="one rank per item"):
        single_run_rank_changes([A, B], ACC, [1, 2, 3])
    with pytest.raises(ValueError, match="method must be one of"):
        single_run_rank_changes([A, B], ACC, [1, 2], method="jackknife")  # type: ignore[arg-type]


def test_rank_agreement_between_metrics_with_opposite_orientations() -> None:
    map50 = [0.70, 0.75, 0.72, 0.68]
    lamr = [0.30, 0.25, 0.31, 0.35]
    result = rank_agreement(map50, ACC, lamr, ERROR, names=["a", "b", "c", "d"])
    assert result.discordant == (("a", "c"),)
    assert result.kendall_tau == pytest.approx(
        stats.kendalltau([3, 1, 2, 4], [2, 1, 3, 4]).statistic
    )
    with pytest.raises(ValueError, match="one name per item"):
        rank_agreement(map50, ACC, lamr, ERROR, names=["a"])
    with pytest.raises(ValueError, match="same items, at least 2"):
        rank_agreement(map50, ACC, lamr[:2], ERROR)


def test_win_matrix_is_complementary_without_ties() -> None:
    result = win_matrix({"a": A, "b": A[::-1] + 0.001, "c": A + 100.0}, SCORE)
    shares = result.shares
    assert shares[0][0] is None
    a_over_b, b_over_a = shares[0][1], shares[1][0]
    assert a_over_b is not None
    assert b_over_a is not None
    assert a_over_b + b_over_a == pytest.approx(1.0)
    assert (shares[2][0], shares[2][1]) == (1.0, 1.0)
    with pytest.raises(ValueError, match="same number of seeds"):
        win_matrix({"a": A, "b": B[:10]}, SCORE)


def test_misranking_uncertainty_agrees_with_the_reference() -> None:
    generator = np.random.default_rng(5)
    for _ in range(5):
        generator.normal(0.7, 0.02, 5)
    generator.normal(0.72, 0.02, 5)
    generator.normal(0.715, 0.02, 5)
    a, b = generator.normal(0.70, 0.02, 30), generator.normal(0.69, 0.025, 30)
    cases: list[tuple[Method, float]] = [
        ("bootstrap", 0.06552152756957953),
        ("montecarlo", 0.06305185035207081),
    ]
    for method, reference_sd in cases:
        result = misranking_uncertainty(
            a, b, ACC, 1, method=method, reference="best", n_outer=4000, rng=3
        )
        assert result.sd == pytest.approx(reference_sd, rel=0.05)
        assert result.ci[0] < result.p_switch < result.ci[1]


def test_misranking_uncertainty_without_overlap_gives_the_rule_of_three() -> None:
    # No resampled run of the worse condition beats one of the better: the estimate is 0 and the
    # bound for zero events in n runs is 3/n, with n the smaller number of runs (Hanley and
    # Lippman-Hand 1983). It bounds a probability, so it is never above 1.
    result = misranking_uncertainty(
        [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        SCORE,
        1,
        method="bootstrap",
        rng=0,
        n_outer=50,
    )
    assert (result.p_switch, result.rule_of_three) == (0.0, 3.0 / 5.0)
    two_runs = misranking_uncertainty(
        [3.0, 4.0, 5.0], [1.0, 2.0], SCORE, 1, method="bootstrap", rng=0, n_outer=50
    )
    assert (two_runs.p_switch, two_runs.rule_of_three) == (0.0, 1.0)


def test_misranking_uncertainty_checks_its_input() -> None:
    with pytest.raises(ValueError, match="no exact form"):
        misranking_uncertainty(A, B, ACC, 3, statistic="quantile")
    with pytest.raises(ValueError, match="need n_outer >= 2"):
        misranking_uncertainty(A, B, ACC, 1, n_outer=1)


class _Serializable(Protocol):
    def to_dict(self) -> dict[str, object]: ...


def test_new_results_are_json_serializable() -> None:
    results: list[_Serializable] = [
        misranking_uncertainty(A, B, ACC, 1, method="bootstrap", n_outer=20, rng=0),
        rank_changes([1, 2, 3], [2, 1, 3]),
        single_run_rank_changes([A, B, A + 0.01], ACC, [3, 2, 1], n_resamples=100, rng=0),
        rank_agreement([1.0, 2.0, 3.0], SCORE, [3.0, 1.0, 2.0], SCORE),
        win_matrix({"a": A, "b": A + 0.01}, SCORE),
    ]
    for result in results:
        data = result.to_dict()
        assert json.loads(json.dumps(data)) == data

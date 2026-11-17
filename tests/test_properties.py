"""Property-based tests: invariants that every input must keep, checked on generated samples.

The properties are the symmetries and bounds that the definitions imply: reversing the orientation of
a metric and negating its values changes nothing, a shift or a positive scale changes nothing that
does not depend on location or units, probabilities stay in [0, 1], adjusted p-values never fall
below the raw ones, and the order in which two conditions are passed does not matter.
"""

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.typing import NDArray

from tetera import ablation, compare, components, describe, planning, ranking
from tetera.metric import Metric

HIGHER = Metric("score", higher_is_better=True)
LOWER = Metric("error", higher_is_better=False)
FAST = settings(max_examples=40, deadline=None)

values = st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False)


def runs(min_size: int = 4, max_size: int = 30) -> st.SearchStrategy[NDArray[np.float64]]:
    """Samples of runs with some spread, so that variances are positive."""
    return arrays(np.float64, st.integers(min_size, max_size), elements=values).filter(
        lambda a: float(np.std(a)) > 1e-3 * (1.0 + float(np.max(np.abs(a))))
    )


@FAST
@given(runs(), runs(), st.integers(1, 6))
def test_misranking_is_unchanged_by_negating_and_reversing_the_metric(
    a: NDArray[np.float64], b: NDArray[np.float64], n_runs: int
) -> None:
    assume(abs(float(np.mean(a) - np.mean(b))) > 1e-6)
    higher = ranking.misranking_exact(a, b, HIGHER, n_runs, statistic="mean", method="montecarlo")
    lower = ranking.misranking_exact(-a, -b, LOWER, n_runs, statistic="mean", method="montecarlo")
    assert higher.p_switch == pytest.approx(lower.p_switch, abs=1e-12)
    assert higher.better_by_reference == lower.better_by_reference
    assert 0.0 <= higher.p_switch <= 1.0


@FAST
@given(runs(min_size=2, max_size=6), runs(min_size=2, max_size=6), st.integers(1, 3))
def test_misranking_does_not_depend_on_the_order_of_the_conditions(
    a: NDArray[np.float64], b: NDArray[np.float64], n_runs: int
) -> None:
    assume(abs(float(np.max(a)) - float(np.max(b))) > 1e-6)
    forward = ranking.misranking_exact(a, b, HIGHER, n_runs, statistic="best", method="bootstrap")
    backward = ranking.misranking_exact(b, a, HIGHER, n_runs, statistic="best", method="bootstrap")
    assert forward.p_switch == pytest.approx(backward.p_switch, abs=1e-12)
    assert forward.p_tie == pytest.approx(backward.p_tie, abs=1e-12)
    assert forward.p_switch + forward.p_tie <= 1.0 + 1e-12


@FAST
@given(runs(), runs(), st.floats(-50, 50), st.floats(0.1, 10))
def test_comparison_is_invariant_to_shift_and_scale(
    a: NDArray[np.float64], b: NDArray[np.float64], shift: float, scale: float
) -> None:
    base = compare.compare(a, b, HIGHER)
    moved = compare.compare(scale * a + shift, scale * b + shift, HIGHER)
    assert moved.summary.p_value == pytest.approx(base.summary.p_value, rel=1e-6, abs=1e-12)
    assert moved.effect_size == pytest.approx(base.effect_size, rel=1e-6, abs=1e-9)
    assert moved.label == base.label


@FAST
@given(runs(), runs())
def test_comparison_favors_the_same_condition_after_reversing_the_metric(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> None:
    higher = compare.compare(a, b, HIGHER)
    lower = compare.compare(-a, -b, LOWER)
    assert higher.label == lower.label
    assert higher.favored == lower.favored
    assert higher.summary.p_value == pytest.approx(lower.summary.p_value, rel=1e-9, abs=1e-12)


@FAST
@given(runs(), st.floats(-50, 50))
def test_fitted_quantile_follows_a_shift_and_mirrors_under_negation(
    a: NDArray[np.float64], shift: float
) -> None:
    upper = describe.fitted_quantile(a, 0.9).value
    assert describe.fitted_quantile(a + shift, 0.9).value == pytest.approx(upper + shift, abs=1e-8)
    assert describe.fitted_quantile(-a, 0.1).value == pytest.approx(-upper, abs=1e-8)


@FAST
@given(runs(min_size=6, max_size=40), st.floats(-20, 20))
def test_hodges_lehmann_follows_a_shift_and_lies_in_its_interval(
    d: NDArray[np.float64], shift: float
) -> None:
    base = compare.hodges_lehmann(d)
    moved = compare.hodges_lehmann(d + shift)
    assert moved.estimate == pytest.approx(base.estimate + shift, abs=1e-8)
    assert base.ci[0] <= base.estimate <= base.ci[1]


@FAST
@given(runs(min_size=3, max_size=12))
def test_sign_flip_is_symmetric_and_a_probability(d: NDArray[np.float64]) -> None:
    forward = compare.sign_flip_test(d)
    assert 0.0 < forward.p_value <= 1.0
    assert compare.sign_flip_test(-d).p_value == pytest.approx(forward.p_value, abs=1e-12)


@FAST
@given(st.lists(st.floats(1e-6, 1.0), min_size=1, max_size=20))
def test_adjusted_p_values_never_fall_below_the_raw_ones(p_values: list[float]) -> None:
    holm = ablation.adjust_pvalues(p_values, method="holm")
    bonferroni = ablation.adjust_pvalues(p_values, method="bonferroni")
    bh = ablation.adjust_pvalues(p_values, method="bh")
    for raw, h, b, f in zip(p_values, holm.adjusted, bonferroni.adjusted, bh.adjusted, strict=True):
        assert raw - 1e-15 <= h <= b + 1e-15 <= 1.0 + 1e-15
        assert raw - 1e-15 <= f <= 1.0 + 1e-15


@FAST
@given(
    arrays(np.float64, (6, 5), elements=st.floats(-5, 5)),
    arrays(np.float64, (5,), elements=st.floats(-5, 5)),
)
def test_icc_ignores_a_shift_of_each_condition(
    matrix: NDArray[np.float64], shifts: NDArray[np.float64]
) -> None:
    assume(float(np.std(matrix - matrix.mean(axis=0) - matrix.mean(axis=1, keepdims=True))) > 1e-3)
    base = ablation.icc_3_1(matrix)
    moved = ablation.icc_3_1(matrix + shifts)
    assert moved.icc == pytest.approx(base.icc, abs=1e-8)
    assert base.ci[0] <= base.icc <= base.ci[1]


@FAST
@given(arrays(np.float64, (6, 7), elements=st.floats(-5, 5)))
def test_variance_components_are_non_negative_and_shares_add_up(grid: NDArray[np.float64]) -> None:
    assume(float(np.std(grid)) > 1e-3)
    result = components.seed_factorial(grid, n_resamples=0).components
    assert min(result.row, result.column, result.interaction) >= 0.0
    if result.total > 0:
        shares = result.row_share + result.column_share + result.interaction_share
        assert shares == pytest.approx(1.0, abs=1e-9)


@FAST
@given(st.floats(0.01, 0.99), st.integers(1, 50))
def test_runs_to_target_and_the_chance_of_at_least_one(p: float, n_runs: int) -> None:
    target = planning.runs_to_target(p)
    assert target.expected_runs_until_success == pytest.approx(1.0 / p)
    assert target.expected_failures_before_success == pytest.approx((1.0 - p) / p)
    first = planning.prob_at_least_one(p, n_runs)
    second = planning.prob_at_least_one(p, n_runs + 1)
    assert isinstance(first, float)
    assert isinstance(second, float)
    assert 0.0 < first <= second <= 1.0


@FAST
@given(st.floats(0.05, 3.0), st.integers(2, 60))
def test_power_grows_with_the_effect_and_with_the_runs(effect: float, n_runs: int) -> None:
    power = planning.two_sample_power(1.0, effect, n_runs)
    assert 0.0 < power < 1.0 + 1e-12
    assert planning.two_sample_power(1.0, effect * 1.2, n_runs) >= power - 1e-12
    assert planning.two_sample_power(1.0, effect, n_runs + 1) >= power - 1e-12

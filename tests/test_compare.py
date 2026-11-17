import json
import math
from typing import Protocol

import numpy as np
import pytest
from scipy import stats

from tetera import Metric
from tetera import compare as cmp
from tetera.exceptions import SmallSampleWarning

SCORE = Metric("score", higher_is_better=True)
ERROR = Metric("error", higher_is_better=False)
_GENERATOR = np.random.default_rng(7)
A = _GENERATOR.normal(10.0, 1.0, 12)
B = _GENERATOR.normal(9.0, 1.5, 15)
PAIRED_B = A - _GENERATOR.normal(0.6, 0.5, 12)


@pytest.mark.parametrize(("test", "equal_var"), [("welch", False), ("student", True)])
def test_unpaired_tests_match_scipy(test: str, equal_var: bool) -> None:
    ours = cmp.compare(A, B, SCORE, test=test)  # type: ignore[arg-type]
    theirs = stats.ttest_ind(A, B, equal_var=equal_var)
    interval = theirs.confidence_interval(0.95)
    assert ours.summary.t == pytest.approx(theirs.statistic)
    assert ours.summary.p_value == pytest.approx(theirs.pvalue)
    assert ours.summary.df == pytest.approx(theirs.df)
    assert ours.summary.ci == pytest.approx((interval.low, interval.high))


def test_paired_test_matches_scipy() -> None:
    ours = cmp.compare(A, PAIRED_B, SCORE, paired=True)
    theirs = stats.ttest_rel(A, PAIRED_B)
    assert ours.test == "paired_t"
    assert ours.summary.p_value == pytest.approx(theirs.pvalue)
    interval = theirs.confidence_interval(0.95)
    assert ours.summary.ci == pytest.approx((interval.low, interval.high))
    d = A - PAIRED_B
    assert ours.effect_size == pytest.approx(d.mean() / d.std(ddof=1))


def test_cohens_d_uses_the_pooled_sd() -> None:
    pooled = ((A.size - 1) * A.var(ddof=1) + (B.size - 1) * B.var(ddof=1)) / (A.size + B.size - 2)
    assert cmp.compare(A, B, SCORE).effect_size == pytest.approx(
        (A.mean() - B.mean()) / math.sqrt(pooled)
    )


def test_the_favored_condition_follows_the_orientation() -> None:
    higher = cmp.compare(A + 5, A, SCORE)
    lower = cmp.compare(A + 5, A, ERROR)
    assert (higher.label, higher.favored) == ("separated", "a")
    assert (lower.label, lower.favored) == ("separated", "b")


def test_overlapping_conditions_are_not_separated() -> None:
    result = cmp.compare(A, A + 0.01, SCORE)
    assert (result.label, result.favored) == ("not_separated", None)


def test_zero_spread_collapses_the_interval() -> None:
    result = cmp.compare([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], SCORE)
    assert result.summary.ci == (0.5, 0.5)
    assert (result.summary.p_value, result.label, result.effect_size) == (0.0, "separated", None)


def test_z_quantile_has_no_degrees_of_freedom() -> None:
    result = cmp.compare(A, PAIRED_B, SCORE, paired=True, distribution="z")
    half = result.summary.ci[1] - result.summary.estimate
    assert result.summary.df is None
    assert half == pytest.approx(stats.norm.ppf(0.975) * result.summary.se)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"test": "paired_t"}, "does not match paired=False"),
        ({"test": "welch", "paired": True}, "does not match paired=True"),
        ({"test": "kruskal"}, "test must be"),
        ({"alpha": 0.6}, "alpha must be strictly between 0 and 0.5"),
        ({"distribution": "chi2"}, "distribution must be"),
    ],
)
def test_invalid_comparisons(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cmp.compare(A, B, SCORE, **options)  # type: ignore[arg-type]


def test_paired_runs_need_the_same_length() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        cmp.compare(A, B, SCORE, paired=True)


def test_unpaired_runs_need_two_runs() -> None:
    with pytest.raises(ValueError, match="at least 2 runs per condition"):
        cmp.compare([1.0], B, SCORE)


def test_equivalence_is_the_tost_interval_inside_the_margin() -> None:
    for margin in (0.2, 0.5, 1.0, 2.0):
        result = cmp.equivalence(A, PAIRED_B, SCORE, margin=margin, paired=True)
        low, high = result.summary.ci_tost
        assert result.equivalent == (-margin < low and high < margin)
        assert result.equivalent == (result.p_tost < 0.05)


@pytest.mark.parametrize(
    ("estimate", "se", "expected"),
    [
        (3.0, 0.5, "superior"),
        (0.5, 0.15, "real_small"),
        (0.1, 0.2, "equivalent"),
        (0.1, 2.0, "inconclusive"),
        (-0.5, 0.15, "real_small_negative"),
        (-3.0, 0.5, "inferior"),
    ],
)
def test_readings(estimate: float, se: float, expected: str) -> None:
    summary = cmp.t_summary(estimate, se, 20)
    assert cmp.equivalence_from_summary(summary, SCORE, margin=1.0).reading == expected


def test_reading_follows_the_orientation() -> None:
    summary = cmp.t_summary(3.0, 0.5, 20)
    assert cmp.equivalence_from_summary(summary, ERROR, margin=1.0).reading == "inferior"


def test_equivalence_with_zero_spread() -> None:
    summary = cmp.t_summary(0.1, 0.0, 5)
    assert cmp.equivalence_from_summary(summary, SCORE, margin=1.0).p_tost == 0.0
    assert cmp.equivalence_from_summary(summary, SCORE, margin=0.05).p_tost == 1.0


def test_margin_must_be_positive() -> None:
    with pytest.raises(ValueError, match="margin must be positive"):
        cmp.equivalence(A, B, SCORE, margin=0.0)


def test_negative_standard_error_is_rejected() -> None:
    with pytest.raises(ValueError, match="se must be zero or positive"):
        cmp.t_summary(1.0, -0.1, 5)


def test_hodges_lehmann_is_the_median_of_walsh_averages() -> None:
    d = np.array([0.4, 1.2, 0.8, -0.1, 0.9, 1.5, 0.3, 0.7, 1.1])
    walsh = [(d[i] + d[j]) / 2 for i in range(d.size) for j in range(i, d.size)]
    result = cmp.hodges_lehmann(d)
    assert result.estimate == pytest.approx(np.median(walsh))
    # With 9 differences the exact interval is [W(6), W(40)], confidence 0.961.
    ordered = np.sort(walsh)
    assert result.ci == (ordered[5], ordered[-6])
    assert result.level == pytest.approx(0.9609375)


def test_hodges_lehmann_with_two_differences_is_the_widest_interval() -> None:
    with pytest.warns(SmallSampleWarning, match="cannot reach a confidence of 0.95"):
        result = cmp.hodges_lehmann([1.0, 3.0])
    assert result.ci == (1.0, 3.0)
    assert result.level == pytest.approx(0.5)


def test_hodges_lehmann_switches_to_the_normal_approximation() -> None:
    d = np.random.default_rng(3).normal(0.2, 1.0, 301)
    approximate = cmp.hodges_lehmann(d)
    exact = cmp.hodges_lehmann(d[:300])
    assert (approximate.method, exact.method) == ("normal", "exact")
    assert approximate.level == pytest.approx(0.95, abs=0.002)
    assert approximate.ci[0] < approximate.estimate < approximate.ci[1]


def test_hodges_lehmann_bootstrap_is_reproducible() -> None:
    first = cmp.hodges_lehmann(A - PAIRED_B, method="bootstrap", rng=1, n_resamples=500)
    second = cmp.hodges_lehmann(A - PAIRED_B, method="bootstrap", rng=1, n_resamples=500)
    assert first == second
    assert first.method == "bootstrap"


def test_hodges_lehmann_rejects_an_unknown_interval() -> None:
    with pytest.raises(ValueError, match="method must be"):
        cmp.hodges_lehmann(A, method="jackknife")  # type: ignore[arg-type]


def test_exact_sign_flip_matches_brute_force() -> None:
    d = np.random.default_rng(5).normal(0.3, 1.0, 8)
    count = 0
    for pattern in range(2**8):
        signs = np.array([1.0 if pattern >> i & 1 else -1.0 for i in range(8)])
        count += abs(float(signs @ d)) >= abs(float(d.sum())) - 1e-9
    result = cmp.sign_flip_test(d)
    assert result.exact
    assert result.p_value == pytest.approx(count / 2**8)


def test_sampled_sign_flip_stays_valid() -> None:
    result = cmp.sign_flip_test(np.ones(20), n_resamples=5000, rng=0)
    assert not result.exact
    assert 1 / 5001 <= result.p_value <= 3 / 5001


def test_seed_wins_follow_the_orientation_and_count_ties() -> None:
    a, b = [1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]
    higher = cmp.seed_wins(a, b, SCORE)
    lower = cmp.seed_wins(a, b, ERROR)
    assert (higher.wins_a, higher.wins_b, higher.ties, higher.share_a) == (2, 1, 1, 0.5)
    assert (lower.wins_a, lower.wins_b) == (1, 2)


def test_seed_wins_need_paired_runs() -> None:
    with pytest.raises(ValueError, match="same length"):
        cmp.seed_wins(A, B, SCORE)


# Cross-check with an earlier, independent implementation of these unit contrasts, computed on
# 15 Nov 2026 on the same synthetic data. The library gave identical results.
def _unit_matrix() -> np.ndarray:
    generator = np.random.default_rng(2026)
    matrix = generator.normal(1.0, 2.0, (9, 5)) + generator.normal(0, 1.0, (9, 1))
    matrix[2, 4] = matrix[5, 3] = np.nan
    return matrix


def test_unit_contrast_matches_an_earlier_implementation() -> None:
    top1 = Metric("top-1 (pp)", higher_is_better=True)
    result = cmp.unit_contrast(_unit_matrix())
    assert result.random.estimate == pytest.approx(2.3995557980443167, abs=1e-12)
    assert (result.random.df, result.fixed.df if result.fixed else None) == (8.0, 34.0)
    assert result.heterogeneity is not None
    assert result.heterogeneity.tau == pytest.approx(0.9741295397222434, abs=1e-12)
    readings = {
        m: cmp.equivalence_from_summary(result.random, top1, margin=m).reading for m in (5.35, 2.68)
    }
    assert readings == {5.35: "real_small", 2.68: "superior"}
    means = np.array(result.unit_means)
    hl = cmp.hodges_lehmann(means)
    assert hl.estimate == pytest.approx(2.354229427264456, abs=1e-12)
    assert hl.ci == pytest.approx((1.5183793773428502, 3.4008560269922308), abs=1e-12)
    assert cmp.sign_flip_test(means).p_value == pytest.approx(0.00390625)


def test_independent_heterogeneity_matches_an_earlier_implementation() -> None:
    generator = np.random.default_rng(2026)
    generator.normal(1.0, 2.0, (9, 5))
    generator.normal(0, 1.0, (9, 1))
    a, b = generator.normal(70, 2, (9, 5)), generator.normal(69, 2.5, (9, 5))
    assert cmp.heterogeneity_independent(a, b).tau == pytest.approx(1.1857875427632423, abs=1e-12)


def test_gain_against_seed_noise_matches_an_earlier_implementation() -> None:
    generator = np.random.default_rng(2026)
    for shape, (loc, scale) in (((9, 5), (1.0, 2.0)), ((9, 1), (0, 1.0)), ((9, 5), (70, 2))):
        generator.normal(loc, scale, shape)
    generator.normal(69, 2.5, (9, 5))
    baseline = generator.normal(75, 1.5, (9, 3))
    result = cmp.gain_vs_seed_noise(baseline, [0.5, 1.0, 2.68])
    assert result.n_pairs == 54
    assert result.two_sided == pytest.approx(
        (0.8148148148148148, 0.7037037037037037, 0.37037037037037035)
    )
    assert result.gains == (0.5, 1.0, 2.68)
    assert result.one_sided[2] == pytest.approx(0.18518518518518517)


def test_unit_contrast_without_enough_seeds_has_no_fixed_estimand() -> None:
    matrix = np.array([[1.0, np.nan], [2.0, 2.5], [np.nan, np.nan], [0.5, 1.5]])
    result = cmp.unit_contrast(matrix)
    assert result.n_units == 3
    assert result.seeds_per_unit == (1, 2, 2)
    assert (result.fixed, result.heterogeneity) == (None, None)
    assert json.loads(json.dumps(result.to_dict()))["fixed"] is None


def test_unit_contrast_needs_two_units() -> None:
    with pytest.raises(ValueError, match="at least 2 units"):
        cmp.unit_contrast([[1.0, 2.0], [np.nan, np.nan]])


@pytest.mark.parametrize(
    ("a", "b", "message"),
    [
        ([[1.0, np.nan], [2.0, 3.0]], [[1.0, 2.0], [2.0, 3.0]], "must be complete"),
        ([[1.0, 2.0]], [[1.0, 2.0]], "same units, at least 2"),
        ([[1.0], [2.0]], [[1.0], [2.0]], "at least 2 seeds"),
    ],
)
def test_independent_heterogeneity_checks_its_input(a: object, b: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cmp.heterogeneity_independent(a, b)


def test_gain_against_noise_on_one_dimensional_runs() -> None:
    baseline = np.array([70.0, 71.0, 73.0])
    result = cmp.gain_vs_seed_noise(baseline, [1.5])
    pairs = [baseline[i] - baseline[j] for i in range(3) for j in range(3) if i != j]
    assert result.two_sided[0] == pytest.approx(np.mean(np.abs(pairs) >= 1.5))
    expected = 2 * stats.norm.sf(1.5 / (math.sqrt(2) * baseline.std(ddof=1)))
    assert result.normal_two_sided[0] == pytest.approx(expected)


def test_gain_against_noise_needs_two_runs() -> None:
    with pytest.raises(ValueError, match="at least one unit with 2 runs"):
        cmp.gain_vs_seed_noise([[70.0, np.nan]], [1.0])


def test_mcnemar_is_the_exact_binomial_on_discordant_items() -> None:
    a = np.array([1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1])
    b = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1])
    result = cmp.paired_items(a, b)
    assert result.discordant == (5, 1)
    assert result.mcnemar_p == pytest.approx(stats.binomtest(5, 6, 0.5).pvalue)
    assert result.mean_difference == pytest.approx(4 / 12)


def test_paired_items_with_shares_have_no_mcnemar() -> None:
    result = cmp.paired_items([0.2, 0.8, 1.0], [0.1, 0.9, 0.5])
    assert (result.mcnemar_p, result.discordant) == (None, None)


def test_strata_weigh_each_stratum_equally() -> None:
    a, b = [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    result = cmp.paired_items(a, b, strata=["x", "x", "x", "y"])
    assert result.mean_difference == pytest.approx(0.5)
    assert result.sign_flip.exact


def test_paired_items_with_many_items_sample_the_signs() -> None:
    generator = np.random.default_rng(1)
    a, b = generator.integers(0, 2, 200), generator.integers(0, 2, 200)
    result = cmp.paired_items(a, b, n_resamples=2000, rng=0)
    assert not result.sign_flip.exact
    assert 0.0 < result.sign_flip.p_value <= 1.0


def test_no_discordant_items_give_p_one() -> None:
    assert cmp.paired_items([1, 0, 1], [1, 0, 1]).mcnemar_p == 1.0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"score_b": [1.0, 0.0]}, "one score per item each"),
        ({"strata": ["x", "y"]}, "one label per item"),
        ({"n_resamples": 0}, "n_resamples must be at least 1"),
    ],
)
def test_paired_items_check_their_input(options: dict[str, object], message: str) -> None:
    settings: dict[str, object] = {
        "score_a": [1.0, 0.0, 1.0],
        "score_b": [0.0, 0.0, 1.0],
        **options,
    }
    with pytest.raises(ValueError, match=message):
        cmp.paired_items(**settings)  # type: ignore[arg-type]


def test_chance_bound_is_a_binomial_quantile() -> None:
    assert cmp.chance_bound(320, 64) == pytest.approx(stats.binom.ppf(0.999, 320, 1 / 64) / 320)


@pytest.mark.parametrize(("n_items", "n_classes", "q"), [(0, 5, 0.9), (10, 1, 0.9), (10, 5, 1.0)])
def test_chance_bound_checks_its_input(n_items: int, n_classes: int, q: float) -> None:
    with pytest.raises(ValueError, match=r"need n_items|q must be"):
        cmp.chance_bound(n_items, n_classes, q=q)


class _Serializable(Protocol):
    def to_dict(self) -> dict[str, object]: ...


def test_results_are_json_serializable() -> None:
    results: list[_Serializable] = [
        cmp.compare(A, B, SCORE),
        cmp.equivalence(A, PAIRED_B, SCORE, margin=1.0, paired=True),
        cmp.hodges_lehmann(A - PAIRED_B),
        cmp.sign_flip_test(A - PAIRED_B),
        cmp.seed_wins(A, PAIRED_B, SCORE),
        cmp.unit_contrast(_unit_matrix()),
        cmp.gain_vs_seed_noise(A, [0.5]),
        cmp.paired_items([1, 0, 1], [0, 0, 1]),
    ]
    for result in results:
        data = result.to_dict()
        assert json.loads(json.dumps(data)) == data


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([1.0, 2.0, 3.0], "must be a \\(units, seeds\\) matrix"),
        ([[1.0, np.inf], [2.0, 3.0]], "infinite values"),
        ([[np.nan, np.nan], [np.nan, np.nan]], "has no runs"),
    ],
)
def test_unit_matrices_are_checked(matrix: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cmp.unit_contrast(matrix)

"""Regression tests for the errors that the audit before the first release found.

Each test reproduces one case that gave a wrong result, or failed, before its fix. The expected
values come from a computation that shares no code with the function under test: a numerical
integration, a simulation written here, a closed form or another library.
"""

import itertools
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from tetera import (
    ablation,
    checks,
    compare,
    components,
    describe,
    epochs,
    planning,
    ranking,
    report,
    reproducibility,
    seeding,
)
from tetera.compare import equivalence, gain_vs_seed_noise, sign_flip_test, t_summary
from tetera.families import Family
from tetera.metric import Metric
from tetera.ranking import Reference, Statistic
from tetera.report import Serializable

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
ERROR = Metric("error", higher_is_better=False, bounds=(0.0, None))

# --- planning: power of the t test with few degrees of freedom ---------------------------------


def _t_power_by_integration(noncentrality: float, df: int, alpha: float) -> float:
    """Two-sided t power, integrating the normal probability over the chi-square of the variance."""
    critical = float(stats.t.ppf(1 - alpha / 2, df))

    def rejected(level: float) -> float:
        scale = critical * math.sqrt(float(stats.chi2.ppf(level, df)) / df)
        return float(stats.norm.sf(scale - noncentrality) + stats.norm.cdf(-scale - noncentrality))

    value, _ = integrate.quad(rejected, 0.0, 1.0, limit=400)
    return float(value)


@pytest.mark.parametrize(
    ("delta", "n_runs", "alpha"),
    [(8.0, 2, 0.01), (8.25, 2, 0.05), (12.0, 2, 0.01), (6.0, 3, 0.001), (3.0, 4, 0.01)],
)
def test_t_power_with_few_runs_matches_the_integration(
    delta: float, n_runs: int, alpha: float
) -> None:
    """The far tail of the noncentral t is not computable there; the power must not depend on it."""
    expected = _t_power_by_integration(delta / math.sqrt(2.0 / n_runs), 2 * n_runs - 2, alpha)
    assert planning.two_sample_power(1.0, delta, n_runs, alpha=alpha) == pytest.approx(
        expected, abs=2e-3
    )


def test_unit_power_with_two_units_matches_the_integration() -> None:
    # Two units, one seed each, no within-unit noise: SE = tau / sqrt(2) = 1, one degree of freedom.
    power = planning.unit_power(delta=8.0, tau=math.sqrt(2.0), sigma_w=0.0, n_seeds=1, n_units=2)
    assert power == pytest.approx(_t_power_by_integration(8.0, 1, 0.05), abs=2e-3)
    assert power > 0.4


@pytest.mark.parametrize("alpha", [0.05, 0.01, 0.001])
@pytest.mark.parametrize("n_runs", [2, 3, 4])
def test_t_power_grows_with_the_difference(alpha: float, n_runs: int) -> None:
    deltas = np.linspace(0.5, 40.0, 80)
    powers = [planning.two_sample_power(1.0, float(d), n_runs, alpha=alpha) for d in deltas]
    assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in powers)
    assert np.all(np.diff(powers) >= -1e-12)


@pytest.mark.parametrize(
    ("n_units", "alpha", "power"), [(2, 0.05, 0.8), (2, 0.05, 0.5), (2, 0.01, 0.9), (3, 0.001, 0.8)]
)
def test_unit_min_detectable_reaches_its_power(n_units: int, alpha: float, power: float) -> None:
    """Also beyond 100 standard errors, where the fixed search limit used to fail."""
    effect = planning.unit_min_detectable(1.0, n_units, alpha=alpha, power=power)
    assert _t_power_by_integration(effect, n_units - 1, alpha) == pytest.approx(power, abs=2e-3)


def test_min_detectable_difference_reaches_its_power_with_two_runs() -> None:
    delta = planning.min_detectable_difference(1.0, 2, method="t", alpha=0.01)
    assert _t_power_by_integration(delta, 2, 0.01) == pytest.approx(0.8, abs=2e-3)
    assert planning.min_detectable_eta2(1, 1, alpha=1e-4) < 1.0


@pytest.mark.parametrize(("delta", "power"), [(0.1, 0.06), (0.1, 0.1), (12.0, 0.8), (1.0, 0.8)])
def test_runs_for_difference_with_the_t_is_the_smallest_number(delta: float, power: float) -> None:
    result = planning.n_runs_for_difference(1.0, delta, alpha=0.01, power=power, method="t")
    noncentrality = delta / math.sqrt(2.0 / result.n_runs)
    assert _t_power_by_integration(noncentrality, 2 * result.n_runs - 2, 0.01) >= power - 2e-3
    if result.n_runs > 2:
        fewer = result.n_runs - 1
        below = _t_power_by_integration(delta / math.sqrt(2.0 / fewer), 2 * fewer - 2, 0.01)
        assert below < power


# --- planning: probability of showing equivalence over units -----------------------------------


def _equivalence_by_simulation(
    tau: float, sigma_w: float, n_seeds: int, n_units: int, margin: float, alpha: float
) -> float:
    """Share of simulated studies whose t interval over the unit means lies inside the margin."""
    generator = np.random.default_rng(2026)
    sd_unit = math.sqrt(tau**2 + sigma_w**2 / n_seeds)
    means = generator.normal(0.0, sd_unit, (200_000, n_units))
    centre = means.mean(axis=1)
    half = stats.t.ppf(1 - alpha, n_units - 1) * means.std(axis=1, ddof=1) / math.sqrt(n_units)
    return float(np.mean((centre - half > -margin) & (centre + half < margin)))


@pytest.mark.parametrize(
    ("tau", "sigma_w", "n_seeds", "n_units", "margin"),
    [
        (0.0, 1.0, 1, 10, 100.0),  # a margin far beyond the standard error: certain
        (0.0, 0.0003, 5, 12, 0.01),
        (0.0, 1.0, 1, 10, 1.0),
        (0.5, 1.0, 3, 8, 0.9),  # heterogeneity between units enters the variance
        (1.2, 0.4, 2, 5, 2.5),
    ],
)
def test_unit_equivalence_probability_matches_a_simulated_study(
    tau: float, sigma_w: float, n_seeds: int, n_units: int, margin: float
) -> None:
    expected = _equivalence_by_simulation(tau, sigma_w, n_seeds, n_units, margin, 0.05)
    analytical = planning.unit_equivalence_probability(
        tau=tau, sigma_w=sigma_w, n_seeds=n_seeds, n_units=n_units, margin=margin
    )
    simulated = planning.unit_equivalence_probability(
        tau=tau,
        sigma_w=sigma_w,
        n_seeds=n_seeds,
        n_units=n_units,
        margin=margin,
        method="montecarlo",
        rng=0,
    )
    assert 0.0 <= analytical <= 1.0
    assert analytical == pytest.approx(expected, abs=0.005)
    assert simulated == pytest.approx(expected, abs=0.006)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: planning.min_detectable_difference(1.0, 5, alpha=0.0), "alpha"),
        (lambda: planning.n_runs_for_difference(1.0, 1.0, alpha=-0.1), "alpha"),
        (lambda: planning.contrast_power(1.0, 8, 0.4, alpha=1.2), "alpha"),
        (lambda: planning.contrast_power(math.nan, 8, 0.4), "effect"),
        (lambda: planning.two_sample_power(1.0, math.nan, 5), "delta"),
        (
            lambda: planning.unit_equivalence_probability(
                tau=0.0, sigma_w=1.0, n_seeds=1, n_units=5, margin=1.0, alpha=0.5
            ),
            "alpha",
        ),
        (
            lambda: planning.unit_equivalence_probability(
                tau=0.0,
                sigma_w=1.0,
                n_seeds=1,
                n_units=5,
                margin=1.0,
                method="montecarlo",
                n_resamples=0,
            ),
            "n_resamples",
        ),
    ],
)
def test_planning_rejects_levels_and_effects_that_are_not_valid(call: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


# --- ranking: exact forms and their inputs --------------------------------------------------------


def _best_of_n_by_simulation(
    better: list[float], worse: list[float], metric: Metric, n_runs: int, *, log: bool = False
) -> float:
    """Share of simulated studies in which the best run of ``worse`` beats the best of ``better``."""
    generator = np.random.default_rng(11)

    def best(values: list[float]) -> np.ndarray:
        data = np.log(values) if log else np.asarray(values)
        draws = generator.normal(data.mean(), data.std(ddof=1), (400_000, n_runs))
        return draws.max(axis=1) if metric.higher_is_better else draws.min(axis=1)

    best_better, best_worse = best(better), best(worse)
    wins = best_worse > best_better if metric.higher_is_better else best_worse < best_better
    return float(np.mean(wins))


@pytest.mark.parametrize(
    ("better", "worse", "metric", "family"),
    [
        # The worse condition is 100 and 10,000 times narrower: its density is a spike that an
        # integral over the range of the wider one used to miss, returning zero.
        ([0.95, 0.99, 0.98], [0.9712, 0.9713, 0.9712], ACC, "normal"),
        ([0.95, 0.99, 0.98], [0.971200, 0.971202, 0.971201], ACC, "normal"),
        # The better condition is the narrow one: a step inside the density of the worse.
        ([0.9812, 0.9813, 0.9812], [0.95, 0.99, 0.97], ACC, "normal"),
        ([0.91, 0.93, 0.95, 0.92], [0.90, 0.92, 0.94, 0.915], ACC, "normal"),
        ([1.10, 1.30, 1.20, 1.25], [1.262, 1.263, 1.2625, 1.2628], ERROR, "lognormal"),
    ],
)
@pytest.mark.parametrize("n_runs", [2, 5])
def test_exact_best_of_n_matches_a_simulation_whatever_the_spreads(
    better: list[float], worse: list[float], metric: Metric, family: Family, n_runs: int
) -> None:
    exact = ranking.misranking_exact(
        better, worse, metric, n_runs, statistic="best", family=family, reference="mean"
    )
    assert exact.better_by_reference == "a"
    expected = _best_of_n_by_simulation(better, worse, metric, n_runs, log=family == "lognormal")
    tolerance = 4.0 * math.sqrt(max(expected * (1.0 - expected), 1e-4) / 400_000)
    assert exact.p_switch == pytest.approx(expected, abs=tolerance)


def test_misranking_uncertainty_reports_the_corrected_exact_value() -> None:
    result = ranking.misranking_uncertainty(
        [0.95, 0.99, 0.98], [0.9712, 0.9713, 0.9712], ACC, 2, reference="mean", n_outer=20, rng=0
    )
    assert result.p_switch == pytest.approx(0.212, abs=0.004)


@pytest.mark.parametrize("statistic", ["mean", "best"])
def test_exact_forms_reject_a_condition_with_no_more_runs_than_ddof(statistic: Statistic) -> None:
    """The simulation raises for the same input; the exact forms used to return NaN."""
    with pytest.raises(ValueError, match="more than ddof = 1 runs"):
        ranking.misranking_exact([0.9], [0.8, 0.85], ACC, 2, statistic=statistic)
    with pytest.raises(ValueError, match="more than ddof = 1 runs"):
        ranking.misranking_uncertainty([0.9], [0.8, 0.85], ACC, 2, statistic=statistic, n_outer=5)
    with pytest.raises(ValueError, match="more than ddof = 1 runs"):
        ranking.misranking_probability([0.9], [0.8, 0.85], ACC, 2, statistic=statistic, rng=0)


def test_single_run_rank_changes_validates_what_it_draws_from() -> None:
    groups = [[0.9], [0.8, 0.85]]
    with pytest.raises(ValueError, match="more than ddof = 1 runs"):
        ranking.single_run_rank_changes(groups, ACC, [1, 2], method="montecarlo", rng=0)
    # One run is enough to resample it: the ranking never changes.
    fixed = ranking.single_run_rank_changes(groups, ACC, [1, 2], method="bootstrap", rng=0)
    assert (fixed.mean_abs_shift, fixed.p_leader_same) == (0.0, 1.0)
    with pytest.raises(ValueError, match="n_resamples"):
        ranking.single_run_rank_changes([[0.9, 0.8], [0.7, 0.6]], ACC, [1, 2], n_resamples=0)
    with pytest.raises(ValueError, match="whole numbers"):
        ranking.single_run_rank_changes([[0.9, 0.8], [0.7, 0.6]], ACC, [1.5, 2.0])
    with pytest.raises(ValueError, match="has no runs"):
        ranking.single_run_rank_changes([[0.9, 0.8], []], ACC, [1, 2])


@pytest.mark.parametrize("reference", ["mean", "best", "statistic"])
def test_the_quantile_statistic_checks_the_family_for_every_reference(reference: Reference) -> None:
    """A zero cannot come from a lognormal: no reference order may let it through as NaN."""
    with pytest.raises(ValueError, match="strictly positive"):
        ranking.misranking_probability(
            [0.0, 0.5, 0.6, 0.55],
            [0.1, 0.2, 0.3, 0.25],
            ERROR,
            3,
            statistic="quantile",
            family="lognormal",
            method="bootstrap",
            reference=reference,
            rng=0,
        )


def test_misranking_of_the_fitted_p90_matches_a_simulation() -> None:
    """The quantile statistic of the normal family, with a simulation that shares no code."""
    # A steady condition and a spread one: their order by the P90 is not their order by the P10.
    a = np.array([0.921, 0.925, 0.929, 0.923, 0.927, 0.924, 0.926, 0.925])
    b = np.array([0.905, 0.935, 0.915, 0.930, 0.900, 0.940, 0.921, 0.914])
    z90 = float(stats.norm.ppf(0.9))
    generator = np.random.default_rng(3)

    def p90_of_five(values: np.ndarray) -> np.ndarray:
        draws = generator.normal(values.mean(), values.std(ddof=1), (300_000, 5))
        return np.clip(draws.mean(axis=1) + z90 * draws.std(axis=1, ddof=1), 0.0, 1.0)

    a_is_better = a.mean() + z90 * a.std(ddof=1) > b.mean() + z90 * b.std(ddof=1)
    p90_a, p90_b = p90_of_five(a), p90_of_five(b)
    expected = float(np.mean(p90_b > p90_a if a_is_better else p90_a > p90_b))
    result = ranking.misranking_probability(
        a, b, ACC, 5, statistic="quantile", n_resamples=300_000, rng=0
    )
    assert result.better_by_reference == ("a" if a_is_better else "b")
    assert result.q == 0.9
    tolerance = 4.0 * math.sqrt(expected * (1.0 - expected) * 2.0 / 300_000)
    assert result.p_switch == pytest.approx(expected, abs=tolerance)
    # The P10 of the same runs gives a clearly different probability, so the test tells them apart.
    p10 = ranking.misranking_probability(
        a, b, ACC, 5, statistic="quantile", q=0.1, n_resamples=300_000, rng=0
    )
    assert abs(p10.p_switch - result.p_switch) > 10.0 * tolerance


# --- ablation: designs that do not determine an effect, and results without residual --------------


def _crossed_design() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Four seeds, each run once in every cell of a 2 x 2 design, with a seed effect."""
    generator = np.random.default_rng(4)
    factor_a = np.tile(np.repeat(["a0", "a1"], 2), 4)
    factor_b = np.tile(["b0", "b1"], 8)
    seed = np.repeat([10, 11, 12, 13], 4)
    seed_effect = np.repeat([0.00, 0.03, -0.02, 0.05], 4)
    values = (
        0.80
        + 0.04 * (factor_a == "a1")
        + 0.01 * (factor_b == "b1")
        + seed_effect
        + generator.normal(0.0, 0.004, 16)
    )
    return values, factor_a, factor_b, seed


def test_two_way_anova_with_a_block_matches_the_orthogonal_decomposition() -> None:
    """In a complete design the sums of squares are those of the cell, level and block means."""
    y, a, b, seed = _crossed_design()
    grand = y.mean()

    def between(labels: np.ndarray) -> float:
        return float(
            sum(np.sum(labels == g) * (y[labels == g].mean() - grand) ** 2 for g in set(labels))
        )

    cells = np.array([f"{i}{j}" for i, j in zip(a, b, strict=True)])
    ss_a, ss_b, ss_block = between(a), between(b), between(seed)
    ss_ab = between(cells) - ss_a - ss_b
    ss_residual = float(np.sum((y - grand) ** 2)) - ss_a - ss_b - ss_ab - ss_block
    table = ablation.two_way_anova(y, a, b, block=seed)
    for name, expected, df in (
        ("A", ss_a, 1),
        ("B", ss_b, 1),
        ("A:B", ss_ab, 1),
        ("block", ss_block, 3),
    ):
        assert table.term(name).ss == pytest.approx(expected, rel=1e-9)
        assert table.term(name).df == df
    residual = table.term("residual")
    assert residual.ss == pytest.approx(ss_residual, rel=1e-9)
    assert residual.df == 9
    assert table.term("A").f == pytest.approx(ss_a / (ss_residual / 9), rel=1e-9)
    # Without the block its variance stays in the residual, which is what the block is for.
    plain = ablation.two_way_anova(y, a, b).term("residual")
    assert plain.ss == pytest.approx(ss_residual + ss_block, rel=1e-9)
    assert plain.df == 12


def test_two_way_anova_rejects_a_block_nested_in_a_factor() -> None:
    """Seeds used with one level only leave nothing to estimate that factor from."""
    y, a, b, _ = _crossed_design()
    nested = np.where(a == "a0", 0, 4) + np.tile([0, 0, 1, 1], 4)
    with pytest.raises(ValueError, match="confounded with a factor"):
        ablation.two_way_anova(y, a, b, block=nested)


def test_main_effects_anova_rejects_confounded_factors() -> None:
    values = [0.90, 0.91, 0.95, 0.96, 0.90, 0.92]
    first, second = [0, 0, 1, 1, 0, 0], ["x", "x", "y", "y", "x", "x"]
    with pytest.raises(ValueError, match="factors are confounded"):
        ablation.main_effects_anova(values, {"A": first, "B": second})


def test_simple_effects_use_the_pooled_residual_of_every_cell() -> None:
    """Standard error, interval and p-value against the residual of the four cells, by hand."""
    cells = {
        ("x", "p"): [0.900, 0.910, 0.905],
        ("y", "p"): [0.930, 0.950, 0.940],
        ("x", "q"): [0.800, 0.860, 0.830],  # a wider cell: it must enter every comparison
        ("y", "q"): [0.870, 0.880, 0.875],
    }
    values = [v for runs in cells.values() for v in runs]
    factor_a = [key[0] for key, runs in cells.items() for _ in runs]
    factor_b = [key[1] for key, runs in cells.items() for _ in runs]
    within = sum(float(np.sum((np.array(runs) - np.mean(runs)) ** 2)) for runs in cells.values())
    df = 12 - 4
    se = math.sqrt(within / df) * math.sqrt(1 / 3 + 1 / 3)
    half = float(stats.t.ppf(0.975, df)) * se
    result = ablation.simple_effects(values, factor_a, factor_b)
    by_level = {pair.first: pair for pair in result.pairs}
    for level, expected in (("x | p", 0.905 - 0.940), ("x | q", 0.830 - 0.875)):
        pair = by_level[level]
        assert pair.difference == pytest.approx(expected, abs=1e-12)
        assert pair.ci == pytest.approx((expected - half, expected + half), abs=1e-12)
        assert pair.p_value == pytest.approx(2 * stats.t.sf(abs(expected) / se, df), rel=1e-9)


def test_simple_effects_without_residual_do_not_call_a_zero_difference_significant() -> None:
    values = [0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.95, 0.95]
    result = ablation.simple_effects(values, list("xxyyxxyy"), ["p"] * 4 + ["q"] * 4)
    p_values = {pair.first: (pair.difference, pair.p_value) for pair in result.pairs}
    assert p_values["x | p"] == (0.0, 1.0)
    assert p_values["x | q"][1] == 0.0
    assert p_values["x | q"][0] == pytest.approx(-0.15)


@pytest.mark.parametrize("scale", [1.0, 1.1, 1e6])
def test_icc_of_identical_seeds_is_undefined_at_any_scale(scale: float) -> None:
    """Rounding leaves two residues there, and their ratio used to be returned as an ICC."""
    for columns in ([0.1, 0.3, 0.7], [0.1, 0.3, 0.7, 0.9]):
        matrix = np.array([columns] * 5) * scale
        with pytest.raises(ValueError, match="ICC is undefined"):
            ablation.icc_3_1(matrix)


def test_a_joint_claim_needs_both_tests_in_the_same_direction() -> None:
    up, down = t_summary(0.05, 0.01, 10), t_summary(-0.05, 0.01, 10)
    opposite = ablation.intersection_union(up, down)
    assert (opposite.claim, opposite.p_claim, opposite.significant) == ("none", 1.0, False)
    both = ablation.intersection_union(up, t_summary(0.03, 0.01, 10))
    assert (both.claim, both.significant) == ("positive", True)
    assert both.p_claim == both.p_value == pytest.approx(t_summary(0.03, 0.01, 10).p_value)
    against = ablation.intersection_union(up, t_summary(0.03, 0.01, 10), sign=-1)
    assert (against.claim, against.significant) == ("none", False)
    with pytest.raises(ValueError, match="sign must be"):
        ablation.intersection_union(up, down, sign=2)  # type: ignore[arg-type]


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.5, -1.0, math.nan])
def test_ablation_rejects_levels_outside_its_range(alpha: float) -> None:
    values, a, b = (
        [0.9, 0.8, 0.95, 0.85, 0.91, 0.81, 0.96, 0.86],
        list("xyxyxyxy"),
        list("ppqqppqq"),
    )
    with pytest.raises(ValueError, match="alpha"):
        ablation.simple_effects(values, a, b, alpha=alpha)
    with pytest.raises(ValueError, match="alpha"):
        ablation.icc_3_1([[1.0, 1.1], [2.0, 2.1], [3.0, 3.2]], alpha=alpha)
    with pytest.raises(ValueError, match="alpha"):
        ablation.adjust_pvalues([0.01, 0.04], alpha=alpha)


# --- runs, grids and units without spread ----------------------------------------------------------
#
# The standard deviation of equal values is a rounding residue (about 1e-16 for 0.1 or 0.7) and not
# exactly zero, so each of these cases used to pass a test of "SD == 0" and return garbage.

CONSTANTS = [0.1, 0.3, 0.7, 0.9137, 1.0]


@pytest.mark.parametrize("value", CONSTANTS)
@pytest.mark.parametrize("shape", [(2, 2), (2, 3), (3, 3), (10, 10)])
def test_a_constant_grid_has_no_components(value: float, shape: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="the grid has no spread"):
        components.two_way_components(np.full(shape, value))


def test_component_intervals_leave_out_every_constant_resample() -> None:
    """A resample of one row and one column twice is constant, whatever its rounding residue."""
    grid = [[0.912, 0.907, 0.915], [0.921, 0.903, 0.911]]
    result = components.two_way_components(grid, n_resamples=20_000, rng=0)
    assert result.ci is not None
    for low, high in result.ci.values():
        assert 0.0 <= low <= high <= 1.0
    # Both rows the same (1/2) and the three columns the same (3/27): 1/18 of the resamples.
    assert result.n_degenerate / 20_000 == pytest.approx(1 / 18, abs=4 * math.sqrt(1 / 18 / 20_000))


def test_an_additive_grid_has_no_interaction() -> None:
    grid = np.add.outer([0.10, 0.25, 0.40], [0.00, 0.03, 0.07, 0.20])
    result = components.two_way_components(grid)
    assert result.interaction == 0.0
    assert result.ss_shares[2] == 0.0
    assert sum(result.ss_shares) == pytest.approx(1.0)
    # Closed form of the additive grid: each component is the variance of its effects.
    assert result.row == pytest.approx(np.var([0.10, 0.25, 0.40], ddof=1))
    assert result.column == pytest.approx(np.var([0.00, 0.03, 0.07, 0.20], ddof=1))


@pytest.mark.parametrize("value", CONSTANTS)
def test_a_unit_without_spread_across_seeds_has_no_log_sd_ratio(value: float) -> None:
    generator = np.random.default_rng(0)
    a, b = generator.normal(0.8, 0.02, (5, 6)), generator.normal(0.8, 0.02, (5, 6))
    a[0] = value
    result = components.log_sd_ratio(a, b)
    assert result.summary is None
    assert result.problem is not None
    assert "SD is 0" in result.problem


@pytest.mark.parametrize("value", CONSTANTS)
def test_runs_without_spread_are_rejected_at_any_value(value: float) -> None:
    generator = np.random.default_rng(1)
    with pytest.raises(ValueError, match="runs have no spread"):
        components.seed_vs_test([value] * 3, generator.normal(0.0, 1.0, (3, 5)))
    per_item = np.full((7, 3), value)
    per_item[:, 1] = value / 2
    with pytest.raises(ValueError, match="no spread across seeds"):
        components.item_concentration(per_item)
    shift = reproducibility.machine_shift(
        np.full(6, value), generator.normal(value, 0.01, 6), Metric("x", higher_is_better=True)
    )
    assert math.isnan(shift.shift_in_seed_sd)
    (not_run,) = checks.check_runs_for_difference([value] * 6, [value] * 6, ACC)
    assert "repeat one value" in not_run.message


def test_item_concentration_needs_spread_in_the_aggregate() -> None:
    """Items that vary but cancel out leave an aggregate whose variance is only rounding."""
    with pytest.raises(ValueError, match="no spread across seeds"):
        components.item_concentration([[0.1, 0.2], [0.2, 0.1], [0.1, 0.2], [0.3, 0.0]])


def test_a_machine_without_spread_orders_no_pair_of_seeds() -> None:
    generator = np.random.default_rng(2)
    base = generator.normal(0.9, 0.01, 8)
    constant = np.full(8, 0.9)
    two = reproducibility.compare_machines({"m1": base, "m2": constant}, ACC, n_resamples=50, rng=0)
    assert math.isnan(two.spearman_median)
    assert math.isnan(two.inverted_share)
    # With a third machine that reverses the first, the only pair that orders seeds is inverted.
    three = reproducibility.compare_machines(
        {"m1": base, "m2": constant, "m3": 1.8 - base}, ACC, n_resamples=50, rng=0
    )
    assert (three.spearman_median, three.inverted_share) == (-1.0, 1.0)


def test_the_check_of_runs_for_a_difference_reports_the_observed_difference() -> None:
    a, b = [0.90, 0.92, 0.91, 0.93], [0.89, 0.93, 0.90, 0.92]
    (finding,) = checks.check_runs_for_difference(a, b, ACC)
    details = finding.details
    assert details["observed"] == pytest.approx(abs(np.mean(a) - np.mean(b)))
    assert details["n_runs"] == 4
    pooled = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    # The difference four runs resolve, from the t test and not from its normal approximation,
    # which with few runs gives a number below a difference that the test does not separate.
    assert details["resolvable"] == pytest.approx(
        planning.min_detectable_difference(pooled, 4, method="t")
    )
    resolvable, observed = details["resolvable"], details["observed"]
    assert isinstance(resolvable, float)
    assert isinstance(observed, float)
    assert resolvable > observed
    (single,) = checks.check_runs_for_difference([0.9], [0.8], ACC)
    assert (single.level, single.details) == ("information", {"not_run": True})


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: components.two_way_components([[1.0, 2.0], [3.0, 5.0]], n_resamples=-1),
            "n_resamples",
        ),
        (
            lambda: components.two_way_components(
                [[1.0, 2.0], [3.0, 5.0]], n_resamples=9, alpha=2.0
            ),
            "alpha",
        ),
        (
            lambda: components.factorial_screening(
                np.arange(16.0).reshape(4, 4) ** 2, 2, n_resamples=0
            ),
            "n_resamples",
        ),
        (
            lambda: components.factorial_screening(
                np.arange(16.0).reshape(4, 4) ** 2, 2, alpha=3.0
            ),
            "alpha",
        ),
        (
            lambda: reproducibility.compare_machines(
                {"m1": [0.1, 0.2, 0.3], "m2": [0.2, 0.1, 0.4]}, ACC, n_resamples=0
            ),
            "n_resamples",
        ),
    ],
)
def test_resampling_arguments_are_validated(call: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


# --- epochs: which epoch is read --------------------------------------------------------------------

LOSS = Metric("loss", higher_is_better=False, bounds=(0.0, None))


def _one_run() -> pd.DataFrame:
    """A run whose validation loss is lowest at epoch 3, where its test accuracy is 0.80."""
    curves: pd.DataFrame = pd.DataFrame(
        {
            "run_id": 1,
            "epoch": [1, 2, 3, 4, 5],
            "val_loss": [0.9, 0.5, 0.3, 0.4, 0.6],
            "test_acc": [0.50, 0.70, 0.80, 0.78, 0.75],
        }
    )
    return curves


def test_selection_gap_needs_the_orientation_of_the_column_that_selects() -> None:
    """Selecting on a loss with the orientation of the accuracy chose the worst epoch."""
    with pytest.raises(ValueError, match="needs select_metric"):
        epochs.selection_gap(_one_run(), "test_acc", ACC, select_on="val_loss", by=None)
    gap = epochs.selection_gap(
        _one_run(), "test_acc", ACC, select_on="val_loss", select_metric=LOSS, by=None
    ).iloc[0]
    assert gap["mean_selected"] == pytest.approx(0.80)
    assert gap["mean_last"] == pytest.approx(0.75)
    assert gap["mean_gap"] == pytest.approx(0.05)
    assert gap["mean_epochs_after"] == 2.0
    # Selecting on the value itself needs nothing else: its best epoch is also epoch 3.
    own = epochs.selection_gap(_one_run(), "test_acc", ACC, by=None).iloc[0]
    assert (own["mean_selected"], own["mean_epochs_after"]) == (pytest.approx(0.80), 2.0)


def test_read_epoch_keeps_its_own_columns_apart_from_those_of_the_curves() -> None:
    curves = pd.DataFrame(
        {
            "run_id": [1, 2, 2],
            "epoch": [1, 1, 2],
            "test_acc": [0.5, 0.6, 0.7],
            "train_loss": [0.8, 0.4, 0.3],
            "seed": [11, 12, 12],
        }
    )
    read = epochs.read_epoch(curves, "test_acc")
    assert read["value"].tolist() == [0.5, 0.7]
    # The seed is one value per run; the loss of a run of one epoch is not a per-run column.
    assert read["seed"].tolist() == [11, 12]
    assert "train_loss" not in read.columns
    clash = curves.assign(value=[0.8, 0.3, 0.3])
    with pytest.raises(ValueError, match="rename them"):
        epochs.read_epoch(clash, "test_acc")
    # A column named like that which varies within a run is a metric, and is left alone.
    varying = curves.assign(value=[0.8, 0.3, 0.2])
    assert epochs.read_epoch(varying, "test_acc")["value"].tolist() == [0.5, 0.7]
    with pytest.raises(ValueError, match="no runs"):
        epochs.read_epoch(curves.iloc[:0], "test_acc")


def test_a_run_repeated_in_one_list_per_metric_is_an_error() -> None:
    """Two lines with the same run used to be joined into one longer run."""
    lines = pd.DataFrame({"run_id": [1, 1], "seed": [11, 12], "acc": [[0.5, 0.6, 0.7], [0.8, 0.9]]})
    with pytest.raises(ValueError, match="a run repeats"):
        epochs.read_curves(lines)
    single = epochs.read_curves(lines.assign(run_id=[1, 2]))
    assert single.groupby("run_id")["epoch"].max().tolist() == [3, 2]


# --- describe: fit test of tied runs next to a bound ------------------------------------------------


@pytest.mark.parametrize("family", ["beta", "logit_normal", "lognormal_to_bound"])
def test_fit_test_of_tied_runs_keeps_them_inside_the_support(family: Family) -> None:
    """Runs on a grid of 0.03 with one at 0.99: half a step of noise would cross the bound at 1.

    A run pushed onto the bound was an outlier of about -37 on the fitted scale, which gave the
    smallest possible p-value or a failed fit in one seed out of five.
    """
    runs = [0.93, 0.93, 0.96, 0.96, 0.99, 0.90, 0.96, 0.93]
    smallest = 1.0 / (99 + 1)
    p_values = [
        describe.family_fit_test(runs, ACC, family, n_resamples=99, n_jitter=1, rng=seed).p_value
        for seed in range(12)
    ]
    assert all(p > smallest for p in p_values)
    result = describe.family_fit_test(runs, ACC, family, n_resamples=99, n_jitter=3, rng=0)
    assert (result.ties_broken, result.n_jitter) == (True, 3)


def test_fit_test_of_tied_runs_is_the_median_over_several_noise_draws() -> None:
    """One draw of the noise moved the p-value more than the runs did; the median does not."""
    runs = np.round(np.random.default_rng(0).normal(0.9, 0.02, 20), 2)
    single = [
        describe.family_fit_test(runs, ACC, "normal", n_jitter=1, rng=seed).p_value
        for seed in range(8)
    ]
    several = [
        describe.family_fit_test(runs, ACC, "normal", n_jitter=25, rng=seed).p_value
        for seed in range(8)
    ]
    assert np.ptp(several) < np.ptp(single) / 2
    assert min(single) <= np.median(several) <= max(single)
    # Without ties there is no noise, and the number of draws is not used.
    untied = describe.family_fit_test([0.81, 0.86, 0.9, 0.93, 0.95], ACC, "normal", rng=0)
    assert (untied.ties_broken, untied.n_jitter) == (False, 0)
    with pytest.raises(ValueError, match="n_jitter"):
        describe.family_fit_test(runs, ACC, "normal", n_jitter=0)


# --- plain values, and results at the bounds of the metric ------------------------------------------


def test_results_are_plain_values_also_with_numpy_arguments() -> None:
    """A sweep over ``numpy.arange`` passes NumPy integers, which JSON does not write."""
    bounded = Metric("accuracy", higher_is_better=True, bounds=(np.float64(0), np.float64(1)))
    assert bounded.bounds == (0.0, 1.0)
    assert all(type(bound) is float for bound in bounded.bounds)
    a, b = np.array([0.91, 0.92, 0.93, 0.94]), np.array([0.90, 0.91, 0.92, 0.95])
    quantile = describe.fitted_quantile([0.97, 0.99, 0.995, 0.999, 0.98], 0.99, metric=bounded)
    assert quantile.clipped is True
    results: list[Serializable] = [
        ranking.misranking_probability(
            a, b, bounded, np.int64(2), n_resamples=np.int64(200), rng=0
        ),
        quantile,
        describe.summarize(a, bounded),
        describe.sd_ci(np.std(a, ddof=1), 3),
        equivalence(a, b, bounded, margin=0.05, alpha=np.float64(0.05)),
        planning.power_by_simulation(a, b, 0.01, np.int64(3), n_resamples=200, rng=0),
        planning.runs_to_target(np.float32(0.25)),
    ]
    for result in results:
        data = result.to_dict()
        assert json.loads(json.dumps(data)).keys() == data.keys()
    misranking = results[0].to_dict()
    assert type(misranking["n_runs"]) is int
    assert type(misranking["n_resamples"]) is int
    with pytest.raises(ValueError, match="finite sd"):
        describe.sd_ci(math.nan, 4)


def test_the_analytical_interval_is_built_around_the_unclipped_quantile() -> None:
    runs = np.array([0.975, 0.985, 0.99, 0.995, 0.999, 0.97, 0.998, 0.9995])
    z = float(stats.norm.ppf(0.9))
    sd = float(runs.std(ddof=1))
    quantile = float(runs.mean()) + z * sd
    half = float(stats.norm.ppf(0.975)) * sd / math.sqrt(8) * math.sqrt(1 + z**2 / 2)
    assert quantile > 1.0 > quantile - half
    interval = describe.quantile_ci(runs, ACC, method="analytical")
    assert interval.estimate == 1.0
    assert interval.ci == pytest.approx((quantile - half, 1.0))
    # Without bounds nothing is clipped, and the same interval is centred on the quantile.
    free = describe.quantile_ci(runs, Metric("x", higher_is_better=True), method="analytical")
    assert free.ci == pytest.approx((quantile - half, quantile + half))


def test_the_fitted_best_of_n_stays_within_the_bounds() -> None:
    runs = [0.97, 0.98, 0.99, 0.995, 0.96]
    # The expected largest of 100 standard normal draws is 2.50759.
    unbounded = float(np.mean(runs) + 2.50759 * np.std(runs, ddof=1))
    free = Metric("x", higher_is_better=True)
    assert unbounded > 1.0
    assert planning.expected_best_of_n(runs, free, 100, method="fitted") == pytest.approx(
        unbounded, abs=1e-6
    )
    assert planning.expected_best_of_n(runs, ACC, 100, method="fitted") == 1.0
    errors = [1.0 - value for value in runs]
    assert planning.expected_best_of_n(errors, ERROR, 100, method="fitted") == 0.0


def test_power_by_simulation_settles_resamples_without_spread() -> None:
    """Runs that are all equal leave nothing to test: a shift is certain, and no shift is nothing."""
    constant = [0.5, 0.5, 0.5]
    result = planning.power_by_simulation(constant, constant, 0.1, 2, n_resamples=500, rng=0)
    assert (result.power, result.false_positive_rate) == (1.0, 0.0)
    # With two values many resamples repeat one of them; none may leak a warning or a NaN.
    mixed = planning.power_by_simulation(
        [0.90, 0.91, 0.90], [0.90, 0.91, 0.90], 0.01, 2, n_resamples=2000, rng=0
    )
    assert 0.0 <= mixed.false_positive_rate <= mixed.power <= 1.0
    with pytest.raises(ValueError, match="alpha"):
        planning.power_by_simulation(constant, constant, 0.1, 2, alpha=2.0)
    with pytest.raises(ValueError, match="delta must be finite"):
        planning.power_by_simulation(constant, constant, math.nan, 2)


# --- checks: a wrong input must not pass as a clean protocol ---------------------------------------


@pytest.mark.parametrize("data", ["test", "Test", "TEST", " test "])
def test_selection_on_the_test_set_is_an_error_however_it_is_written(data: str) -> None:
    (finding,) = checks.check_selection({"selection_data": data})
    assert (finding.check, finding.level) == ("selection", "error")


@pytest.mark.parametrize("data", ["test set", "tset", "", 5, True])
def test_an_unknown_selection_data_is_rejected(data: object) -> None:
    with pytest.raises(ValueError, match="selection_data must be one of"):
        checks.check_selection({"selection_data": data})
    assert checks.check_selection({"selection_data": "Validation"}) == []
    assert checks.check_selection({})[0].level == "warning"


def test_protocols_are_compared_by_value() -> None:
    same = [
        {"lr": 0.1, "batch": 100, "size": [32, 32], "aug": {"flip": True, "crop": 4}},
        {"lr": np.float64(0.1), "batch": 100.0, "size": (32, 32), "aug": {"crop": 4, "flip": True}},
        {
            "lr": 0.1,
            "batch": np.int64(100),
            "size": np.array([32, 32]),
            "aug": {"flip": True, "crop": 4},
        },
    ]
    assert checks.check_protocol_consistency(same, ["lr", "batch", "size", "aug"]) == []
    sets: list[dict[str, object]] = [
        {"ops": {"flip", "crop"}},
        {"ops": frozenset({"crop", "flip"})},
    ]
    assert checks.check_protocol_consistency(sets, ["ops"]) == []
    differing = [{"lr": 0.1, "batch": 100}, {"lr": 0.2, "batch": 100}]
    (finding,) = checks.check_protocol_consistency(differing, ["lr", "batch"])
    assert finding.level == "error"
    assert finding.details == {"differing": {"lr": ["0.1", "0.2"]}}
    # A key that no run records cannot be checked, and saying nothing would read as consistent.
    (absent,) = checks.check_protocol_consistency(differing, ["batch", "optimizer"])
    assert (absent.level, absent.details) == ("warning", {"absent": ["optimizer"]})
    with pytest.raises(TypeError, match="not one string"):
        checks.check_protocol_consistency(differing, "lr")
    with pytest.raises(TypeError, match="not one string"):
        checks.check_reporting("mean, sd, n")


def test_the_first_runs_rule_with_ties_and_with_too_few_runs() -> None:
    times = {"A": [1.0, 1.0, 1.0, 2.0], "B": [5.0, 3.0, 4.0]}
    # Three runs of A share the first time: any two of them are its first two runs.
    for kept in ([0, 1], [1, 2], [0, 2]):
        assert checks.check_selection_rule(times, {"A": kept, "B": [1, 2]}, 2) == []
    for kept in ([0, 3], [0, 0], [0], [0, 1, 2], [0, 9]):
        (finding,) = checks.check_selection_rule(times, {"A": kept, "B": [1, 2]}, 2)
        assert finding.details == {"conditions": ["A"]}
    # A condition with fewer runs than the number fixed does not keep it.
    (short,) = checks.check_selection_rule({"A": [1.0, 2.0]}, {"A": [0, 1]}, 5)
    assert short.details == {"conditions": ["A"]}
    with pytest.raises(ValueError, match="n_runs must be an integer of at least 1"):
        checks.check_selection_rule(times, {"A": [0, 1], "B": [1, 2]}, 0)
    with pytest.raises(ValueError, match="without timestamps"):
        checks.check_selection_rule(times, {"A": [0, 1], "B": [1, 2], "C": [0, 1]}, 2)


# --- report: tables as they are read ----------------------------------------------------------------


def test_the_best_value_in_bold_is_the_best_one_as_printed() -> None:
    """Two cells that print the same number are both the best, whatever their hidden digits."""
    frame = pd.DataFrame({"acc": [0.9004, 0.9001, 0.85], "err": [0.0996, 0.0999, 0.15]})
    latex = report.to_latex(frame, decimals=3, bold_best={"acc": ACC, "err": ERROR})
    assert latex.count(r"\textbf{0.900}") == 2
    assert latex.count(r"\textbf{0.100}") == 2
    assert r"\textbf{0.850}" not in latex
    # With one more decimal the two cells differ, and only one is the best.
    finer = report.to_latex(frame, decimals=4, bold_best={"acc": ACC})
    assert finer.count(r"\textbf") == 1
    assert r"\textbf{0.9004}" in finer


def test_only_intervals_are_split_into_their_limits() -> None:
    two = ablation.adjust_pvalues([0.01, 0.04])
    columns = report.table([two]).columns.tolist()
    assert "p_values" in columns
    assert "adjusted" in columns
    assert not [column for column in columns if column.endswith((".low", ".high"))]
    interval = describe.sd_ci(1.0, 4)
    assert {"ci.low", "ci.high"} <= set(report.table([interval]).columns)
    grid = np.add.outer([0.1, 0.4, 0.2], [0.0, 0.3, 0.1]) + np.diag([0.05, -0.02, 0.01])
    components_table = report.table([components.two_way_components(grid, n_resamples=50, rng=0)])
    assert {"ci.rows.low", "ci.rows.high", "ci.interaction.low"} <= set(components_table.columns)


def test_decimals_of_a_table_are_validated_and_zero_has_no_sign() -> None:
    frame = pd.DataFrame({"gain": [-0.0001, 0.25, -0.4]})
    assert report.to_text(frame, decimals=np.int64(1)).split() == [
        "gain",
        "0",
        "0.0",
        "1",
        "0.2",
        "2",
        "-0.4",
    ]
    assert "-0.000" not in report.to_latex(frame)
    assert r"0.2 \\" in report.to_latex(frame, decimals=np.int64(1))
    for bad in (1.5, -1, True, "2"):
        with pytest.raises(ValueError, match="decimals must be an integer"):
            report.to_latex(frame, decimals=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not have"):
        report.to_latex(frame, decimals={"loss": 2})
    with pytest.raises(ValueError, match="does not have"):
        report.to_latex(frame, bold_best={"loss": ACC})


# --- epochs: readers that read nothing, or read text where a number was logged -------------------


class _DivergedRun:
    """A stand-in for a W&B run whose loss stops being finite, which W&B writes as text."""

    id, name, config = "w1", "run", {"seed": 1}

    def scan_history(self, keys: list[str]) -> list[dict[str, object]]:
        values: dict[str, list[object]] = {"val_loss": [0.9, 0.5, "NaN", "Infinity"]}
        return [
            {"_step": step, keys[0]: value} for step, value in enumerate(values.get(keys[0], []))
        ]


class _DivergedApi:
    def runs(self, path: str, filters: dict[str, Any] | None = None) -> list[_DivergedRun]:
        assert (path, filters) == ("team/project", None)
        return [_DivergedRun()]


def test_values_that_are_not_finite_in_wandb_are_missing_values() -> None:
    curves = epochs.read_wandb("team/project", ["val_loss"], api=_DivergedApi())
    assert curves["val_loss"].dtype == float
    assert curves["val_loss"].isna().tolist() == [False, False, True, True]
    best = epochs.read_epoch(curves, "val_loss", rule="best", select_metric=LOSS)
    assert (best["epoch"].iloc[0], best["value"].iloc[0]) == (1, 0.5)
    # A metric that no run logged is a wrong name, not an empty curve.
    with pytest.raises(ValueError, match="logged \\['val_accuracy'\\]"):
        epochs.read_wandb("team/project", ["val_loss", "val_accuracy"], api=_DivergedApi())
    with pytest.raises(TypeError, match="metrics must be a collection"):
        epochs.read_wandb("team/project", "val_loss", api=_DivergedApi())


class _OneStepClient:
    """A stand-in for MlflowClient whose run logged its metric three times without a step."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = tracking_uri

    def get_experiment_by_name(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(experiment_id="1", name=name)

    def search_runs(self, ids: list[str], filter_string: str, page_token: str | None) -> Any:
        assert (ids, filter_string, page_token) == (["1"], "", None)
        run = SimpleNamespace(
            info=SimpleNamespace(run_id="r1", run_name="seed"), data=SimpleNamespace(params={})
        )
        return _Page([run])

    def get_metric_history(self, run_id: str, key: str) -> list[SimpleNamespace]:
        steps = {"val_acc": [0, 0, 0], "resumed": [0, 1, 1]}[key]
        return [
            SimpleNamespace(step=step, timestamp=1000 + i, value=0.5 + i / 10, run=run_id)
            for i, step in enumerate(steps)
        ]


class _Page(list[Any]):
    token = None


def test_an_mlflow_curve_logged_at_one_step_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("tracking")
    module.MlflowClient = _OneStepClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlflow.tracking", module)
    with pytest.raises(ValueError, match="3 values of 'val_acc' at one step"):
        epochs.read_mlflow("demo", ["val_acc"])
    # A step logged twice among others is a resumed run: the later value is kept.
    resumed = epochs.read_mlflow("demo", ["resumed"])
    assert resumed["epoch"].tolist() == [0, 1]
    assert resumed["resumed"].tolist() == pytest.approx([0.5, 0.7])
    with pytest.raises(TypeError, match="metrics must be a collection"):
        epochs.read_mlflow("demo", "val_acc")


def test_readers_reject_logs_without_epochs_and_runs_of_other_tasks(tmp_path: Path) -> None:
    empty = tmp_path / "run" / "log.csv"
    empty.parent.mkdir()
    empty.write_text("epoch,loss,val_accuracy\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no epoch was read"):
        epochs.read_keras_csv(empty)
    with pytest.raises(TypeError, match="paths must be a collection"):
        epochs.read_many(str(empty), epochs.read_keras_csv)
    segment = tmp_path / "segment"
    segment.mkdir()
    columns = [*epochs.ULTRALYTICS_BOX_METRICS, "metrics/mAP50-95(M)"]
    pd.DataFrame([[1, *[0.5] * 5], [2, *[0.6] * 5]], columns=["epoch", *columns]).to_csv(
        segment / "results.csv", index=False
    )
    with pytest.raises(ValueError, match="mask or pose"):
        epochs.read_ultralytics(segment, fitness_weights=epochs.ULTRALYTICS_FITNESS_V8_4)
    # Without the fitness the run reads as any other.
    assert epochs.read_ultralytics(segment)["epoch"].tolist() == [1, 2]


# --- results that must not depend on the units of the metric ---------------------------------------


@pytest.mark.parametrize("scale", [1e6, 1.0, 1e-6, 1e-9, 1e-12])
def test_the_sign_flip_test_does_not_depend_on_the_units(scale: float) -> None:
    """Five differences of one sign: only 2 of the 32 sign patterns are as extreme."""
    differences = np.array([0.4, 1.2, 0.8, 0.1, 0.9]) * scale
    assert sign_flip_test(differences).p_value == 2 / 32
    sampled = np.linspace(0.1, 2.0, 20) * scale
    assert sign_flip_test(sampled, n_resamples=2000, rng=0).p_value < 0.01


@pytest.mark.parametrize("scale", [1e3, 1.0, 1e-9])
def test_the_gain_against_seed_noise_does_not_depend_on_the_units(scale: float) -> None:
    """Runs 1, 2, 3, 4: of the 12 ordered pairs, 6 differ by 1 or more in one direction."""
    runs = np.array([1.0, 2.0, 3.0, 4.0]) * scale
    result = gain_vs_seed_noise(runs, [0.5 * scale, 1.5 * scale, 1.0 * scale])
    assert result.one_sided == pytest.approx((6 / 12, 3 / 12, 6 / 12))
    assert result.two_sided == pytest.approx((1.0, 6 / 12, 1.0))


def test_the_sequential_search_takes_its_tie_tolerance() -> None:
    cells = {
        ("a0", "b0"): [1.00e-8, 1.02e-8, 1.01e-8],
        ("a0", "b1"): [1.10e-8, 1.12e-8, 1.11e-8],
        ("a1", "b0"): [1.20e-8, 1.22e-8, 1.21e-8],
        ("a1", "b1"): [1.40e-8, 1.42e-8, 1.41e-8],
    }
    tiny = Metric("tiny", higher_is_better=False)
    # On this scale every cell is within the default tolerance of the best one.
    with pytest.raises(ValueError, match="target is tied"):
        ablation.sequential_ablation_risk(cells, tiny, n_resamples=200, rng=0)
    risk = ablation.sequential_ablation_risk(cells, tiny, n_resamples=200, tie_tolerance=0.0, rng=0)
    # The cells do not overlap, so every start reaches the best cell.
    assert all(p == 1.0 for p in risk.reach.values())
    assert risk.mean_reach == 1.0
    with pytest.raises(ValueError, match="tie_tolerance must be zero or positive"):
        ablation.sequential_ablation_risk(cells, tiny, tie_tolerance=-1.0)
    with pytest.raises(ValueError, match="ddof must be zero or positive"):
        ablation.sequential_ablation_risk(cells, tiny, ddof=-1, tie_tolerance=0.0)


def test_the_family_check_validates_its_degrees_of_freedom() -> None:
    runs = [0.90, 0.92, 0.91, 0.93, 0.89, 0.94]
    for ddof in (-1, 6, 7):
        with pytest.raises(ValueError, match="ddof must be between 0"):
            describe.family_check(runs, ACC, families=("normal",), ddof=ddof)
        with pytest.raises(ValueError, match="ddof must be between 0"):
            describe.family_discrimination(runs, ACC, ddof=ddof, n_resamples=10)
    # Five degrees of freedom fit the six runs, and leave none to the fits that leave one out.
    fit = describe.family_check(runs, ACC, families=("normal",), ddof=5).fits[0]
    assert fit.coverage is not None
    assert fit.coverage_loo is None
    with pytest.raises(ValueError, match="min_runs_loo must be at least 3"):
        describe.family_check(runs, ACC, min_runs_loo=1)


def test_a_declared_family_that_cannot_describe_the_runs_is_a_finding() -> None:
    """Negative values cannot come from a lognormal, and a beta needs both bounds."""
    free = Metric("x", higher_is_better=True)
    runs = np.random.default_rng(0).normal(0.0, 1.0, 12)
    for family in ("lognormal", "beta"):
        (finding,) = checks.check_family(runs, free, family=family, n_resamples=50, rng=0)
        assert (finding.check, finding.level) == ("family", "warning")
        assert "cannot describe the runs" in finding.message
        assert finding.details == {"unsupported": [""]}
    groups = {"low": [0.2, 0.3, 0.25, 0.28], "negative": [-0.1, 0.1, 0.0, 0.05]}
    findings = checks.check_family(groups, free, family="lognormal", n_resamples=50, rng=0)
    assert findings[0].details == {"unsupported": ["negative"]}


def test_the_same_estimator_for_every_family_leaves_the_gap_of_their_shapes() -> None:
    """With five runs most of the gap between families is n - 1 against maximum likelihood."""
    runs = np.random.default_rng(3).normal(0.92, 0.01, 5)
    options = {"families": ("normal", "gamma", "beta"), "n_resamples": 50, "rng": 0}
    default = describe.family_discrimination(runs, ACC, **options)  # type: ignore[arg-type]
    same = describe.family_discrimination(runs, ACC, ddof=0, **options)  # type: ignore[arg-type]
    assert same.quantile_gap < default.quantile_gap / 5
    # The gamma and beta quantiles do not depend on ddof: they are maximum-likelihood fits.
    for family in ("gamma", "beta"):
        assert same.quantile[family] == pytest.approx(default.quantile[family])
    assert same.quantile["normal"] < default.quantile["normal"]


# --- describe: normality of several groups ----------------------------------------------------------


def test_normality_of_several_small_groups_keeps_its_level() -> None:
    """Twenty groups of five normal runs used to be rejected nine times in ten at the 5 % level."""
    generator = np.random.default_rng(12)
    free = Metric("x", higher_is_better=True)
    rejected = 0
    for _ in range(100):
        groups = {f"g{i}": generator.normal(0.0, 1.0 + i, 5) for i in range(20)}
        report = describe.family_check(
            groups, free, families=("normal",), n_resamples=99, rng=generator
        )
        rejected += report.shapiro_p < 0.05
    assert rejected <= 13  # 5 expected; 13 is beyond three binomial standard errors
    # Skewed runs are still found: the test did not lose its power with its level.
    skewed = {f"g{i}": generator.lognormal(0.0, 0.8, 10) for i in range(20)}
    found = describe.family_check(skewed, free, families=("normal",), n_resamples=99, rng=0)
    assert found.shapiro_p == pytest.approx(1 / 100)
    assert found.n_resamples == 99


def test_normality_of_several_groups_with_and_without_ties() -> None:
    generator = np.random.default_rng(4)
    untied = {f"g{i}": generator.normal(0.9, 0.02, 12) for i in range(6)}
    report = describe.family_check(untied, ACC, families=("normal",), n_resamples=99, rng=1)
    assert report.shapiro_p_without_ties == report.shapiro_p
    # The same seed gives the same simulated null, and so the same p-value.
    again = describe.family_check(untied, ACC, families=("normal",), n_resamples=99, rng=1)
    assert again.shapiro_p == report.shapiro_p
    tied = {name: np.round(values, 2) for name, values in untied.items()}
    rounded = describe.family_check(
        tied, ACC, families=("normal",), n_resamples=99, n_jitter=20, rng=1
    )
    assert 0.0 < rounded.shapiro_p_without_ties <= 1.0
    # One group is the usual test: its tabulated p-value, and no simulated null.
    single = describe.family_check(untied["g0"], ACC, families=("normal",), rng=1)
    assert single.shapiro_p == pytest.approx(stats.shapiro(untied["g0"]).pvalue)
    assert single.n_resamples == 0
    with pytest.raises(ValueError, match="n_resamples"):
        describe.family_check(untied, ACC, n_resamples=0)


# --- arguments that used to give NaN, a cryptic error or a silent answer ------------------------------


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: t_summary(1.0, 0.5, 0), "df must be positive"),
        (lambda: t_summary(math.nan, 0.5, 5), "estimate must be finite"),
        (
            lambda: compare.hodges_lehmann(
                [0.1, 0.3, -0.2, 0.4], method="bootstrap", n_resamples=0
            ),
            "n_resamples",
        ),
        (lambda: compare.chance_bound(10.5, 2), "whole numbers"),  # type: ignore[arg-type]
        (lambda: planning.two_sample_power(1.0, 1.0, 2.5), "whole number"),  # type: ignore[arg-type]
        (lambda: planning.expected_best_of_n([0.9, 0.8, 0.7], ACC, 2.5), "whole number"),  # type: ignore[arg-type]
        (
            lambda: planning.unit_power(delta=1.0, tau=-1.0, sigma_w=1.0, n_seeds=2, n_units=4),
            "tau >= 0",
        ),
        (
            lambda: planning.unit_power(delta=math.nan, tau=1.0, sigma_w=1.0, n_seeds=2, n_units=4),
            "finite delta",
        ),
        (lambda: planning.unit_min_detectable(math.inf, 3), "se must be finite"),
        (
            lambda: planning.exceedance_probability([0.9, 0.8], ACC, math.nan),
            "threshold must be a number",
        ),
        (
            lambda: planning.exceedance_probability([0.9, 0.8], ACC, 0.9, method="fitted", ddof=5),
            "ddof must be between",
        ),
        (
            lambda: planning.expected_best_of_n([0.9, 0.8], ACC, 3, method="fitted", ddof=2),
            "ddof must be between",
        ),
        (
            lambda: planning.sampling_error([0.9, 0.8, 0.7], "mean", 5, ddof=3),
            "ddof must be between",
        ),
        (
            lambda: planning.sampling_error(
                [0.9, 0.8, 0.7], "mean", 5, method="bootstrap", n_resamples=1
            ),
            "n_resamples",
        ),
        (lambda: planning.subsample_study({}, np.mean, [2]), "runs has no condition"),
    ],
)
def test_compare_and_planning_reject_arguments_that_are_not_valid(
    call: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


def test_runs_that_are_all_equal_have_no_standard_error_and_no_effect_size() -> None:
    """Their variance is zero, not the rounding residue that gave an effect size of 1e15."""
    result = compare.compare([0.9, 0.9, 0.9], [0.8, 0.8, 0.8], ACC)
    assert (result.summary.se, result.effect_size, result.label) == (0.0, None, "separated")
    paired = compare.compare([0.9, 0.8, 0.7], [0.8, 0.7, 0.6], ACC, paired=True)
    assert paired.summary.se == 0.0
    assert paired.effect_size is None
    # One constant condition leaves the spread of the other.
    mixed = compare.compare([0.9, 0.9, 0.9], [0.80, 0.82, 0.84], ACC)
    assert mixed.summary.se == pytest.approx(np.std([0.80, 0.82, 0.84], ddof=1) / math.sqrt(3))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: ranking.misranking_probability([0.9, 0.8], [0.7, 0.6], ACC, 2, q=0.9),
            "q only applies",
        ),
        (lambda: ranking._level(None), "needs its level"),
        (lambda: ablation.best_condition_per_seed({}, ACC), "at least two conditions"),
        (lambda: ablation.tukey_hsd({"a": [0.5, 0.5], "b": [0.7, 0.7]}), "needs some spread"),
    ],
)
def test_ranking_and_ablation_reject_inputs_they_cannot_use(call: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


# --- reproducibility, checks and seeding: smaller points ---------------------------------------------


def test_upper_half_agreement_at_its_ends() -> None:
    """Perfect agreement is 1 and perfect reversal is 0, not within 1e-8 of them."""
    assert reproducibility.upper_half_agreement(1.0) == 1.0
    assert reproducibility.upper_half_agreement(-1.0) == 0.0
    assert reproducibility.upper_half_agreement(0.0) == 0.5


def test_bit_identity_needs_a_hash_on_both_machines() -> None:
    same = reproducibility.bit_identity({"m1": {1: "aa", 2: "bb"}, "m2": {1: "aa", 2: "cc"}})
    assert same.pairs == {"m1 | m2": (1, 2)}
    assert not same.all_identical
    # Two runs without a hash are not two identical runs.
    with pytest.raises(ValueError, match="have no hash"):
        reproducibility.bit_identity({"m1": {1: None}, "m2": {1: None}})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="separates the two machines"):
        reproducibility.bit_identity({"a | b": {1: "aa"}, "c": {1: "aa"}})


def test_a_finding_names_an_item_of_the_checklist_and_keeps_its_details() -> None:
    with pytest.raises(ValueError, match="item must be one of"):
        checks.Finding("family", "warning", "text", "not an item")
    finding = checks.Finding("family", "warning", "text", "family", {"n": 3})
    exported = finding.to_dict()
    assert exported["item_text"] == checks.CHECKLIST["family"]
    details = exported["details"]
    assert isinstance(details, dict)
    details["n"] = 99
    assert finding.details == {"n": 3}
    # A report without its family is filed under the family, not under the summary.
    stated = [item for item in checks.REPORTING_ITEMS if item != "family"]
    assert checks.check_reporting(stated)[0].item == "family"
    assert checks.check_reporting(["n_runs"])[0].item == "summary"


def test_keyed_generators_and_seed_pools_validate_their_seeds() -> None:
    first = seeding.keyed_rng(7, "a").random(3).tolist()
    assert first == seeding.keyed_rng(7, "a").random(3).tolist()
    assert first != seeding.keyed_rng(7, "b").random(3).tolist()
    assert first != seeding.keyed_rng(7, "a", "b").random(3).tolist()
    # An empty key would give the generator of one key fewer, and a fraction that of its floor.
    with pytest.raises(ValueError, match="keys must not be empty"):
        seeding.keyed_rng(7, "a", "")
    for seed in (7.9, -1, True):
        with pytest.raises(ValueError, match="seed must be a whole number"):
            seeding.keyed_rng(seed, "a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="master_seed must be a whole number"):
        seeding.seed_pool(123.0, "cnn", size=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="size must be a whole number"):
        seeding.seed_pool(123, "cnn", size=2.5)  # type: ignore[arg-type]
    assert seeding.seed_pool(123, "cnn", size=np.int64(3)) == seeding.seed_pool(123, "cnn", size=3)


# --- a check that had nothing to look at says so; a value that is not finite is no value ------------


def test_checks_without_enough_runs_do_not_count_as_passed() -> None:
    """One run per condition leaves nothing to compare: no check may read as passed for it."""
    generator = np.random.default_rng(0)
    one = {name: generator.normal(0.9, 0.01, 1) for name in "abc"}
    report_one = checks.run_checks(metric=ACC, groups=one, pair=("a", "b"), rng=0)
    assert report_one.passed == ()
    not_run = {f.check for f in report_one.findings if f.details.get("not_run")}
    assert not_run == {"family", "unresolved_pairs", "variance_homogeneity", "runs_for_difference"}
    assert all(f.level == "information" for f in report_one.findings)
    # Two runs per condition are too few for a family and for the spread check, not for the pairs.
    two = {name: generator.normal(0.9, 0.01, 2) for name in "abc"}
    report_two = checks.run_checks(metric=ACC, groups=two, rng=0)
    assert "family" not in report_two.passed
    assert "variance_homogeneity" not in report_two.passed
    (alone,) = checks.check_unresolved_pairs({"a": [0.90, 0.91]}, ACC)
    assert "two conditions or more" in alone.message
    # With enough runs the same checks run, and pass or find something about the runs.
    many = {name: generator.normal(0.9, 0.01, 30) for name in "abc"}
    report_many = checks.run_checks(metric=ACC, groups=many, rng=0)
    assert not any(f.details.get("not_run") for f in report_many.findings)
    assert "variance_homogeneity" in report_many.passed


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"attributes_variance": True}, "attributes_variance needs protocol"),
        ({"metric": ACC}, "metric needs groups"),
        ({"seed_groups": ["a", "b"]}, "seed_groups needs seeds"),
        (
            {"metric": ACC, "groups": {"a": [0.1, 0.2], "b": [0.2, 0.3]}, "pair": ("a", "a")},
            "two different",
        ),
    ],
)
def test_run_checks_rejects_an_input_without_the_ones_it_needs(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        checks.run_checks(**options)


def test_values_that_are_not_finite_are_none_when_exported() -> None:
    """Strict JSON has no NaN and no infinity; a reader such as a browser rejects them."""
    deterministic = ablation.two_way_anova(
        [0.9, 0.9, 0.8, 0.8, 0.95, 0.95, 0.7, 0.7], list("xxxxyyyy"), list("ppqqppqq")
    )
    term = deterministic.term("A")
    assert (term.f, term.p_value) == (math.inf, 0.0)  # the result keeps the infinite F
    exported = deterministic.to_dict()
    assert json.loads(json.dumps(exported, allow_nan=False)) == exported
    first = exported["terms"][0]  # type: ignore[index]
    assert (first["f"], first["p_value"]) == (None, 0.0)
    constant = ranking.rank_agreement([0.5, 0.5, 0.5], ACC, [0.1, 0.2, 0.3], ACC)
    assert math.isnan(constant.kendall_tau)
    assert constant.to_dict()["kendall_tau"] is None
    json.dumps(constant.to_dict(), allow_nan=False)


def test_the_family_report_records_its_noise_draws() -> None:
    runs = np.round(np.random.default_rng(1).normal(0.9, 0.02, 30), 2)
    report_ = describe.family_check(runs, ACC, families=("normal",), n_jitter=40, rng=0)
    assert report_.n_jitter == 40
    assert report_.to_dict()["n_jitter"] == 40


def test_the_wilcoxon_of_a_machine_shift_is_exact_also_with_seeds_that_do_not_move() -> None:
    """Seeds identical on both machines are zero differences, which the method leaves out.

    Handed to SciPy before 1.15, they made it give up the exact distribution with a warning. The
    expected value is the enumeration of the sign patterns of the six seeds that do move.
    """
    seeds = np.array([0.90, 0.91, 0.93, 0.92, 0.95, 0.94, 0.89, 0.96])
    shift = np.array([0.0, 0.01, 0.0, -0.005, 0.002, 0.003, -0.001, 0.004])
    moved = shift[shift != 0]
    ranks = stats.rankdata(np.abs(moved))
    observed = min(ranks[moved > 0].sum(), ranks[moved < 0].sum())
    smaller = []
    for signs in itertools.product((1, -1), repeat=moved.size):
        positive = sum(rank for rank, sign in zip(ranks, signs, strict=True) if sign > 0)
        smaller.append(min(positive, ranks.sum() - positive) <= observed)
    result = reproducibility.machine_shift(seeds, seeds + shift, ACC)
    assert result.wilcoxon_p == pytest.approx(float(np.mean(smaller)))
    assert result.wilcoxon_p == pytest.approx(0.4375)
    assert reproducibility.machine_shift(seeds, seeds, ACC).wilcoxon_p == 1.0


# --- last minor points: readers, tables and tests that had no variance to compare ------------------


def test_lightning_rows_without_an_epoch_keep_their_values(tmp_path: Path) -> None:
    """The learning-rate monitor logs rows without an epoch, which used to be dropped."""
    file = tmp_path / "version_0" / "metrics.csv"
    file.parent.mkdir()
    file.write_text(
        "epoch,step,lr-Adam,train_loss,val_acc\n"
        ",0,0.001,,\n0,9,,0.9,\n0,9,,,0.5\n,10,0.0005,,\n1,19,,0.7,\n1,19,,,0.6\n",
        encoding="utf-8",
    )
    curves = epochs.read_lightning_csv(file)
    assert curves["epoch"].tolist() == [0, 1]
    assert curves["epoch"].dtype.kind == "i"
    assert curves["lr-Adam"].tolist() == [0.001, 0.0005]
    assert curves["val_acc"].tolist() == [0.5, 0.6]
    stepless = tmp_path / "version_2" / "metrics.csv"
    stepless.parent.mkdir()
    stepless.write_text("epoch,train_loss\n0,0.9\n1,0.7\n", encoding="utf-8")
    assert epochs.read_lightning_csv(stepless)["train_loss"].tolist() == [0.9, 0.7]
    headless = tmp_path / "version_1" / "metrics.csv"
    headless.parent.mkdir()
    headless.write_text("step,train_loss\n0,0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no epoch column"):
        epochs.read_lightning_csv(headless)


def test_readers_take_a_separator_a_bare_file_name_and_a_list_in_the_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="tetera")
    run = tmp_path / "cnn_seed1"
    run.mkdir()
    (run / "log.csv").write_text("epoch;acc\n0;0.5\n1;0.6\n", encoding="utf-8")
    assert epochs.read_keras_csv(run / "log.csv", separator=";")["acc"].tolist() == [0.5, 0.6]
    # Given by its name alone, from its folder, the run is still named after that folder.
    monkeypatch.chdir(run)
    assert epochs.read_keras_csv("log.csv", separator=";")["run_id"].unique().tolist() == [
        "cnn_seed1"
    ]
    columns = ["epoch", *epochs.ULTRALYTICS_BOX_METRICS]
    pd.DataFrame([[1, *[0.5] * 4], [2, *[0.6] * 4]], columns=columns).to_csv(
        run / "results.csv", index=False
    )
    (run / "args.yaml").write_text("seed: 3\ndevice: [0, 1, 2]\n", encoding="utf-8")
    curves = epochs.read_ultralytics(".", args=("seed", "device", "sed"))
    assert curves["run_id"].unique().tolist() == ["cnn_seed1"]
    assert curves["device"].tolist() == [[0, 1, 2], [0, 1, 2]]  # whole in every row, not spread
    assert curves["seed"].tolist() == [3, 3]
    assert curves["sed"].isna().all()
    assert "has no entry ['sed']: those columns are empty" in caplog.text


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"patience": 2.5}, "patience must be an integer"),
        ({"patience": True}, "patience must be an integer"),
        ({"patience": 2, "min_delta": -0.1}, "min_delta must be zero or more"),
        ({"patience": 2, "min_delta": math.nan}, "min_delta must be zero or more"),
    ],
)
def test_early_stopping_validates_its_patience_and_its_margin(
    options: dict[str, Any], message: str
) -> None:
    curves = pd.DataFrame({"run_id": 1, "epoch": [1, 2, 3], "val_loss": [0.5, 0.4, 0.45]})
    with pytest.raises(ValueError, match=message):
        epochs.emulate_early_stopping(curves, "val_loss", LOSS, **options)


def test_tables_need_named_columns_and_leave_missing_cells_empty() -> None:
    frame = pd.DataFrame(
        {
            "n": pd.array([5, pd.NA], dtype="Int64"),
            "x": [0.5, 0.25],
            "when": [pd.NaT, pd.Timestamp("2026-01-01")],
        }
    )
    lines = report.to_text(frame).splitlines()
    assert lines[1].split() == ["0", "5", "0.500"]
    assert lines[2].split() == ["1", "0.250", "2026-01-01", "00:00:00"]
    assert "<NA>" not in report.to_latex(frame)
    assert "NaT" not in report.to_markdown(frame)
    for writer in (report.to_text, report.to_markdown, report.to_latex):
        with pytest.raises(ValueError, match="has no columns"):
            writer(pd.DataFrame(index=["a"]))
        with pytest.raises(ValueError, match="several columns named \\['x'\\]"):
            writer(pd.DataFrame([[1.0, 2.0]], columns=["x", "x"]))


def test_comparisons_of_spread_without_any_spread_to_compare() -> None:
    """Nothing may leak a warning of SciPy, and nothing may read as a result."""
    constant = reproducibility.machine_shift(np.full(6, 0.7), np.full(6, 0.8), ACC)
    assert math.isnan(constant.levene_p)
    assert constant.to_dict()["levene_p"] is None
    two_values = {"a": [0.5, 0.75, 0.5, 0.75], "b": [0.5, 0.75, 0.5, 0.75]}
    (finding,) = checks.check_variance_homogeneity(two_values, ACC)
    assert (finding.level, finding.details) == ("information", {"not_run": True})
    assert "do not vary within the conditions" in finding.message
    with pytest.raises(ValueError, match="factor 'f' has a missing level"):
        components.log_sd_anova([0.1, 0.2, 0.3, 0.4], {"f": ["a", "a", np.nan, "b"]})

"""Regression tests for the errors that the independent review of 0.1.0 found.

Each test reproduces one case that gave a wrong or misleading result, or failed, before the fix:
degenerate resamples without spread, deterministic runs with zero residual variance, empty cells,
unpaired seeds, keys that never meet, rows out of epoch order and text cells with LaTeX specials.
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import special

from tetera import ablation, checks, components, describe, epochs, ranking, report, reproducibility
from tetera.compare import compare
from tetera.metric import Metric

ACC = Metric("accuracy", higher_is_better=True)
UNBOUNDED = Metric("x", higher_is_better=True)


def test_bootstrap_intervals_accept_a_metric_without_bounds() -> None:
    """A1: the clipping of the draws skips the bounds that are None."""
    interval = describe.quantile_ci([1.0, 2.0, 3.0, 4.0, 5.0], UNBOUNDED, q=0.9, rng=0)
    assert interval.ci[0] <= interval.estimate <= interval.ci[1]
    assert UNBOUNDED.clip_array(np.array([-1e9, 1e9])).tolist() == [-1e9, 1e9]
    bounded = Metric("share", higher_is_better=True, bounds=(0.0, 1.0))
    assert bounded.clip_array(np.array([-0.5, 0.5, 1.5])).tolist() == [0.0, 0.5, 1.0]


def test_shapiro_without_ties_works_at_any_scale_and_rejects_no_spread() -> None:
    """A2: ties are the exact repeated values, so a small scale is not read as all tied."""
    small = describe.shapiro_p_without_ties([1e-10, 2e-10, 3e-10, 4e-10, 5e-10], rng=0)
    plain = describe.shapiro_p_without_ties([1.0, 2.0, 3.0, 4.0, 5.0], rng=0)
    assert small == pytest.approx(plain)
    with pytest.raises(ValueError, match="no spread"):
        describe.shapiro_p_without_ties([2.0, 2.0, 2.0, 2.0])
    with pytest.raises(ValueError, match="n_jitter"):
        describe.shapiro_p_without_ties([1.0, 1.0, 2.0, 3.0, 4.0], n_jitter=0)


def test_uncertainty_of_the_best_run_survives_resamples_without_spread() -> None:
    """A3: an outer resample without spread is a point mass, not an error."""
    x = [0.80, 0.81, 0.82, 0.83, 0.84]
    y = [0.79, 0.80, 0.815, 0.82, 0.83]
    result = ranking.misranking_uncertainty(x, y, ACC, 1, method="montecarlo", n_outer=300, rng=0)
    assert 0.0 <= result.ci[0] <= result.p_switch <= result.ci[1] <= 1.0
    better, worse = np.array([[0.9, 0.9, 0.9]]), np.array([[0.8, 0.85, 0.82]])
    p_switch, p_tie = ranking._exact_best_parametric(better, worse, ACC, 3, "normal", 1)
    assert p_tie[0] == 0.0
    assert 0.0 <= p_switch[0] < 0.5
    same = ranking._exact_best_parametric(better, better, ACC, 3, "normal", 1)
    assert (same[0][0], same[1][0]) == (0.0, 1.0)


def test_exact_mean_form_of_constant_conditions_is_a_fixed_outcome() -> None:
    """A4: a constant resample with the order reversed switches for sure."""
    low, high = np.full((1, 3), 0.90), np.full((1, 3), 0.91)
    for better, worse, expected in (
        (low, high, (1.0, 0.0)),
        (high, low, (0.0, 0.0)),
        (low, low, (0.0, 1.0)),
    ):
        p_switch, p_tie = ranking._exact_mean_normal(better, worse, ACC, 3, 1)
        assert (p_switch[0], p_tie[0]) == expected


def test_ablation_risk_rejects_a_cell_too_small_for_its_fit() -> None:
    """A5: a single-run cell cannot be fitted by Monte Carlo with ddof = 1."""
    cells = {
        (1, "x"): [0.80],
        (1, "y"): [0.82, 0.83],
        (2, "x"): [0.81, 0.80],
        (2, "y"): [0.84, 0.85],
    }
    with pytest.raises(ValueError, match="ddof"):
        ablation.sequential_ablation_risk(cells, ACC, 1, n_resamples=200, rng=0)


def test_ablation_risk_rejects_non_positive_values_with_the_lognormal_family() -> None:
    """A6: the log of a non-positive value is not drawn in silence."""
    cells = {
        (1, "x"): [0.0, 0.1],
        (1, "y"): [0.82, 0.83],
        (2, "x"): [0.81, 0.80],
        (2, "y"): [0.84, 0.85],
    }
    with pytest.raises(ValueError, match="positive"):
        ablation.sequential_ablation_risk(cells, ACC, 1, family="lognormal", n_resamples=200, rng=0)


def test_two_way_anova_rejects_an_empty_cell() -> None:
    """A7: without every cell the interaction cannot be tested, so it is not reported."""
    values = [1.0, 1.2, 2.0, 2.1, 3.0, 3.3]
    factor_a = ["p", "p", "p", "p", "q", "q"]
    factor_b = ["u", "u", "v", "v", "u", "u"]
    with pytest.raises(ValueError, match="empty"):
        ablation.two_way_anova(values, factor_a, factor_b)


def test_two_way_anova_with_deterministic_runs_gives_infinite_f() -> None:
    """A8: identical runs within each cell leave no residual variance and no rounding noise."""
    factor_a = ["p"] * 4 + ["q"] * 4
    factor_b = ["u", "u", "v", "v"] * 2
    values = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    table = ablation.two_way_anova(values, factor_a, factor_b)
    terms = {term.name: term for term in table.terms}
    assert terms["A"].f == np.inf
    assert terms["A"].p_value == 0.0
    interaction = next(term for name, term in terms.items() if ":" in name)
    assert interaction.ss == pytest.approx(0.0, abs=1e-12)
    assert interaction.f is not None
    assert np.isnan(interaction.f)
    for term in table.terms:
        if term.partial_eta2 is not None and not np.isnan(term.partial_eta2):
            assert 0.0 <= term.partial_eta2 <= 1.0


def test_component_intervals_leave_out_resamples_without_spread() -> None:
    """A9: a small grid gives some degenerate resamples; they are counted, not turned into NaN."""
    grid = np.array([[0.80, 0.82], [0.81, 0.85]])
    result = components.two_way_components(grid, n_resamples=500, rng=0)
    assert result.ci is not None
    assert result.n_resamples == 500
    assert 0 < result.n_degenerate < 500
    for low, high in result.ci.values():
        assert np.isfinite(low)
        assert np.isfinite(high)


def test_log_sd_ratio_uses_only_the_paired_seeds() -> None:
    """A10: a seed present in one condition only does not enter its SD."""
    a = np.array([[1.0, 2.0, 3.0, 100.0], [1.0, 2.0, 4.0, 100.0], [2.0, 3.0, 5.0, 100.0]])
    b = np.array([[1.0, 3.0, 4.0, np.nan], [1.0, 2.0, 6.0, np.nan], [2.0, 4.0, 5.0, np.nan]])
    result = components.log_sd_ratio(a, b)
    paired_only = components.log_sd_ratio(a[:, :3], b[:, :3])
    assert result.log_ratios == pytest.approx(paired_only.log_ratios)
    assert all(abs(ratio) < 1.0 for ratio in result.log_ratios)
    with pytest.raises(ValueError, match="same units and seeds"):
        components.log_sd_ratio(a, b[:, :3])


def test_bit_identity_rejects_machines_with_no_shared_key() -> None:
    """A11: no compared run is not the same as every run identical."""
    hashes: dict[str, dict[Any, str]] = {
        "m1": {("yolo", 1): "aa", ("yolo", 2): "bb"},
        "m2": {"yolo_1": "aa", "yolo_2": "bb"},
    }
    with pytest.raises(ValueError, match="share no"):
        reproducibility.bit_identity(hashes)
    same = reproducibility.bit_identity({"m1": {1: "aa", 2: "bb"}, "m2": {1: "aa", 2: "cc"}})
    assert same.all_identical is False


def test_runs_for_difference_follows_the_comparison_label() -> None:
    """A12: a difference that compare separates is never advised as not separated."""
    rng = np.random.default_rng(3)
    a = 0.80 + 0.01 * rng.standard_normal(10)
    b = a.mean() - 0.012 + 0.01 * rng.standard_normal(10)
    assert compare(a, b, ACC).label == "separated"
    assert checks.check_runs_for_difference(a, b, ACC) == []
    close = a.mean() - 0.002 + 0.01 * rng.standard_normal(10)
    assert compare(a, close, ACC).label != "separated"
    (finding,) = checks.check_runs_for_difference(a, close, ACC)
    assert "not separated" in finding.message


def test_read_epoch_reads_by_epoch_not_by_row_order() -> None:
    """A13: rows out of epoch order give the same reading as the sorted table."""
    curves = pd.DataFrame(
        {
            "run_id": ["r"] * 4,
            "epoch": [3, 1, 4, 2],
            "val": [0.9, 0.5, 0.8, 0.9],
            "test": [0.7, 0.4, 0.6, 0.65],
        }
    )
    last = epochs.read_epoch(curves, "test")
    assert last.loc[0, "epoch"] == 4
    assert last.loc[0, "value"] == pytest.approx(0.6)
    best = epochs.read_epoch(curves, "test", rule="best", select_on="val", select_metric=ACC)
    assert best.loc[0, "epoch"] == 2
    stopped = epochs.emulate_early_stopping(curves, "val", ACC, 1)
    assert stopped.loc[0, "best_epoch"] == 2
    with pytest.raises(ValueError, match="rule"):
        epochs.read_epoch(curves, "test", rule="final")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="rule"):
        epochs.read_epoch(curves, "test", rule=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="epoch"):
        epochs.read_epoch(curves.drop(columns="epoch"), "test")


def test_latex_tables_escape_text_cells_and_every_special() -> None:
    """A14: labels of the results themselves, in cells, compile."""
    frame = pd.DataFrame(
        {"test": ["paired_t", "a & b"], "note": ["50% {x}", "~^$#\\"]}, index=["real_small", "r2"]
    )
    latex = report.to_latex(frame)
    assert r"paired\_t" in latex
    assert r"a \& b" in latex
    assert r"50\% \{x\}" in latex
    assert r"\textasciitilde{}\textasciicircum{}\$\#\textbackslash{}" in latex
    assert r"real\_small" in latex


def test_degenerate_inputs_have_closed_answers_or_clear_errors() -> None:
    """The degenerate branches of the fixes: point masses, perfect agreement, no variance."""
    from_table: Any = np.True_
    assert Metric("a", higher_is_better=from_table).higher_is_better is True
    better, constant_worse = np.array([[0.80, 0.85, 0.82]]), np.full((1, 3), 0.84)
    p_switch, p_tie = ranking._exact_best_parametric(better, constant_worse, ACC, 2, "normal", 1)
    z = (0.84 - better.mean()) / better.std(ddof=1)
    assert p_switch[0] == pytest.approx(float(special.ndtr(z)) ** 2)
    assert p_tie[0] == 0.0
    additive = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    assert ablation.icc_3_1(additive).icc == 1.0
    with pytest.raises(ValueError, match="ICC is undefined"):
        ablation.icc_3_1(np.ones((3, 3)))
    with pytest.raises(ValueError, match="no variance"):
        ablation.two_way_anova([1.0] * 8, ["p"] * 4 + ["q"] * 4, ["u", "u", "v", "v"] * 2)


def test_resamples_that_all_lack_spread_raise() -> None:
    """When no resample or subgrid has spread, there is no interval to report."""
    with pytest.raises(ValueError, match="too small"):
        components.two_way_components(np.array([[0.80, 0.82], [0.81, 0.85]]), n_resamples=1, rng=4)
    one_cell = np.zeros((3, 3))
    one_cell[0, 0] = 1.0
    with pytest.raises(ValueError, match="larger size"):
        components.factorial_screening(one_cell, 2, n_resamples=1, rng=0)


def test_machines_with_constant_runs_have_no_rank_agreement() -> None:
    """A machine without spread has no ranks, so the Spearman summary is NaN, not an error."""
    runs = {"m1": [0.80, 0.81, 0.82, 0.83, 0.84], "m2": [0.80] * 5}
    result = reproducibility.compare_machines(runs, ACC, n_resamples=100, rng=0)
    spearman = (result.spearman_median, result.spearman_min, result.spearman_max)
    assert all(np.isnan(value) for value in spearman)
    assert np.isnan(result.upper_half_agreement)

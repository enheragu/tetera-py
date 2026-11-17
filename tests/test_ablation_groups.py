"""Effect sizes and estimates of the ANOVA, Welch's one-way ANOVA, Games-Howell and the spread check."""

import inspect
import json

import numpy as np
import pytest
from scipy import stats

from tetera import Metric, ablation, checks, compare

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
SCORE = Metric("score", higher_is_better=True)


def _design(
    seed: int, sizes: tuple[int, int, int, int]
) -> tuple[list[float], list[int], list[str]]:
    """A two-by-two design with factor levels 0/1 and "low"/"high" and the given cell sizes."""
    generator = np.random.default_rng(seed)
    cells = [(0, "low"), (1, "low"), (0, "high"), (1, "high")]
    shift = {(0, "low"): 0.0, (1, "low"): 0.6, (0, "high"): 0.3, (1, "high"): 1.5}
    values, a, b = [], [], []
    for cell, size in zip(cells, sizes, strict=True):
        values += list(generator.normal(shift[cell], 1.0, size))
        a += [cell[0]] * size
        b += [cell[1]] * size
    return values, a, b


@pytest.mark.parametrize("sizes", [(5, 5, 5, 5), (3, 6, 4, 8)])
def test_the_estimates_are_contrasts_of_the_cell_means(sizes: tuple[int, int, int, int]) -> None:
    """The cells are weighted equally, and the interval uses the t of the residual."""
    values, a, b = _design(1, sizes)
    table = ablation.two_way_anova(values, a, b, names=("augment", "warmup"))
    y, va, vb = np.array(values), np.array(a), np.array(b)
    m = {(i, j): y[(va == i) & (vb == j)].mean() for i in (0, 1) for j in ("high", "low")}
    n = {(i, j): int(np.sum((va == i) & (vb == j))) for i in (0, 1) for j in ("high", "low")}
    residual = table.term("residual")
    mse = residual.ss / residual.df
    inverse = sum(1 / size for size in n.values())
    q = stats.t.ppf(0.975, residual.df)
    expected = {
        "augment": ((m[1, "high"] + m[1, "low"]) - (m[0, "high"] + m[0, "low"])) / 2,
        "warmup": ((m[0, "low"] + m[1, "low"]) - (m[0, "high"] + m[1, "high"])) / 2,
        "augment:warmup": (m[1, "low"] - m[0, "low"]) - (m[1, "high"] - m[0, "high"]),
    }
    variance = {"augment": mse * inverse / 4, "warmup": mse * inverse / 4}
    variance["augment:warmup"] = mse * inverse
    for name, value in expected.items():
        term = table.term(name)
        assert term.estimate == pytest.approx(value, rel=1e-10, abs=1e-12)
        assert term.se is not None
        assert term.se == pytest.approx(np.sqrt(variance[name]), rel=1e-10)
        assert term.ci == pytest.approx((value - q * term.se, value + q * term.se), rel=1e-10)
    assert table.term("augment").levels == ("0", "1")
    assert table.term("warmup").levels == ("high", "low")
    assert table.term("augment:warmup").levels is None
    assert [t.name for t in table.terms] == [
        "augment",
        "warmup",
        "augment:warmup",
        "residual",
    ]
    assert table.level == pytest.approx(0.95)


def test_factors_with_more_levels_have_no_estimate() -> None:
    generator = np.random.default_rng(2)
    a = ["x", "y", "z"] * 8
    b = ["p"] * 12 + ["q"] * 12
    table = ablation.two_way_anova(generator.normal(0, 1, 24), a, b, alpha=0.1)
    assert table.term("A").estimate is None
    assert table.term("A").levels is None
    assert table.term("A:B").estimate is None
    assert table.term("B").estimate is not None
    assert table.level == pytest.approx(0.9)
    data = json.loads(json.dumps(table.to_dict()))
    assert data["terms"][1]["levels"] == ["p", "q"]
    assert data["terms"][1]["ci"] == pytest.approx(list(table.term("B").ci or ()))
    assert data["terms"][0]["ci"] is None


def test_generalized_eta_squared_keeps_the_seed_variance_in_the_denominator() -> None:
    generator = np.random.default_rng(3)
    seeds = np.repeat(np.arange(10), 4)
    a = np.tile(["off", "on", "off", "on"], 10)
    b = np.tile(["low", "low", "high", "high"], 10)
    values = generator.normal(0, 1, 40) + generator.normal(0, 2, 10)[seeds] + (a == "on") * 0.8
    plain = ablation.two_way_anova(values, a, b)
    for term in plain.terms[:3]:
        assert term.generalized_eta2 == pytest.approx(term.partial_eta2)
    blocked = ablation.two_way_anova(values, a, b, block=seeds.tolist())
    block, residual = blocked.term("block"), blocked.term("residual")
    for term in blocked.terms[:3]:
        expected = term.ss / (term.ss + block.ss + residual.ss)
        assert term.generalized_eta2 == pytest.approx(expected)
        assert term.generalized_eta2 is not None
        assert term.partial_eta2 is not None
        assert term.generalized_eta2 < term.partial_eta2
    assert block.generalized_eta2 is None
    assert residual.generalized_eta2 is None
    assert blocked.term("A").estimate == pytest.approx(plain.term("A").estimate)
    assert (blocked.term("A").se or 0.0) < (plain.term("A").se or 0.0)


def test_deterministic_runs_give_exact_estimates() -> None:
    values = [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0]
    a = ["x", "x", "y", "y"] * 2
    b = ["p"] * 4 + ["q"] * 4
    table = ablation.two_way_anova(values, a, b)
    assert table.term("A").estimate == pytest.approx(1.0)
    assert table.term("A").se == 0.0
    assert table.term("A").ci == pytest.approx((1.0, 1.0))
    assert np.isnan(table.term("B").generalized_eta2 or 0.0)


@pytest.mark.parametrize(
    "names",
    [("same", "same"), ("block", "b"), ("a", "residual"), ("a:x", "b"), ("", "b"), ("a",)],
)
def test_two_way_anova_checks_the_names(names: tuple[str, ...]) -> None:
    values, a, b = _design(4, (3, 3, 3, 3))
    with pytest.raises(ValueError, match="names must be two different"):
        ablation.two_way_anova(values, a, b, names=names)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        ablation.two_way_anova(values, a, b, alpha=0.7)


def test_main_effects_anova_gives_adjusted_differences() -> None:
    values, a, b = _design(5, (5, 5, 5, 5))
    table = ablation.main_effects_anova(values, {"augment": a, "warmup": b})
    y, va = np.array(values), np.array(a)
    assert table.term("augment").estimate == pytest.approx(y[va == 1].mean() - y[va == 0].mean())
    assert table.term("augment").levels == ("0", "1")
    single = ablation.main_effects_anova(values, {"augment": a})
    groups = [y[va == 0], y[va == 1]]
    assert single.term("augment").p_value == pytest.approx(stats.f_oneway(*groups).pvalue)
    with pytest.raises(ValueError, match="name rows of the table"):
        ablation.main_effects_anova(values, {"block": a})
    with pytest.raises(ValueError, match="alpha"):
        ablation.main_effects_anova(values, {"augment": a}, alpha=0.0)


def test_welch_anova_of_two_groups_is_welch_t() -> None:
    generator = np.random.default_rng(6)
    a, b = generator.normal(0.92, 0.004, 5), generator.normal(0.925, 0.012, 7)
    welch = ablation.one_way_anova({"a": a, "b": b})
    t_test = compare.compare(a, b, ACC)
    assert t_test.test == "welch"
    assert welch.f == pytest.approx(t_test.summary.t**2)
    assert welch.p_value == pytest.approx(t_test.summary.p_value)
    assert welch.df_den == pytest.approx(t_test.summary.df)
    fisher = ablation.one_way_anova({"a": a, "b": b}, test="fisher")
    student = compare.compare(a, b, ACC, test="student")
    assert fisher.f == pytest.approx(student.summary.t**2)
    assert fisher.p_value == pytest.approx(student.summary.p_value)
    assert (welch.n_groups, welch.n_runs, welch.df_num) == (2, 12, 1)


def test_one_way_anova_of_several_groups() -> None:
    generator = np.random.default_rng(7)
    groups = {
        "a": generator.normal(0, 1, 6),
        "b": generator.normal(1, 3, 8),
        "c": generator.normal(0.5, 0.4, 7),
    }
    samples = list(groups.values())
    fisher = ablation.one_way_anova(groups, test="fisher")
    assert fisher.f == pytest.approx(stats.f_oneway(*samples).statistic)
    assert fisher.eta2 == ablation.one_way_anova(groups).eta2
    if "equal_var" in inspect.signature(stats.f_oneway).parameters:
        reference = stats.f_oneway(*samples, equal_var=False)
        assert ablation.one_way_anova(groups).p_value == pytest.approx(reference.pvalue)
    assert json.loads(json.dumps(fisher.to_dict()))["test"] == "fisher"


def test_one_way_anova_checks_its_input() -> None:
    with pytest.raises(ValueError, match="'welch' or 'fisher'"):
        ablation.one_way_anova({"a": [1, 2], "b": [3, 4]}, test="student")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least two groups"):
        ablation.one_way_anova({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="at least 2 runs"):
        ablation.one_way_anova({"a": [1.0], "b": [1.0, 2.0]})
    with pytest.raises(ValueError, match="'b' has none"):
        ablation.one_way_anova({"a": [1.0, 2.0], "b": [3.0, 3.0]})
    with pytest.raises(ValueError, match="nothing to compare"):
        ablation.one_way_anova({"a": [1.0, 1.0], "b": [1.0, 1.0]}, test="fisher")
    flat = ablation.one_way_anova({"a": [1.0, 1.0], "b": [2.0, 2.0]}, test="fisher")
    assert (flat.f, flat.p_value) == (np.inf, 0.0)


def test_games_howell_reads_like_tukey_with_its_own_errors() -> None:
    generator = np.random.default_rng(8)
    groups = {name: generator.normal(mean, 1.0, 20) for name, mean in (("x", 0), ("y", 0.9))}
    groups["z"] = generator.normal(0.4, 1.0, 20)
    howell, tukey = ablation.games_howell(groups), ablation.tukey_hsd(groups)
    assert howell.method == "games_howell"
    for ours, theirs in zip(howell.pairs, tukey.pairs, strict=True):
        assert ours.difference == pytest.approx(theirs.difference)
        assert ours.p_value == pytest.approx(theirs.p_value, abs=0.03)
        assert (ours.p_value < 0.05) == (ours.ci[0] > 0 or ours.ci[1] < 0)
    swapped = ablation.games_howell({"y": groups["y"], "x": groups["x"]})
    pair = ablation.games_howell({"x": groups["x"], "y": groups["y"]}).pairs[0]
    assert swapped.pairs[0].difference == pytest.approx(-pair.difference)
    assert swapped.pairs[0].p_value == pytest.approx(pair.p_value)
    data = json.loads(json.dumps(howell.to_dict()))
    assert data["method"] == "games_howell"
    with pytest.raises(ValueError, match="'b' has none"):
        ablation.games_howell({"a": [1.0, 2.0], "b": [3.0, 3.0]})
    with pytest.raises(ValueError, match="at least two groups"):
        ablation.games_howell({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="alpha"):
        ablation.games_howell(groups, alpha=0.6)


def test_simple_effects_use_a_snake_case_label() -> None:
    values, a, b = _design(9, (3, 3, 3, 3))
    assert ablation.simple_effects(values, a, b).method == "simple_effects"


def test_the_spread_check_flags_different_spreads() -> None:
    generator = np.random.default_rng(10)
    groups = {
        "steady": generator.normal(0.80, 0.006, 20),
        "noisy": generator.normal(0.75, 0.020, 20),
        "calm": generator.normal(0.90, 0.005, 20),
        "pilot": [0.8, 0.81],
    }
    (finding,) = checks.check_variance_homogeneity(groups, ACC)
    assert finding.check == "variance_homogeneity"
    assert finding.level == "warning"
    assert finding.item == "ablation"
    assert "'noisy'" in finding.message
    assert "games_howell" in finding.message
    assert finding.details["left_out"] == ["pilot"]
    ratio = finding.details["ratio"]
    assert isinstance(ratio, float)
    assert ratio > 2
    json.dumps(finding.to_dict())


def test_the_spread_check_is_quiet_when_it_has_nothing_to_say() -> None:
    generator = np.random.default_rng(11)
    similar = {name: generator.normal(0.9, 0.01, 15) for name in "abc"}
    assert checks.check_variance_homogeneity(similar, ACC) == []
    # Without two conditions of three runs, or without any spread, it says that it did not run.
    for groups in (
        {"a": [0.9, 0.91, 0.92], "b": [0.9, 0.9]},
        {"a": [0.9, 0.9, 0.9], "b": [0.8, 0.8, 0.8]},
    ):
        (finding,) = checks.check_variance_homogeneity(groups, ACC)
        assert (finding.level, finding.details) == ("information", {"not_run": True})


def test_the_spread_check_names_a_condition_without_spread() -> None:
    groups = {
        "flat": [5.0] * 12,
        "wide": list(np.random.default_rng(12).normal(5.0, 2.0, 12)),
    }
    (finding,) = checks.check_variance_homogeneity(groups, SCORE)
    assert "'flat' has no spread" in finding.message
    assert finding.details["ratio"] is None


def test_run_checks_tests_the_spread_with_three_conditions_or_more() -> None:
    generator = np.random.default_rng(13)
    three = {name: generator.normal(0.9, 0.01, 10) for name in "abc"}
    report = checks.run_checks(metric=ACC, groups=three, rng=0)
    assert "variance_homogeneity" in report.passed
    two = {name: three[name] for name in "ab"}
    report = checks.run_checks(metric=ACC, groups=two, rng=0)
    assert "variance_homogeneity" not in report.passed
    assert all(f.check != "variance_homogeneity" for f in report.findings)


def test_the_sequential_search_names_its_factors() -> None:
    generator = np.random.default_rng(14)
    cells = {
        (a, b): generator.normal(a * 0.01 + b * 0.1, 0.02, 6) for a in (16, 32) for b in (0, 1)
    }
    risk = ablation.sequential_ablation_risk(
        cells, SCORE, 1, names=("batch", "lr"), n_resamples=200, rng=0
    )
    assert list(risk.reach) == ["batch = 16", "batch = 32", "lr = 0", "lr = 1"]
    assert risk.trees[0].start == "batch = 16"
    with pytest.raises(ValueError, match="names must be two different"):
        ablation.sequential_ablation_risk(cells, SCORE, 1, names=("x", "x"), n_resamples=10)

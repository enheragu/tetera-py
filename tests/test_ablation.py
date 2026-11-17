import json

import numpy as np
import pytest
from scipy import stats

from tetera import Metric, ablation
from tetera.compare import t_summary

SCORE = Metric("score", higher_is_better=True)
ERROR = Metric("error", higher_is_better=False)


def _unbalanced() -> tuple[np.ndarray, list[str], list[str]]:
    generator = np.random.default_rng(4)
    a_levels, b_levels, values = [], [], []
    for a, na in (("x", 5), ("y", 7), ("z", 4)):
        for b, nb in (("p", 3), ("q", 6)):
            for _ in range(na + nb):
                a_levels.append(a)
                b_levels.append(b)
                values.append(
                    generator.normal({"x": 0, "y": 0.5, "z": 1}[a] + {"p": 0, "q": 0.3}[b], 1)
                )
    return np.array(values), a_levels, b_levels


# Cross-check with statsmodels 0.14 (anova_lm on y ~ C(a, Sum) * C(b, Sum)), 15 Nov 2026.
@pytest.mark.parametrize(
    ("ss_type", "expected"),
    [
        (2, (6.645484697, 2.5833701302, 0.0531685712, 57.1049333628)),
        (3, (6.6350650352, 2.4616323315, 0.0531685712, 57.1049333628)),
    ],
)
def test_unbalanced_anova_matches_statsmodels(ss_type: int, expected: tuple[float, ...]) -> None:
    values, a, b = _unbalanced()
    table = ablation.two_way_anova(values, a, b, ss_type=ss_type)  # type: ignore[arg-type]
    assert tuple(term.ss for term in table.terms) == pytest.approx(expected, abs=1e-9)
    assert not table.balanced


def test_balanced_types_coincide() -> None:
    generator = np.random.default_rng(1)
    a = [x for x in ("u", "v") for _ in range(12)]
    b = [y for _ in ("u", "v") for y in ("p", "q", "r") for _ in range(4)]
    values = generator.normal(0, 1, 24)
    two, three = (
        ablation.two_way_anova(values, a, b),
        ablation.two_way_anova(values, a, b, ss_type=3),
    )
    assert [t.ss for t in two.terms] == pytest.approx([t.ss for t in three.terms])
    assert two.balanced
    assert sum(t.ss for t in two.terms) == pytest.approx(two.ss_total)
    assert sum(t.eta2 for t in two.terms) == pytest.approx(1.0)


def test_anova_effect_sizes() -> None:
    values, a, b = _unbalanced()
    table = ablation.two_way_anova(values, a, b)
    term, residual = table.term("A"), table.term("residual")
    assert term.partial_eta2 == pytest.approx(term.ss / (term.ss + residual.ss))
    assert term.eta2 == pytest.approx(term.ss / table.ss_total)
    with pytest.raises(KeyError, match="no term 'C'"):
        table.term("C")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ss_type": 1}, "ss_type must be 2 or 3"),
        ({"factor_b": ["p"] * 4}, "one label per run"),
        ({"factor_a": ["x"] * 6}, "at least two levels"),
    ],
)
def test_anova_checks_its_input(kwargs: dict[str, object], message: str) -> None:
    settings: dict[str, object] = {
        "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "factor_a": ["x", "x", "x", "y", "y", "y"],
        "factor_b": ["p", "q", "p", "q", "p", "q"],
        **kwargs,
    }
    with pytest.raises(ValueError, match=message):
        ablation.two_way_anova(**settings)  # type: ignore[arg-type]


def test_anova_needs_replicated_cells() -> None:
    with pytest.raises(ValueError, match="no residual degrees of freedom"):
        ablation.two_way_anova([1.0, 2.0, 3.0, 4.0], ["x", "x", "y", "y"], ["p", "q", "p", "q"])


def test_simple_effects_use_the_pooled_residual() -> None:
    values, a, b = _unbalanced()
    result = ablation.simple_effects(values, a, b)
    assert len(result.pairs) == 6
    first = result.pairs[0]
    array, labels_a, labels_b = values, np.array(a), np.array(b)
    x = array[(labels_a == "x") & (labels_b == "p")]
    y = array[(labels_a == "y") & (labels_b == "p")]
    assert first.difference == pytest.approx(x.mean() - y.mean())
    assert first.ci[0] < first.difference < first.ci[1]


def test_tukey_matches_scipy() -> None:
    generator = np.random.default_rng(2)
    groups = {
        "a": generator.normal(0, 1, 10),
        "b": generator.normal(1, 1, 12),
        "c": generator.normal(0.5, 1, 8),
    }
    result = ablation.tukey_hsd(groups)
    reference = stats.tukey_hsd(*groups.values())
    assert [p.p_value for p in result.pairs] == pytest.approx(
        [reference.pvalue[0, 1], reference.pvalue[0, 2], reference.pvalue[1, 2]]
    )
    with pytest.raises(ValueError, match="at least two groups"):
        ablation.tukey_hsd({"a": [1.0, 2.0]})


def test_icc_of_perfectly_consistent_seeds_is_one() -> None:
    base = np.random.default_rng(3).normal(0, 1, 20)
    result = ablation.icc_3_1(np.column_stack([base, base + 1.0, base - 2.0]))
    assert result.icc == pytest.approx(1.0)


def test_icc_checks_its_input() -> None:
    with pytest.raises(ValueError, match="complete"):
        ablation.icc_3_1([[1.0, np.nan], [2.0, 3.0]])


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("bonferroni", (0.04, 0.12, 0.08, 1.0)),
        ("holm", (0.04, 0.06, 0.06, 0.5)),
        ("bh", (0.04, 0.04, 0.04, 0.5)),
    ],
)
def test_adjusted_p_values(method: str, expected: tuple[float, ...]) -> None:
    result = ablation.adjust_pvalues({"a": 0.01, "b": 0.03, "c": 0.02, "d": 0.5}, method=method)  # type: ignore[arg-type]
    assert result.adjusted == pytest.approx(expected)
    assert result.names == ("a", "b", "c", "d")


def test_holm_step_down_values() -> None:
    # An earlier, independent implementation gave the same values on these p-values (15 Nov 2026).
    result = ablation.adjust_pvalues({"F1": 0.004, "F2": 0.03, "F3": 0.02, "F4": 0.2})
    assert result.adjusted == pytest.approx((0.016, 0.06, 0.06, 0.2))
    assert result.rejected == (True, False, False, False)


def test_adjust_pvalues_checks_its_input() -> None:
    with pytest.raises(ValueError, match="values in \\[0, 1\\]"):
        ablation.adjust_pvalues([1.5])
    with pytest.raises(ValueError, match="method must be"):
        ablation.adjust_pvalues([0.1], method="sidak")  # type: ignore[arg-type]


def test_intersection_union_needs_both_with_the_same_sign() -> None:
    up, down, flat = t_summary(3.0, 1.0, 10), t_summary(-3.0, 1.0, 10), t_summary(0.1, 1.0, 10)
    both = ablation.intersection_union(up, t_summary(2.5, 1.0, 10))
    assert (both.claim, both.significant) == ("positive", True)
    assert both.p_claim == both.p_value
    mixed = ablation.intersection_union(up, down)
    assert (mixed.claim, mixed.p_claim) == ("none", 1.0)
    assert ablation.intersection_union(up, flat).claim == "none"
    assert ablation.intersection_union(down, down).claim == "negative"
    assert ablation.intersection_union(up, up, sign=-1).claim == "none"


def _grid() -> dict[tuple[str, str], np.ndarray]:
    generator = np.random.default_rng(6)
    means = {("a1", "b1"): 0.0, ("a1", "b2"): 0.2, ("a2", "b1"): 0.1, ("a2", "b2"): 1.0}
    return {key: generator.normal(mean, 0.3, 40) for key, mean in means.items()}


def test_a_clear_optimum_is_always_reached() -> None:
    generator = np.random.default_rng(7)
    cells = {
        key: generator.normal(mean, 0.01, 30)
        for key, mean in {
            ("a1", "b1"): 0.0,
            ("a1", "b2"): 0.2,
            ("a2", "b1"): 0.1,
            ("a2", "b2"): 1.0,
        }.items()
    }
    result = ablation.sequential_ablation_risk(cells, SCORE, rng=0, n_resamples=2000)
    assert result.target == "(a2, b2)"
    assert result.reach == pytest.approx(
        {"A = a1": 1.0, "A = a2": 1.0, "B = b1": 1.0, "B = b2": 1.0}
    )


def test_trees_are_consistent_with_the_reach() -> None:
    result = ablation.sequential_ablation_risk(
        _grid(), SCORE, method="bootstrap", rng=0, n_resamples=4000
    )
    for tree in result.trees:
        assert sum(tree.first_choices.values()) == pytest.approx(1.0)
        assert sum(tree.final_cells.values()) == pytest.approx(1.0)
        assert tree.final_cells.get(result.target, 0.0) == pytest.approx(tree.reach)
        assert tree.to_dot().startswith("digraph ablation {")
        assert "\\begin{tikzpicture}" in tree.to_tikz()
    assert result.mean_reach == pytest.approx(np.mean(list(result.reach.values())))


def test_best_run_target_and_lower_is_better() -> None:
    cells = {key: -values for key, values in _grid().items()}
    result = ablation.sequential_ablation_risk(
        cells, ERROR, target="best_run", rng=0, n_resamples=500
    )
    assert result.target_rule == "best_run"
    lognormal = ablation.sequential_ablation_risk(
        {key: values + 5.0 for key, values in _grid().items()},
        SCORE,
        family="lognormal",
        rng=0,
        n_resamples=500,
    )
    assert 0.0 <= lognormal.mean_reach <= 1.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cells": {("a1", "b1"): [1.0, 2.0], ("a2", "b1"): [1.0, 2.0]}}, "complete grid"),
        ({"n_runs": 0}, "need n_runs >= 1"),
        ({"target": "median"}, "target must be"),
    ],
)
def test_sequential_ablation_checks_its_input(kwargs: dict[str, object], message: str) -> None:
    settings: dict[str, object] = {"cells": _grid(), "metric": SCORE, **kwargs}
    with pytest.raises(ValueError, match=message):
        ablation.sequential_ablation_risk(**settings)  # type: ignore[arg-type]


def test_best_condition_per_seed_shares_ties() -> None:
    runs = {"a": [1.0, 2.0, 3.0, 1.0], "b": [1.0, 3.0, 2.0, 0.0], "c": [0.0, 0.0, 3.0, 0.0]}
    fractional = ablation.best_condition_per_seed(runs, SCORE)
    first = ablation.best_condition_per_seed(runs, SCORE, ties="first")
    assert fractional.shares == pytest.approx(
        {"a": (0.5 + 0 + 0.5 + 1) / 4, "b": (0.5 + 1 + 0 + 0) / 4, "c": 0.5 / 4}
    )
    assert (fractional.n_seeds, fractional.ties, first.ties) == (4, "fractional", "first")
    assert first.shares == pytest.approx({"a": 0.75, "b": 0.25, "c": 0.0})
    assert fractional.to_dict()["n_seeds"] == 4
    assert ablation.best_condition_per_seed(runs, ERROR).shares["c"] == pytest.approx(
        (1 + 1 + 0 + 0.5) / 4
    )
    with pytest.raises(ValueError, match="ties must be"):
        ablation.best_condition_per_seed(runs, SCORE, ties="last")  # type: ignore[arg-type]


def test_closest_pair_rules() -> None:
    cells = {"a": [1.0, 1.2], "b": [0.9, 1.1], "c": [0.5, 0.52], "d": [0.48, 0.5]}
    two_best = ablation.closest_pair(cells, SCORE)
    assert (two_best.better, two_best.other, two_best.rule) == ("a", "b", "two_best")
    assert two_best.gap == pytest.approx(0.1)
    assert two_best.to_dict()["better"] == "a"
    smallest = ablation.closest_pair(cells, SCORE, pair="smallest_gap")
    assert (smallest.better, smallest.other, smallest.rule) == ("c", "d", "smallest_gap")
    lower = ablation.closest_pair(cells, ERROR)
    assert (lower.better, lower.other) == ("d", "c")
    with pytest.raises(ValueError, match="pair must be"):
        ablation.closest_pair(cells, SCORE, pair="widest")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least two cells"):
        ablation.closest_pair({"a": [1.0]}, SCORE)


def test_results_are_json_serializable() -> None:
    values, a, b = _unbalanced()
    results = [
        ablation.two_way_anova(values, a, b),
        ablation.icc_3_1(np.random.default_rng(0).normal(0, 1, (10, 3))),
        ablation.adjust_pvalues([0.01, 0.2]),
        ablation.intersection_union(t_summary(3.0, 1.0, 10), t_summary(2.0, 1.0, 10)),
        ablation.simple_effects(values, a, b),
        ablation.sequential_ablation_risk(_grid(), SCORE, rng=0, n_resamples=200),
    ]
    for result in results:
        data = result.to_dict()  # type: ignore[attr-defined]
        assert json.loads(json.dumps(data)) == data


def test_levels_that_cannot_be_sorted_keep_their_order() -> None:
    values = [1.0, 2.0, 1.5, 3.0, 2.5, 3.5, 1.2, 2.2]
    table = ablation.two_way_anova(
        values, ["a", 1, "a", 1, "a", 1, "a", 1], ["p", "p", "q", "q"] * 2
    )
    assert table.term("A").df == 1


def test_absorbed_block_matches_explicit_dummies() -> None:
    generator = np.random.default_rng(8)
    seeds = [s for s in range(10) for _ in range(4)]
    a = ["x", "x", "y", "y"] * 10
    b = ["p", "q", "p", "q"] * 10
    values = generator.normal(0, 1, 40) + np.repeat(generator.normal(0, 2, 10), 4)
    blocked = ablation.two_way_anova(values, a, b, block=seeds)
    dummies = ablation.two_way_anova(values, a, b)
    assert blocked.term("block").df == 9
    assert blocked.term("A").ss == pytest.approx(dummies.term("A").ss)
    assert blocked.term("residual").ss + blocked.term("block").ss == pytest.approx(
        dummies.term("residual").ss
    )
    with pytest.raises(ValueError, match="block needs at least two levels"):
        ablation.two_way_anova(values, a, b, block=[0] * 40)


def test_main_effects_anova_checks_its_input() -> None:
    with pytest.raises(ValueError, match="at least one factor"):
        ablation.main_effects_anova([1.0, 2.0, 3.0], {})
    with pytest.raises(ValueError, match="no residual degrees of freedom"):
        ablation.main_effects_anova([1.0, 2.0, 3.0], {"f": ["a", "b", "c"]})

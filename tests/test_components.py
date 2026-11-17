import json
from typing import Protocol

import numpy as np
import pytest

from tetera import components

GENERATOR = np.random.default_rng(3)
ROWS = GENERATOR.normal(0, 2.0, (20, 1))
COLUMNS = GENERATOR.normal(0, 1.0, (1, 20))
GRID = 10.0 + ROWS + COLUMNS + GENERATOR.normal(0, 0.5, (20, 20))


def test_components_recover_the_generating_variances() -> None:
    big_rows = GENERATOR.normal(0, 2.0, (300, 1))
    big_columns = GENERATOR.normal(0, 1.0, (1, 300))
    grid = big_rows + big_columns + GENERATOR.normal(0, 0.5, (300, 300))
    result = components.two_way_components(grid)
    assert result.row == pytest.approx(4.0, rel=0.2)
    assert result.column == pytest.approx(1.0, rel=0.2)
    assert result.interaction == pytest.approx(0.25, rel=0.05)
    assert result.row_share + result.column_share + result.interaction_share == pytest.approx(1.0)


def test_components_are_truncated_at_zero() -> None:
    grid = np.random.default_rng(1).normal(0, 1, (6, 6))
    result = components.two_way_components(grid)
    assert min(result.row, result.column, result.interaction) >= 0.0


def test_components_with_bootstrap_intervals() -> None:
    result = components.two_way_components(
        GRID, row_name="seed", column_name="machine", n_resamples=500, rng=0
    )
    assert result.ci is not None
    low, high = result.ci["seed"]
    assert low <= result.row_share <= high
    assert set(result.ci) == {"seed", "machine", "interaction"}


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ([[1.0, 2.0, 3.0]], "at least 2 by 2"),
        ([[1.0, np.nan], [2.0, 3.0]], "complete"),
        ([[1.0, 1.0], [1.0, 1.0]], "no spread"),
    ],
)
def test_components_check_the_grid(grid: list[list[float]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        components.two_way_components(grid)


def test_seed_factorial_slicing() -> None:
    result = components.seed_factorial(GRID, n_resamples=0)
    assert result.components.ci is None
    assert result.slicing.full_sd == pytest.approx(GRID.std(ddof=1))
    assert result.slicing.diagonal_sd == pytest.approx(np.diag(GRID).std(ddof=1))
    assert result.slicing.rows_only_mean == pytest.approx(GRID.std(axis=0, ddof=1).mean())
    rectangular = components.seed_factorial(GRID[:, :10], n_resamples=0)
    assert rectangular.slicing.diagonal_sd is None


def test_factorial_screening() -> None:
    result = components.factorial_screening(GRID, 8, n_resamples=300, rng=0)
    assert result.row_share[0] <= result.row_share[1]
    with pytest.raises(ValueError, match="size must be between 2 and 20"):
        components.factorial_screening(GRID, 30)


def test_item_sampling_error_bootstrap_agrees_with_the_formula() -> None:
    per_item = GENERATOR.normal(1.0, 0.3, (40, 60)) + GENERATOR.normal(0, 0.5, (1, 60))
    analytical = components.item_sampling_error(per_item)
    simulated = components.item_sampling_error(per_item, method="bootstrap", rng=0)
    assert simulated == pytest.approx(analytical, rel=0.05)
    with pytest.raises(ValueError, match="method must be"):
        components.item_sampling_error(per_item, method="jackknife")
    with pytest.raises(ValueError, match="complete"):
        components.item_sampling_error([[1.0, np.nan], [2.0, 3.0]])


def test_seed_against_test_sampling() -> None:
    per_item = GENERATOR.normal(1.0, 0.3, (40, 60)) + GENERATOR.normal(0, 0.5, (1, 60))
    result = components.seed_vs_test(per_item.mean(axis=1), per_item)
    assert result.dominant == "test_sampling"
    assert result.ratio == pytest.approx(result.sigma_test / result.sigma_seed)
    with pytest.raises(ValueError, match="no spread"):
        components.seed_vs_test([1.0, 1.0, 1.0], per_item)


def test_item_concentration_finds_the_variable_items() -> None:
    per_item = GENERATOR.normal(1.0, 0.01, (30, 20))
    per_item[:, 3] += GENERATOR.normal(0, 1.0, 30)
    result = components.item_concentration(per_item, top=(1, 5))
    assert result.most_variable[0] == 3
    assert result.share_of_summed_variance[1] > 0.9
    assert result.share_of_aggregate_variance[1] > 0.9
    with pytest.raises(ValueError, match="between 1 and 20"):
        components.item_concentration(per_item, top=(25,))
    with pytest.raises(ValueError, match="at least 3 seeds"):
        components.item_concentration(per_item[:2])


# Cross-check with two earlier, independent implementations (one through statsmodels, type II), on
# the same synthetic data, 15 Nov 2026: identical values.
def test_log_sd_anova_matches_earlier_implementations() -> None:
    generator = np.random.default_rng(12)
    sds = generator.uniform(0.005, 0.03, 24)
    arch = ["e", "m", "l", "s"] * 6
    eq = [x for x in ("a", "b", "c") for _ in range(8)]
    result = components.log_sd_anova(sds, {"arch": arch, "eq": eq})
    assert [t.ss for t in result.table.terms] == pytest.approx(
        [0.7526066956, 0.8532749156, 4.3580447007], abs=1e-9
    )
    assert result.table.term("arch").p_value == pytest.approx(0.4002986826, abs=1e-9)
    assert result.geometric_means["eq"]["c"] == pytest.approx(0.0199172992, abs=1e-9)


def test_log_sd_ratio_pairs_the_seeds_first() -> None:
    """The seeds are paired first and then the log SD ratio is taken; values from an earlier implementation."""
    generator = np.random.default_rng(12)
    generator.uniform(0.005, 0.03, 24)
    a, b = generator.normal(70, 2, (9, 5)), generator.normal(69, 3, (9, 5))
    a[1, 2] = np.nan
    result = components.log_sd_ratio(a, b)
    assert result.summary is not None
    assert result.summary.estimate == pytest.approx(-0.5522033251933606, abs=1e-12)
    assert result.summary.p_value == pytest.approx(0.024134164495505313, abs=1e-12)


def test_log_sd_checks() -> None:
    with pytest.raises(ValueError, match="every SD must be positive"):
        components.log_sd_anova([0.1, 0.0, 0.2], {"f": ["a", "b", "a"]})
    with pytest.raises(ValueError, match="same units"):
        components.log_sd_ratio(np.ones((3, 2)), np.ones((2, 2)))
    few = components.log_sd_ratio([[1.0, 2.0], [np.nan, 1.0]], [[1.0, 3.0], [1.0, 1.0]])
    assert few.summary is None
    flat = components.log_sd_ratio([[1.0, 1.0], [1.0, 2.0]], [[1.0, 3.0], [1.0, 1.5]])
    assert flat.problem is not None


class _Serializable(Protocol):
    def to_dict(self) -> dict[str, object]: ...


def test_results_are_json_serializable() -> None:
    results: list[_Serializable] = [
        components.two_way_components(GRID, n_resamples=20, rng=0),
        components.seed_factorial(GRID, n_resamples=20, rng=0),
        components.factorial_screening(GRID, 5, n_resamples=20, rng=0),
        components.seed_vs_test(GRID.mean(axis=1), GRID),
        components.item_concentration(GRID),
        components.log_sd_anova(np.linspace(0.1, 0.5, 6), {"f": ["a", "b"] * 3}),
        components.log_sd_ratio(GRID[:5, :4], GRID[5:10, :4]),
    ]
    for result in results:
        data = result.to_dict()
        assert json.loads(json.dumps(data)) == data

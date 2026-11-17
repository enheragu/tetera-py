"""Regression tests of the ablation analyses against studies 08 (eeha_tex/06_ablation_tests.tex) and 06."""

from typing import cast

import numpy as np
import pandas as pd
import pytest
from published import matches_printed, matches_simulated

from tetera import Metric
from tetera.ablation import (
    closest_pair,
    icc_3_1,
    sequential_ablation_risk,
    two_way_anova,
)
from tetera.compare import hodges_lehmann, seed_wins

MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))
EXPERIMENTS = {"bourgin": "ablation_bourginmlp", "sparse": "ablation_sparsemlp"}


def _grid(table: pd.DataFrame, study: str) -> pd.DataFrame:
    rows = table[table["experiment"] == EXPERIMENTS[study]]
    grid: pd.DataFrame = rows.pivot_table(index="seed", columns=["factor", "lr"], values="mse_x100")
    return grid


# Table of the two ANOVAs: % of the total sum of squares and F of each term.
ANOVA_08: dict[str, dict[str, tuple[str, str | None]]] = {
    "bourgin": {
        "A": ("0.30", "10.9"),
        "B": ("0.003", "0.1"),
        "A:B": ("1.20", "21.9"),
        "residual": ("98.50", None),
    },
    "sparse": {
        "A": ("50.34", "3815"),
        "B": ("0.11", "8.0"),
        "A:B": ("2.11", "80.0"),
        "residual": ("47.44", None),
    },
}


@pytest.mark.parametrize("study", ["bourgin", "sparse"])
def test_anova_tables(cpc18_ablation: pd.DataFrame, study: str) -> None:
    rows = cpc18_ablation[cpc18_ablation["experiment"] == EXPERIMENTS[study]]
    table = two_way_anova(rows["mse_x100"].to_numpy(), rows["factor"].tolist(), rows["lr"].tolist())
    assert table.balanced
    assert table.term("residual").df == 7191
    for name, (share, f) in ANOVA_08[study].items():
        term = table.term(name)
        assert matches_printed(100 * term.eta2, share), name
        if f is not None:
            assert term.f is not None
            assert matches_printed(term.f, f), name
    if study == "bourgin":
        p_value = table.term("B").p_value
        assert p_value is not None
        assert matches_printed(p_value, "0.890")


def test_generalized_eta2_of_the_mnist_ablation_of_study_06(mnist06_ablation: pd.DataFrame) -> None:
    # Study 06, table of the MNIST ablation: generalized eta squared of the repeated-measures ANOVA
    # with the seed as subject (batch size .632, learning rate .119, interaction .009).
    table = two_way_anova(
        mnist06_ablation["accuracy"].to_numpy(),
        mnist06_ablation["batch_size"].tolist(),
        mnist06_ablation["learning_rate"].tolist(),
        names=("batch_size", "learning_rate"),
        block=mnist06_ablation["seed"].tolist(),
        ss_type=3,
    )
    assert table.balanced
    printed = {"batch_size": "0.632", "learning_rate": "0.119", "batch_size:learning_rate": "0.009"}
    for name, value in printed.items():
        generalized = table.term(name).generalized_eta2
        assert generalized is not None
        assert matches_printed(generalized, value), name


@pytest.mark.parametrize("study", ["bourgin", "sparse"])
def test_blocking_by_seed_keeps_the_significance(cpc18_ablation: pd.DataFrame, study: str) -> None:
    # "Adding the seed as a block changes only the error term, not which effects are significant."
    rows = cpc18_ablation[cpc18_ablation["experiment"] == EXPERIMENTS[study]]
    args = (rows["mse_x100"].to_numpy(), rows["factor"].tolist(), rows["lr"].tolist())
    plain, blocked = two_way_anova(*args), two_way_anova(*args, block=rows["seed"].tolist())
    for name in ("A", "B", "A:B"):
        p_plain, p_blocked = plain.term(name).p_value, blocked.term(name).p_value
        assert p_plain is not None
        assert p_blocked is not None
        assert (p_plain < 0.05) == (p_blocked < 0.05), name


# ICC(3,1) of each grid (seeds by cells), eeha_tex/06_ablation_tests.tex, and of the main pool.
@pytest.mark.parametrize(
    ("study", "printed"),
    [("bourgin", ("0.050", "0.036", "0.067")), ("sparse", ("0.174", "0.152", "0.198"))],
)
def test_icc_of_the_grids(
    cpc18_ablation: pd.DataFrame, study: str, printed: tuple[str, ...]
) -> None:
    result = icc_3_1(_grid(cpc18_ablation, study).to_numpy())
    assert all(
        matches_printed(v, p)
        for v, p in zip((result.icc, result.ci[0], result.ci[1]), printed, strict=True)
    )


def test_icc_of_the_main_pool(cpc18_by_seed: pd.DataFrame) -> None:
    result = icc_3_1(cpc18_by_seed.to_numpy())
    assert matches_printed(result.icc, "0.017")
    # The paper prints this limit as 0.000 with a footnote: a negative limit, rounded to zero.
    assert result.ci[0] < 0.0
    assert matches_printed(max(result.ci[0], 0.0), "0.000")
    assert matches_printed(result.ci[1], "0.038")


# Table "Probability (%) of reaching the cell with the best mean in a one-pass sequential ablation
# with one run per cell", Monte Carlo (lognormal, ddof=0) and Bootstrap, 40,000 searches.
REACH_08: dict[str, dict[str, tuple[str, str]]] = {
    "bourgin": {
        "A = 16.0": ("5.0", "11.9"),
        "A = 32.0": ("27.7", "26.4"),
        "A = 64.0": ("10.4", "10.6"),
        "B = 0.0001": ("11.5", "11.6"),
        "B = 0.001": ("12.9", "13.0"),
        "B = 0.01": ("27.7", "26.4"),
    },
    "sparse": {
        "A = 10.0": ("55.1", "58.0"),
        "A = 20.0": ("17.2", "18.1"),
        "A = 40.0": ("34.7", "36.3"),
        "B = 0.0001": ("43.1", "44.7"),
        "B = 0.001": ("43.1", "45.0"),
        "B = 0.01": ("55.1", "58.0"),
    },
}


@pytest.mark.parametrize("study", ["bourgin", "sparse"])
def test_sequential_ablation_reach(cpc18_ablation: pd.DataFrame, study: str) -> None:
    grid = _grid(cpc18_ablation, study)
    columns = cast(list[tuple[float, float]], list(grid.columns))
    cells = {(float(f), float(lr)): grid[(f, lr)].to_numpy() for f, lr in columns}
    by_method = {
        "montecarlo": sequential_ablation_risk(
            cells, MSE, method="montecarlo", family="lognormal", ddof=0, n_resamples=100_000, rng=1
        ),
        "bootstrap": sequential_ablation_risk(
            cells, MSE, method="bootstrap", n_resamples=100_000, rng=2
        ),
    }
    for start, printed in REACH_08[study].items():
        for method, expected in zip(("montecarlo", "bootstrap"), printed, strict=True):
            value = by_method[method].reach[start]
            assert matches_simulated(
                value, expected, n_resamples=100_000, n_resamples_published=40_000, scale=100.0
            ), (start, method)


# Closest pairs, their gap, the seeds won by the better cell and the Hodges-Lehmann estimate.
CLOSEST_08: dict[str, tuple[str, str, str, str, str]] = {
    "bourgin": ("(32.0, 0.01)", "(16.0, 0.0001)", "0.055", "62.5", "-0.055"),
    "sparse": ("(10.0, 0.01)", "(10.0, 0.001)", "0.041", "70.6", "-0.043"),
}


@pytest.mark.parametrize("study", ["bourgin", "sparse"])
def test_closest_pairs(cpc18_ablation: pd.DataFrame, study: str) -> None:
    grid = _grid(cpc18_ablation, study)
    columns = cast(list[tuple[float, float]], list(grid.columns))
    cells = {f"({float(f)}, {float(lr)})": grid[(f, lr)].to_numpy() for f, lr in columns}
    pair = closest_pair(cells, MSE)
    better, other, gap = pair.better, pair.other, pair.gap
    first, second, printed_gap, wins, hl = CLOSEST_08[study]
    assert (better, other) == (first, second)
    assert matches_printed(gap, printed_gap)
    assert matches_printed(100 * seed_wins(cells[better], cells[other], MSE).share_a, wins)
    assert matches_printed(hodges_lehmann(cells[better] - cells[other]).estimate, hl)
    assert np.isfinite(gap)

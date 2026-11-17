"""Regression tests of the variance components against study 08.

Sources: eeha_tex/05_variance_decomposition.tex, 08_variance_sources.tex and 12_appendix.tex.
"""

import numpy as np
import pytest
from numpy.typing import NDArray
from published import matches_printed

from tetera import components

# Initialization, order and interaction shares (%) with their Bootstrap 95 % intervals (20,000
# resamples of rows and columns). The verifier allows 0.6 units of the last printed digit at the
# interval limits.
FACTORIAL_08 = {
    "BourginMLP": (("43.2", 29, 57, 0), ("45.4", 32, 59, 0), ("11.4", 9, 15, 0)),
    "LinearLogistic": (("96.1", 93, 98, 0), ("3.6", 2.1, 6.2, 1), ("0.2", 0.17, 0.35, 2)),
    "ContextDepNet": (("85.5", 75, 92, 0), ("8.2", 4, 16, 0), ("6.3", 4, 11, 0)),
    "SparseMLP": (("54.5", 42, 67, 0), ("38.5", 26, 51, 0), ("7.0", 5, 9, 0)),
}


@pytest.mark.parametrize("model", list(FACTORIAL_08))
def test_factorial_decomposition(
    cpc18_factorial: dict[str, NDArray[np.float64]], model: str
) -> None:
    result = components.seed_factorial(
        cpc18_factorial[model], n_resamples=20_000, rng=71
    ).components
    assert result.ci is not None
    shares = (result.row_share, result.column_share, result.interaction_share)
    for share, name, (printed, low, high, digits) in zip(
        shares, ("init", "order", "interaction"), FACTORIAL_08[model], strict=True
    ):
        assert matches_printed(100 * share, printed), name
        lo, hi = result.ci[name]
        tolerance = 0.6 * 10.0**-digits
        assert abs(100 * lo - low) <= tolerance, name
        assert abs(100 * hi - high) <= tolerance, name
    largest_gap = max(abs(a - b) for a, b in zip(result.ss_shares, shares, strict=True))
    assert round(100 * largest_gap, 1) <= 0.4


def test_factorial_totals(cpc18_factorial: dict[str, NDArray[np.float64]]) -> None:
    totals = {m: components.two_way_components(g).total for m, g in cpc18_factorial.items()}
    assert matches_printed(totals["LinearLogistic"], "0.0040")
    assert matches_printed(totals["BourginMLP"], "0.0146")
    assert matches_printed(max(totals.values()) / min(totals.values()), "3.6")
    bourgin = components.two_way_components(cpc18_factorial["BourginMLP"])
    assert matches_printed(bourgin.column, "0.0066")


def test_slicing_of_bourgin_mlp(cpc18_factorial: dict[str, NDArray[np.float64]]) -> None:
    slicing = components.seed_factorial(cpc18_factorial["BourginMLP"], n_resamples=0).slicing
    assert slicing.diagonal_sd is not None
    printed = {
        "rows_only_mean": "0.088",
        "columns_only_mean": "0.090",
        "row_means_sd": "0.080",
        "column_means_sd": "0.082",
        "diagonal_sd": "0.126",
        "full_sd": "0.119",
    }
    for name, value in printed.items():
        assert matches_printed(getattr(slicing, name), value), name
    assert matches_printed(slicing.rows_only_range[0], "0.059")
    assert matches_printed(slicing.rows_only_range[1], "0.121")


def test_screening_of_smaller_grids(cpc18_factorial: dict[str, NDArray[np.float64]]) -> None:
    grid = cpc18_factorial["BourginMLP"]
    for size, (low, high) in ((10, (22, 68)), (20, (33, 57))):
        result = components.factorial_screening(grid, size, n_resamples=4000, rng=17)
        assert abs(100 * result.column_share[0] - low) <= 1.5
        assert abs(100 * result.column_share[1] - high) <= 1.5


# eeha_tex/08_variance_sources.tex: sigma_seed, sigma_test and their ratio.
SOURCES_08 = {
    "BEAST_GB": ("0.007", "0.094", "13.7"),
    "PsychForest": ("0.013", "0.127", "10.1"),
    "LinearLogistic": ("0.067", "0.183", "2.7"),
    "SparseMLP": ("0.065", "0.138", "2.1"),
    "ContextDepNet": ("0.071", "0.137", "1.9"),
    "BourginMLP": ("0.122", "0.148", "1.2"),
}


@pytest.mark.parametrize("model", list(SOURCES_08))
def test_seed_against_test_sampling(
    cpc18_runs: dict[str, NDArray[np.float64]],
    cpc18_perproblem: dict[str, NDArray[np.float64]],
    model: str,
) -> None:
    result = components.seed_vs_test(cpc18_runs[model], cpc18_perproblem[model])
    sigma_seed, sigma_test, ratio = SOURCES_08[model]
    assert matches_printed(result.sigma_seed, sigma_seed)
    assert matches_printed(result.sigma_test, sigma_test)
    assert matches_printed(result.ratio, ratio)
    assert result.dominant == "test_sampling"


def test_concentration_over_problems(cpc18_perproblem: dict[str, NDArray[np.float64]]) -> None:
    networks = ("LinearLogistic", "BourginMLP", "ContextDepNet", "SparseMLP")
    results = {m: components.item_concentration(cpc18_perproblem[m]) for m in networks}
    summed = [round(100 * r.share_of_summed_variance[10]) for r in results.values()]
    aggregate = [round(100 * r.share_of_aggregate_variance[10]) for r in results.values()]
    rho = [r.spearman_variance_mean for r in results.values()]
    assert (min(summed), max(summed)) == (77, 90)
    assert (min(aggregate), max(aggregate)) == (80, 91)
    assert round(100 * results["BourginMLP"].share_of_summed_variance[5]) == 52
    assert matches_printed(min(rho), "0.83")
    assert matches_printed(max(rho), "0.91")

"""Regression tests of the cross-machine comparison against study 06.

Sources: eeha_tex/08_cross_machine.tex:16-21 (summary by model) and eeha_tex/12_appendix.tex:481-486
(transfer probabilities, from a resampling null of 40,000 replicates).
"""

import pandas as pd
import pytest
from published import matches_printed, matches_simulated

from tetera import Metric
from tetera.reproducibility import compare_machines

PERCENT = Metric("accuracy (%)", higher_is_better=True, bounds=(0.0, 100.0))
STATISTICS = ("mean", "median", "q90", "q95", "q99", "best")

# cells, seeds, seed SD, range of the mean, of the P90 and of the best run, median Spearman, % of
# inverted seed pairs; then the transfer p of mean, median, P90, P95, P99 and best run.
CROSS_06 = {
    "SimplePerceptron": ((7, 200, "0.12", "0.00", "0.00", "0.00", "1.00", "0"), ("1.00",) * 6),
    "HiddenLayerPerceptron": (
        (7, 200, "0.12", "0.02", "0.07", "0.08", "0.08", "47"),
        ("0.60", "0.92", "0.004", "0.39", "0.66", "0.09"),
    ),
    "CNN_3L": (
        (7, 100, "0.04", "0.01", "0.02", "0.05", "0.19", "43"),
        ("0.71", "0.74", "0.67", "0.33", "0.20", "0.28"),
    ),
    "DNN_6L": (
        (7, 100, "0.16", "0.05", "0.04", "0.12", "0.05", "48"),
        ("0.21", "0.83", "0.71", "0.93", "0.50", "0.61"),
    ),
    "CNN_14L": (
        (7, 100, "0.08", "0.02", "0.02", "0.09", "0.05", "48"),
        ("0.77", "0.61", "0.81", "0.08", "0.07", "0.06"),
    ),
    "CNN_14L_B10": (
        (3, 50, "0.07", "0.01", "0.01", "0.03", "0.04", "48"),
        ("0.78", "0.59", "0.73", "0.91", "0.73", "0.54"),
    ),
}


@pytest.mark.parametrize("model", list(CROSS_06))
def test_cross_machine_tables_of_study_06(gpu06_runs: pd.DataFrame, model: str) -> None:
    rows = gpu06_runs[gpu06_runs["model"] == model]
    cells = sorted(rows["cell"].unique())
    seeds = sorted(set.intersection(*(set(rows[rows["cell"] == c]["seed"]) for c in cells)))
    runs = {
        c: 100 * rows[rows["cell"] == c].set_index("seed").loc[seeds, "accuracy"].to_numpy()
        for c in cells
    }
    result = compare_machines(runs, PERCENT, statistics=STATISTICS, n_resamples=40_000, rng=1)
    summary, transfer = CROSS_06[model]
    assert (len(result.machines), result.n_seeds) == summary[:2]
    computed = (
        result.seed_sd,
        result.ranges["mean"],
        result.ranges["q90"],
        result.ranges["best"],
        result.spearman_median,
        100 * result.inverted_share,
    )
    for value, printed in zip(computed, summary[2:], strict=True):
        assert matches_printed(value, str(printed)), printed
    for name, printed in zip(STATISTICS, transfer, strict=True):
        assert matches_simulated(
            result.transfer_p[name], printed, n_resamples=40_000, n_resamples_published=40_000
        ), name

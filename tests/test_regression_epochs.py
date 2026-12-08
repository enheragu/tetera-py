"""Regression: the sensitivity table of the MNIST study from the deposited per-epoch curves.

The MNIST study read each run at the epoch selected on the test set, with a patience of 10 epochs, and
bounded the optimism of that choice with the last epoch of each run (its sensitivity table, MNIST
rows). The same values come out of the stored curves with :mod:`tetera.epochs`.
"""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest
from published import matches_printed

from tetera import epochs
from tetera.metric import Metric

DATA = Path(__file__).resolve().parent / "data"
ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))

# Runs, mean at the selected and at the last epoch, mean and median difference, and the change of
# the mean when a patience of 7 is emulated instead of 10, all in accuracy points.
SENSITIVITY_MNIST = {
    "SimplePerceptron": ("50", "92.41", "92.06", "0.35", "0.33", "-0.06"),
    "HiddenLayerPerceptron": ("50", "98.10", "97.81", "0.29", "0.23", "-0.09"),
    "DNN_6L": ("50", "98.24", "97.78", "0.46", "0.37", "-0.17"),
    "CNN_3L": ("50", "99.33", "99.20", "0.13", "0.13", "-0.02"),
    "CNN_4L": ("50", "99.41", "99.28", "0.13", "0.12", "-0.02"),
    "CNN_5L": ("50", "99.59", "99.49", "0.10", "0.08", "-0.02"),
    "CNN_14L": ("50", "99.50", "99.33", "0.17", "0.15", "-0.07"),
    "BatchNormMaxoutNetInNet": ("400", "99.22", "99.09", "0.13", "0.12", "-0.07"),
}


@pytest.fixture(scope="module")
def curves() -> pd.DataFrame:
    """The deposited curves of the main runs, read through a JSON Lines file like the deposit."""
    with gzip.open(DATA / "mnist_main_curves.jsonl.gz", "rt", encoding="utf-8") as handle:
        assert all("test_accuracy" in json.loads(line) for line in handle)
    table = epochs.read_curves(DATA / "mnist_main_curves.jsonl.gz", run_id="trial_id")
    renamed: pd.DataFrame = table.rename(columns={"model": "condition"})
    return renamed


def test_selected_against_last_epoch(curves: pd.DataFrame) -> None:
    table = epochs.selection_gap(curves, "test_accuracy", ACC)
    assert (table["mean_epochs_after"] == 10).all()
    for model, (runs, selected, last, mean, median, _) in SENSITIVITY_MNIST.items():
        row = table.loc[model]
        assert matches_printed(row["n_runs"], runs), model
        assert matches_printed(100 * row["mean_selected"], selected), model
        assert matches_printed(100 * row["mean_last"], last), model
        assert matches_printed(100 * row["mean_gap"], mean), model
        assert matches_printed(100 * row["median_gap"], median), model


def test_patience_seven_against_ten(curves: pd.DataFrame) -> None:
    ten = epochs.emulate_early_stopping(curves, "test_accuracy", ACC, 10, value="test_accuracy")
    assert ten["stopped"].all()
    seven = epochs.emulate_early_stopping(curves, "test_accuracy", ACC, 7, value="test_accuracy")
    model = curves.groupby("run_id")["condition"].first()
    change = 100 * (
        seven.groupby(seven["run_id"].map(model))["value"].mean()
        - ten.groupby(ten["run_id"].map(model))["value"].mean()
    )
    for name, expected in SENSITIVITY_MNIST.items():
        assert matches_printed(change[name], expected[5]), name

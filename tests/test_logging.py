"""The log says what each analysis does, and the package configures no handler.

One section per module. Each test reads the records of ``tetera.<module>`` with ``caplog`` and
checks their text and numbers, worked out by hand or from the result they describe. The level is
set inside each test: set in a fixture, it would not reach the handler of the test call, which
keeps the ``log_level`` of the configuration.
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tetera import (
    Metric,
    ablation,
    checks,
    compare,
    components,
    defaults,
    describe,
    epochs,
    io,
    planning,
    ranking,
    reproducibility,
)

SCORE = Metric("score", higher_is_better=True)
ACCURACY = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
RUNS = np.linspace(0.0, 1.0, 21)
SEEDS = np.array([0.90, 0.91, 0.93, 0.92, 0.95, 0.94, 0.89, 0.96])
DEBUG, INFO = logging.DEBUG, logging.INFO


def records(caplog: pytest.LogCaptureFixture, module: str) -> list[tuple[int, str]]:
    """Return the level and message of each record of ``tetera.<module>``, and clear the capture."""
    found = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == f"tetera.{module}"
    ]
    caplog.clear()
    return found


def messages(caplog: pytest.LogCaptureFixture, module: str, level: int = INFO) -> list[str]:
    """Return the messages of ``tetera.<module>`` at ``level``, and clear the capture."""
    return [message for found, message in records(caplog, module) if found == level]


def _curves() -> pd.DataFrame:
    """Two runs of four epochs with a validation and a test column, as in ``test_epochs``."""
    table: pd.DataFrame = pd.DataFrame(
        {
            "run_id": ["a"] * 4 + ["b"] * 4,
            "epoch": [1, 2, 3, 4] * 2,
            "val": [0.5, 0.7, 0.7, 0.6, 0.4, 0.45, 0.3, 0.2],
            "test": [0.6, 0.65, 0.8, 0.62, 0.5, 0.55, 0.52, np.nan],
            "loss": [1.0, 0.8, 0.9, 0.95, 1.2, 1.1, 1.0, 0.9],
            "condition": ["x"] * 4 + ["y"] * 4,
            "seed": [1] * 4 + [2] * 4,
        }
    )
    return table


# package


def test_importing_the_package_configures_no_handler() -> None:
    # A fresh interpreter, because pytest attaches its own handlers to the root logger.
    code = """
import logging

root = logging.getLogger()
before = (list(root.handlers), root.level)
import tetera
from tetera import compare

assert (list(root.handlers), root.level) == before
package = logging.getLogger("tetera")
assert [type(handler).__name__ for handler in package.handlers] == ["NullHandler"]
assert package.level == logging.NOTSET and package.propagate
for name, child in logging.root.manager.loggerDict.items():
    if name.startswith("tetera.") and isinstance(child, logging.Logger):
        assert child.handlers == [] and child.level == logging.NOTSET, name
compare.sign_flip_test([0.4, 1.2, 0.8, 0.1, 0.9])
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert (done.stdout, done.stderr) == ("", "")


# ablation


def test_two_way_anova_logs_the_design_and_a_missing_residual(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    a, b = ["off", "off", "on", "on"] * 2, ["off"] * 4 + ["on"] * 4
    values = [0.90, 0.92, 0.94, 0.96, 0.91, 0.93, 0.96, 0.98]
    ablation.two_way_anova(values, a, b, names=("augment", "warmup"))
    # Unbalanced, with a block of three seeds, the third of them one run short: 11 runs minus
    # 3 effects and 3 blocks leave 5 residual degrees of freedom.
    ablation.two_way_anova(
        [0.1, 0.4, 0.3, 0.8, 0.2, 0.5, 0.35, 0.9, 0.15, 0.45, 0.3],
        (["x", "x", "y", "y"] * 3)[:11],
        (["p", "q", "p", "q"] * 3)[:11],
        block=[1] * 4 + [2] * 4 + [3] * 3,
        ss_type=3,
    )
    # Deterministic runs that repeat within each cell leave no residual.
    ablation.two_way_anova(
        [1, 1, 2, 2, 3, 3, 5, 5], ["x", "x", "y", "y"] * 2, ["p"] * 4 + ["q"] * 4
    )
    assert messages(caplog, "ablation") == [
        (
            "two-way analysis of variance of 8 runs: augment with 2 levels, warmup with 2 levels, "
            "4 cells, balanced; type 2 sums of squares, no blocks, 4 residual degrees of freedom"
        ),
        (
            "two-way analysis of variance of 11 runs: A with 2 levels, B with 2 levels, 4 cells, "
            "unbalanced; type 3 sums of squares, 3 blocks, 5 residual degrees of freedom"
        ),
        (
            "two-way analysis of variance of 8 runs: A with 2 levels, B with 2 levels, 4 cells, "
            "balanced; type 2 sums of squares, no blocks, 4 residual degrees of freedom; no "
            "residual variance, so each F is infinite or undefined"
        ),
    ]
    # The simple effects fit the full two-way model, and say so.
    ablation.simple_effects(values, a, b)
    assert messages(caplog, "ablation") == [
        (
            "two-way analysis of variance of 8 runs: A with 2 levels, B with 2 levels, 4 cells, "
            "balanced; type 2 sums of squares, no blocks, 4 residual degrees of freedom"
        )
    ]


def test_main_effects_anova_logs_the_cells_it_observed(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    generator = np.random.default_rng(0)
    ablation.main_effects_anova(
        generator.normal(0.0, 1.0, 12), {"lr": ["s", "l"] * 6, "bs": [8, 16, 32] * 4}
    )
    ablation.main_effects_anova(
        [0.3, 0.1, 0.4, 0.2, 0.6], {"lr": ["s", "l", "s", "l", "s"], "bs": [8, 16, 32, 8, 16]}
    )
    # Exactly additive values: the main effects explain everything.
    ablation.main_effects_anova(
        [1, 2, 1, 2, 3, 4, 3, 4], {"lr": ["s", "l"] * 4, "bs": [8] * 4 + [16] * 4}
    )
    assert messages(caplog, "ablation") == [
        (
            "main-effects analysis of variance of 12 observations: levels per factor "
            "{'lr': 2, 'bs': 3}, 6 of 6 cells observed, balanced; type 2 sums of squares, "
            "8 residual degrees of freedom"
        ),
        (
            "main-effects analysis of variance of 5 observations: levels per factor "
            "{'lr': 2, 'bs': 3}, 5 of 6 cells observed, unbalanced; type 2 sums of squares, "
            "1 residual degrees of freedom"
        ),
        (
            "main-effects analysis of variance of 8 observations: levels per factor {'lr': 2, "
            "'bs': 2}, 4 of 4 cells observed, balanced; type 2 sums of squares, 5 residual degrees "
            "of freedom; no residual variance, so each F is infinite or undefined"
        ),
    ]


def test_one_way_anova_and_icc_log_their_test_and_degenerate_case(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    ablation.one_way_anova({"a": [0.90, 0.91, 0.92], "b": [0.93, 0.95, 0.97, 0.96]})
    ablation.one_way_anova({"a": [0.9, 0.9], "b": [0.95, 0.95, 0.95]}, test="fisher")
    ablation.icc_3_1([[1.0, 1.1], [2.0, 2.1], [3.0, 3.2]], alpha=0.1)
    ablation.icc_3_1([[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
    assert messages(caplog, "ablation") == [
        "one-way analysis of variance of 2 groups, 7 runs in all (3 to 4 per group): test=welch",
        (
            "one-way analysis of variance of 2 groups, 5 runs in all (2 to 3 per group): "
            "test=fisher; no spread within the groups, so F is infinite"
        ),
        "ICC(3,1) of 3 seeds by 2 conditions, exact F interval at level 0.9",
        (
            "ICC(3,1) of 3 seeds by 2 conditions: no residual variance, so the ICC is 1 and its "
            "interval a single point"
        ),
    ]


def test_sequential_ablation_logs_its_setup_and_each_start(
    caplog: pytest.LogCaptureFixture,
) -> None:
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
    caplog.set_level(logging.CRITICAL, logger="tetera")
    quiet = ablation.sequential_ablation_risk(cells, SCORE, n_runs=2, n_resamples=300, rng=0)
    caplog.set_level(logging.DEBUG, logger="tetera")
    logged = ablation.sequential_ablation_risk(cells, SCORE, n_runs=2, n_resamples=300, rng=0)
    # The log draws no random numbers, so the result does not depend on it.
    assert logged.to_dict() == quiet.to_dict()
    assert messages(caplog, "ablation") == [
        (
            "sequential ablation over a 2 by 2 grid of A and B: target (a2, b2) by best_mean, 2 "
            "runs per cell, method=montecarlo, family=normal, 300 simulated searches from each of "
            "4 starts"
        )
    ]
    ablation.sequential_ablation_risk(cells, SCORE, n_runs=2, n_resamples=300, rng=0)
    # One line per start, none per simulated search.
    assert messages(caplog, "ablation", DEBUG) == [
        f"start {start}: 300 of 300 searches reach the target"
        for start in ("A = a1", "A = a2", "B = b1", "B = b2")
    ]


# checks


def test_run_checks_logs_what_ran_and_what_it_found(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    checks.run_checks(reported=["n_runs"], environment={})
    assert messages(caplog, "checks") == [
        (
            "ran 2 checks ['environment', 'reporting'], left out ['duplicated_seeds', "
            "'seed_streams', 'selection', 'family', 'unresolved_pairs', 'variance_homogeneity', "
            "'runs_for_difference', 'protocol_consistency', 'selection_rule'] for lack of inputs; "
            "findings by level: error 0, warning 2, information 0, of which 0 say a check could "
            "not run on the data"
        )
    ]
    # One run per condition: neither the family nor the unresolved pairs can be checked
    checks.run_checks(metric=SCORE, groups={"a": [1.0], "b": [2.0]})
    assert messages(caplog, "checks") == [
        (
            "ran 2 checks ['family', 'unresolved_pairs'], left out ['duplicated_seeds', "
            "'seed_streams', 'selection', 'variance_homogeneity', 'runs_for_difference', "
            "'protocol_consistency', 'selection_rule', 'environment', 'reporting'] for lack of "
            "inputs; findings by level: error 0, warning 0, information 2, of which 2 say a check "
            "could not run on the data"
        )
    ]


def test_variance_homogeneity_logs_the_conditions_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    a, b = [1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 1.5, 2.0, 2.5, 3.0]
    checks.check_variance_homogeneity({"a": a, "b": b, "c": [1.0, 2.0]}, SCORE)
    p_value = stats.levene(a, b, center="median").pvalue
    assert messages(caplog, "checks") == [
        (
            "spread of 2 conditions by the Brown-Forsythe test, 1 with fewer than 3 runs left out: "
            f"p = {p_value:.3g}"
        )
    ]


# compare


def test_compare_logs_the_test_and_the_standard_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    compare.compare([0.91, 0.92, 0.93, 0.92], [0.88, 0.89, 0.90, 0.89], ACCURACY)
    # Both variances are 0.0002 / 3, so the Welch error is sqrt(2 * 0.0002 / 3 / 4) = 0.01 / sqrt(3)
    assert messages(caplog, "compare") == [
        (
            "difference of 4 and 4 runs: welch test (the default), t distribution, "
            "standard error 0.0057735"
        )
    ]
    compare.compare([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], SCORE, test="student")
    assert messages(caplog, "compare") == [
        (
            "difference of 3 and 3 runs: student test, t distribution, standard error 0: "
            "no spread, so the intervals collapse on the estimate"
        )
    ]
    # The differences 1, 0, 2 have SD 1, so the error is 1 / sqrt(3)
    compare.compare([1.0, 2.0, 3.0], [0.0, 2.0, 1.0], SCORE, paired=True, distribution="z")
    assert messages(caplog, "compare") == [
        (
            "difference of 3 and 3 runs: paired_t test (the default), z distribution, "
            "standard error 0.57735"
        )
    ]


def test_hodges_lehmann_logs_how_its_interval_was_obtained(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    # Nine differences: P(T+ <= 5) = 10 / 512, so the interval drops 5 Walsh averages at each end
    # and keeps the 6th, with level 1 - 20 / 512.
    compare.hodges_lehmann([0.4, 1.2, 0.8, -0.1, 0.9, 1.5, 0.3, 0.7, 1.1])
    assert messages(caplog, "compare") == [
        (
            "interval of the Hodges-Lehmann estimate of 9 differences: exact signed-rank "
            "distribution (the limit of the exact one is 300 differences), Walsh averages 6 from "
            "each end, achieved level 0.9609"
        )
    ]
    large = compare.hodges_lehmann(np.random.default_rng(0).normal(1.0, 1.0, 301))
    (message,) = messages(caplog, "compare")
    assert message.startswith(
        "interval of the Hodges-Lehmann estimate of 301 differences: normal approximation of the "
        "signed-rank distribution (the limit of the exact one is 300 differences)"
    )
    assert message.endswith(f"achieved level {large.level:.4g}")
    compare.hodges_lehmann([0.4, 1.2, 0.8, -0.1], method="bootstrap", n_resamples=50, rng=0)
    assert messages(caplog, "compare") == [
        (
            "interval of the Hodges-Lehmann estimate of 4 differences: bootstrap, 50 resamples, "
            "level 0.95"
        )
    ]


def test_sign_flip_logs_whether_it_enumerates_or_samples(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    compare.sign_flip_test([0.4, 1.2, 0.8, 0.1, 0.9])
    assert messages(caplog, "compare") == ["sign-flip test of 5 differences: all 32 sign patterns"]
    compare.sign_flip_test(np.arange(1, 18) / 10, n_resamples=100, rng=0)
    assert records(caplog, "compare") == [
        (
            INFO,
            "sign-flip test of 17 differences: 100 sampled sign patterns (all of them up to 16)",
        ),
        (DEBUG, "sign patterns 1 to 100 of 100"),
    ]


def test_unit_and_item_contrasts_log_what_they_keep(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    nan = np.nan
    # The third unit has no runs; the second has one seed, so there is no fixed-effects estimand
    compare.unit_contrast([[1, 2, 3], [2, nan, nan], [nan, nan, nan], [0.5, 1, 1.5]])
    assert messages(caplog, "compare") == [
        (
            "unit contrast over 3 of 4 units, with 1 to 3 seeds each; the fixed-effects "
            "estimand and the heterogeneity are left out (units with one seed: 1)"
        )
    ]
    compare.unit_contrast([[1, 2, 3], [2, 3, 5]])
    assert messages(caplog, "compare") == [
        (
            "unit contrast over 2 of 2 units, with 3 to 3 seeds each; the fixed-effects "
            "estimand and the heterogeneity are computed (units with one seed: 0)"
        )
    ]
    # Three runs of one unit give 3 * 2 ordered pairs; the unit with one run is left out
    compare.gain_vs_seed_noise([[1, 2, 3], [4, nan, nan]], [0.5])
    assert messages(caplog, "compare") == [
        (
            "seed-noise gains from 6 ordered pairs of runs in 1 of 2 units; units with fewer "
            "than 2 runs left out"
        )
    ]
    # Items 1 and 4 are right only in a, item 5 only in b
    compare.paired_items([1, 1, 0, 1, 0], [0, 1, 0, 0, 1])
    assert messages(caplog, "compare") == [
        "sign-flip test of 5 differences: all 32 sign patterns",
        (
            "item-level comparison of 5 items (strata: 1), with the exact McNemar test on 2 and 1 "
            "discordant items"
        ),
    ]
    compare.paired_items(
        [0.5, 0.2, 0.9, 0.4], [0.1, 0.3, 0.6, 0.4], strata=["f1", "f1", "f2", "f2"]
    )
    assert messages(caplog, "compare") == [
        "sign-flip test of 4 differences: all 16 sign patterns",
        (
            "item-level comparison of 4 items (strata: 2); the scores are not binary, so there "
            "is no McNemar test"
        ),
    ]


# epochs


def test_read_curves_logs_what_it_read_and_from_where(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    path = tmp_path / "curves.csv"
    path.write_text("run,ep,acc\n2,1,0.3\n1,2,0.2\n1,1,0.1\n", encoding="utf-8")
    epochs.read_curves(_curves())
    epochs.read_curves(path, run_id="run", epoch="ep")
    assert messages(caplog, "epochs") == [
        (
            "read 2 runs, 8 epochs in all, from a data frame; columns: "
            "['run_id', 'epoch', 'val', 'test', 'loss', 'condition', 'seed']"
        ),
        f"read 2 runs, 3 epochs in all, from {path}; columns: ['run_id', 'epoch', 'acc']",
    ]
    lists = pd.DataFrame({"trial_id": [7, 8], "acc": [[0.9, 0.95], [0.8, 0.85]]})
    epochs.read_curves(lists, run_id="trial_id")
    assert messages(caplog, "epochs", DEBUG) == [
        "one list per metric in each of 2 runs: ['acc']; epochs numbered from 1"
    ]
    epochs.read_curves(lists, run_id="trial_id")
    assert messages(caplog, "epochs") == [
        "read 2 runs, 4 epochs in all, from a data frame; columns: ['run_id', 'epoch', 'acc']"
    ]


def test_readers_log_one_line_per_file_and_read_many_one_for_the_stack(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    lightning = tmp_path / "version_0" / "metrics.csv"
    lightning.parent.mkdir()
    lightning.write_text(
        "epoch,step,train_loss,val_acc\n0,10,0.9,\n0,19,,0.5\n1,29,0.7,\n1,39,,0.6\n",
        encoding="utf-8",
    )
    state = tmp_path / "checkpoint" / "trainer_state.json"
    state.parent.mkdir()
    history = [
        {"epoch": 1.0, "loss": 0.9},
        {"epoch": 1.0, "eval_acc": 0.5},
        {"epoch": 2.0, "loss": 0.7},
        {"epoch": 2.0, "eval_acc": 0.6},
    ]
    state.write_text(json.dumps({"log_history": history}), encoding="utf-8")
    epochs.read_lightning_csv(lightning)
    epochs.read_hf_trainer_state(state)
    assert messages(caplog, "epochs", DEBUG) == [
        "merged 4 logged rows into 2 epochs",
        "merged 4 logged entries into 2 epochs",
    ]
    epochs.read_lightning_csv(lightning)
    epochs.read_hf_trainer_state(state)
    # One line for the file each reader read, none for the table it builds from it.
    assert messages(caplog, "epochs") == [
        (
            f"read 1 run, 2 epochs in all, from {lightning}; columns: "
            "['run_id', 'epoch', 'train_loss', 'val_acc']"
        ),
        (
            f"read 1 run, 2 epochs in all, from {state}; columns: "
            "['run_id', 'epoch', 'loss', 'eval_acc']"
        ),
    ]
    paths = []
    for seed in (1, 2):
        keras = tmp_path / f"seed{seed}" / "log.csv"
        keras.parent.mkdir()
        keras.write_text("epoch,acc,loss\n0,0.5,1.0\n1,0.6,0.8\n2,0.7,0.7\n", encoding="utf-8")
        paths.append(keras)
    epochs.read_many(paths, epochs.read_keras_csv, meta=lambda p: {"seed": int(p.parent.name[-1])})
    stacked = records(caplog, "epochs")
    # Read one by one, each file is a line; stacked, the files are the detail of one line.
    summary = (
        "stacked 2 runs from 2 paths read with read_keras_csv; columns: "
        "['run_id', 'epoch', 'acc', 'loss', 'seed']"
    )
    assert [message for level, message in stacked if level == INFO] == [summary]
    assert [message for level, message in stacked if level == DEBUG] == [
        f"read 1 run, 3 epochs in all, from {keras}; columns: ['run_id', 'epoch', 'acc', 'loss']"
        for keras in paths
    ]
    epochs.read_keras_csv(paths[0])
    assert messages(caplog, "epochs") == [
        f"read 1 run, 3 epochs in all, from {paths[0]}; columns: ['run_id', 'epoch', 'acc', 'loss']"
    ]


def test_reading_rules_log_the_rule_and_how_many_runs_it_moved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    curves = _curves()
    epochs.read_epoch(curves, "test")
    epochs.read_epoch(curves, "test", rule=2)
    epochs.read_epoch(curves, "test", rule="best", select_on="val", select_metric=ACCURACY)
    assert messages(caplog, "epochs") == [
        (
            "read 2 runs of 'test' at one epoch each: rule=last, select_on=None, "
            "higher_is_better=None; 0 read before their last epoch; per-run columns: ['condition', "
            "'seed']"
        ),
        (
            "read 2 runs of 'test' at one epoch each: rule=2, select_on=None, "
            "higher_is_better=None; 2 read before their last epoch; per-run columns: ['condition', "
            "'seed']"
        ),
        (
            "read 2 runs of 'test' at one epoch each: rule=best, select_on='val', "
            "higher_is_better=True; 2 read before their last epoch; per-run columns: "
            "['condition', 'seed']"
        ),
    ]
    # Both runs peak at epoch 2 of 4, so neither is read at its last epoch.
    epochs.selection_gap(curves, "val", ACCURACY, by=None)
    assert messages(caplog, "epochs") == [
        (
            "read 2 runs of 'val' at one epoch each: rule=best, select_on='val', "
            "higher_is_better=True; 2 read before their last epoch; per-run columns: "
            "['condition', 'seed']"
        ),
        (
            "gap between the best and the last epoch of 'val': 2 runs in 1 groups, 0 of them read "
            "at their last epoch"
        ),
    ]
    # With a patience of 1 both runs stop at epoch 3; with 5 neither stops.
    epochs.emulate_early_stopping(curves, "val", ACCURACY, 1, value="test")
    epochs.emulate_early_stopping(curves, "val", ACCURACY, 5, min_delta=0.01)
    assert messages(caplog, "epochs") == [
        (
            "early stopping replayed on 2 runs: monitor 'val', patience 1, min_delta 0; 2 stop "
            "before their curve ends"
        ),
        (
            "early stopping replayed on 2 runs: monitor 'val', patience 5, min_delta 0.01; 0 stop "
            "before their curve ends"
        ),
    ]


# planning


def test_the_log_follows_the_search_of_the_runs_for_a_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    planning.n_runs_for_difference(1.0, 1.0)
    assert records(caplog, "planning") == []  # the normal rule searches nothing
    planning.n_runs_for_difference(1.0, 1.0, method="t")
    assert records(caplog, "planning") == [
        (
            DEBUG,
            (
                "searching the runs per condition for an exact t power of 0.8: start at 15, from "
                "the normal approximation 15.7"
            ),
        ),
        (DEBUG, "exact t power below 0.8 with 15 runs per condition"),
        (DEBUG, "exact t power below 0.8 with 16 runs per condition"),
        (DEBUG, "search ends at 17 runs per condition, with an exact t power of 0.807"),
    ]
    caplog.clear()
    # With a low power the normal rule starts too high, and the search walks down.
    result = planning.n_runs_for_difference(1.0, 0.1, power=0.06, method="t")
    steps = [message for _, message in records(caplog, "planning")]
    assert steps[1] == "exact t power of 0.06 reached with 31 runs per condition"
    assert steps[-2] == f"exact t power of 0.06 reached with {result.n_runs} runs per condition"
    assert steps[-1].startswith(f"search ends at {result.n_runs} runs per condition")


def test_the_log_tells_when_the_root_search_widens(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    planning.min_detectable_effect(8, 2 / 5)
    assert records(caplog, "planning") == []
    planning.min_detectable_effect(1, 1.0)
    assert records(caplog, "planning") == [
        (DEBUG, "the target power is not reached at 10: the root search widens tenfold")
    ]


def test_the_log_tells_what_the_simulated_power_settled_without_a_test(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    flat = [1.0, 1.0, 1.0]
    planning.power_by_simulation(flat, flat, 0.0, 3, n_resamples=10, rng=0)
    planning.power_by_simulation(RUNS, RUNS + 0.5, 0.25, 4, equal_var=True, n_resamples=10, rng=0)
    assert records(caplog, "planning") == [
        (
            INFO,
            (
                "power of the Welch t test by resampling: 10 comparisons of 3 runs per condition "
                "from 3 and 3 observed runs, with and without a shift of 0; 10 and 10 of them "
                "without spread in both conditions, settled without the test"
            ),
        ),
        (
            INFO,
            (
                "power of the Student t test by resampling: 10 comparisons of 4 runs per condition "
                "from 21 and 21 observed runs, with and without a shift of 0.25; 0 and 0 of them "
                "without spread in both conditions, settled without the test"
            ),
        ),
    ]


def test_the_log_follows_the_simulated_sampling_error(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    planning.sampling_error(RUNS, "mean", [5, 10])
    assert records(caplog, "planning") == []  # the analytical form simulates nothing
    monkeypatch.setattr(defaults, "CHUNK_DRAWS", 20)  # blocks of 4 sets of 5 runs, 2 of 10
    planning.sampling_error(RUNS, "quantile", [5, 10], method="montecarlo", n_resamples=10, rng=0)
    planning.sampling_error(RUNS, "sd", 10, method="bootstrap", n_resamples=3, rng=0)
    assert records(caplog, "planning") == [
        (
            INFO,
            (
                "standard error of the quantile by Monte Carlo from 21 observed runs: 10 sets of "
                "each of [5, 10] runs; family=normal, q=0.9"
            ),
        ),
        (DEBUG, "sets 1 to 4 of 10 with 5 runs"),
        (DEBUG, "sets 5 to 8 of 10 with 5 runs"),
        (DEBUG, "sets 9 to 10 of 10 with 5 runs"),
        (DEBUG, "sets 1 to 2 of 10 with 10 runs"),
        (DEBUG, "sets 3 to 4 of 10 with 10 runs"),
        (DEBUG, "sets 5 to 6 of 10 with 10 runs"),
        (DEBUG, "sets 7 to 8 of 10 with 10 runs"),
        (DEBUG, "sets 9 to 10 of 10 with 10 runs"),
        (
            INFO,
            (
                "standard error of the sd by Bootstrap from 21 observed runs: 3 sets of each of "
                "[10] runs; family=None, q=None"
            ),
        ),
        (DEBUG, "sets 1 to 2 of 3 with 10 runs"),
        (DEBUG, "sets 3 to 3 of 3 with 10 runs"),
    ]


def test_the_log_follows_the_subsample_study(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    planning.subsample_study(RUNS, np.mean, [5, 10], n_resamples=20, rng=0)
    planning.subsample_study(
        {"a": RUNS, "b": RUNS[::-1]},
        lambda runs: float(runs["a"].max() - runs["b"].max()),
        [4],
        replace=True,
        paired=True,
        n_resamples=3,
        rng=0,
    )
    assert records(caplog, "planning") == [
        (
            INFO,
            (
                "subsample study: 20 subsamples at each of [5, 10] runs, without replacement, from "
                "21 observed runs; estimate from all of them 0.5"
            ),
        ),
        (DEBUG, "drawing 20 subsamples of 5 runs"),
        (DEBUG, "drawing 20 subsamples of 10 runs"),
        (
            INFO,
            (
                "subsample study: 3 subsamples at each of [4] runs, with replacement, paired by "
                "position, from {'a': 21, 'b': 21} observed runs; estimate from all of them 0"
            ),
        ),
        (DEBUG, "drawing 3 subsamples of 4 runs"),
    ]


def test_the_log_tells_how_the_equivalence_probability_is_computed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    design = {"tau": 0.1, "sigma_w": 0.2, "n_seeds": 3, "n_units": 10, "margin": 0.3}
    planning.unit_equivalence_probability(**design)  # type: ignore[arg-type]
    planning.unit_equivalence_probability(
        **design,  # type: ignore[arg-type]
        method="montecarlo",
        n_resamples=100,
        rng=0,
    )
    assert records(caplog, "planning") == [
        (
            INFO,
            (
                "probability of equivalence within 0.3 with 10 units of 3 seeds: integral over the "
                "chi-square distribution of the sample variance"
            ),
        ),
        (
            INFO,
            (
                "probability of equivalence within 0.3 with 10 units of 3 seeds: 100 Monte Carlo "
                "draws of the mean and the variance"
            ),
        ),
    ]


# reproducibility


def test_the_log_follows_the_comparison_of_machines(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    monkeypatch.setattr(defaults, "CHUNK_DRAWS", 30)  # blocks of 2 resamples of 3 machines by 5
    machines = {"x": SEEDS[:5], "y": SEEDS[:5] + 0.001, "z": np.full(5, 0.92)}
    reproducibility.compare_machines(
        machines, ACCURACY, statistics=("mean", "q90"), n_resamples=5, rng=0
    )
    assert records(caplog, "reproducibility") == [
        (DEBUG, "mean: resamples 1 to 2 of 5"),
        (DEBUG, "mean: resamples 3 to 4 of 5"),
        (DEBUG, "mean: resamples 5 to 5 of 5"),
        (DEBUG, "q90: resamples 1 to 2 of 5"),
        (DEBUG, "q90: resamples 3 to 4 of 5"),
        (DEBUG, "q90: resamples 5 to 5 of 5"),
        (
            INFO,
            (
                "comparison of machines ['x', 'y', 'z'] on 5 seeds: statistics ['mean', 'q90'] "
                "against 5 resamples of the pooled runs; 2 of 3 pairs of machines left out of the "
                "seed order, for a machine without spread"
            ),
        ),
    ]


def test_the_log_tells_which_wilcoxon_test_the_machine_shift_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    many = np.linspace(0.5, 0.9, 60)
    shift = np.array([0, 0.01, 0, -0.005, 0.002, 0.003, -0.001, 0.004])
    reproducibility.machine_shift(SEEDS, SEEDS + shift, ACCURACY)
    reproducibility.machine_shift(many, many + np.linspace(-0.01, 0.02, 60), ACCURACY)
    reproducibility.machine_shift(many, many, ACCURACY)
    assert records(caplog, "reproducibility") == [
        (
            INFO,
            (
                "paired shift of 8 seeds between two machines: Wilcoxon signed-rank test (exact) "
                "on 6 nonzero differences, 2 zero differences left out"
            ),
        ),
        (
            INFO,
            (
                "paired shift of 60 seeds between two machines: Wilcoxon signed-rank test (normal "
                "approximation) on 60 nonzero differences, 0 zero differences left out"
            ),
        ),
        (
            INFO,
            (
                "paired shift of 60 seeds between two machines: Wilcoxon signed-rank test (not "
                "run, p-value 1) on 0 nonzero differences, 60 zero differences left out"
            ),
        ),
    ]


def test_the_log_tells_the_quantile_shift_and_its_floor(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    machines = {"x": SEEDS, "y": SEEDS + 0.01}
    first = reproducibility.quantile_shift_floor(machines, ACCURACY, n_resamples=20, rng=0)
    chosen = reproducibility.quantile_shift_floor(
        machines, ACCURACY, reference="y", q=0.5, n_resamples=20, rng=0
    )
    assert records(caplog, "reproducibility") == [
        (
            INFO,
            (
                "shift of the normal quantile at level 0.9 across 2 machines: 0.01, against a "
                f"floor of {first.floor:.6g}, the half-width of the Bootstrap interval on 'x', the "
                "first machine"
            ),
        ),
        (
            INFO,
            (
                "shift of the normal quantile at level 0.5 across 2 machines: 0.01, against a "
                f"floor of {chosen.floor:.6g}, the half-width of the Bootstrap interval on 'y'"
            ),
        ),
    ]


# --- describe, ranking, components and io ----------------------------------------------------------

TIED = [
    0.92, 0.87, 0.85, 0.82, 0.84, 0.86, 0.85, 0.84, 0.87, 0.88, 0.86, 0.87, 0.85, 0.92, 0.85,
    0.84, 0.88, 0.86, 0.81, 0.84, 0.86, 0.85, 0.86, 0.90, 0.86, 0.85, 0.87, 0.85, 0.86, 0.87,
]  # fmt: skip
"""Thirty runs on a grid of 0.01, with ties."""


def _runs() -> pd.DataFrame:
    """Two conditions of two runs each, with their seeds."""
    table: pd.DataFrame = pd.DataFrame(
        {"condition": ["a", "a", "b", "b"], "seed": [1, 2, 3, 4], "value": [0.1, 0.2, 0.3, 0.4]}
    )
    return table


def test_the_log_tells_what_describe_is_doing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    describe.fitted_quantile([0.97, 0.99, 0.995, 0.999, 0.98], 0.99, metric=ACCURACY)
    assert "clipped to the bounds of accuracy: 1" in caplog.text
    caplog.clear()
    describe.fitted_quantiles([[0.9, 0.99, 1.0], [0.5, 0.6, 0.7]], 0.9, metric=ACCURACY)
    assert "at level 0.9 of 2 sets of 3 runs; 1 clipped to the bounds" in caplog.text
    caplog.clear()
    describe.shapiro_p_without_ties(TIED, n_jitter=4000, rng=0)
    assert (
        "normality with ties: 30 runs take 9 values; noise of half the smallest step, 0.005"
        in caplog.text
    )
    assert "over 4000 noise draws; 95 % interval of that median" in caplog.text
    caplog.clear()
    groups = {"a": TIED[:15], "b": [value + 0.01 for value in TIED[15:]]}
    describe.family_check(
        groups, ACCURACY, families=("normal", "beta"), n_resamples=50, n_jitter=5, rng=0
    )
    assert (
        "family check of 30 runs in 2 groups at level 0.9: families ['normal', 'beta']"
        in caplog.text
    )
    assert "family beta: 30 runs fitted in 2 groups, 0 left out for its support" in caplog.text
    assert "normality of 2 groups with 30 runs: p-value from 50 simulated sets" in caplog.text
    caplog.clear()
    describe.quantile_ci(TIED, ACCURACY, n_resamples=20, rng=0)
    assert (
        "Bootstrap interval of the normal quantile at level 0.9: 20 resamples of 30 runs"
        in caplog.text
    )
    caplog.clear()
    describe.family_fit_test(TIED, ACCURACY, "normal", n_resamples=20, n_jitter=2, rng=0)
    assert (
        "fit test of the normal family on 30 runs: statistic ad, 20 samples of its null, ties broken with 2 draws"
        in caplog.text
    )
    caplog.clear()
    describe.family_discrimination(
        TIED, ACCURACY, families=("normal", "gamma"), n_resamples=20, rng=0
    )
    assert "can 30 runs tell ['normal', 'gamma'] apart: 20 simulated samples" in caplog.text


def test_the_log_tells_what_ranking_components_and_io_are_doing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tetera")
    a, b = [0.91, 0.93, 0.95, 0.92], [0.90, 0.92, 0.94, 0.915]
    ranking.misranking_probability(a, b, ACCURACY, 2, n_resamples=50, rng=0)
    assert (
        "order of 2 conditions with 2 runs each: statistic=best, method=montecarlo" in caplog.text
    )
    assert "reference order by best: ['a', 'b']" in caplog.text
    assert "resamples 1 to 50 of 50" in caplog.text
    assert "of 50 resamples, and tied without changing in 0" in caplog.text
    caplog.clear()
    ranking.misranking_exact(a, b, ACCURACY, 1, method="bootstrap")
    ranking.misranking_exact(a, b, ACCURACY, 2, statistic="mean")
    ranking.misranking_uncertainty(a, b, ACCURACY, 2, n_outer=3, rng=0)
    assert (
        "exact misranking of the best of 1 runs: order statistics of the observed runs"
        in caplog.text
    )
    assert "closed form of the difference of two normal means" in caplog.text
    assert (
        "uncertainty of the exact misranking: 3 resamples of the 4 and 4 observed runs"
        in caplog.text
    )
    caplog.clear()
    ranking.single_run_rank_changes(
        [a, b, [0.80, 0.82]], ACCURACY, [1, 2, 3], n_resamples=20, rng=0
    )
    assert (
        "rankings of 3 items from one run each: method=bootstrap, 20 resamples, 3 pairs"
        in caplog.text
    )
    caplog.clear()
    grid = [[0.912, 0.907, 0.915], [0.921, 0.903, 0.911]]
    result = components.two_way_components(grid, n_resamples=200, rng=0)
    assert (
        f"200 Bootstrap resamples of rows and columns, {result.n_degenerate} of them without spread"
        in caplog.text
    )
    components.factorial_screening(np.arange(16.0).reshape(4, 4) ** 2, 2, n_resamples=10, rng=0)
    assert (
        "screening with 10 subgrids of 2 by 2 from a 4 by 4 grid; 0 without spread" in caplog.text
    )
    generator = np.random.default_rng(0)
    first, second = generator.normal(0.8, 0.02, (5, 6)), generator.normal(0.8, 0.02, (5, 6))
    first[0, :5] = np.nan
    components.log_sd_ratio(first, second)
    assert (
        "log ratio of seed SDs: 4 of 5 units have two or more seeds in both conditions"
        in caplog.text
    )
    caplog.clear()
    table = io.read_runs(_runs().assign(seed=[1, 2, 2, 3]))
    io.paired(table)
    assert "read 4 runs of 2 conditions; columns: ['value', 'condition', 'seed']" in caplog.text
    assert "paired 2 conditions by seed: 1 of 3 seeds are in all of them" in caplog.text

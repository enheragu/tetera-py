"""Tests of the robustness fixes of the independent review of 0.1.0.

Each test covers one input that used to pass in silence, fail with an internal message, or give a
result whose meaning was unclear: unknown column names, missing labels, NumPy integers, ties in a
search, scales without spread, mismatched options and text that breaks a table format.
"""

import math
import platform
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tetera import (
    ablation,
    checks,
    compare,
    components,
    describe,
    environment,
    epochs,
    io,
    planning,
    report,
    seeding,
)
from tetera.exceptions import TeteraWarning
from tetera.metric import Metric

ACC = Metric("accuracy", higher_is_better=True)
RNG = np.random.default_rng(5)
A = 0.80 + 0.01 * RNG.standard_normal(12)
B = 0.79 + 0.01 * RNG.standard_normal(12)


def test_read_runs_rejects_unknown_names_missing_columns_and_conditions() -> None:
    frame = pd.DataFrame({"acc": [0.8, 0.81, 0.79], "condition": ["a", "a", "b"], "s": [1, 2, 1]})
    with pytest.raises(ValueError, match="not standard names"):
        io.read_runs(frame, columns={"value": "acc", "seeds": "s"})
    with pytest.raises(ValueError, match="no column 'sd' for 'seed'"):
        io.read_runs(frame, columns={"value": "acc", "seed": "sd"})
    missing = frame.assign(condition=["a", None, "b"])
    with pytest.raises(ValueError, match="needs a condition"):
        io.read_runs(missing, columns={"value": "acc", "seed": "s"})


def test_groups_and_paired_explain_ambiguous_tables() -> None:
    mixed = io.read_runs(pd.DataFrame({"value": [1.0, 2.0], "condition": [1, "1"]}))
    with pytest.raises(ValueError, match="same name as text"):
        io.groups(mixed)
    runs = io.read_runs(
        pd.DataFrame(
            {
                "value": [1.0, 2.0, 3.0, 4.0],
                "condition": ["a", "a", "b", "b"],
                "seed": [1, 1, 1, 1],
                "machine": ["m1", "m2", "m1", "m2"],
            }
        )
    )
    with pytest.raises(ValueError, match=r"select one value of \['machine'\]"):
        io.paired(runs)
    with pytest.raises(ValueError, match="no condition"):
        io.paired(runs, conditions=["x"])
    raw = pd.DataFrame({"value": [1.0, 2.0], "condition": ["a", "a"], "seed": [1, 1]})
    with pytest.raises(ValueError, match="repeats a seed"):
        io.paired(raw)


def test_metric_bounds_must_be_numbers() -> None:
    with pytest.raises(TypeError, match="lower bound must be a number"):
        Metric("a", higher_is_better=True, bounds=("0", 1.0))  # type: ignore[arg-type]


def test_seeding_rejects_a_string_of_names_and_fractional_seeds() -> None:
    with pytest.raises(TypeError, match="not one string"):
        seeding.spawn_streams(1, names="abc")
    with pytest.raises(ValueError, match="integer"):
        seeding.duplicated_seeds([1.0, 1.7])
    with pytest.raises(ValueError, match="integer"):
        seeding.duplicated_seeds([True, 2])
    assert seeding.duplicated_seeds([1.0, 1, 2]).n_duplicated == 1


def test_seed_pool_keeps_its_values() -> None:
    """The first seeds of a pool, fixed so that a change of Python or of the code shows."""
    assert seeding.seed_pool(2024, "cnn", size=5) == [
        392336814,
        691905950,
        644213404,
        3351922404,
        4054562685,
    ]


def test_environment_reads_the_cpu_model_when_the_processor_is_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor : 0\nmodel name\t: Test CPU 9000\n", encoding="utf-8")
    monkeypatch.setattr(platform, "processor", lambda: "")
    monkeypatch.setattr("tetera.environment.Path", lambda _: cpuinfo)
    hardware = environment.record(packages=())["hardware"]
    assert isinstance(hardware, dict)
    assert hardware["processor"] == "Test CPU 9000"
    cpuinfo.write_text("processor : 0\n", encoding="utf-8")
    assert environment._cpu_model() == ""
    monkeypatch.setattr("tetera.environment.Path", lambda _: tmp_path / "absent")
    assert environment._cpu_model() == ""


def test_family_check_warns_once_beyond_five_thousand_runs() -> None:
    values = np.random.default_rng(0).normal(0.8, 0.01, 5_001)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        describe.family_check(values, ACC, families=("normal",), rng=0)
    ours = [w for w in caught if issubclass(w.category, TeteraWarning)]
    assert len(ours) == 1
    assert "approximate beyond 5000" in str(ours[0].message)
    assert not [w for w in caught if not issubclass(w.category, TeteraWarning)]
    with pytest.warns(TeteraWarning, match="approximate"):
        describe.shapiro_p_without_ties(values)


def test_describe_records_resamples_and_serializes_fits() -> None:
    interval = describe.quantile_ci(A, ACC, q=0.9, n_resamples=300, rng=0)
    assert interval.n_resamples == 300
    assert describe.quantile_ci(A, ACC, q=0.9, method="analytical").n_resamples is None
    with pytest.raises(ValueError, match="n_resamples"):
        describe.quantile_ci(A, ACC, q=0.9, n_resamples=1)
    fit = describe.family_check(A, ACC, families=("normal",), rng=0).fits[0]
    assert fit.to_dict()["family"] == "normal"
    with pytest.raises(ValueError, match="whole dfs"):
        describe.pool_sds([1.0, 2.0], [3.5, 4.5])


def test_comparison_options_must_agree_with_their_inputs() -> None:
    summary = compare.t_summary(0.01, 0.005, 10, distribution="z")
    assert compare.equivalence_from_summary(summary, ACC, margin=0.02).distribution == "z"
    with pytest.raises(ValueError, match="positive"):
        compare.gain_vs_seed_noise(A, [0.01, -0.01])
    with pytest.raises(ValueError, match="label for every item"):
        compare.paired_items([1.0, 0.0, 1.0], [0.0, 0.0, 1.0], strata=["x", None, "y"])
    with pytest.raises(ValueError, match="label for every item"):
        compare.paired_items([1.0, 0.0, 1.0], [0.0, 0.0, 1.0], strata=[1.0, math.nan, 2.0])


def test_intersection_union_needs_one_alpha() -> None:
    first = compare.t_summary(0.02, 0.005, 10, alpha=0.05)
    second = compare.t_summary(0.02, 0.005, 10, alpha=0.01)
    with pytest.raises(ValueError, match="same alpha"):
        ablation.intersection_union(first, second)


def test_ablation_search_ties_and_paths() -> None:
    tied = {
        (1, "x"): [0.8, 0.81],
        (1, "y"): [0.8, 0.81],
        (2, "x"): [0.8, 0.81],
        (2, "y"): [0.7, 0.71],
    }
    with pytest.raises(ValueError, match="tied between cells"):
        ablation.sequential_ablation_risk(tied, ACC, 1, n_resamples=50, rng=0)
    cells = {
        (1, "x"): [0.80, 0.82],
        (1, "y"): [0.81, 0.83],
        (2, "x"): [0.79, 0.80],
        (2, "y"): [0.85, 0.86],
    }
    risk = ablation.sequential_ablation_risk(
        cells, ACC, 1, method="bootstrap", n_resamples=400, rng=0
    )
    for tree in risk.trees:
        assert sum(sum(path.values()) for path in tree.paths.values()) == pytest.approx(1.0)
        for level, p in tree.first_choices.items():
            assert sum(tree.paths[level].values()) == pytest.approx(p)
        assert re.search(r"c\d+ -> f\d+_\d+ ", tree.to_dot())
    quoted = ablation.AblationTree(
        'A = "1"', {"x_1": 1.0}, {"(1, x_1)": 1.0}, 1.0, {"x_1": {"(1, x_1)": 1.0}}
    )
    assert 'label="A = \\"1\\""' in quoted.to_dot()
    assert r"x\_1" in quoted.to_tikz()
    choices = ablation._argmax_breaking_ties(np.zeros((3, 600)), 0, np.random.default_rng(0))
    assert set(np.bincount(choices, minlength=3) > 150) == {True}


def test_best_condition_per_seed_needs_aligned_conditions() -> None:
    with pytest.raises(ValueError, match="lengths differ"):
        ablation.best_condition_per_seed({"a": [1.0, 2.0], "b": [1.0]}, ACC)


def test_main_effects_anova_reports_a_balanced_design() -> None:
    values = [1.0, 1.2, 2.0, 2.3, 3.1, 2.9, 4.0, 4.2]
    factors = {"a": ["p", "p", "p", "p", "q", "q", "q", "q"], "b": ["u", "u", "v", "v"] * 2}
    assert ablation.main_effects_anova(values, factors).balanced is True
    unbalanced = {"a": ["p", "p", "p", "q", "q", "q", "q", "q"], "b": ["u", "u", "v", "v"] * 2}
    assert ablation.main_effects_anova(values, unbalanced).balanced is False


def test_components_reject_ambiguous_names_and_items_without_spread() -> None:
    grid = np.array([[0.80, 0.82, 0.81], [0.83, 0.85, 0.86], [0.79, 0.80, 0.82]])
    with pytest.raises(ValueError, match="'interaction'"):
        components.two_way_components(grid, row_name="interaction")
    items = np.array([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="n_resamples"):
        components.item_sampling_error(items, method="bootstrap", n_resamples=1)
    assert set(components.item_concentration(items).share_of_summed_variance) == {4}
    with pytest.raises(ValueError, match="no spread"):
        components.item_concentration(np.ones((3, 4)))


def test_checks_turn_ties_and_constant_runs_into_findings() -> None:
    report_ = checks.run_checks(
        metric=ACC, groups={"a": [0.8, 0.81, 0.82], "b": [0.82, 0.81, 0.80]}, rng=0
    )
    (pair,) = [f for f in report_.findings if f.check == "unresolved_pairs"]
    assert pair.details["pairs"] == [{"pair": ["a", "b"], "p_switch": None, "tied": True}]
    (family,) = checks.check_family({"a": [0.8] * 5}, ACC, rng=0)
    assert family.level == "information"
    with pytest.raises(ValueError, match="family must be one of"):
        checks.check_family(A, ACC, family="weibull", rng=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="streams_decoupled"):
        checks.check_seed_streams({"streams_decoupled": "no"})
    finding = checks.Finding("x", "warning", "message", "family")
    assert finding.to_dict()["item"] == "family"
    assert finding.to_dict()["item_text"] == checks.CHECKLIST["family"]


def test_run_checks_runs_the_pair_protocol_and_selection_checks() -> None:
    result = checks.run_checks(
        metric=ACC,
        groups={"a": A, "b": A - 0.0005},
        pair=("a", "b"),
        protocols=[{"lr": 0.1}, {"lr": 0.2}],
        protocol_keys=["lr"],
        timestamps={"a": [1.0, 2.0, 3.0]},
        selected={"a": [0, 2]},
        n_fixed=2,
        rng=0,
    )
    found = {f.check for f in result.findings}
    assert {"runs_for_difference", "protocol_consistency", "selection_rule"} <= found
    with pytest.raises(ValueError, match="pair needs"):
        checks.run_checks(pair=("a", "b"), rng=0)
    with pytest.raises(ValueError, match="go together"):
        checks.run_checks(protocols=[{"lr": 0.1}], rng=0)
    with pytest.raises(ValueError, match="go together"):
        checks.run_checks(n_fixed=2, rng=0)


def test_read_many_names_runs_by_path_and_rejects_repeated_names(tmp_path: Path) -> None:
    paths = []
    for experiment in ("exp1", "exp2"):
        folder = tmp_path / experiment / "lightning_logs" / "version_0"
        folder.mkdir(parents=True)
        (folder / "metrics.csv").write_text("epoch,step,val_acc\n0,10,0.5\n1,20,0.6\n")
        paths.append(folder / "metrics.csv")
    with pytest.raises(ValueError, match="both named 'version_0'"):
        epochs.read_many(paths, epochs.read_lightning_csv)
    curves = epochs.read_many(paths, epochs.read_lightning_csv, run_id=lambda p: p.parts[-4])
    assert sorted(curves["run_id"].unique()) == ["exp1", "exp2"]
    with pytest.raises(TypeError, match="function of the path"):
        epochs.read_many(paths, epochs.read_lightning_csv, run_id="x")  # type: ignore[arg-type]
    read = epochs.read_epoch(curves, "val_acc")
    assert read["epoch"].dtype == curves["epoch"].dtype


def test_planning_accepts_numpy_integers_and_checks_its_options() -> None:
    assert isinstance(planning.prob_at_least_one(0.1, np.int64(5)), float)
    assert len(planning.prob_at_least_one(0.1, np.arange(1, 4))) == 3
    error = planning.sampling_error(A, "mean", np.int64(5))
    assert error.n_runs == (5,)
    assert error.family == "normal"
    assert error.n_resamples is None
    with pytest.raises(TypeError, match="integer"):
        planning.prob_at_least_one(0.1, 2.5)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="normal family"):
        planning.sampling_error(A, "mean", 5, family="lognormal")
    with pytest.raises(ValueError, match="strictly positive"):
        planning.sampling_error(A - 1.0, "mean", 5, method="montecarlo", family="lognormal")
    with pytest.raises(ValueError, match="family must be"):
        planning.sampling_error(A, "mean", 5, family="weibull")  # type: ignore[arg-type]
    simulated = planning.sampling_error(
        A, "quantile", [3, 5], method="montecarlo", n_resamples=200, rng=0
    )
    assert simulated.q == pytest.approx(0.9)
    assert simulated.n_resamples == 200
    with pytest.raises(ValueError, match="exceed alpha"):
        planning.min_detectable_difference(1.0, 10, power=0.04)
    assert planning.min_detectable_effect(8, 1e8) > 1e3
    assert planning.min_detectable_effect(1, 1.0, power=0.99) == pytest.approx(32.83, abs=0.01)


def test_subsample_study_passes_arrays_and_can_keep_the_pairing() -> None:
    study = planning.subsample_study(
        [1.0, 2.0, 3.0, 4.0], lambda x: x.mean(), np.array([2]), n_resamples=20, rng=0
    )
    assert study.reference == pytest.approx(2.5)
    assert study.rows[0].to_dict()["n_runs"] == 2
    seeds = np.arange(10.0)
    runs = {"a": seeds, "b": seeds + 1.0}
    paired = planning.subsample_study(
        runs, lambda r: float(np.mean(r["b"] - r["a"])), [4], paired=True, n_resamples=50, rng=0
    )
    assert paired.paired is True
    assert paired.rows[0].sd == pytest.approx(0.0)
    with pytest.raises(ValueError, match="same number of runs"):
        planning.subsample_study({"a": seeds, "b": seeds[:5]}, lambda _: 0.0, [2], paired=True)
    with pytest.raises(ValueError, match="alpha"):
        planning.subsample_study(seeds, np.mean, [2], alpha=1.5)


def test_tables_split_intervals_and_handle_missing_and_special_cells() -> None:
    results = [compare.t_summary(0.01, 0.005, 10), compare.t_summary(0.02, 0.004, 12)]
    frame = report.table(results, index=["x", "y"])
    assert {"ci.low", "ci.high", "ci_tost.low", "ci_tost.high"} <= set(frame.columns)
    cells = pd.DataFrame({"note": ["a|b", None], "value": [math.nan, 1.0]}, index=["r|1", "r2"])
    markdown = report.to_markdown(cells)
    assert r"a\|b" in markdown
    assert r"r\|1" in markdown
    assert "| r2 |  | 1.000 |" in markdown
    with pytest.raises(ValueError, match="needs numbers"):
        report.to_latex(cells, bold_best={"note": ACC})
    assert "P97.5" in report.summary_table({"a": A}, ACC, q=0.975).columns


def test_fitted_planning_takes_the_family_apart_from_the_method() -> None:
    positive = np.exp(np.random.default_rng(8).normal(-0.2, 0.3, 40))
    logs = np.log(positive)
    mu, s = logs.mean(), logs.std(ddof=1)
    draws = np.exp(np.random.default_rng(9).normal(mu, s, (200_000, 3)))
    best = planning.expected_best_of_n(positive, ACC, 3, method="fitted", family="lognormal")
    assert best == pytest.approx(draws.max(axis=1).mean(), rel=2e-3)
    lowest = planning.expected_best_of_n(
        positive, Metric("error", higher_is_better=False), 3, method="fitted", family="lognormal"
    )
    assert lowest == pytest.approx(draws.min(axis=1).mean(), rel=2e-3)
    with pytest.raises(ValueError, match="family must be"):
        planning.exceedance_probability(A, ACC, 0.8, method="fitted", family="weibull")  # type: ignore[arg-type]

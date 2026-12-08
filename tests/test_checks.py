import json

import numpy as np
import pytest

from tetera import Metric, checks

SCORE = Metric("score", higher_is_better=True)
MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))
GENERATOR = np.random.default_rng(4)


def test_duplicated_seeds_warn() -> None:
    seeds = list(GENERATOR.integers(0, 300, 40))
    findings = checks.check_duplicated_seeds(seeds, ["a"] * 20 + ["b"] * 20)
    assert findings
    assert findings[0].level == "warning"
    assert findings[0].item == "seeds"
    assert checks.check_duplicated_seeds([1, 2, 3]) == []


def test_duplicated_seeds_message_agrees_in_number() -> None:
    (one,) = checks.check_duplicated_seeds([1, 1, 2])
    assert one.message.startswith("1 run repeats a seed of its condition")
    (two,) = checks.check_duplicated_seeds([1, 1, 2, 2, 3])
    assert two.message.startswith("2 runs repeat a seed of their condition")


@pytest.mark.parametrize(
    ("protocol", "attributes", "level"),
    [
        ({}, False, "warning"),
        ({"streams_decoupled": False}, True, "warning"),
        ({"streams_decoupled": False}, False, None),
        ({"streams_decoupled": True}, True, None),
    ],
)
def test_seed_streams(protocol: dict[str, object], attributes: bool, level: str | None) -> None:
    findings = checks.check_seed_streams(protocol, attributes_variance=attributes)
    assert (findings[0].level if findings else None) == level


@pytest.mark.parametrize(
    ("data", "level"), [(None, "warning"), ("test", "error"), ("validation", None)]
)
def test_selection(data: str | None, level: str | None) -> None:
    protocol = {} if data is None else {"selection_data": data}
    findings = checks.check_selection(protocol)
    assert (findings[0].level if findings else None) == level


def test_runs_for_difference() -> None:
    a = GENERATOR.normal(0.0, 1.0, 5)
    assert checks.check_runs_for_difference(a, a + 0.1, SCORE)[0].item == "n_fixed"
    assert checks.check_runs_for_difference(a, a + 10.0, SCORE) == []
    (constant,) = checks.check_runs_for_difference([1.0, 1.0], [1.0, 1.0], SCORE)
    assert (constant.level, constant.details) == ("information", {"not_run": True})


def test_unresolved_pairs() -> None:
    groups = {
        "a": GENERATOR.normal(0, 1, 30),
        "b": GENERATOR.normal(0.05, 1, 30),
        "c": GENERATOR.normal(10, 1, 30),
    }
    single = checks.check_unresolved_pairs(groups, SCORE, rng=0)
    assert single[0].level == "information"
    assert single[0].details["pairs"][0]["pair"] == ["b", "a"]  # type: ignore[index]
    assert single[0].message.startswith("1 adjacent pair would come out reversed")
    assert "with 1 run per condition" in single[0].message
    several = checks.check_unresolved_pairs(groups, SCORE, n_runs=3, rng=0)
    assert "with 3 runs per condition" in several[0].message
    assert "Consider reporting its order as unresolved" in single[0].message
    two_pairs = {**groups, "d": groups["c"] + 0.05}
    (both,) = checks.check_unresolved_pairs(two_pairs, SCORE, rng=0)
    assert both.message.startswith("2 adjacent pairs would come out reversed")
    assert "Consider reporting their order as unresolved" in both.message
    separated = {"a": GENERATOR.normal(0, 0.1, 30), "c": GENERATOR.normal(10, 0.1, 30)}
    assert checks.check_unresolved_pairs(separated, SCORE, rng=0) == []


def test_family_check_of_a_skewed_sample() -> None:
    skewed = GENERATOR.lognormal(0.0, 0.8, 2000)
    findings = checks.check_family(skewed, MSE, rng=0)
    assert [(f.check, f.level) for f in findings] == [
        ("family", "warning"),
        ("family_resolution", "warning"),
    ]
    assert "like samples from lognormal" in findings[1].message
    symmetric = checks.check_family(GENERATOR.normal(10, 1, 300), SCORE, rng=0)
    assert all(f.check == "family_resolution" and f.level == "information" for f in symmetric)


def test_protocol_consistency() -> None:
    same = [{"epochs": 50, "patience": 10}] * 3
    assert checks.check_protocol_consistency(same, ["epochs", "patience"]) == []
    mixed = [{"epochs": 50}, {"epochs": 40}]
    assert checks.check_protocol_consistency(mixed, ["epochs"])[0].level == "error"


def test_environment_and_reporting() -> None:
    assert (
        checks.check_environment({"python": "3.12", "packages": {"numpy": "2"}, "hardware": "cpu"})
        == []
    )
    assert checks.check_environment({"python": "3.12"})[0].details["missing"] == [
        "packages",
        "hardware",
    ]
    assert checks.check_reporting(checks.REPORTING_ITEMS) == []
    plots = checks.check_reporting([i for i in checks.REPORTING_ITEMS if i != "distribution_plot"])
    assert plots[0].item == "plots"
    assert checks.check_reporting(["mean"])[0].item == "summary"


def test_selection_rule() -> None:
    times = {"a": [3.0, 1.0, 2.0, 4.0], "b": [1.0, 2.0, 3.0]}
    assert checks.check_selection_rule(times, {"a": [1, 2], "b": [0, 1]}, 2) == []
    assert checks.check_selection_rule(times, {"a": [0, 1], "b": [0, 1]}, 2)[0].level == "error"


def test_selection_rule_message_agrees_in_number() -> None:
    times = {"a": [3.0, 1.0, 2.0], "b": [1.0, 2.0, 3.0]}
    (one,) = checks.check_selection_rule(times, {"a": [0, 1], "b": [0, 1]}, 2)
    assert one.message.startswith("1 condition does not keep its first 2 runs")
    late = {"a": [3.0, 1.0, 2.0], "b": [3.0, 1.0, 2.0]}
    (two,) = checks.check_selection_rule(late, {"a": [0, 1], "b": [0, 1]}, 2)
    assert two.message.startswith("2 conditions do not keep their first 2 runs")


def test_run_checks_orders_errors_first_and_serializes() -> None:
    groups = {"a": GENERATOR.normal(0, 1, 30), "b": GENERATOR.normal(0.05, 1, 30)}
    report = checks.run_checks(
        metric=SCORE,
        groups=groups,
        seeds=[1, 1, 2],
        protocol={"selection_data": "test", "streams_decoupled": True},
        environment={"python": "3.12"},
        reported=["mean"],
        rng=0,
    )
    assert report.has_errors
    assert report.findings[0].level == "error"
    assert "family" in report.passed
    assert json.loads(json.dumps(report.to_dict())) == report.to_dict()
    with pytest.raises(ValueError, match="groups needs a metric"):
        checks.run_checks(groups=groups, rng=0)


def test_checks_on_the_models_of_the_cpc18_study(cpc18_runs: dict[str, np.ndarray]) -> None:
    # With one trial per model, the two close pairs of the CPC18 study (ContextDepNet-SparseMLP and
    # LinearLogistic-BourginMLP) are the unresolved ones. The 800 trials of BourginMLP and of
    # ContextDepNet look unlike normal samples and like lognormal ones, as the appendix table of
    # families of the CPC18 study found; for BEAST_GB, LinearLogistic and PsychForest the families cannot
    # be told apart. SparseMLP sits at the threshold of that check and falls on either side of it
    # with the seed, so the test does not say which.
    report = checks.run_checks(metric=MSE, groups=cpc18_runs, rng=0)
    pairs = next(f for f in report.findings if f.check == "unresolved_pairs").details["pairs"]
    listed = {frozenset(p["pair"]) for p in pairs}  # type: ignore[attr-defined]
    assert frozenset({"ContextDepNet", "SparseMLP"}) in listed
    assert frozenset({"LinearLogistic", "BourginMLP"}) in listed
    resolution = [f for f in report.findings if f.check == "family_resolution"]
    warned = [f for f in resolution if f.level == "warning"]
    assert len(warned) == 1
    assert "of BourginMLP" in warned[0].message
    assert "like samples from lognormal" in warned[0].message
    (unsettled,) = [
        f for f in resolution if "cannot tell the candidate families apart" in f.message
    ]
    assert {"BEAST_GB", "LinearLogistic", "PsychForest"} <= set(unsettled.details)
    assert set(unsettled.details) <= {"BEAST_GB", "LinearLogistic", "PsychForest", "SparseMLP"}
    assert any("of ContextDepNet" in f.message and f.level == "information" for f in resolution)

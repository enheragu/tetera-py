import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tetera import Metric, checks, environment, io, report
from tetera.describe import summarize

SCORE = Metric("score", higher_is_better=True)
MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))
GROUPS = {"a_1": np.array([0.70, 0.72, 0.71, 0.73]), "b": np.array([0.60, 0.65, 0.62, 0.61])}


def test_table_flattens_results() -> None:
    frame = report.table([summarize(v, SCORE) for v in GROUPS.values()], index=list(GROUPS))
    assert "quantile.value" in frame.columns
    assert list(frame.index) == ["a_1", "b"]
    with pytest.raises(ValueError, match="one label per result"):
        report.table([summarize(GROUPS["b"], SCORE)], index=["x", "y"])


def test_summary_table_and_formats() -> None:
    frame = report.summary_table(GROUPS, SCORE)
    assert list(frame.columns) == ["N", "best", "mean", "sd", "P90", "family", "check"]
    text = report.to_text(frame)
    assert text.splitlines()[1].startswith("a_1")
    markdown = report.to_markdown(frame, decimals=2)
    assert markdown.splitlines()[1] == "|---|" + "---|" * 7
    assert "| 0.73 |" in markdown


def test_latex_options() -> None:
    frame = report.summary_table(GROUPS, SCORE).drop(columns="family")
    plain = report.to_latex(frame)
    assert plain.startswith("\\begin{tabular}{lcccccc}")
    assert "a\\_1 &" in plain
    ruled = report.to_latex(
        frame,
        vertical_rules=True,
        percent=["check"],
        bold_best={"mean": SCORE},
        decimals={"check": 1},
    )
    assert ruled.startswith("\\begin{tabular}{|l|c|c|c|c|c|c|}")
    assert "\\textbf{0.715}" in ruled
    assert "\\%" in ruled


def test_findings_to_markdown() -> None:
    empty = checks.CheckReport((), ("selection",))
    assert report.findings_to_markdown(empty) == "No findings. Checks run: selection."
    assert report.findings_to_markdown(checks.CheckReport((), ())) == "No findings."
    full = checks.run_checks(
        protocol={"selection_data": "test", "streams_decoupled": True}, seeds=[1, 2], rng=0
    )
    text = report.findings_to_markdown(full)
    assert text.startswith("- **error** (selection;")
    assert "Passed:" in text


def test_read_runs_with_column_names(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"model": ["x", "x", "y", "y"], "seed": [1, 2, 1, 2], "acc": [0.1, 0.2, 0.3, 0.4]}
    )
    runs = io.read_runs(frame, columns={"value": "acc", "condition": "model"})
    assert list(runs.columns) == ["value", "condition", "seed"]
    assert io.groups(runs)["y"].tolist() == [0.3, 0.4]
    assert io.paired(runs).shape == (2, 2)
    assert list(io.paired(runs, conditions=["y", "x"]).columns) == ["y", "x"]
    path = tmp_path / "runs.csv"
    frame.to_csv(path, index=False)
    assert len(io.read_runs(path, columns={"value": "acc", "condition": "model"})) == 4


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame({"condition": ["a"]}), "no column 'value'"),
        (pd.DataFrame({"value": ["x"], "condition": ["a"]}), "finite number"),
        (
            pd.DataFrame({"value": [1.0, 2.0], "condition": ["a", "a"], "seed": [3, 3]}),
            "repeats a combination",
        ),
    ],
)
def test_read_runs_checks_the_table(frame: pd.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        io.read_runs(frame)


def test_paired_needs_seeds() -> None:
    with pytest.raises(ValueError, match="no seed column"):
        io.paired(io.read_runs(pd.DataFrame({"value": [1.0], "condition": ["a"]})))


def test_environment_record() -> None:
    data = environment.record()
    packages = data["packages"]
    assert isinstance(packages, dict)
    assert "numpy" in packages
    assert environment.record(packages=("not-a-real-distribution",))["packages"] == {}
    detailed = environment.record(framework_details=True)
    if importlib.util.find_spec("torch") is None:
        assert detailed["torch"] is None
    else:  # pragma: no cover - depends on the environment
        assert isinstance(detailed["torch"], dict)
    assert not checks.check_environment(data)
    json.dumps(data)


# Study 08, eeha_tex/07_suggestions.tex:33-38: the reporting table, written by to_latex. The
# BEAST-GB row is left out: its check is exactly 74 of 800 trials (9.25 %), which the paper rounds
# half up to 9.3 and Python's format rounds half to even.
ROWS_08 = [
    r"PsychForest & 800 & 0.734 & 0.773 & 0.013 & 0.757 & 9.5\% \\",
    r"LinearLogistic & 800 & 0.795 & 0.998 & 0.067 & 0.914 & 9.9\% \\",
    r"ContextDepNet & 800 & 0.704 & 0.898 & 0.071 & 0.810 & 9.1\% \\",
    r"BourginMLP & 800 & 0.719 & 1.009 & 0.122 & 0.860 & 9.5\% \\",
    r"SparseMLP & 800 & 0.744 & 0.901 & 0.065 & 0.819 & 9.1\% \\",
]


def test_reporting_table_of_study_08_in_latex(cpc18_runs: dict[str, np.ndarray]) -> None:
    order = ["PsychForest", "LinearLogistic", "ContextDepNet", "BourginMLP", "SparseMLP"]
    frame = report.summary_table({m: cpc18_runs[m] for m in order}, MSE, family="lognormal", ddof=0)
    latex = report.to_latex(
        frame.drop(columns="family"),
        decimals={"check": 1},
        percent=["check"],
    )
    for row in ROWS_08:
        assert row in latex.splitlines(), row


def test_torch_details_with_a_stand_in_module(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.SimpleNamespace(
        __version__="9.9.9",
        version=types.SimpleNamespace(cuda="12.8"),
        cuda=types.SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda i: f"GPU {i}"
        ),
        __config__=types.SimpleNamespace(show=lambda: "  - CPU capability usage: AVX2\n"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    details = environment.record(packages=(), framework_details=True)["torch"]
    assert details == {
        "version": "9.9.9",
        "cuda": "12.8",
        "devices": ["GPU 0"],
        "cpu_capability": "AVX2",
    }

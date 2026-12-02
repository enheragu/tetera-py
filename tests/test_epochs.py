"""Tests of the training-log readers and of the reading rules."""

import gzip
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tetera import epochs
from tetera.metric import Metric

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
LOSS = Metric("loss", higher_is_better=False, bounds=(0.0, None))


def _curves() -> pd.DataFrame:
    """Two runs of four epochs with a validation and a test column."""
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


def test_read_curves_long_csv(tmp_path: Path) -> None:
    path = tmp_path / "curves.csv"
    pd.DataFrame({"run": [2, 1, 1], "ep": [1, 2, 1], "acc": [0.3, 0.2, 0.1]}).to_csv(
        path, index=False
    )
    curves = epochs.read_curves(path, run_id="run", epoch="ep")
    assert list(curves.columns) == ["run_id", "epoch", "acc"]
    assert curves[["run_id", "epoch"]].to_numpy().tolist() == [[1, 1], [1, 2], [2, 1]]


@pytest.mark.parametrize("name", ["curves.jsonl", "curves.jsonl.gz"])
def test_read_curves_json_lines_with_lists(tmp_path: Path, name: str) -> None:
    records = [
        {"trial_id": 7, "acc": [0.9, 0.95], "loss": [0.3, 0.2], "model": "A"},
        {"trial_id": 8, "acc": [0.8, 0.85, 0.9], "loss": [0.5, 0.4, 0.3], "model": "B"},
        {},
    ]
    text = "\n".join(json.dumps(r) for r in records[:2]) + "\n\n"
    path = tmp_path / name
    if name.endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    curves = epochs.read_curves(path, run_id="trial_id")
    assert curves["epoch"].tolist() == [1, 2, 1, 2, 3]
    assert curves["model"].tolist() == ["A", "A", "B", "B", "B"]
    assert curves["acc"].dtype == float


def test_read_curves_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no column 'run_id'"):
        epochs.read_curves(pd.DataFrame({"epoch": [1], "acc": [0.5]}))
    with pytest.raises(ValueError, match="differ in length"):
        epochs.read_curves(pd.DataFrame({"run_id": [1], "a": [[1.0, 2.0]], "b": [[1.0]]}))
    with pytest.raises(ValueError, match="repeats an epoch"):
        epochs.read_curves(pd.DataFrame({"run_id": [1, 1], "epoch": [1, 1], "a": [0.1, 0.2]}))
    with pytest.raises(ValueError, match="neither an epoch column"):
        epochs.read_curves(pd.DataFrame({"run_id": [1], "a": [0.1]}))
    other = tmp_path / "curves.txt"
    other.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        epochs.read_curves(other)


def test_read_epoch_rules() -> None:
    curves = _curves()
    last = epochs.read_epoch(curves, "test")
    assert last["epoch"].tolist() == [4, 3]
    assert last["value"].tolist() == pytest.approx([0.62, 0.52])
    assert last["condition"].tolist() == ["x", "y"]
    assert last["seed"].tolist() == [1, 2]
    assert "loss" not in last.columns
    fixed = epochs.read_epoch(curves, "test", rule=2)
    assert fixed["value"].tolist() == pytest.approx([0.65, 0.55])
    best = epochs.read_epoch(curves, "test", rule="best", select_on="val", select_metric=ACC)
    assert best["epoch"].tolist() == [2, 2]
    assert best["value"].tolist() == pytest.approx([0.65, 0.55])
    on_loss = epochs.read_epoch(curves, "test", rule="best", select_on="loss", select_metric=LOSS)
    assert on_loss["epoch"].tolist() == [2, 3]


def test_read_epoch_errors() -> None:
    curves = _curves()
    with pytest.raises(ValueError, match="no column 'missing'"):
        epochs.read_epoch(curves, "missing")
    with pytest.raises(ValueError, match="needs select_metric"):
        epochs.read_epoch(curves, "test", rule="best")
    with pytest.raises(ValueError, match="has no epoch 9"):
        epochs.read_epoch(curves, "test", rule=9)
    empty = curves.assign(test=np.nan)
    with pytest.raises(ValueError, match="never logged 'test'"):
        epochs.read_epoch(empty, "test")
    no_selector = curves.assign(val=np.nan)
    with pytest.raises(ValueError, match="never logged 'val'"):
        epochs.read_epoch(no_selector, "test", rule="best", select_on="val", select_metric=ACC)


def test_selection_gap() -> None:
    curves = _curves()
    table = epochs.selection_gap(curves, "test", ACC)
    assert list(table.index) == ["x", "y"]
    assert table.loc["x", "mean_gap"] == pytest.approx(0.8 - 0.62)
    assert table.loc["x", "mean_epochs_after"] == 1
    assert table.loc["y", "mean_gap"] == pytest.approx(0.55 - 0.52)
    overall = epochs.selection_gap(curves, "loss", LOSS, by=None)
    assert overall.loc["all", "n_runs"] == 2
    assert overall.loc["all", "mean_gap"] == pytest.approx(((0.95 - 0.8) + (0.9 - 0.9)) / 2)
    with pytest.raises(ValueError, match="no per-run column 'machine'"):
        epochs.selection_gap(curves, "test", ACC, by="machine")


def test_emulate_early_stopping() -> None:
    curves = _curves()
    two = epochs.emulate_early_stopping(curves, "val", ACC, 2, value="test")
    assert two["best_epoch"].tolist() == [2, 2]
    assert two["stop_epoch"].tolist() == [4, 4]
    assert two["stopped"].tolist() == [True, True]
    assert two["value"].tolist() == pytest.approx([0.65, 0.55])
    patient = epochs.emulate_early_stopping(curves, "loss", LOSS, 5)
    assert patient["stopped"].tolist() == [False, False]
    assert patient["best_epoch"].tolist() == [2, 4]
    assert "value" not in patient.columns
    strict = epochs.emulate_early_stopping(curves, "val", ACC, 1, min_delta=0.25)
    assert strict["best_epoch"].tolist() == [1, 1]
    assert strict["stop_epoch"].tolist() == [2, 2]
    with pytest.raises(ValueError, match="at least 1"):
        epochs.emulate_early_stopping(curves, "val", ACC, 0)
    with pytest.raises(ValueError, match="never logged 'val'"):
        epochs.emulate_early_stopping(curves.assign(val=np.nan), "val", ACC, 2)


def test_read_keras_csv(tmp_path: Path) -> None:
    folder = tmp_path / "run1"
    folder.mkdir()
    pd.DataFrame({"epoch": [0, 1], "accuracy": [0.8, 0.9], "val_accuracy": [0.7, 0.75]}).to_csv(
        folder / "training.log", index=False
    )
    curves = epochs.read_keras_csv(folder / "training.log")
    assert curves["run_id"].unique().tolist() == ["run1"]
    assert curves["epoch"].tolist() == [0, 1]
    named = epochs.read_keras_csv(folder / "training.log", run_id=5)
    assert named["run_id"].unique().tolist() == [5]


def test_read_lightning_csv(tmp_path: Path) -> None:
    path = tmp_path / "version_0" / "metrics.csv"
    path.parent.mkdir()
    pd.DataFrame(
        {
            "epoch": [0, 0, 1, 1],
            "step": [9, 10, 19, 20],
            "train_loss": [1.0, np.nan, 0.8, np.nan],
            "val_acc": [np.nan, 0.5, np.nan, 0.6],
        }
    ).to_csv(path, index=False)
    curves = epochs.read_lightning_csv(path)
    assert "step" not in curves.columns
    assert curves["run_id"].unique().tolist() == ["version_0"]
    assert curves["train_loss"].tolist() == [1.0, 0.8]
    assert curves["val_acc"].tolist() == [0.5, 0.6]


def test_read_hf_trainer_state(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint-10" / "trainer_state.json"
    path.parent.mkdir()
    history = [
        {"epoch": 0.5, "loss": 1.0, "step": 5},
        {"epoch": 1.0, "loss": 0.8, "step": 10},
        {"epoch": 1.0, "eval_loss": 0.9, "eval_accuracy": 0.7, "step": 10},
    ]
    path.write_text(json.dumps({"log_history": history}), encoding="utf-8")
    curves = epochs.read_hf_trainer_state(path)
    assert curves["epoch"].tolist() == [0.5, 1.0]
    assert curves.loc[curves["epoch"] == 1.0, "eval_accuracy"].item() == 0.7
    assert curves.loc[curves["epoch"] == 1.0, "loss"].item() == 0.8


def _ultralytics_run(folder: Path, *, padded: bool, args: str | None) -> None:
    """Write a results.csv in the 8.0 (padded, no time) or the 8.4 (with time) layout."""
    folder.mkdir()
    names = ["epoch", "train/box_loss", *epochs.ULTRALYTICS_BOX_METRICS]
    rows = [[1, 1.5, 0.5, 0.4, 0.3, 0.2], [2, 1.2, 0.6, 0.5, 0.4, 0.3]]
    if not padded:
        names.insert(1, "time")
        rows = [[r[0], 10.0 * r[0], *r[1:]] for r in rows]
    header = ",".join(f"{n:>23}" if padded else n for n in names)
    body = "\n".join(",".join(str(v) for v in row) for row in rows)
    (folder / "results.csv").write_text(f"{header}\n{body}\n", encoding="utf-8")
    if args is not None:
        (folder / "args.yaml").write_text(args, encoding="utf-8")


def test_read_ultralytics(tmp_path: Path) -> None:
    _ultralytics_run(tmp_path / "old", padded=True, args="seed: 7\ndeterministic: true\n")
    old = epochs.read_ultralytics(tmp_path / "old", fitness_weights=epochs.ULTRALYTICS_FITNESS_V8_0)
    assert old["run_id"].unique().tolist() == ["old"]
    assert old["seed"].tolist() == [7, 7]
    assert old["fitness"].tolist() == pytest.approx([0.1 * 0.3 + 0.9 * 0.2, 0.1 * 0.4 + 0.9 * 0.3])
    assert "metrics/mAP50(B)" in old.columns
    _ultralytics_run(tmp_path / "new", padded=False, args=None)
    new = epochs.read_ultralytics(
        tmp_path / "new", run_id="r", fitness_weights=epochs.ULTRALYTICS_FITNESS_V8_4
    )
    assert "seed" not in new.columns
    assert new["fitness"].tolist() == pytest.approx([0.2, 0.3])
    assert new["time"].tolist() == [10.0, 20.0]
    _ultralytics_run(tmp_path / "empty_args", padded=False, args="")
    assert epochs.read_ultralytics(tmp_path / "empty_args")["seed"].isna().all()
    with pytest.raises(ValueError, match="one weight for each"):
        epochs.read_ultralytics(tmp_path / "new", fitness_weights=(1.0,))
    (tmp_path / "bare").mkdir()
    pd.DataFrame({"epoch": [1], "train/box_loss": [1.0]}).to_csv(
        tmp_path / "bare" / "results.csv", index=False
    )
    with pytest.raises(ValueError, match="no column 'metrics/precision"):
        epochs.read_ultralytics(tmp_path / "bare", fitness_weights=epochs.ULTRALYTICS_FITNESS_V8_4)


def test_read_ultralytics_without_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _ultralytics_run(tmp_path / "run", padded=False, args="seed: 1\n")
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(ImportError, match=r"tetera\[yaml\]"):
        epochs.read_ultralytics(tmp_path / "run")
    assert "seed" not in epochs.read_ultralytics(tmp_path / "run", args=()).columns


class _Accumulator:
    """A stand-in for TensorBoard's EventAccumulator, with its attributes."""

    def __init__(self, path: str, size_guidance: dict[str, int]) -> None:
        self.path = path
        assert size_guidance == {"scalars": 0}

    def Reload(self) -> None:  # noqa: N802
        """Load the events."""

    def Tags(self) -> dict[str, list[str]]:  # noqa: N802
        return {"scalars": ["val/acc", "val/loss"], "tensors": []}

    def Scalars(self, tag: str) -> list[SimpleNamespace]:  # noqa: N802
        values = {"val/acc": [0.5, 0.6, 0.65, 0.7], "val/loss": [1.0, 0.7, 0.6, 0.5]}[tag]
        steps = [0, 1, 2, 2]
        return [
            SimpleNamespace(wall_time=0.0, step=s, value=v)
            for s, v in zip(steps, values, strict=True)
        ]


def test_read_tensorboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("event_accumulator")
    module.EventAccumulator = _Accumulator  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "tensorboard.backend.event_processing.event_accumulator", module
    )
    curves = epochs.read_tensorboard(tmp_path / "run_a")
    assert curves["run_id"].unique().tolist() == ["run_a"]
    assert curves["epoch"].tolist() == [0, 1, 2]
    assert curves["val/acc"].tolist() == pytest.approx([0.5, 0.6, 0.7])
    one = epochs.read_tensorboard(tmp_path / "run_a", tags=["val/loss"], run_id="r")
    assert list(one.columns) == ["run_id", "epoch", "val/loss"]
    with pytest.raises(ValueError, match="no scalar tag 'val/f1'"):
        epochs.read_tensorboard(tmp_path, tags=["val/f1"])
    monkeypatch.setitem(sys.modules, "tensorboard.backend.event_processing.event_accumulator", None)
    with pytest.raises(ImportError, match=r"tetera\[tensorboard\]"):
        epochs.read_tensorboard(tmp_path)


class _Page(list[Any]):
    """A page of MLflow runs with its continuation token."""

    def __init__(self, runs: list[Any], token: str | None) -> None:
        super().__init__(runs)
        self.token = token


class _MlflowClient:
    """A stand-in for MLflow's MlflowClient, with the calls the reader makes."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = tracking_uri

    def get_experiment_by_name(self, name: str) -> SimpleNamespace | None:
        return SimpleNamespace(experiment_id="1") if name == "demo" else None

    def search_runs(self, ids: list[str], filter_string: str, page_token: str | None) -> _Page:
        assert ids == ["1"]
        assert filter_string == ""
        run = SimpleNamespace(
            info=SimpleNamespace(run_id="r1" if page_token is None else "r2", run_name="seed"),
            data=SimpleNamespace(params={"seed": "3" if page_token is None else "x1", "lr": "0.1"}),
        )
        return _Page([run], "next" if page_token is None else None)

    def get_metric_history(self, run_id: str, key: str) -> list[SimpleNamespace]:
        assert run_id in {"r1", "r2"}
        assert key == "val_acc"
        return [SimpleNamespace(step=s, timestamp=1000 + s, value=0.5 + s / 10) for s in range(3)]


def test_read_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("tracking")
    module.MlflowClient = _MlflowClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlflow.tracking", module)
    curves = epochs.read_mlflow("demo", ["val_acc"], params=("seed", "lr", "missing"))
    assert curves["run_id"].unique().tolist() == ["r1", "r2"]
    assert curves.groupby("run_id")["seed"].first().tolist() == [3, "x1"]
    assert curves["lr"].unique().tolist() == [0.1]
    assert curves["missing"].isna().all()
    assert curves["val_acc"].tolist()[:3] == pytest.approx([0.5, 0.6, 0.7])
    with pytest.raises(ValueError, match="no MLflow experiment named 'other'"):
        epochs.read_mlflow("other", ["val_acc"])


class _WandbRun:
    """A stand-in for a W&B public-API run."""

    def __init__(self, run_id: str, seed: int) -> None:
        self.id, self.name, self.config = run_id, f"run-{seed}", {"seed": seed}

    def scan_history(self, keys: list[str]) -> list[dict[str, float]]:
        assert keys == ["val_acc", "_step"]
        return [{"_step": s, "val_acc": 0.5 + s / 10} for s in range(2)]


class _WandbApi:
    """A stand-in for wandb.Api."""

    def runs(self, path: str, filters: dict[str, Any] | None = None) -> list[_WandbRun]:
        assert path == "team/project"
        return [_WandbRun("w1", 1), _WandbRun("w2", 2)] if filters is None else [_WandbRun("w3", 3)]


def test_read_wandb(monkeypatch: pytest.MonkeyPatch) -> None:
    curves = epochs.read_wandb("team/project", ["val_acc"], api=_WandbApi())
    assert curves["run_id"].unique().tolist() == ["w1", "w2"]
    assert curves.groupby("run_id")["seed"].first().tolist() == [1, 2]
    assert curves["epoch"].tolist() == [0, 1, 0, 1]
    module = ModuleType("wandb")
    module.Api = _WandbApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", module)
    filtered = epochs.read_wandb("team/project", ["val_acc"], filters={"state": "finished"})
    assert filtered["run_id"].unique().tolist() == ["w3"]


def test_read_many(tmp_path: Path) -> None:
    paths = []
    for name in ("cnn_seed1", "cnn_seed2"):
        folder = tmp_path / name
        folder.mkdir()
        pd.DataFrame({"epoch": [0, 1], "val_accuracy": [0.7, 0.8]}).to_csv(
            folder / "log.csv", index=False
        )
        paths.append(folder / "log.csv")
    curves = epochs.read_many(
        paths,
        epochs.read_keras_csv,
        meta=lambda p: {"condition": "cnn", "seed": int(p.parent.name[-1])},
    )
    assert curves["run_id"].unique().tolist() == ["cnn_seed1", "cnn_seed2"]
    assert curves["seed"].tolist() == [1, 1, 2, 2]
    plain = epochs.read_many(paths, epochs.read_keras_csv)
    assert "condition" not in plain.columns
    with pytest.raises(ValueError, match="no runs were found"):
        epochs.read_many([], epochs.read_keras_csv)

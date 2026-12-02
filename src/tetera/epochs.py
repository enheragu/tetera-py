"""The epoch each run is read at: per-epoch curves, the reading rule, and readers of training logs.

The result of a run depends on the epoch it is read at, and choosing that epoch on the test set
makes the result optimistic (:func:`tetera.checks.check_selection` flags it). This module reads
per-epoch curves into one long table, with one row per run and epoch, and turns it into a table of
runs with an explicit reading rule.

- :func:`read_curves` reads a long CSV file or data frame, or JSON Lines with one run per line and
  one list per metric, the format of the per-run deposits of the studies the library comes from.
- :func:`read_epoch` reads each run at its last epoch, at a fixed epoch or at its best epoch by a
  stated column and orientation. :func:`selection_gap` compares the selected and the last epoch,
  and :func:`emulate_early_stopping` replays early stopping with another patience on stored curves.
- :func:`read_keras_csv`, :func:`read_lightning_csv`, :func:`read_hf_trainer_state` and
  :func:`read_ultralytics` read the files that those frameworks write, without importing them.
- :func:`read_tensorboard`, :func:`read_mlflow` and :func:`read_wandb` import their package only
  when they are called; install them with the extras ``tensorboard``, ``mlflow`` or ``wandb``.
- :func:`read_many` applies one reader to many runs.

Every reader returns a long table with the same layout: ``run_id``, ``epoch`` and one column per
metric, plus any per-run metadata such as ``condition`` or ``seed``. The ``epoch`` keeps the
numbering of the framework, so that it matches what the framework prints: Keras and Lightning
number from 0, Ultralytics and the JSON Lines lists from 1, Hugging Face logs a fractional epoch
(1.0 at the end of the first one), and TensorBoard, MLflow and Weights & Biases give the logged
step, which can be a global step rather than an epoch. A fixed epoch in :func:`read_epoch` is read
in that numbering, and tables from different frameworks are best not stacked before aligning it.
"""

import contextvars
import gzip
import importlib
import json
import logging
import math
import numbers
from collections.abc import Callable, Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from tetera._text import count
from tetera.metric import Metric

logger = logging.getLogger(__name__)

__all__ = [
    "ULTRALYTICS_FITNESS_V8_0",
    "ULTRALYTICS_FITNESS_V8_4",
    "emulate_early_stopping",
    "read_curves",
    "read_epoch",
    "read_hf_trainer_state",
    "read_keras_csv",
    "read_lightning_csv",
    "read_many",
    "read_mlflow",
    "read_tensorboard",
    "read_ultralytics",
    "read_wandb",
    "selection_gap",
]

Source = str | PathLike[str]

ULTRALYTICS_FITNESS_V8_0 = (0.0, 0.0, 0.1, 0.9)
"""Weights of precision, recall, mAP50 and mAP50-95 in the best epoch of Ultralytics 8.0 (8.0.200)."""
ULTRALYTICS_FITNESS_V8_4 = (0.0, 0.0, 0.0, 1.0)
"""Weights of precision, recall, mAP50 and mAP50-95 in the best epoch of Ultralytics 8.4 (8.4.213)."""
_MASK_POSE = ("(M)", "(P)")
"""Suffixes of the mask and pose metrics that Ultralytics writes in segmentation and pose runs."""

ULTRALYTICS_BOX_METRICS = (
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
)
"""The detection metrics of an Ultralytics ``results.csv``, in the order of the fitness weights."""


def read_curves(
    source: Source | pd.DataFrame,
    *,
    run_id: str = "run_id",
    epoch: str = "epoch",
) -> pd.DataFrame:
    """Read per-epoch curves into a long table.

    Parameters
    ----------
    source : path or pandas.DataFrame
        A data frame, a CSV file, or a JSON Lines file (``.jsonl`` or ``.jsonl.gz``). A long table
        has one row per run and epoch. A JSON Lines file may instead hold one run per line, with one
        list per metric and the same length in all of them; its epochs are numbered from 1.
    run_id : str, default "run_id"
        The column that identifies each run, such as ``"trial_id"``.
    epoch : str, default "epoch"
        The column of the epoch in a long table.

    Returns
    -------
    pandas.DataFrame
        ``run_id``, ``epoch`` and the other columns, sorted by run and epoch.

    Raises
    ------
    ValueError
        If the run column is missing, the lists of a run differ in length, a run repeats an
        epoch, or, with one list per metric, a run takes more than one row.

    Examples
    --------
    >>> runs = pd.DataFrame({"trial_id": [1], "acc": [[0.9, 0.95]]})
    >>> curves = read_curves(runs, run_id="trial_id")
    >>> curves[["run_id", "epoch", "acc"]].to_dict("list")
    {'run_id': [1, 1], 'epoch': [1, 2], 'acc': [0.9, 0.95]}
    """
    frame = source.copy() if isinstance(source, pd.DataFrame) else _read_table(Path(source))
    table = _long_table(frame, run_id=run_id, epoch=epoch)
    logger.info(
        "read %s, %s in all, from %s; columns: %s",
        count(int(table["run_id"].nunique()), "run"),
        count(len(table), "epoch"),
        "a data frame" if isinstance(source, pd.DataFrame) else source,
        list(table.columns),
    )
    return table


def read_epoch(
    curves: pd.DataFrame,
    value: str,
    *,
    rule: Literal["last", "best"] | int = "last",
    select_on: str | None = None,
    select_metric: Metric | None = None,
) -> pd.DataFrame:
    """Read each run at one epoch, with an explicit rule.

    Parameters
    ----------
    curves : pandas.DataFrame
        A table from :func:`read_curves` or from one of the readers.
    value : str
        The column to read, such as the test metric.
    rule : {"last", "best"} or int, default "last"
        ``"last"`` reads the last epoch at which ``value`` was logged, an integer reads that
        epoch, and ``"best"`` reads the epoch with the best ``select_on``. Ties go to the earliest
        epoch, as in early stopping.
    select_on : str, optional
        The column that chooses the best epoch; by default ``value`` itself, which is a selection
        on the data that are evaluated.
    select_metric : Metric, optional
        The orientation of ``select_on``; required with ``rule="best"``.

    Returns
    -------
    pandas.DataFrame
        One row per run: ``run_id``, ``value``, ``epoch`` (the epoch read), ``last_epoch``,
        ``last_value`` and the columns that are constant within each run, such as ``condition``
        or ``seed``. With a ``condition`` column it can go to :func:`tetera.io.read_runs`.

    Raises
    ------
    ValueError
        If a column is missing, ``rule`` is a string other than ``"last"`` or ``"best"``,
        ``rule="best"`` comes without ``select_metric``, or a run lacks the fixed epoch.
    TypeError
        If ``rule`` is neither a string nor an integer.

    Notes
    -----
    Each run is read in epoch order, whatever the order of its rows in the table.
    """
    selector = value if select_on is None else select_on
    _require_columns(curves, ["run_id", "epoch", value, selector])
    given: object = rule
    if isinstance(given, str):
        if given not in ("last", "best"):
            msg = f"rule must be 'last', 'best' or an epoch number, got {given!r}"
            raise ValueError(msg)
    elif isinstance(given, bool) or not isinstance(given, numbers.Integral):
        msg = f"rule must be 'last', 'best' or an epoch number, got {given!r}"
        raise TypeError(msg)
    higher = True
    if rule == "best":
        if select_metric is None:
            msg = "rule='best' needs select_metric, the orientation of the column that selects"
            raise ValueError(msg)
        higher = select_metric.higher_is_better
    metadata = _per_run_columns(curves, exclude={value, selector})
    rows = []
    for run, group in _runs_by_epoch(curves):
        logged = group[group[value].notna()]
        if logged.empty:
            msg = f"run {run!r} never logged {value!r}"
            raise ValueError(msg)
        last = logged.iloc[-1]
        if rule == "last":
            chosen = last
        elif rule == "best":
            candidates = logged[logged[selector].notna()]
            if candidates.empty:
                msg = f"run {run!r} never logged {selector!r} with {value!r}"
                raise ValueError(msg)
            scores = candidates[selector].to_numpy(dtype=float)
            index = int(np.argmax(scores) if higher else np.argmin(scores))
            chosen = candidates.iloc[index]
        else:
            matches = logged[logged["epoch"] == rule]
            if matches.empty:
                msg = f"run {run!r} has no epoch {rule}"
                raise ValueError(msg)
            chosen = matches.iloc[0]
        row = {
            "run_id": run,
            "value": float(chosen[value]),
            "epoch": chosen["epoch"],
            "last_epoch": last["epoch"],
            "last_value": float(last[value]),
        }
        row.update({column: group[column].iloc[0] for column in metadata})
        rows.append(row)
    if not rows:
        msg = "the curves have no runs"
        raise ValueError(msg)
    table: pd.DataFrame = pd.DataFrame(rows)
    for column in ("epoch", "last_epoch"):
        table[column] = table[column].astype(curves["epoch"].dtype)
    logger.info(
        "read %d runs of %r at one epoch each: rule=%s, select_on=%r, higher_is_better=%s; %d "
        "read before their last epoch; per-run columns: %s",
        len(table),
        value,
        rule,
        selector if rule == "best" else None,
        higher if rule == "best" else None,
        int((table["epoch"] != table["last_epoch"]).sum()),
        metadata,
    )
    return table


def selection_gap(
    curves: pd.DataFrame,
    value: str,
    metric: Metric,
    *,
    select_on: str | None = None,
    select_metric: Metric | None = None,
    by: str | None = "condition",
) -> pd.DataFrame:
    """Compare each run read at its best epoch with the same run read at its last epoch.

    When every run stops by patience, its last epoch lies a fixed number of epochs after the
    selected one. The last-epoch reading picks nothing, but it can fall below a selection on
    independent data, so the gap bounds from above the optimism of selecting on the evaluated data.
    That bound assumes that the last epoch is not better than such a selection, which is
    plausible when every run stopped by patience and less so for runs cut by a fixed budget.

    Parameters
    ----------
    curves : pandas.DataFrame
        A table from :func:`read_curves` or from one of the readers.
    value : str
        The column that is reported.
    metric : Metric
        The orientation of ``value``; the gap is positive when the selected epoch is better.
    select_on, select_metric : optional
        As in :func:`read_epoch`; by default the best epoch is chosen on ``value`` with ``metric``.
    by : str or None, default "condition"
        The column that groups the runs; ``None`` for one group.

    Returns
    -------
    pandas.DataFrame
        One row per group: ``n_runs``, ``mean_selected``, ``mean_last``, ``mean_gap``,
        ``median_gap`` and ``mean_epochs_after`` (epochs from the selected to the last).
    """
    if select_on is not None and select_on != value and select_metric is None:
        msg = (
            f"select_on={select_on!r} needs select_metric, the orientation of that column: "
            f"the one of {value!r} does not apply to it"
        )
        raise ValueError(msg)
    runs = read_epoch(
        curves,
        value,
        rule="best",
        select_on=select_on,
        select_metric=metric if select_metric is None else select_metric,
    )
    sign = 1.0 if metric.higher_is_better else -1.0
    runs["gap"] = sign * (runs["value"] - runs["last_value"])
    runs["epochs_after"] = runs["last_epoch"] - runs["epoch"]
    if by is None:
        runs["group"] = "all"
        by = "group"
    elif by not in runs.columns:
        msg = f"the curves have no per-run column {by!r} to group by"
        raise ValueError(msg)
    table: pd.DataFrame = runs.groupby(by, sort=True).agg(
        n_runs=("value", "size"),
        mean_selected=("value", "mean"),
        mean_last=("last_value", "mean"),
        mean_gap=("gap", "mean"),
        median_gap=("gap", "median"),
        mean_epochs_after=("epochs_after", "mean"),
    )
    logger.info(
        "gap between the best and the last epoch of %r: %d runs in %d groups, %d of them read at "
        "their last epoch",
        value,
        len(runs),
        len(table),
        int((runs["epochs_after"] == 0).sum()),
    )
    return table


def emulate_early_stopping(
    curves: pd.DataFrame,
    monitor: str,
    monitor_metric: Metric,
    patience: int,
    *,
    value: str | None = None,
    min_delta: float = 0.0,
) -> pd.DataFrame:
    """Replay early stopping on stored curves, for example with a shorter patience.

    The monitored column improves when it beats its best so far by more than ``min_delta`` in the
    orientation of ``monitor_metric``. Training stops after ``patience`` epochs without improvement,
    and the run is read at its best epoch up to that point.

    Parameters
    ----------
    curves : pandas.DataFrame
        A table from :func:`read_curves` or from one of the readers.
    monitor : str
        The column that early stopping watches.
    monitor_metric : Metric
        Its orientation.
    patience : int
        Epochs without improvement before stopping; at least 1.
    value : str, optional
        A column to read at the best epoch, such as the test metric.
    min_delta : float, default 0.0
        The smallest change that counts as an improvement.

    Returns
    -------
    pandas.DataFrame
        One row per run: ``run_id``, ``best_epoch``, ``stop_epoch``, ``stopped`` (whether patience
        ran out before the stored curve ended) and, with ``value``, the ``value`` at the best epoch.
    """
    waited: object = patience
    if isinstance(waited, bool) or not isinstance(waited, numbers.Integral) or patience < 1:
        msg = f"patience must be an integer of at least 1, got {patience!r}"
        raise ValueError(msg)
    if not (math.isfinite(min_delta) and min_delta >= 0):
        msg = f"min_delta must be zero or more, got {min_delta}"
        raise ValueError(msg)
    columns = ["run_id", "epoch", monitor] + ([] if value is None else [value])
    _require_columns(curves, columns)
    sign = 1.0 if monitor_metric.higher_is_better else -1.0
    rows = []
    for run, group in _runs_by_epoch(curves):
        logged = group[group[monitor].notna()]
        if logged.empty:
            msg = f"run {run!r} never logged {monitor!r}"
            raise ValueError(msg)
        scores = sign * logged[monitor].to_numpy(dtype=float)
        best, best_index, wait, stop_index, stopped = scores[0], 0, 0, len(scores) - 1, False
        for index in range(1, len(scores)):
            if scores[index] > best + min_delta:
                best, best_index, wait = scores[index], index, 0
            else:
                wait += 1
                if wait >= patience:
                    stop_index, stopped = index, True
                    break
        row: dict[str, object] = {
            "run_id": run,
            "best_epoch": logged["epoch"].iloc[best_index],
            "stop_epoch": logged["epoch"].iloc[stop_index],
            "stopped": stopped,
        }
        if value is not None:
            row["value"] = float(logged[value].iloc[best_index])
        rows.append(row)
    table: pd.DataFrame = pd.DataFrame(rows)
    logger.info(
        "early stopping replayed on %d runs: monitor %r, patience %d, min_delta %g; %d stop "
        "before their curve ends",
        len(rows),
        monitor,
        patience,
        min_delta,
        sum(bool(row["stopped"]) for row in rows),
    )
    return table


def read_keras_csv(
    path: Source, *, run_id: str | int | None = None, separator: str = ","
) -> pd.DataFrame:
    """Read the CSV file written by the ``CSVLogger`` callback of Keras.

    Parameters
    ----------
    path : path
        The log file, with an ``epoch`` column numbered from 0 as Keras writes it.
    run_id : optional
        The identifier of the run; by default the name of the folder that holds the file.
    separator : str, default ","
        The separator of the file, the one given to ``CSVLogger``.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`.
    """
    frame = pd.read_csv(path, sep=separator)
    return _with_run(frame, path, run_id)


def read_lightning_csv(path: Source, *, run_id: str | int | None = None) -> pd.DataFrame:
    """Read the ``metrics.csv`` file written by the ``CSVLogger`` of PyTorch Lightning.

    Lightning writes training metrics at some steps and validation metrics at the end of each
    epoch, each on its own row. The rows of an epoch are merged, keeping the last logged value of
    each column; the ``step`` column is dropped.

    Parameters
    ----------
    path : path
        The ``metrics.csv`` file, with an ``epoch`` column numbered from 0.
    run_id : optional
        The identifier of the run; by default the name of the folder that holds the file.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`.
    """
    frame = pd.read_csv(path)
    if "epoch" not in frame.columns:
        msg = f"{path} has no epoch column"
        raise ValueError(msg)
    if "step" in frame.columns:
        frame = frame.sort_values("step", kind="stable").drop(columns=["step"])
    # Callbacks such as the learning-rate monitor log rows without an epoch: each takes the
    # epoch of the rows logged after it, or of the last ones if nothing follows.
    epochs = frame["epoch"].bfill().ffill()
    frame = frame.assign(epoch=epochs.astype(int) if (epochs == epochs.round()).all() else epochs)
    merged = frame.groupby("epoch", sort=True).last().reset_index()
    logger.debug("merged %d logged rows into %d epochs", len(frame), len(merged))
    return _with_run(merged, path, run_id)


def read_hf_trainer_state(path: Source, *, run_id: str | int | None = None) -> pd.DataFrame:
    """Read the ``log_history`` of the ``trainer_state.json`` file of the Hugging Face ``Trainer``.

    The entries logged at the same (possibly fractional) epoch, such as the training loss and the
    evaluation metrics, are merged, keeping the last value of each key.

    Parameters
    ----------
    path : path
        The ``trainer_state.json`` file.
    run_id : optional
        The identifier of the run; by default the name of the folder that holds the file.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`, with the epoch as Hugging Face logs it.
    """
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    history = pd.DataFrame(state["log_history"])
    merged = history.groupby("epoch", sort=True).last().reset_index()
    logger.debug("merged %d logged entries into %d epochs", len(history), len(merged))
    return _with_run(merged, path, run_id)


def read_ultralytics(
    run_dir: Source,
    *,
    run_id: str | int | None = None,
    fitness_weights: Sequence[float] | None = None,
    args: Sequence[str] = ("seed",),
) -> pd.DataFrame:
    """Read the ``results.csv`` (and ``args.yaml``) of an Ultralytics training run.

    Parameters
    ----------
    run_dir : path
        The folder of the run.
    run_id : optional
        The identifier of the run; by default the name of the folder.
    fitness_weights : sequence of four float, optional
        Weights of precision, recall, mAP50 and mAP50-95 for a ``fitness`` column, the quantity
        by which Ultralytics keeps its best checkpoint. It changed between versions:
        :data:`ULTRALYTICS_FITNESS_V8_0` and :data:`ULTRALYTICS_FITNESS_V8_4`.
    args : sequence of str, default ("seed",)
        Arguments of ``args.yaml`` to add as columns, when that file exists. Reading it needs the
        ``yaml`` extra (PyYAML).

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`; the epoch is numbered from 1, as Ultralytics writes
        it. Header names are stripped of the padding that earlier versions added.
    """
    folder = Path(run_dir)
    frame = pd.read_csv(folder / "results.csv")
    frame.columns = [str(c).strip() for c in frame.columns]
    if fitness_weights is not None:
        if len(fitness_weights) != len(ULTRALYTICS_BOX_METRICS):
            msg = "fitness_weights needs one weight for each of precision, recall, mAP50, mAP50-95"
            raise ValueError(msg)
        missing = [c for c in ULTRALYTICS_BOX_METRICS if c not in frame.columns]
        if missing:
            msg = f"results.csv has no column {missing[0]!r} for the fitness"
            raise ValueError(msg)
        other_tasks = [
            c for c in frame.columns if c.startswith("metrics/") and c[-3:] in _MASK_POSE
        ]
        if other_tasks:
            msg = (
                "the fitness column is the one of detection; this run also has mask or pose "
                f"metrics ({other_tasks[0]!r}), which Ultralytics adds to its fitness"
            )
            raise ValueError(msg)
        frame["fitness"] = sum(
            w * frame[c] for w, c in zip(fitness_weights, ULTRALYTICS_BOX_METRICS, strict=True)
        )
    args_file = folder / "args.yaml"
    if args and args_file.exists():
        yaml = _require("yaml", "yaml")
        settings = yaml.safe_load(args_file.read_text(encoding="utf-8")) or {}
        absent = [name for name in args if name not in settings]
        if absent:
            logger.info("args.yaml of %s has no entry %s: those columns are empty", folder, absent)
        for name in args:
            # One value per run: a list, such as the devices, is kept whole in every row.
            frame[name] = pd.Series([settings.get(name)] * len(frame), index=frame.index)
    identifier = folder.resolve().name if run_id is None else run_id
    return _checked(_long_table(frame.assign(run_id=identifier)), folder / "results.csv")


def read_tensorboard(
    logdir: Source,
    *,
    tags: Sequence[str] | None = None,
    run_id: str | int | None = None,
) -> pd.DataFrame:
    """Read the scalar summaries of a TensorBoard log folder.

    Needs the ``tensorboard`` extra. The step of each scalar becomes the ``epoch`` column; when a
    step was logged twice, as after a restart, its last value is kept. Summaries written as tensors
    by TensorFlow 2 are not read.

    Parameters
    ----------
    logdir : path
        The folder with the event files of one run.
    tags : sequence of str, optional
        The scalar tags to read; by default all of them.
    run_id : optional
        The identifier of the run; by default the name of the folder.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`, one column per tag.
    """
    module = _require("tensorboard.backend.event_processing.event_accumulator", "tensorboard")
    accumulator = module.EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = list(accumulator.Tags()["scalars"])
    wanted = available if tags is None else list(tags)
    unknown = [t for t in wanted if t not in available]
    if unknown:
        msg = f"no scalar tag {unknown[0]!r}; available: {available}"
        raise ValueError(msg)
    series = {
        tag: pd.Series({e.step: e.value for e in accumulator.Scalars(tag)}, dtype=float)
        for tag in wanted
    }
    frame = pd.DataFrame(series).rename_axis("epoch").reset_index()
    identifier = Path(logdir).resolve().name if run_id is None else run_id
    return _checked(_long_table(frame.assign(run_id=identifier)), logdir)


def read_mlflow(
    experiment: str,
    metrics: Sequence[str],
    *,
    tracking_uri: str | None = None,
    params: Sequence[str] = ("seed",),
    filter_string: str = "",
) -> pd.DataFrame:
    """Read the metric histories of the runs of an MLflow experiment.

    Needs the ``mlflow`` extra. The step of each logged value becomes the ``epoch`` column; when
    a metric was logged twice at one step, the later value by timestamp is kept.

    Parameters
    ----------
    experiment : str
        The name of the experiment.
    metrics : sequence of str
        The metrics to read.
    tracking_uri : str, optional
        The tracking server or store; by default the one MLflow is configured with.
    params : sequence of str, default ("seed",)
        Run parameters to add as columns. MLflow stores them as text; values that are integers are
        converted.
    filter_string : str, default ""
        An MLflow filter on the runs.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`; ``run_id`` is the MLflow run identifier, and
        ``run_name`` is added.
    """
    _require_names(metrics, "metrics")
    tracking = _require("mlflow.tracking", "mlflow")
    client = tracking.MlflowClient(tracking_uri=tracking_uri)
    found = client.get_experiment_by_name(experiment)
    if found is None:
        msg = f"no MLflow experiment named {experiment!r}"
        raise ValueError(msg)
    frames = []
    token = None
    while True:
        page = client.search_runs(
            [found.experiment_id], filter_string=filter_string, page_token=token
        )
        for run in page:
            series = {}
            for name in metrics:
                history = sorted(
                    client.get_metric_history(run.info.run_id, name),
                    key=lambda m: (m.step, m.timestamp),
                )
                if len(history) > 1 and len({m.step for m in history}) == 1:
                    msg = (
                        f"run {run.info.run_id!r} logged {len(history)} values of {name!r} at one "
                        "step, so its epochs cannot be told apart; log the metric with its step"
                    )
                    raise ValueError(msg)
                series[name] = pd.Series({m.step: m.value for m in history}, dtype=float)
            frame = pd.DataFrame(series).rename_axis("epoch").reset_index()
            frame["run_name"] = run.info.run_name
            for name in params:
                frame[name] = _as_number(run.data.params.get(name))
            frames.append(frame.assign(run_id=run.info.run_id))
        token = page.token
        if not token:
            break
    return _checked(_concat(frames), f"the MLflow experiment {experiment!r}", metrics)


def read_wandb(
    path: str,
    metrics: Sequence[str],
    *,
    epoch: str = "_step",
    config: Sequence[str] = ("seed",),
    filters: Mapping[str, Any] | None = None,
    api: Any = None,
) -> pd.DataFrame:
    """Read the histories of the runs of a Weights & Biases project.

    Needs the ``wandb`` extra and access to the project. Every logged row is read with
    ``scan_history``, which, unlike ``history``, does not sample the rows. That call returns only
    the rows that hold every requested key, and metrics logged in separate calls to ``wandb.log``
    (training and validation, for example) share no row; each metric is therefore read on its own
    and the metrics are joined by ``epoch``, keeping the last value logged at each one.

    Parameters
    ----------
    path : str
        The project, as ``"entity/project"``.
    metrics : sequence of str
        The metrics to read.
    epoch : str, default "_step"
        The logged key that numbers the epochs, such as ``"epoch"`` when it was logged.
    config : sequence of str, default ("seed",)
        Configuration values to add as columns.
    filters : mapping, optional
        A W&B filter on the runs.
    api : wandb.Api, optional
        An existing API object; by default a new one.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves`; ``run_id`` is the W&B run identifier, and
        ``run_name`` is added.
    """
    _require_names(metrics, "metrics")
    if api is None:
        api = _require("wandb", "wandb").Api()
    frames = []
    for run in api.runs(path, filters=dict(filters) if filters is not None else None):
        frame = pd.DataFrame({"epoch": pd.Series(dtype=float)})
        for metric in metrics:
            rows = list(run.scan_history(keys=[metric, epoch]))
            series = pd.DataFrame(rows, columns=[epoch, metric]).rename(columns={epoch: "epoch"})
            # W&B writes the values that are not finite as text ("NaN", "Infinity"). As text they
            # would be compared as such when choosing an epoch; they are missing values.
            values = pd.to_numeric(series[metric], errors="coerce")
            series[metric] = values.where(np.isfinite(values))
            series = series.groupby("epoch", sort=True).last().reset_index()
            frame = frame.merge(series, on="epoch", how="outer")
        frame = frame.sort_values("epoch").reset_index(drop=True)
        frame["run_name"] = run.name
        for name in config:
            frame[name] = run.config.get(name)
        frames.append(frame.assign(run_id=run.id))
    return _checked(_concat(frames), f"the W&B project {path!r}", metrics)


def read_many(
    paths: Iterable[Source],
    reader: Callable[..., pd.DataFrame],
    *,
    meta: Callable[[Path], Mapping[str, object]] | None = None,
    run_id: Callable[[Path], str | int] | None = None,
    **options: Any,
) -> pd.DataFrame:
    """Apply one reader to many runs and stack the results.

    Parameters
    ----------
    paths : iterable of path
        One log file or folder per run.
    reader : callable
        One of the readers of this module, such as :func:`read_keras_csv`.
    meta : callable, optional
        A function of the path that returns per-run columns, such as the condition and the seed.
        A ``run_id`` key there also names the run.
    run_id : callable, optional
        A function of the path that names each run. By default each reader names the run after
        the folder that holds the file, which repeats when several runs share a folder name, as
        in ``exp1/lightning_logs/version_0`` and ``exp2/lightning_logs/version_0``; a function
        such as ``lambda p: "/".join(p.parts[-4:-1])`` keeps them apart.
    **options
        Passed to the reader.

    Returns
    -------
    pandas.DataFrame
        The long table of :func:`read_curves` with the runs of every path.

    Raises
    ------
    ValueError
        If no run was found, or two paths give the same run name.
    """
    _require_names(paths, "paths")
    naming: object = run_id
    if naming is not None and not callable(naming):
        msg = "run_id must be a function of the path; one fixed name would repeat for every run"
        raise TypeError(msg)
    frames: list[pd.DataFrame] = []
    seen: dict[object, Source] = {}
    for path in paths:
        named = {} if run_id is None else {"run_id": run_id(Path(path))}
        # Hundreds of files would give hundreds of lines: here each file is a detail of the stack.
        token = _ONE_OF_MANY.set(True)
        try:
            frame = reader(path, **options, **named)
        finally:
            _ONE_OF_MANY.reset(token)
        for name, entry in (meta(Path(path)) if meta is not None else {}).items():
            frame[name] = cast("Any", entry)
        for name in frame["run_id"].unique():
            if name in seen:
                msg = (
                    f"the runs of {seen[name]} and {path} are both named {name!r}; pass run_id, a "
                    "function of the path, or a run_id key in meta"
                )
                raise ValueError(msg)
            seen[name] = path
        frames.append(frame)
    table = _concat(frames)
    logger.info(
        "stacked %s from %s read with %s; columns: %s",
        count(int(table["run_id"].nunique()), "run"),
        count(len(frames), "path"),
        getattr(reader, "__name__", reader),
        list(table.columns),
    )
    return table


_ONE_OF_MANY: contextvars.ContextVar[bool] = contextvars.ContextVar("one_of_many", default=False)
"""Whether a reader is being called by :func:`read_many`, which logs the stack and not each file."""


def _long_table(
    frame: pd.DataFrame, *, run_id: str = "run_id", epoch: str = "epoch"
) -> pd.DataFrame:
    """Return per-epoch curves as the long table of :func:`read_curves`, sorted by run and epoch."""
    if run_id not in frame.columns:
        msg = f"the curves have no column {run_id!r} for the run"
        raise ValueError(msg)
    frame = frame.rename(columns={run_id: "run_id"})
    if epoch in frame.columns:
        frame = frame.rename(columns={epoch: "epoch"})
    else:
        frame = _explode_lists(frame)
    if frame.duplicated(["run_id", "epoch"]).any():
        msg = "some run repeats an epoch"
        raise ValueError(msg)
    ordered = ["run_id", "epoch", *[c for c in frame.columns if c not in ("run_id", "epoch")]]
    result: pd.DataFrame = frame[ordered].sort_values(["run_id", "epoch"]).reset_index(drop=True)
    return result


def _read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or JSON Lines file."""
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".csv"):
        return pd.read_csv(path)
    if suffixes.endswith((".jsonl", ".jsonl.gz")):
        if suffixes.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
        records: pd.DataFrame = pd.DataFrame([json.loads(line) for line in lines if line.strip()])
        return records
    msg = f"cannot read {path.name!r}: use a CSV or JSON Lines (.jsonl, .jsonl.gz) file"
    raise ValueError(msg)


def _explode_lists(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn one row per run with one list per metric into one row per run and epoch."""
    lists = [c for c in frame.columns if frame[c].map(lambda v: isinstance(v, list)).all()]
    if not lists:
        msg = "the curves have neither an epoch column nor one list per metric"
        raise ValueError(msg)
    repeated = frame["run_id"][frame["run_id"].duplicated()].unique().tolist()
    if repeated:
        msg = f"a run repeats: {repeated[:5]}; with one list per metric, each run is one row"
        raise ValueError(msg)
    lengths = frame[lists].apply(lambda column: column.map(len))
    if not lengths.eq(lengths.iloc[:, 0], axis=0).all().all():
        msg = "the lists of some run differ in length"
        raise ValueError(msg)
    long: pd.DataFrame = frame.explode(lists, ignore_index=True)
    long["epoch"] = long.groupby("run_id").cumcount() + 1
    for column in lists:
        long[column] = pd.to_numeric(long[column])
    logger.debug(
        "one list per metric in each of %d runs: %s; epochs numbered from 1", len(frame), lists
    )
    return long


def _require_columns(curves: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise when the curves lack one of the columns."""
    for column in dict.fromkeys(columns):
        if column not in curves.columns:
            msg = f"the curves have no column {column!r}"
            raise ValueError(msg)


def _runs_by_epoch(curves: pd.DataFrame) -> Iterable[tuple[Any, pd.DataFrame]]:
    """Each run with its rows in epoch order; rows of the same epoch keep their order."""
    for run, group in curves.groupby("run_id", sort=True):
        yield run, group.sort_values("epoch", kind="stable")


_READ_COLUMNS = ("value", "last_value", "last_epoch")
"""Columns that :func:`read_epoch` writes beside ``run_id`` and ``epoch``."""


def _per_run_columns(curves: pd.DataFrame, *, exclude: set[str]) -> list[str]:
    """Return the columns that keep one value over the epochs of every run, such as the seed.

    A column counts only if it is constant in each run, so a run of a single epoch does not turn
    its metrics into per-run columns.
    """
    skip = {"run_id", "epoch", *exclude}
    columns = []
    for column in curves.columns:
        if column in skip:
            continue
        per_run = curves.groupby("run_id", sort=False)[column].nunique(dropna=False)
        if bool((per_run <= 1).all()):
            columns.append(str(column))
    clash = sorted(set(columns) & set(_READ_COLUMNS))
    if clash:
        msg = f"the curves have per-run columns named {clash}, which read_epoch writes; rename them"
        raise ValueError(msg)
    return columns


def _with_run(frame: pd.DataFrame, path: Source, run_id: str | int | None) -> pd.DataFrame:
    """Add the run identifier, by default the folder of the log file, and check the table."""
    # Resolved, so that a file given by its name alone is named after the folder that holds it.
    identifier = Path(path).resolve().parent.name if run_id is None else run_id
    return _checked(_long_table(frame.assign(run_id=identifier)), path)


def _checked(table: pd.DataFrame, source: object, metrics: Iterable[str] = ()) -> pd.DataFrame:
    """Return the table of a reader, after checking that it read some epoch of each metric."""
    if table.empty:
        msg = f"no epoch was read from {source}"
        raise ValueError(msg)
    never = [m for m in metrics if m not in table.columns or bool(table[m].isna().all())]
    if never:
        msg = f"no run of {source} logged {never}; check the names of the metrics"
        raise ValueError(msg)
    logger.log(
        logging.DEBUG if _ONE_OF_MANY.get() else logging.INFO,
        "read %s, %s in all, from %s; columns: %s",
        count(int(table["run_id"].nunique()), "run"),
        count(len(table), "epoch"),
        source,
        list(table.columns),
    )
    return table


def _require_names(names: object, argument: str) -> None:
    """Raise when one string is given where a collection of names or paths is expected."""
    if isinstance(names, str | bytes | PathLike):
        msg = f"{argument} must be a collection, not one name, got {names!r}"
        raise TypeError(msg)


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack per-run tables into one long table."""
    if not frames:
        msg = "no runs were found"
        raise ValueError(msg)
    return _long_table(pd.concat(frames, ignore_index=True))


def _as_number(text: object) -> object:
    """Convert a number stored as text, as MLflow stores parameters; leave anything else."""
    if not isinstance(text, str):
        return text
    if text.lstrip("-").isdigit():
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _require(module: str, extra: str) -> Any:
    """Import an optional dependency, or say which extra installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        msg = f"this reader needs the optional dependency of 'tetera[{extra}]'"
        raise ImportError(msg) from error

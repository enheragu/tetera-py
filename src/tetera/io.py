"""Reading per-run tables into the form the analyses take.

The analyses work on arrays: the runs of each condition, or a matrix of runs paired by seed. This
module reads a long-format table, one row per run, checks it and returns those arrays.
"""

import logging
from collections.abc import Mapping, Sequence
from os import PathLike

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tetera._text import count

logger = logging.getLogger(__name__)

__all__ = [
    "groups",
    "paired",
    "read_runs",
]

REQUIRED = ("value", "condition")


def read_runs(
    source: str | PathLike[str] | pd.DataFrame,
    *,
    columns: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Read and check a long-format table of runs.

    Parameters
    ----------
    source : path or pandas.DataFrame
        A CSV file or a DataFrame with one row per run.
    columns : mapping of str to str, optional
        The name in ``source`` of each standard column. The standard names are ``value`` and
        ``condition`` (required), and ``seed``, ``init_seed``, ``order_seed``, ``unit``,
        ``machine`` and ``run_id`` (optional); for example ``{"value": "accuracy"}``.

    Returns
    -------
    pandas.DataFrame
        The columns under their standard names, in that order.

    Raises
    ------
    ValueError
        If the table is empty or has two columns of the same name; a required column, or one
        named in ``columns``, is missing; ``columns`` has a key that is not a standard name; a
        run has no condition, seed, unit, machine or ``run_id`` where the table has that column;
        a value is not a finite number; a condition repeats a combination of its seeds, unit and
        machine; or ``run_id`` repeats.
    """
    frame = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    repeated = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
    if repeated:
        msg = f"the table has several columns named {repeated}"
        raise ValueError(msg)
    if frame.empty:
        msg = "the table has no runs"
        raise ValueError(msg)
    optional = ("seed", "init_seed", "order_seed", "unit", "machine", "run_id")
    unknown = sorted(set(columns or {}) - {*REQUIRED, *optional})
    if unknown:
        msg = f"columns has keys that are not standard names: {unknown}"
        raise ValueError(msg)
    mapping = {"value": "value", "condition": "condition", **(columns or {})}
    renamed = {}
    for standard in (*REQUIRED, *optional):
        name = mapping.get(standard, standard)
        if name in frame.columns:
            renamed[standard] = frame[name]
        elif standard in REQUIRED or standard in (columns or {}):
            msg = f"the table has no column {name!r} for {standard!r}"
            raise ValueError(msg)
    runs: pd.DataFrame = pd.DataFrame(renamed)
    if runs["condition"].isna().any():
        msg = "every run needs a condition; some rows have none"
        raise ValueError(msg)
    values = pd.to_numeric(runs["value"], errors="coerce")
    if values.isna().any() or not np.all(np.isfinite(values.to_numpy(dtype=float))):
        msg = "every value must be a finite number"
        raise ValueError(msg)
    runs["value"] = values.astype(float)
    keys = [k for k in ("seed", "init_seed", "order_seed", "unit", "machine") if k in runs.columns]
    missing = [k for k in (*keys, "run_id") if k in runs.columns and runs[k].isna().any()]
    if missing:
        msg = f"some runs have no value of {missing}"
        raise ValueError(msg)
    if keys and runs.duplicated(["condition", *keys]).any():
        msg = f"some condition repeats a combination of {keys}"
        raise ValueError(msg)
    if "run_id" in runs.columns and runs["run_id"].duplicated().any():
        msg = "run_id repeats: it must name one run"
        raise ValueError(msg)
    logger.info(
        "read %s of %s; columns: %s",
        count(len(runs), "run"),
        count(int(runs["condition"].nunique()), "condition"),
        list(runs.columns),
    )
    return runs


def groups(runs: pd.DataFrame) -> dict[str, NDArray[np.float64]]:
    """Return the runs of each condition, by name.

    Parameters
    ----------
    runs : pandas.DataFrame
        A table from :func:`read_runs`.

    Returns
    -------
    dict of str to numpy.ndarray

    Raises
    ------
    ValueError
        If two conditions have the same name as text.
    """
    result = {
        str(name): rows["value"].to_numpy(dtype=np.float64)
        for name, rows in runs.groupby("condition", sort=False)
    }
    if len(result) != runs["condition"].nunique():
        msg = "two conditions have the same name as text, such as 1 and '1'; rename one"
        raise ValueError(msg)
    return result


def paired(runs: pd.DataFrame, *, conditions: Sequence[str] | None = None) -> pd.DataFrame:
    """Return a (seed, condition) table of the seeds every selected condition has.

    Parameters
    ----------
    runs : pandas.DataFrame
        A table from :func:`read_runs` with a ``seed`` column.
    conditions : sequence of str, optional
        The conditions to keep; by default all.

    Returns
    -------
    pandas.DataFrame
        One row per shared seed and one column per condition.

    Raises
    ------
    ValueError
        If the table has no seed column, a selected condition is missing, a condition repeats
        a seed, as when the table holds several units or machines, or no seed is shared by every
        selected condition.
    """
    if "seed" not in runs.columns:
        msg = "the table has no seed column, so runs cannot be paired"
        raise ValueError(msg)
    if conditions is not None:
        missing = [c for c in conditions if c not in set(runs["condition"])]
        if missing:
            msg = f"the table has no condition {missing}"
            raise ValueError(msg)
    selected = runs if conditions is None else runs[runs["condition"].isin(list(conditions))]
    if selected.duplicated(["seed", "condition"]).any():
        extra = [c for c in ("unit", "machine", "init_seed", "order_seed") if c in runs.columns]
        msg = (
            "some condition repeats a seed, so the runs cannot be paired by seed alone; "
            f"select one value of {extra} first"
            if extra
            else "some condition repeats a seed"
        )
        raise ValueError(msg)
    wide = selected.pivot(index="seed", columns="condition", values="value")  # noqa: PD010
    complete: pd.DataFrame = wide.dropna()
    logger.info(
        "paired %d conditions by seed: %d of %d seeds are in all of them",
        wide.shape[1],
        len(complete),
        len(wide),
    )
    if complete.empty:
        msg = "no seed is shared by every selected condition, so no run can be paired"
        raise ValueError(msg)
    if conditions is not None:
        complete = complete[list(conditions)]
    return complete

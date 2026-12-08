"""Reports: tables of results in plain text, Markdown, LaTeX and CSV.

Every result of the library has ``to_dict()``. :func:`table` turns a list of results into a pandas
DataFrame, from which CSV comes directly (``DataFrame.to_csv``). :func:`to_text`,
:func:`to_markdown` and :func:`to_latex` write a DataFrame as a plain-text, Markdown or LaTeX
table. The LaTeX output is neutral by default; decimals, vertical rules and bold for the best value
of a column are options, so that the format of each journal can be followed.

:func:`summary_table` builds the variance-aware reporting table of a set of conditions: number of
runs, mean, standard deviation, fitted quantile with its family, best run and the fit check.
:func:`findings_to_markdown` writes the findings of :mod:`tetera.checks`.
"""

import numbers
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from tetera import defaults
from tetera._text import latex_escape
from tetera.checks import CHECKLIST, CheckReport
from tetera.describe import summarize
from tetera.families import Family
from tetera.metric import Metric

__all__ = [
    "Serializable",
    "findings_to_markdown",
    "summary_table",
    "table",
    "to_latex",
    "to_markdown",
    "to_text",
]


class Serializable(Protocol):
    """Any result of the library: it has ``to_dict()``."""

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain values."""
        ...


def table(results: Sequence[Serializable], *, index: Sequence[str] | None = None) -> pd.DataFrame:
    """Return a DataFrame with one row per result and one column per field.

    Nested results are flattened with dotted names, for example ``quantile.value``, and the two
    limits of an interval become two columns, for example ``ci.low`` and ``ci.high``, so that
    they are formatted like any other number.

    Parameters
    ----------
    results : sequence
        Results of the library.
    index : sequence of str, optional
        A label per result, used as the index.

    Returns
    -------
    pandas.DataFrame
    """
    rows = [_flatten(result.to_dict()) for result in results]
    frame: pd.DataFrame = pd.DataFrame(rows)
    if index is not None:
        if len(index) != len(rows):
            msg = f"index needs one label per result, got {len(index)} for {len(rows)}"
            raise ValueError(msg)
        frame.index = pd.Index(list(index))
    return frame


def summary_table(
    groups: Mapping[str, ArrayLike],
    metric: Metric,
    *,
    family: Family = "normal",
    q: float | None = None,
    ddof: int = defaults.DDOF,
    clip: bool = True,
) -> pd.DataFrame:
    """Return the variance-aware reporting table of several conditions.

    Parameters
    ----------
    groups : mapping of str to array_like
        The runs of each condition.
    metric : Metric
        The metric, with its orientation and bounds.
    family : str, default "normal"
        Family of the reported quantile.
    q : float, optional
        Level of the reported quantile; by default the one of the metric (P90 or P10).
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.
    clip : bool, default True
        Clip the quantile to the bounds of the metric, as in :func:`tetera.describe.summarize`.

    Returns
    -------
    pandas.DataFrame
        Columns ``N``, ``best``, ``mean``, ``sd``, the quantile (``P90`` or ``P10``), ``family``
        and ``check``, one row per condition. ``check`` is the share of runs at the quantile or
        better (``Summary.share_at_or_beyond``), named as in the reporting tables of the
        MNIST and CPC18 studies.
    """
    rows = {}
    label = ""
    for name, values in groups.items():
        summary = summarize(values, metric, family=family, q=q, ddof=ddof, clip=clip)
        label = f"P{100 * summary.quantile.q:g}"
        rows[name] = {
            "N": summary.n_runs,
            "best": summary.best,
            "mean": summary.mean,
            "sd": summary.sd,
            label: summary.quantile.value,
            "family": summary.quantile.family,
            "check": summary.share_at_or_beyond,
        }
    result: pd.DataFrame = pd.DataFrame.from_dict(rows, orient="index")
    return result


def to_text(frame: pd.DataFrame, *, decimals: int = 3) -> str:
    """Return the table as aligned plain text.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table.
    decimals : int, default 3
        Decimals of the floating-point columns.

    Returns
    -------
    str
    """
    _check_columns(frame)
    cells = _formatted(frame, _places(decimals), {}, bold=None)
    header = ["", *[str(c) for c in frame.columns]]
    body = [[str(i), *row] for i, row in zip(frame.index, cells, strict=True)]
    widths = [max(len(r[k]) for r in [header, *body]) for k in range(len(header))]
    lines = [
        "  ".join(
            cell.ljust(widths[k]) if k == 0 else cell.rjust(widths[k]) for k, cell in enumerate(row)
        )
        for row in [header, *body]
    ]
    return "\n".join(line.rstrip() for line in lines)


def to_markdown(frame: pd.DataFrame, *, decimals: int = 3) -> str:
    """Return the table in Markdown (pipe table).

    Parameters
    ----------
    frame : pandas.DataFrame
        The table.
    decimals : int, default 3
        Decimals of the floating-point columns.

    Returns
    -------
    str
    """
    _check_columns(frame)
    cells = _formatted(frame, _places(decimals), {}, bold=None, escape=_escape_pipe)
    header = "| | " + " | ".join(_escape_pipe(str(c)) for c in frame.columns) + " |"
    rule = "|---|" + "---|" * len(frame.columns)
    body = [
        f"| {_escape_pipe(str(index))} | " + " | ".join(row) + " |"
        for index, row in zip(frame.index, cells, strict=True)
    ]
    return "\n".join([header, rule, *body])


def to_latex(
    frame: pd.DataFrame,
    *,
    decimals: int | Mapping[str, int] = 3,
    percent: Sequence[str] = (),
    vertical_rules: bool = False,
    bold_best: Mapping[str, Metric] | None = None,
) -> str:
    r"""Return the table as a LaTeX ``tabular``.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table.
    decimals : int or mapping of str to int, default 3
        Decimals of the floating-point columns, for all or per column.
    percent : sequence of str, default ()
        Columns that hold shares, written as percentages with ``\%``.
    vertical_rules : bool, default False
        Rules between columns, as in some house styles; journals often ask for none.
    bold_best : mapping of str to Metric, optional
        Columns whose best value, by the orientation of their metric, is set in bold.

    Returns
    -------
    str
    """
    _check_columns(frame)
    if isinstance(decimals, Mapping):
        unknown = sorted(set(decimals) - {str(column) for column in frame.columns})
        if unknown:
            msg = f"decimals names columns that the table does not have: {unknown}"
            raise ValueError(msg)
        per_column = {column: _places(places) for column, places in decimals.items()}
        default = 3
    else:
        per_column, default = {}, _places(decimals)
    cells = _formatted(
        frame, default, per_column, bold=bold_best, percent=set(percent), escape=_escape
    )
    separator = "|" if vertical_rules else ""
    spec = separator + separator.join(["l"] + ["c"] * len(frame.columns)) + separator
    header = " & " + " & ".join(_escape(str(c)) for c in frame.columns) + r" \\"
    body = [
        f"{_escape(str(index))} & " + " & ".join(row) + r" \\"
        for index, row in zip(frame.index, cells, strict=True)
    ]
    return "\n".join(
        [
            f"\\begin{{tabular}}{{{spec}}}",
            r"\hline",
            header,
            r"\hline",
            *body,
            r"\hline",
            r"\end{tabular}",
        ]
    )


def findings_to_markdown(report: CheckReport) -> str:
    """Return the findings of a check report as a Markdown list, errors first.

    Parameters
    ----------
    report : CheckReport
        The result of :func:`tetera.checks.run_checks`.

    Returns
    -------
    str
    """
    if not report.findings:
        return "No findings." + (
            f" Checks run: {', '.join(report.passed)}." if report.passed else ""
        )
    lines = [
        f"- **{f.level}** ({f.check}; {CHECKLIST[f.item]}): {f.message}" for f in report.findings
    ]
    if report.passed:
        lines.append(f"- Passed: {', '.join(report.passed)}.")
    return "\n".join(lines)


INTERVAL_FIELDS = frozenset(
    {
        "ci",
        "ci_tost",
        "row_share",
        "column_share",
        "interaction_share",
        "rows_only_range",
        "columns_only_range",
    }
)
"""Fields of the results that hold the two limits of an interval, when they are a pair."""


def _flatten(
    data: Mapping[str, object], prefix: str = "", *, intervals: bool = False
) -> dict[str, object]:
    """Flatten nested mappings with dotted keys, and intervals into ``.low`` and ``.high``.

    Only the fields that are intervals are split: a pair of p-values or of fitted parameters is
    two values of one field, not a lower and an upper limit.
    """
    flat: dict[str, object] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        interval = intervals or key in INTERVAL_FIELDS
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}.", intervals=interval))
        elif interval and _is_pair(value):
            low, high = cast("Sequence[float]", value)
            flat[f"{name}.low"], flat[f"{name}.high"] = low, high
        else:
            flat[name] = value
    return flat


def _places(decimals: object) -> int:
    """Return the number of decimals as an integer of zero or more."""
    if isinstance(decimals, bool) or not isinstance(decimals, numbers.Integral) or decimals < 0:
        msg = f"decimals must be an integer of zero or more, got {decimals!r}"
        raise ValueError(msg)
    return int(decimals)


def _escape_pipe(text: str) -> str:
    """Escape the column separator of a Markdown pipe table."""
    return text.replace("|", "\\|")


def _is_pair(value: object) -> bool:
    """Whether a value is a pair of numbers, as the limits of an interval are."""
    return (
        isinstance(value, list | tuple)
        and len(value) == 2
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    )


def _formatted(
    frame: pd.DataFrame,
    decimals: int,
    per_column: Mapping[str, int],
    *,
    bold: Mapping[str, Metric] | None,
    percent: set[str] | None = None,
    escape: Callable[[str], str] | None = None,
) -> list[list[str]]:
    """Return the cells of the table as strings; ``escape`` applies to the cells that are text."""
    percent = percent or set()
    unknown = sorted((set(bold or {}) | percent) - {str(column) for column in frame.columns})
    if unknown:
        msg = f"bold_best and percent name columns that the table does not have: {unknown}"
        raise ValueError(msg)
    best_rows: dict[str, set[int]] = {}
    for column, metric in (bold or {}).items():
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isnan(values)):
            msg = f"bold_best needs numbers in column {column!r}"
            raise ValueError(msg)
        # The best value is the best one as printed: two cells that read the same are both best.
        places = per_column.get(column, decimals)
        scale = 100.0 if column in percent else 1.0
        shown = np.array([float(f"{scale * v:.{places}f}") for v in values])
        target = np.nanmax(shown) if metric.higher_is_better else np.nanmin(shown)
        best_rows[column] = {i for i, v in enumerate(shown) if v == target}
    rows = []
    for i in range(len(frame)):
        cells = []
        for column in frame.columns:
            value = frame[column].iloc[i]
            places = per_column.get(str(column), decimals)
            if (
                value is None
                or value is pd.NA
                or value is pd.NaT
                or (isinstance(value, float | np.floating) and np.isnan(value))
            ):
                text = ""
            elif isinstance(value, float | np.floating):
                text = _number(float(100 * value if column in percent else value), places)
                if column in percent:
                    text += "\\%"
            else:
                text = str(value) if escape is None else escape(str(value))
            if i in best_rows.get(str(column), set()):
                text = f"\\textbf{{{text}}}"
            cells.append(text)
        rows.append(cells)
    return rows


def _check_columns(frame: pd.DataFrame) -> None:
    """Raise unless the table has columns, each with its own name."""
    if len(frame.columns) == 0:
        msg = "the table has no columns"
        raise ValueError(msg)
    repeated = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
    if repeated:
        msg = f"the table has several columns named {repeated}"
        raise ValueError(msg)


def _number(value: float, places: int) -> str:
    """Format a number with its decimals; a value that rounds to zero is not written as -0."""
    text = f"{value:.{places}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


_escape = latex_escape

"""Ablations: whether a conclusion about the levels of two factors holds.

An ablation varies the levels of factors such as a batch size and a learning rate, and reads which
combination is best and how much each factor matters. With repeated runs per cell this module
provides:

- the analysis of variance of a two-factor design, with its effect sizes and, for factors with two
  levels, the size of each effect with its interval (:func:`two_way_anova`), simple effects
  (:func:`simple_effects`) and Tukey's comparisons (:func:`tukey_hsd`);
- the one-way analysis of variance of several groups, by default Welch's, which does not assume
  that the groups share their spread (:func:`one_way_anova`), and the Games-Howell comparisons,
  which do not assume it either (:func:`games_howell`);
- the consistency of seeds across conditions, ICC(3,1) (:func:`icc_3_1`);
- the correction for multiple comparisons (:func:`adjust_pvalues`, :func:`intersection_union`);
- the risk of a one-pass sequential search, and its decision trees
  (:func:`sequential_ablation_risk`);
- the best condition of each seed and the closest pair of cells (:func:`best_condition_per_seed`,
  :func:`closest_pair`).

References
----------
.. [1] Shrout, P. E. and Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater
   reliability. Psychological Bulletin, 86, 420-428.
.. [2] McGraw, K. O. and Wong, S. P. (1996). Forming inferences about some intraclass correlation
   coefficients. Psychological Methods, 1, 30-46.
.. [3] Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian
   Journal of Statistics, 6, 65-70.
.. [4] Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. Journal of the
   Royal Statistical Society B, 57, 289-300.
.. [5] Olejnik, S. and Algina, J. (2003). Generalized eta and omega squared statistics: measures
   of effect size for some common research designs. Psychological Methods, 8, 434-447.
.. [6] Bakeman, R. (2005). Recommended effect size statistics for repeated measures designs.
   Behavior Research Methods, 37, 379-384.
.. [7] Welch, B. L. (1951). On the comparison of several mean values: an alternative approach.
   Biometrika, 38, 330-336.
.. [8] Games, P. A. and Howell, J. F. (1976). Pairwise multiple comparison procedures with
   unequal n's and/or variances: a Monte Carlo study. Journal of Educational Statistics, 1,
   113-125.
.. [9] Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling.
   Technometrics, 24, 295-300.
"""

import logging
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from tetera import defaults
from tetera._serialize import plain_dict
from tetera._text import dot_escape, latex_escape
from tetera._validation import as_runs, check_alpha
from tetera.compare import TSummary
from tetera.families import Family
from tetera.metric import Metric
from tetera.ranking import _draw

logger = logging.getLogger(__name__)

__all__ = [
    "ICC",
    "AblationRisk",
    "AblationTree",
    "AdjustedPValues",
    "AnovaTable",
    "AnovaTerm",
    "BestPerSeed",
    "ClosestPair",
    "IntersectionUnion",
    "OneWayAnova",
    "Pairwise",
    "PairwiseDifference",
    "adjust_pvalues",
    "best_condition_per_seed",
    "closest_pair",
    "games_howell",
    "icc_3_1",
    "intersection_union",
    "main_effects_anova",
    "one_way_anova",
    "sequential_ablation_risk",
    "simple_effects",
    "tukey_hsd",
    "two_way_anova",
]

RNG = np.random.Generator | int | None
Labels = Sequence[Hashable] | NDArray[np.object_]


@dataclass(frozen=True)
class AnovaTerm:
    """One term of an analysis of variance.

    Attributes
    ----------
    name : str
        The name of a factor, the interaction ``"<first>:<second>"``, ``"block"`` or
        ``"residual"``.
    ss : float
        Sum of squares.
    df : int
        Degrees of freedom.
    f : float or None
        F statistic, ``None`` for the residual.
    p_value : float or None
        p-value of the F test, ``None`` for the residual.
    eta2 : float
        Share of the total sum of squares (classical eta squared).
    partial_eta2 : float or None
        ``ss / (ss + ss_residual)``, ``None`` for the residual.
    generalized_eta2 : float or None
        ``ss / (ss + ss_block + ss_residual)`` [5]_ [6]_. The factors are taken as manipulated
        and the block, such as the seed shared by all cells, as the measured units, so the
        variance between blocks stays in the denominator; without a block it equals
        ``partial_eta2``. ``None`` for the block and the residual.
    estimate : float or None
        For a factor with two levels, the mean at its second level minus the mean at its first
        (``levels``), with the cells of the other factors weighted equally. For the interaction
        of two such factors, the difference of these differences between the two levels of the
        second factor. ``None`` for factors with more levels.
    se : float or None
        Standard error of ``estimate``, from the residual mean square.
    ci : tuple of float or None
        Interval of ``estimate`` at the level of the table, ``(low, high)``, from the t
        distribution with the residual degrees of freedom.
    levels : tuple of str or None
        The two levels that ``estimate`` contrasts, ``(first, second)``, for a main effect.
    """

    name: str
    ss: float
    df: int
    f: float | None
    p_value: float | None
    eta2: float
    partial_eta2: float | None
    generalized_eta2: float | None = None
    estimate: float | None = None
    se: float | None = None
    ci: tuple[float, float] | None = None
    levels: tuple[str, str] | None = None


@dataclass(frozen=True)
class AnovaTable:
    """A two-factor analysis of variance.

    Attributes
    ----------
    terms : tuple of AnovaTerm
        Factors, interaction, block (if any) and residual.
    ss_type : {2, 3}
        Type of the sums of squares. In a balanced design both coincide.
    ss_total : float
        Total sum of squares around the grand mean.
    balanced : bool
        Whether every cell has the same number of runs.
    level : float
        Confidence level of the intervals of the estimates.
    """

    terms: tuple[AnovaTerm, ...]
    ss_type: int
    ss_total: float
    balanced: bool
    level: float = 1.0 - defaults.ALPHA

    def term(self, name: str) -> AnovaTerm:
        """Return the term called ``name``."""
        for term in self.terms:
            if term.name == name:
                return term
        msg = f"no term {name!r}; the terms are {[t.name for t in self.terms]}"
        raise KeyError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        terms = []
        for term in self.terms:
            data = asdict(term)
            for key in ("ci", "levels"):
                if data[key] is not None:
                    data[key] = list(data[key])
            terms.append(data)
        return plain_dict(
            {
                "terms": terms,
                "ss_type": self.ss_type,
                "ss_total": self.ss_total,
                "balanced": self.balanced,
                "level": self.level,
            }
        )


@dataclass(frozen=True)
class OneWayAnova:
    """A one-way analysis of variance over several groups.

    Attributes
    ----------
    test : {"welch", "fisher"}
        Welch's test, which does not assume a common spread, or the classical F test.
    f : float
        F statistic.
    df_num : int
        Degrees of freedom of the numerator, the number of groups minus one.
    df_den : float
        Degrees of freedom of the denominator; fractional for Welch's test.
    p_value : float
        p-value of the F test.
    eta2 : float
        Share of the total sum of squares between the groups (descriptive, for both tests).
    n_groups : int
        Number of groups.
    n_runs : int
        Number of runs over all groups.
    """

    test: Literal["welch", "fisher"]
    f: float
    df_num: int
    df_den: float
    p_value: float
    eta2: float
    n_groups: int
    n_runs: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class ICC:
    """Intraclass correlation ICC(3,1) with its exact interval.

    Attributes
    ----------
    icc : float
        ``(MS_rows - MS_error) / (MS_rows + (k - 1) MS_error)``.
    ci : tuple of float
        Limits of the exact F interval, ``(low, high)``; the lower one can be negative.
    f : float
        ``MS_rows / MS_error``.
    df_rows, df_error : int
        Degrees of freedom of the F test.
    level : float
        Confidence level.
    """

    icc: float
    ci: tuple[float, float]
    f: float
    df_rows: int
    df_error: int
    level: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class AdjustedPValues:
    """p-values adjusted for multiple comparisons.

    Attributes
    ----------
    names : tuple of str
        The hypotheses.
    p_values, adjusted : tuple of float
        Raw and adjusted p-values, in the order of ``names``.
    rejected : tuple of bool
        Whether each adjusted p-value is below ``alpha``.
    method : {"holm", "bonferroni", "bh"}
        The adjustment.
    alpha : float
        Significance level.
    """

    names: tuple[str, ...]
    p_values: tuple[float, ...]
    adjusted: tuple[float, ...]
    rejected: tuple[bool, ...]
    method: Literal["holm", "bonferroni", "bh"]
    alpha: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()
            }
        )


@dataclass(frozen=True)
class IntersectionUnion:
    """Claim supported by two tests at once, such as beating two controls.

    Attributes
    ----------
    p_value : float
        The larger p-value of the two tests.
    p_claim : float
        ``p_value`` when both estimates share their sign (and it is ``sign``, if given), 1 otherwise.
        It is the value to feed to a Holm procedure.
    claim : {"positive", "negative", "none"}
        Both intervals above zero, both below, or neither.
    significant : bool
        Whether both tests reject in the same direction: ``p_claim < alpha``.
    """

    p_value: float
    p_claim: float
    claim: Literal["positive", "negative", "none"]
    significant: bool

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class PairwiseDifference:
    """Difference between two cells or groups, with its interval.

    Attributes
    ----------
    first, second : str
        The two cells or groups.
    difference : float
        Mean of ``first`` minus mean of ``second``.
    ci : tuple of float
        Interval limits, ``(low, high)``.
    p_value : float
        Two-sided p-value.
    """

    first: str
    second: str
    difference: float
    ci: tuple[float, float]
    p_value: float

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["ci"] = list(self.ci)
        return plain_dict(data)


@dataclass(frozen=True)
class Pairwise:
    """A set of pairwise differences.

    Attributes
    ----------
    pairs : tuple of PairwiseDifference
        The differences.
    level : float
        Confidence level of the intervals.
    method : str
        ``"tukey"``, ``"games_howell"`` or ``"simple_effects"``.
    """

    pairs: tuple[PairwiseDifference, ...]
    level: float
    method: str

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "pairs": [p.to_dict() for p in self.pairs],
                "level": self.level,
                "method": self.method,
            }
        )


@dataclass(frozen=True)
class AblationTree:
    """The decision tree of a one-pass sequential search from one start.

    Attributes
    ----------
    start : str
        For example ``"A = 16"``: the first factor is held at 16 while the second is chosen.
    first_choices : dict of str to float
        Probability of each level chosen in the first step.
    final_cells : dict of str to float
        Probability of each cell where the search ends.
    reach : float
        Probability of ending in the target cell.
    paths : dict of str to dict of str to float
        For each first choice, the probability of each path that goes through it to a final
        cell; the probabilities of all the paths add up to one.
    """

    start: str
    first_choices: dict[str, float]
    final_cells: dict[str, float]
    reach: float
    paths: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dot(self) -> str:
        """Return the tree in the Graphviz DOT language: start, first choices and final cells."""
        lines = ["digraph ablation {", f'  start [label="{dot_escape(self.start)}", shape=box];']
        for i, (level, p) in enumerate(self.first_choices.items()):
            lines.append(f'  c{i} [label="{dot_escape(level)}"];')
            lines.append(f'  start -> c{i} [label="{p:.3f}"];')
            for j, (cell, q) in enumerate(self.paths.get(level, {}).items()):
                lines.append(f'  f{i}_{j} [label="{dot_escape(cell)}", shape=ellipse];')
                lines.append(f'  c{i} -> f{i}_{j} [label="{q:.3f}"];')
        lines.append("}")
        return "\n".join(lines)

    def to_tikz(self) -> str:
        """Return the tree as a TikZ picture with the ``trees`` library layout.

        Each edge carries the probability of the path up to its child.
        """

        def leaves(level: str) -> str:
            return " ".join(
                f"child {{ node {{{latex_escape(cell)}}} edge from parent node[left] {{{q:.3f}}} }}"
                for cell, q in self.paths.get(level, {}).items()
            )

        children = " ".join(
            f"child {{ node {{{latex_escape(level)}}} {leaves(level)} "
            f"edge from parent node[left] {{{p:.3f}}} }}"
            for level, p in self.first_choices.items()
        )
        root = latex_escape(self.start)
        return f"\\begin{{tikzpicture}}\n\\node {{{root}}} {children};\n\\end{{tikzpicture}}"

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class AblationRisk:
    """Probability that a one-pass sequential ablation reaches the target cell.

    Attributes
    ----------
    target : str
        The target cell, as ``"(a, b)"``.
    target_rule : {"best_mean", "best_run"}
        How the target was chosen.
    reach : dict of str to float
        Probability of reaching the target from each start.
    mean_reach : float
        Mean over the starts.
    trees : tuple of AblationTree
        One per start.
    n_runs : int
        Runs per cell in each simulated search.
    method : {"montecarlo", "bootstrap"}
        Estimator.
    n_resamples : int
        Simulated searches.
    """

    target: str
    target_rule: Literal["best_mean", "best_run"]
    reach: dict[str, float]
    mean_reach: float
    trees: tuple[AblationTree, ...]
    n_runs: int
    method: Literal["montecarlo", "bootstrap"]
    n_resamples: int

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        data = asdict(self)
        data["trees"] = [tree.to_dict() for tree in self.trees]
        return plain_dict(data)


def two_way_anova(
    values: ArrayLike,
    factor_a: Labels,
    factor_b: Labels,
    *,
    names: tuple[str, str] = ("A", "B"),
    block: Labels | None = None,
    ss_type: Literal[2, 3] = 2,
    alpha: float = defaults.ALPHA,
) -> AnovaTable:
    """Return the analysis of variance of a two-factor design with replicated runs.

    The model is fitted by least squares with sum-to-zero coding, so both types of sums of
    squares are available for unbalanced designs; in a balanced one they coincide. With a ``block``, such as the seed shared by all cells, the block enters every model as
    an additive factor and only the residual changes.

    For a factor with two levels, its term also gives the size of the effect with its interval:
    the difference between the two levels and, for the interaction of two such factors, the
    difference of differences. They come from the full model, so in an unbalanced design they
    weight the cells equally and with a block they are adjusted for it. In a balanced design with
    complete blocks they are the plain differences of the cell means.

    Parameters
    ----------
    values : array_like
        One value per run.
    factor_a, factor_b : sequence
        The level of each factor for each run.
    names : tuple of str, default ("A", "B")
        Names of the two factors in the table; the interaction is ``"<first>:<second>"``.
    block : sequence, optional
        A blocking label per run.
    ss_type : {2, 3}, default 2
        Type of the sums of squares.
    alpha : float, default 0.05
        One minus the confidence level of the intervals of the estimates.

    Returns
    -------
    AnovaTable

    Examples
    --------
    >>> table = two_way_anova(
    ...     [0.90, 0.92, 0.94, 0.96, 0.91, 0.93, 0.96, 0.98],
    ...     ["off", "off", "on", "on"] * 2,
    ...     ["off"] * 4 + ["on"] * 4,
    ...     names=("augment", "warmup"),
    ... )
    >>> augment = table.term("augment")
    >>> augment.levels, round(augment.estimate, 3)
    (('off', 'on'), 0.045)
    """
    y = as_runs(values, name="values", min_runs=3)
    a, b = _labels(factor_a, y.size, "factor_a"), _labels(factor_b, y.size, "factor_b")
    if ss_type not in (2, 3):
        msg = f"ss_type must be 2 or 3, got {ss_type}"
        raise ValueError(msg)
    first, second = _factor_names(names)
    check_alpha(alpha)
    present = set(zip(a, b, strict=True))
    missing = [(x, z) for x in dict.fromkeys(a) for z in dict.fromkeys(b) if (x, z) not in present]
    if missing:
        msg = (
            f"the design has {len(missing)} empty cell(s), such as {missing[0]}; the interaction "
            "cannot be estimated, so fit the main effects with main_effects_anova"
        )
        raise ValueError(msg)
    design_a, design_b = _sum_coding(a), _sum_coding(b)
    design_ab = np.column_stack(
        [
            design_a[:, i] * design_b[:, j]
            for i in range(design_a.shape[1])
            for j in range(design_b.shape[1])
        ]
    )
    absorb = _BlockAbsorber(_labels(block, y.size, "block")) if block is not None else None
    ones = np.ones((y.size, 1))

    def rss(*parts: NDArray[np.float64], with_block: bool = True) -> tuple[float, int]:
        if absorb is not None and with_block:
            target = absorb.demean(y[:, None])[:, 0]
            design = absorb.demean(np.column_stack(parts))
            coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
            residual = target - design @ coef
            return float(residual @ residual), int(rank) + absorb.n_blocks
        design = np.column_stack([ones, *parts])
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coef
        return float(residual @ residual), int(rank)

    rss_full, rank_full = rss(design_a, design_b, design_ab)
    n_effects = design_a.shape[1] + design_b.shape[1] + design_ab.shape[1]
    if rank_full < n_effects + (absorb.n_blocks if absorb is not None else 1):
        msg = (
            "the block is confounded with a factor, so the effect of that factor cannot be "
            "estimated: every block must hold runs of more than one of its levels"
        )
        raise ValueError(msg)
    df_resid = y.size - rank_full
    if df_resid < 1:
        msg = "the design leaves no residual degrees of freedom; it needs replicated cells"
        raise ValueError(msg)
    interaction = f"{first}:{second}"
    if ss_type == 2:
        rss_main = rss(design_a, design_b)[0]
        ss = {
            first: rss(design_b)[0] - rss_main,
            second: rss(design_a)[0] - rss_main,
            interaction: rss_main - rss_full,
        }
    else:
        ss = {
            first: rss(design_b, design_ab)[0] - rss_full,
            second: rss(design_a, design_ab)[0] - rss_full,
            interaction: rss(design_a, design_b)[0] - rss_full,
        }
    dfs = {first: design_a.shape[1], second: design_b.shape[1], interaction: design_ab.shape[1]}
    if absorb is not None:
        ss["block"] = rss(design_a, design_b, design_ab, with_block=False)[0] - rss_full
        dfs["block"] = absorb.n_blocks - 1
    ss_total = float(np.sum((y - y.mean()) ** 2))
    parts = {first: design_a, second: design_b, interaction: design_ab}
    scales = {name: -2.0 for name in (first, second) if parts[name].shape[1] == 1}
    if design_ab.shape[1] == 1:
        scales[interaction] = 4.0
    levels = {
        name: _level_pair(labels)
        for name, labels in ((first, a), (second, b))
        if parts[name].shape[1] == 1
    }
    estimates = _two_level_estimates(
        y, parts, scales, absorb, _residual_ss(rss_full, ss_total), df_resid, alpha
    )
    terms = _anova_terms(
        ss,
        dfs,
        rss_full,
        df_resid,
        ss_total,
        estimates=estimates,
        levels=levels,
        measured=("block",) if absorb is not None else (),
    )
    counts = dict.fromkeys(zip(a, b, strict=True), 0)
    for cell in zip(a, b, strict=True):
        counts[cell] += 1
    balanced = len(set(counts.values())) == 1
    logger.info(
        "two-way analysis of variance of %d runs: %s with %d levels, %s with %d levels, %d cells, "
        "%s; type %d sums of squares, %s blocks, %d residual degrees of freedom%s",
        y.size,
        first,
        design_a.shape[1] + 1,
        second,
        design_b.shape[1] + 1,
        len(counts),
        "balanced" if balanced else "unbalanced",
        ss_type,
        "no" if absorb is None else absorb.n_blocks,
        df_resid,
        "" if terms[-1].ss > 0.0 else "; no residual variance, so each F is infinite or undefined",
    )
    return AnovaTable(tuple(terms), ss_type, ss_total, balanced, 1.0 - alpha)


def main_effects_anova(
    values: ArrayLike, factors: Mapping[str, Labels], *, alpha: float = defaults.ALPHA
) -> AnovaTable:
    """Return the type II analysis of variance of a main-effects model with any number of factors.

    With a single factor it is the classical one-way analysis of variance; :func:`one_way_anova`
    gives Welch's version, which does not assume that the groups share their spread.

    Parameters
    ----------
    values : array_like
        One value per observation.
    factors : mapping of str to sequence
        The level of each factor for each observation.
    alpha : float, default 0.05
        One minus the confidence level of the intervals of the estimates.

    Returns
    -------
    AnovaTable
        One term per factor, named as in ``factors``, and the residual. A factor with two levels
        also gives the difference between them, adjusted for the other factors, with its
        interval.
    """
    y = as_runs(values, name="values", min_runs=3)
    if not factors:
        msg = "factors needs at least one factor"
        raise ValueError(msg)
    check_alpha(alpha)
    reserved = {"residual", "block"} & set(factors)
    if reserved:
        msg = f"'block' and 'residual' name rows of the table, not factors; got {sorted(reserved)}"
        raise ValueError(msg)
    labelled = {name: _labels(labels, y.size, name) for name, labels in factors.items()}
    designs = {name: _sum_coding(labels) for name, labels in labelled.items()}
    ones = np.ones((y.size, 1))

    def rss(names: Sequence[str]) -> tuple[float, int]:
        design = np.column_stack([ones, *[designs[n] for n in names]])
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coef
        return float(residual @ residual), int(rank)

    rss_full, rank_full = rss(list(designs))
    if rank_full < 1 + sum(design.shape[1] for design in designs.values()):
        msg = (
            "the factors are confounded: the levels of one follow from the others, so their "
            "effects cannot be told apart"
        )
        raise ValueError(msg)
    df_resid = y.size - rank_full
    if df_resid < 1:
        msg = "the design leaves no residual degrees of freedom"
        raise ValueError(msg)
    ss_total = float(np.sum((y - y.mean()) ** 2))
    ss = {name: rss([n for n in designs if n != name])[0] - rss_full for name in designs}
    dfs = {name: design.shape[1] for name, design in designs.items()}
    two_levels = [name for name, design in designs.items() if design.shape[1] == 1]
    estimates = _two_level_estimates(
        y,
        designs,
        dict.fromkeys(two_levels, -2.0),
        None,
        _residual_ss(rss_full, ss_total),
        df_resid,
        alpha,
    )
    levels = {name: _level_pair(labelled[name]) for name in two_levels}
    terms = _anova_terms(ss, dfs, rss_full, df_resid, ss_total, estimates=estimates, levels=levels)
    labels = [column.tolist() for column in labelled.values()]
    cells: dict[tuple[object, ...], int] = {}
    for key in zip(*labels, strict=True):
        cells[key] = cells.get(key, 0) + 1
    n_cells = math.prod(len(set(column)) for column in labels)
    balanced = len(cells) == n_cells and len(set(cells.values())) == 1
    logger.info(
        "main-effects analysis of variance of %d observations: levels per factor %s, %d of %d "
        "cells observed, %s; type 2 sums of squares, %d residual degrees of freedom%s",
        y.size,
        {name: df + 1 for name, df in dfs.items()},
        len(cells),
        n_cells,
        "balanced" if balanced else "unbalanced",
        df_resid,
        "" if terms[-1].ss > 0.0 else "; no residual variance, so each F is infinite or undefined",
    )
    return AnovaTable(tuple(terms), 2, ss_total, balanced=balanced, level=1.0 - alpha)


Estimate = tuple[float, float, tuple[float, float]]


def _anova_terms(
    ss: Mapping[str, float],
    dfs: Mapping[str, int],
    rss_full: float,
    df_resid: int,
    ss_total: float,
    *,
    estimates: Mapping[str, Estimate] | None = None,
    levels: Mapping[str, tuple[str, str]] | None = None,
    measured: Sequence[str] = (),
) -> list[AnovaTerm]:
    """Return the ANOVA terms and the residual row, robust to runs without residual variance.

    Sums of squares within rounding of zero, relative to the total, are set to zero. Without
    residual variance, as with deterministic runs that repeat exactly within each cell, a term with
    a positive sum of squares has an infinite F and a p-value of 0, and a term without one has
    neither (NaN). The terms in ``measured`` (the block) stay in the denominator of the
    generalized eta squared of the others and have none of their own.
    """
    if ss_total <= 0.0:
        msg = "the runs have no variance, so there is nothing to decompose"
        raise ValueError(msg)
    tolerance = defaults.ROUNDING * ss_total
    rss = _residual_ss(rss_full, ss_total)
    ms_resid = rss / df_resid
    cleaned = {name: 0.0 if abs(raw) <= tolerance else float(raw) for name, raw in ss.items()}
    measured_ss = sum(cleaned[name] for name in measured)
    estimates = estimates or {}
    levels = levels or {}
    terms = []
    for name, value in cleaned.items():
        if ms_resid > 0.0:
            f = (value / dfs[name]) / ms_resid
            p_value = float(stats.f.sf(f, dfs[name], df_resid))
        elif value > 0.0:
            f, p_value = math.inf, 0.0
        else:
            f, p_value = math.nan, math.nan
        partial = value / (value + rss) if value + rss > 0.0 else math.nan
        generalized: float | None = None
        if name not in measured:
            denominator = value + measured_ss + rss
            generalized = value / denominator if denominator > 0.0 else math.nan
        estimate, se, ci = estimates.get(name, (None, None, None))
        terms.append(
            AnovaTerm(
                name=name,
                ss=value,
                df=dfs[name],
                f=float(f),
                p_value=p_value,
                eta2=value / ss_total,
                partial_eta2=partial,
                generalized_eta2=generalized,
                estimate=estimate,
                se=se,
                ci=ci,
                levels=levels.get(name),
            )
        )
    terms.append(AnovaTerm("residual", rss, df_resid, None, None, rss / ss_total, None))
    return terms


def _residual_ss(rss_full: float, ss_total: float) -> float:
    """Return the residual sum of squares, set to zero within rounding of it."""
    return 0.0 if rss_full <= defaults.ROUNDING * ss_total else rss_full


def _two_level_estimates(
    y: NDArray[np.float64],
    parts: Mapping[str, NDArray[np.float64]],
    scales: Mapping[str, float],
    absorb: "_BlockAbsorber | None",
    rss: float,
    df_resid: int,
    alpha: float,
) -> dict[str, Estimate]:
    """Return the estimate, standard error and interval of each single-column term in ``scales``.

    The full model holds every part in ``parts`` (and the block, if any). With sum-to-zero coding
    the first level of a factor is coded +1 and the second -1, so the difference between the two
    levels is ``-2`` times the coefficient, and the difference of differences of a two-by-two
    interaction is ``4`` times its coefficient.
    """
    order = list(parts)
    design = np.column_stack([parts[name] for name in order])
    if absorb is not None:
        x, target, offset = absorb.demean(design), absorb.demean(y[:, None])[:, 0], 0
    else:
        x, target, offset = np.column_stack([np.ones(y.size), design]), y, 1
    coef = np.linalg.lstsq(x, target, rcond=None)[0]
    covariance = np.linalg.pinv(x.T @ x) * (rss / df_resid)
    starts = np.cumsum([0, *(parts[name].shape[1] for name in order)])
    q = float(stats.t.ppf(1 - alpha / 2, df_resid))
    estimates: dict[str, Estimate] = {}
    for name, scale in scales.items():
        k = offset + int(starts[order.index(name)])
        estimate = float(scale * coef[k])
        se = float(abs(scale) * math.sqrt(max(float(covariance[k, k]), 0.0)))
        estimates[name] = (estimate, se, (estimate - q * se, estimate + q * se))
    return estimates


def _level_pair(labels: NDArray[np.object_]) -> tuple[str, str]:
    """Return the two levels of a factor in the order its coding uses, as text."""
    first, second = _levels(labels)
    return str(first), str(second)


def _factor_names(names: tuple[str, str]) -> tuple[str, str]:
    """Return the two factor names after checking that they can name the rows of a table."""
    items: tuple[object, ...] = tuple(names)
    valid = (
        len(items) == 2
        and all(isinstance(name, str) and name and ":" not in name for name in items)
        and items[0] != items[1]
        and not {"block", "residual"} & set(items)
    )
    if not valid:
        msg = (
            "names must be two different, non-empty strings without ':', other than 'block' "
            f"and 'residual'; got {names!r}"
        )
        raise ValueError(msg)
    return str(items[0]), str(items[1])


def simple_effects(
    values: ArrayLike,
    factor_a: Labels,
    factor_b: Labels,
    *,
    alpha: float = defaults.ALPHA,
) -> Pairwise:
    """Return the differences between the levels of ``factor_a`` at each level of ``factor_b``.

    Each interval uses the residual SD of the full two-way model, pooled over all cells, and its
    degrees of freedom. The intervals and p-values are not adjusted for multiplicity; when
    several are read together, :func:`adjust_pvalues` adjusts their p-values.

    Parameters
    ----------
    values, factor_a, factor_b
        As in :func:`two_way_anova`.
    alpha : float, default 0.05
        One minus the confidence level.

    Returns
    -------
    Pairwise
    """
    check_alpha(alpha)
    y = as_runs(values, name="values", min_runs=3)
    a, b = _labels(factor_a, y.size, "factor_a"), _labels(factor_b, y.size, "factor_b")
    table = two_way_anova(y, a, b)
    residual = table.term("residual")
    s = math.sqrt(residual.ss / residual.df)
    q = float(stats.t.ppf(1 - alpha / 2, residual.df))
    levels_a, levels_b = _levels(a), _levels(b)
    pairs = []
    for level_b in levels_b:
        for i, first in enumerate(levels_a):
            for second in levels_a[i + 1 :]:
                x = y[(a == first) & (b == level_b)]
                z = y[(a == second) & (b == level_b)]
                difference = float(x.mean() - z.mean())
                se = s * math.sqrt(1 / x.size + 1 / z.size)
                if se > 0:
                    t = difference / se
                else:  # no residual: a difference is certain, and no difference is no evidence
                    t = math.copysign(math.inf, difference) if difference != 0 else 0.0
                pairs.append(
                    PairwiseDifference(
                        first=f"{first} | {level_b}",
                        second=f"{second} | {level_b}",
                        difference=difference,
                        ci=(difference - q * se, difference + q * se),
                        p_value=float(2 * stats.t.sf(abs(t), residual.df)),
                    )
                )
    return Pairwise(tuple(pairs), 1.0 - alpha, "simple_effects")


def tukey_hsd(groups: Mapping[str, ArrayLike], *, alpha: float = defaults.ALPHA) -> Pairwise:
    """Return Tukey's honestly significant differences between every pair of groups.

    Parameters
    ----------
    groups : mapping of str to array_like
        The runs of each group (for example each cell of an ablation), at least two groups.
    alpha : float, default 0.05
        Family-wise error rate of the intervals.

    Returns
    -------
    Pairwise

    See Also
    --------
    games_howell : The same comparisons without assuming that the groups share their spread.
    """
    names = list(groups)
    if len(names) < 2:
        msg = "tukey_hsd needs at least two groups"
        raise ValueError(msg)
    samples = [as_runs(groups[n], name=f"groups[{n!r}]", min_runs=2) for n in names]
    if not any(np.ptp(sample) > 0 for sample in samples):
        msg = "tukey_hsd needs some spread within the groups: every group repeats one value"
        raise ValueError(msg)
    result = stats.tukey_hsd(*samples)
    interval = result.confidence_interval(confidence_level=1.0 - alpha)
    pairs = [
        PairwiseDifference(
            first=names[i],
            second=names[j],
            difference=float(result.statistic[i, j]),
            ci=(float(interval.low[i, j]), float(interval.high[i, j])),
            p_value=float(result.pvalue[i, j]),
        )
        for i in range(len(names))
        for j in range(i + 1, len(names))
    ]
    return Pairwise(tuple(pairs), 1.0 - alpha, "tukey")


def one_way_anova(
    groups: Mapping[str, ArrayLike], *, test: Literal["welch", "fisher"] = "welch"
) -> OneWayAnova:
    """Return the one-way analysis of variance of several groups, by default Welch's.

    Welch's test [7]_ compares the means without assuming that the groups share their spread,
    which in training runs can differ between conditions as much as their means do. With two
    groups its F is the square of Welch's t, and its p-value is that of
    :func:`tetera.compare.compare`. ``test="fisher"`` gives the classical F test with the pooled
    residual, which with two groups matches Student's t and with more is
    :func:`main_effects_anova` with a single factor.

    Parameters
    ----------
    groups : mapping of str to array_like
        The runs of each group, at least two groups of at least two runs.
    test : {"welch", "fisher"}, default "welch"
        Welch's test or the classical one.

    Returns
    -------
    OneWayAnova

    Raises
    ------
    ValueError
        With Welch's test, if a group has no spread: its weight would be infinite.

    See Also
    --------
    games_howell : Which pairs of groups differ, without assuming a common spread.
    tetera.checks.check_variance_homogeneity : Whether the spreads differ.

    Examples
    --------
    >>> result = one_way_anova({"a": [0.90, 0.91, 0.92], "b": [0.93, 0.95, 0.97]})
    >>> result.test, round(result.f, 2), round(result.df_den, 2)
    ('welch', 9.6, 2.94)
    """
    if test not in ("welch", "fisher"):
        msg = f"test must be 'welch' or 'fisher', got {test!r}"
        raise ValueError(msg)
    samples = _group_samples(groups, "one_way_anova")
    sizes = np.array([s.size for s in samples], dtype=np.float64)
    means = np.array([s.mean() for s in samples])
    variances = np.array([s.var(ddof=1) for s in samples])
    pooled = np.concatenate(samples)
    k, n = len(samples), int(pooled.size)
    ss_total = float(np.sum((pooled - pooled.mean()) ** 2))
    if ss_total <= 0.0:
        msg = "the runs have no variance, so there is nothing to compare"
        raise ValueError(msg)
    ss_between = float(np.sum(sizes * (means - pooled.mean()) ** 2))
    if test == "fisher":
        ss_within = float(np.sum((sizes - 1) * variances))
        df_den: float = float(n - k)
        if ss_within <= defaults.ROUNDING * ss_total:
            f, p_value = math.inf, 0.0
        else:
            f = (ss_between / (k - 1)) / (ss_within / df_den)
            p_value = float(stats.f.sf(f, k - 1, df_den))
    else:
        flat = [name for name, v in zip(groups, variances, strict=True) if v <= 0.0]
        if flat:
            msg = (
                f"Welch's test weights each group by its spread, and {flat[0]!r} has none; with "
                "deterministic runs use test='fisher'"
            )
            raise ValueError(msg)
        weights = sizes / variances
        total = float(weights.sum())
        center = float(np.sum(weights * means)) / total
        between = float(np.sum(weights * (means - center) ** 2)) / (k - 1)
        correction = float(np.sum((1 - weights / total) ** 2 / (sizes - 1)))
        f = between / (1 + 2 * (k - 2) * correction / (k * k - 1))
        df_den = (k * k - 1) / (3 * correction)
        p_value = float(stats.f.sf(f, k - 1, df_den))
    logger.info(
        "one-way analysis of variance of %d groups, %d runs in all (%d to %d per group): test=%s%s",
        k,
        n,
        int(np.min(sizes)),
        int(np.max(sizes)),
        test,
        "" if math.isfinite(f) else "; no spread within the groups, so F is infinite",
    )
    return OneWayAnova(
        test=test,
        f=float(f),
        df_num=k - 1,
        df_den=df_den,
        p_value=p_value,
        eta2=ss_between / ss_total,
        n_groups=k,
        n_runs=n,
    )


def games_howell(groups: Mapping[str, ArrayLike], *, alpha: float = defaults.ALPHA) -> Pairwise:
    """Return the Games-Howell comparisons between every pair of groups.

    Like Tukey's comparisons, they keep the family-wise error rate over all pairs, but each pair
    uses its own standard error and Welch's degrees of freedom, so the groups need not share
    their spread [8]_. With similar spreads and sizes they give nearly the same intervals as
    :func:`tukey_hsd`.

    Parameters
    ----------
    groups : mapping of str to array_like
        The runs of each group, at least two groups of at least two runs, each with some spread.
    alpha : float, default 0.05
        Family-wise error rate of the intervals.

    Returns
    -------
    Pairwise
        The difference is the mean of ``first`` minus the mean of ``second``.
    """
    check_alpha(alpha)
    samples = _group_samples(groups, "games_howell")
    names = list(groups)
    flat = [name for name, s in zip(names, samples, strict=True) if s.var(ddof=1) <= 0.0]
    if flat:
        msg = f"Games-Howell needs some spread in every group, and {flat[0]!r} has none"
        raise ValueError(msg)
    k = len(samples)
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            x, z = samples[i], samples[j]
            vx, vz = x.var(ddof=1) / x.size, z.var(ddof=1) / z.size
            se = math.sqrt(vx + vz)
            df = (vx + vz) ** 2 / (vx**2 / (x.size - 1) + vz**2 / (z.size - 1))
            difference = float(x.mean() - z.mean())
            q = abs(difference) / se * math.sqrt(2)
            half = float(stats.studentized_range.ppf(1 - alpha, k, df)) / math.sqrt(2) * se
            p_value = float(np.clip(stats.studentized_range.sf(q, k, df), 0.0, 1.0))
            pairs.append(
                PairwiseDifference(
                    first=names[i],
                    second=names[j],
                    difference=difference,
                    ci=(difference - half, difference + half),
                    p_value=p_value,
                )
            )
    return Pairwise(tuple(pairs), 1.0 - alpha, "games_howell")


def _group_samples(groups: Mapping[str, ArrayLike], caller: str) -> list[NDArray[np.float64]]:
    """Return the runs of each group, checking that there are two groups of two runs or more."""
    if len(groups) < 2:
        msg = f"{caller} needs at least two groups"
        raise ValueError(msg)
    return [as_runs(groups[name], name=f"groups[{name!r}]", min_runs=2) for name in groups]


def icc_3_1(matrix: ArrayLike, *, alpha: float = defaults.ALPHA) -> ICC:
    """Return the consistency ICC(3,1) of a (seeds, conditions) matrix with its exact interval.

    A high value means that a seed that does well in one condition tends to do well in the
    others, so comparisons on shared seeds are paired in a useful way; a value near zero means
    that the seed effect does not carry over between conditions [1]_ [2]_.

    Parameters
    ----------
    matrix : array_like
        One row per seed and one column per condition, complete.
    alpha : float, default 0.05
        One minus the confidence level.

    Returns
    -------
    ICC

    Examples
    --------
    >>> round(icc_3_1([[1.0, 1.1], [2.0, 2.1], [3.0, 3.2]]).icc, 3)
    0.998
    """
    m = np.array(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[1] < 2 or not np.all(np.isfinite(m)):
        msg = "matrix must be a complete (seeds, conditions) matrix, at least 2 by 2"
        raise ValueError(msg)
    check_alpha(alpha)
    n, k = m.shape
    grand = float(m.mean())
    ss_rows = k * float(np.sum((m.mean(axis=1) - grand) ** 2))
    residual = m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + grand
    ss_error = float(np.sum(residual**2))
    df_rows, df_error = n - 1, (n - 1) * (k - 1)
    ms_rows, ms_error = ss_rows / df_rows, ss_error / df_error
    # Sums of squares within rounding of the total are zero: equal seeds leave a residue of
    # about 1e-33, and a ratio of two such residues is not an ICC.
    negligible = defaults.ROUNDING * float(np.sum((m - grand) ** 2))
    if ss_error <= negligible:
        if ss_rows <= negligible:
            msg = "the matrix has no variance between seeds or within them, so the ICC is undefined"
            raise ValueError(msg)
        logger.info(
            "ICC(3,1) of %d seeds by %d conditions: no residual variance, so the ICC is 1 and its "
            "interval a single point",
            n,
            k,
        )
        return ICC(1.0, (1.0, 1.0), math.inf, df_rows, df_error, 1.0 - alpha)
    icc = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error)
    f = ms_rows / ms_error
    f_low = f / float(stats.f.ppf(1 - alpha / 2, df_rows, df_error))
    f_high = f * float(stats.f.ppf(1 - alpha / 2, df_error, df_rows))
    logger.info(
        "ICC(3,1) of %d seeds by %d conditions, exact F interval at level %g", n, k, 1.0 - alpha
    )
    return ICC(
        icc=float(icc),
        ci=(float((f_low - 1) / (f_low + k - 1)), float((f_high - 1) / (f_high + k - 1))),
        f=float(f),
        df_rows=df_rows,
        df_error=df_error,
        level=1.0 - alpha,
    )


def adjust_pvalues(
    p_values: Mapping[str, float] | Sequence[float],
    *,
    method: Literal["holm", "bonferroni", "bh"] = "holm",
    alpha: float = defaults.ALPHA,
) -> AdjustedPValues:
    """Adjust p-values for multiple comparisons.

    Holm's step-down procedure [3]_ controls the family-wise error rate and is uniformly more
    powerful than Bonferroni's; Benjamini-Hochberg [4]_ controls the false discovery rate.

    Parameters
    ----------
    p_values : mapping of str to float, or sequence of float
        The raw p-values, by name or in order.
    method : {"holm", "bonferroni", "bh"}, default "holm"
        The adjustment.
    alpha : float, default 0.05
        Level at which a hypothesis is rejected.

    Returns
    -------
    AdjustedPValues

    Examples
    --------
    >>> adjust_pvalues([0.01, 0.04, 0.03]).adjusted
    (0.03, 0.06, 0.06)
    """
    if isinstance(p_values, Mapping):
        names, raw = [str(k) for k in p_values], np.array(list(p_values.values()), dtype=np.float64)
    else:
        raw = np.array(p_values, dtype=np.float64)
        names = [str(i) for i in range(raw.size)]
    if raw.ndim != 1 or raw.size < 1 or np.any((raw < 0) | (raw > 1)) or np.any(np.isnan(raw)):
        msg = "p_values must be a non-empty set of values in [0, 1]"
        raise ValueError(msg)
    check_alpha(alpha)
    m = raw.size
    order = np.argsort(raw, kind="stable")
    adjusted = np.empty(m)
    choice: str = method
    if choice == "bonferroni":
        adjusted = np.minimum(1.0, m * raw)
    elif choice == "holm":
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, min(1.0, (m - rank) * raw[index]))
            adjusted[index] = running
    elif choice == "bh":
        running = 1.0
        for rank in range(m - 1, -1, -1):
            index = order[rank]
            running = min(running, raw[index] * m / (rank + 1))
            adjusted[index] = running
    else:
        msg = f"method must be 'holm', 'bonferroni' or 'bh', got {method!r}"
        raise ValueError(msg)
    return AdjustedPValues(
        names=tuple(names),
        p_values=tuple(float(p) for p in raw),
        adjusted=tuple(float(p) for p in adjusted),
        rejected=tuple(bool(p < alpha) for p in adjusted),
        method=method,
        alpha=alpha,
    )


def intersection_union(
    first: TSummary, second: TSummary, *, sign: Literal[1, -1] | None = None
) -> IntersectionUnion:
    """Combine two tests into one claim that needs both, such as beating two controls.

    The claim holds only if each test rejects, so its p-value is the larger of the two and needs
    no correction for multiplicity: the intersection-union test [9]_.

    Parameters
    ----------
    first, second : TSummary
        The two tests, for example two contrasts of :mod:`tetera.compare`.
    sign : {1, -1}, optional
        The direction the hypothesis fixes, if any.

    Returns
    -------
    IntersectionUnion

    Raises
    ------
    ValueError
        If the two tests use different significance levels, or ``sign`` is not 1, -1 or None.
    """
    if first.alpha != second.alpha:
        msg = f"the two tests need the same alpha, got {first.alpha} and {second.alpha}"
        raise ValueError(msg)
    if sign not in (None, 1, -1):
        msg = f"sign must be 1, -1 or None, got {sign!r}"
        raise ValueError(msg)
    p_value = max(first.p_value, second.p_value)
    signs = {int(np.sign(first.estimate)), int(np.sign(second.estimate))}
    same = len(signs) == 1 and 0 not in signs and (sign is None or signs == {sign})
    directions = {_direction(first), _direction(second)}
    claim: Literal["positive", "negative", "none"] = "none"
    if directions == {1}:
        claim = "positive"
    elif directions == {-1}:
        claim = "negative"
    if sign is not None and claim != "none" and directions != {sign}:
        claim = "none"
    return IntersectionUnion(
        p_value=float(p_value),
        p_claim=float(p_value) if same else 1.0,
        claim=claim,
        significant=bool(same and p_value < first.alpha),
    )


def sequential_ablation_risk(
    cells: Mapping[tuple[Any, Any], ArrayLike],
    metric: Metric,
    n_runs: int = 1,
    *,
    target: Literal["best_mean", "best_run"] = "best_mean",
    method: Literal["montecarlo", "bootstrap"] = "montecarlo",
    family: Family = "normal",
    ddof: int = defaults.DDOF,
    n_resamples: int = defaults.N_RESAMPLES,
    names: tuple[str, str] = ("A", "B"),
    tie_tolerance: float = defaults.TIE_TOLERANCE,
    rng: RNG = None,
) -> AblationRisk:
    """Return how often a one-pass sequential ablation reaches the target cell.

    A one-pass search holds one factor at a starting level, picks the best level of the other
    factor from its cells, and then picks the best level of the first factor at that level. Each
    cell is judged by the mean of ``n_runs`` runs, simulated from its observed runs; the same
    simulated runs serve both steps of a search, as they would in a real study. A tie within a
    step, frequent with Bootstrap draws of a discrete metric, goes to one of the tied levels at
    random, so that no level gains from coming first.

    Parameters
    ----------
    cells : mapping of (level_a, level_b) to array_like
        The runs of each cell of a complete two-factor grid.
    metric : Metric
        The metric, with its orientation.
    n_runs : int, default 1
        Runs per cell in each simulated search.
    target : {"best_mean", "best_run"}, default "best_mean"
        The cell with the best mean of all its runs, or the one with the best single run.
    method : {"montecarlo", "bootstrap"}, default "montecarlo"
        Draw the runs of each cell from ``family`` fitted to its runs, or resample them.
    family : str, default "normal"
        Family of the Monte Carlo draws.
    ddof : int, default 1
        Delta degrees of freedom of the fitted scale.
    n_resamples : int, default 40000
        Simulated searches.
    names : tuple of str, default ("A", "B")
        Names of the two factors in the labels of the starts, such as ``"A = 16"``.
    tie_tolerance : float, default 1e-9
        Values closer than this, in the units of the metric, are tied: in the target, where a tie
        is an error, and in each step of the search, where it is broken at random. It is an
        absolute difference, so a metric on a very small scale needs a smaller one.
    rng : numpy.random.Generator, int or None, default None
        Generator or seed (SPEC 7).

    Returns
    -------
    AblationRisk
        With the probability from each start and its decision tree.

    Raises
    ------
    ValueError
        If the cells do not form a complete grid, the target is tied between cells, a cell is too
        small for its fit, or an option is unknown.
    """
    name_a, name_b = _factor_names(names)
    levels_a = _levels(np.array([key[0] for key in cells], dtype=object))
    levels_b = _levels(np.array([key[1] for key in cells], dtype=object))
    if len(levels_a) < 2 or len(levels_b) < 2 or len(cells) != len(levels_a) * len(levels_b):
        msg = "cells must form a complete grid of at least two levels per factor"
        raise ValueError(msg)
    if n_runs < 1 or n_resamples < 1:
        msg = f"need n_runs >= 1 and n_resamples >= 1, got {n_runs} and {n_resamples}"
        raise ValueError(msg)
    if ddof < 0:
        msg = f"ddof must be zero or positive, got {ddof}"
        raise ValueError(msg)
    if tie_tolerance < 0 or math.isnan(tie_tolerance):
        msg = f"tie_tolerance must be zero or positive, got {tie_tolerance}"
        raise ValueError(msg)
    if target not in ("best_mean", "best_run") or method not in ("montecarlo", "bootstrap"):
        msg = "target must be 'best_mean' or 'best_run', and method 'montecarlo' or 'bootstrap'"
        raise ValueError(msg)
    runs = {key: metric.check_runs(values, name=f"cells[{key!r}]") for key, values in cells.items()}
    sign = 1.0 if metric.higher_is_better else -1.0
    scores = np.array(
        [[sign * _target_score(runs[(a, b)], metric, target) for b in levels_b] for a in levels_a]
    )
    if np.count_nonzero(scores >= scores.max() - tie_tolerance) > 1:
        msg = "the target is tied between cells, so the search has no single cell to reach"
        raise ValueError(msg)
    best = np.unravel_index(int(np.argmax(scores)), scores.shape)
    logger.info(
        "sequential ablation over a %d by %d grid of %s and %s: target (%s, %s) by %s, %d runs per "
        "cell, method=%s, family=%s, %d simulated searches from each of %d starts",
        len(levels_a),
        len(levels_b),
        name_a,
        name_b,
        levels_a[best[0]],
        levels_b[best[1]],
        target,
        n_runs,
        method,
        family,
        n_resamples,
        len(levels_a) + len(levels_b),
    )
    generator = np.random.default_rng(rng)
    simulated = np.empty((len(levels_a), len(levels_b), n_resamples))
    for i, a in enumerate(levels_a):
        for j, b in enumerate(levels_b):
            simulated[i, j] = sign * _draw_means(
                runs[(a, b)], n_runs, n_resamples, method, family, ddof, generator, metric
            )
    index = np.arange(n_resamples)
    reach, trees = {}, []
    for i, a in enumerate(levels_a):
        first = _argmax_breaking_ties(simulated[i], 0, generator, tie_tolerance)
        second = _argmax_breaking_ties(simulated[:, first, index], 0, generator, tie_tolerance)
        label = f"{name_a} = {a}"
        trees.append(_tree(label, first, second, levels_b, levels_a, best, final_first=False))
        reach[label] = trees[-1].reach
        logger.debug(
            "start %s: %d of %d searches reach the target",
            label,
            round(reach[label] * n_resamples),
            n_resamples,
        )
    for j, b in enumerate(levels_b):
        first = _argmax_breaking_ties(simulated[:, j], 0, generator, tie_tolerance)
        second = _argmax_breaking_ties(simulated[first, :, index], 1, generator, tie_tolerance)
        label = f"{name_b} = {b}"
        trees.append(_tree(label, first, second, levels_a, levels_b, best, final_first=True))
        reach[label] = trees[-1].reach
        logger.debug(
            "start %s: %d of %d searches reach the target",
            label,
            round(reach[label] * n_resamples),
            n_resamples,
        )
    return AblationRisk(
        target=f"({levels_a[best[0]]}, {levels_b[best[1]]})",
        target_rule=target,
        reach=reach,
        mean_reach=float(np.mean(list(reach.values()))),
        trees=tuple(trees),
        n_runs=n_runs,
        method=method,
        n_resamples=n_resamples,
    )


@dataclass(frozen=True)
class BestPerSeed:
    """How often each condition is the best one on a seed.

    Attributes
    ----------
    shares : dict of str to float
        Share of the seeds on which each condition is the best.
    n_seeds : int
        Seeds compared.
    ties : {"fractional", "first"}
        How a tie between conditions on a seed was counted.
    """

    shares: dict[str, float]
    n_seeds: int
    ties: Literal["fractional", "first"]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


@dataclass(frozen=True)
class ClosestPair:
    """The closest pair of cells by their means.

    Attributes
    ----------
    better, other : str
        The cell with the better mean, and the other one.
    gap : float
        Absolute difference between their means.
    rule : {"two_best", "smallest_gap"}
        How the pair was chosen.
    """

    better: str
    other: str
    gap: float
    rule: Literal["two_best", "smallest_gap"]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(asdict(self))


def best_condition_per_seed(
    runs_by_seed: Mapping[str, ArrayLike],
    metric: Metric,
    *,
    ties: Literal["fractional", "first"] = "fractional",
) -> BestPerSeed:
    """Return the share of seeds on which each condition is the best.

    Parameters
    ----------
    runs_by_seed : mapping of str to array_like
        The runs of each condition, aligned by seed.
    metric : Metric
        The metric, with its orientation.
    ties : {"fractional", "first"}, default "fractional"
        Share a tie among the tied conditions, or give it to the first.

    Returns
    -------
    BestPerSeed
    """
    names = list(runs_by_seed)
    if len(names) < 2:
        msg = f"runs_by_seed needs at least two conditions, got {len(names)}"
        raise ValueError(msg)
    columns = [metric.check_runs(runs_by_seed[n], name=f"runs_by_seed[{n!r}]") for n in names]
    if len({column.size for column in columns}) > 1:
        msg = "every condition needs one run per seed, aligned; their lengths differ"
        raise ValueError(msg)
    matrix = np.column_stack(columns)
    oriented = matrix if metric.higher_is_better else -matrix
    if ties == "first":
        winners = np.argmax(oriented, axis=1)
        shares = {name: float(np.mean(winners == i)) for i, name in enumerate(names)}
        return BestPerSeed(shares, int(matrix.shape[0]), "first")
    rule: str = ties
    if rule != "fractional":
        msg = f"ties must be 'fractional' or 'first', got {ties!r}"
        raise ValueError(msg)
    top = oriented == oriented.max(axis=1, keepdims=True)
    credit = top / top.sum(axis=1, keepdims=True)
    shares = {name: float(credit[:, i].mean()) for i, name in enumerate(names)}
    return BestPerSeed(shares, int(matrix.shape[0]), "fractional")


def closest_pair(
    cells: Mapping[str, ArrayLike],
    metric: Metric,
    *,
    pair: Literal["two_best", "smallest_gap"] = "two_best",
) -> ClosestPair:
    """Return the closest pair of cells by their means.

    Parameters
    ----------
    cells : mapping of str to array_like
        The runs of each cell.
    metric : Metric
        The metric, with its orientation.
    pair : {"two_best", "smallest_gap"}, default "two_best"
        The two cells with the best means (the pair that decides the ablation), or the pair with
        the smallest gap between means among all pairs.

    Returns
    -------
    ClosestPair
    """
    names = list(cells)
    if len(names) < 2:
        msg = "closest_pair needs at least two cells"
        raise ValueError(msg)
    means = {n: float(metric.check_runs(cells[n], name=f"cells[{n!r}]").mean()) for n in names}
    ordered = sorted(names, key=lambda n: -means[n] if metric.higher_is_better else means[n])
    choice: str = pair
    rule: Literal["two_best", "smallest_gap"] = "two_best"
    if choice == "two_best":
        first, second = ordered[0], ordered[1]
    elif choice == "smallest_gap":
        candidates = [
            (abs(means[x] - means[y]), x, y)
            for i, x in enumerate(ordered)
            for y in ordered[i + 1 :]
        ]
        _, first, second = min(candidates)
        rule = "smallest_gap"
    else:
        msg = f"pair must be 'two_best' or 'smallest_gap', got {pair!r}"
        raise ValueError(msg)
    return ClosestPair(first, second, abs(means[first] - means[second]), rule)


class _BlockAbsorber:
    """Removes an additive blocking factor by centering within each block (Frisch-Waugh-Lovell)."""

    def __init__(self, labels: NDArray[np.object_]) -> None:
        index = {label: k for k, label in enumerate(dict.fromkeys(labels.tolist()))}
        if len(index) < 2:
            msg = "the block needs at least two levels"
            raise ValueError(msg)
        self.codes = np.array([index[label] for label in labels.tolist()])
        self.n_blocks = len(index)
        self.counts = np.bincount(self.codes, minlength=self.n_blocks).astype(np.float64)

    def demean(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``matrix`` minus the mean of its block, column by column."""
        sums = np.zeros((self.n_blocks, matrix.shape[1]))
        np.add.at(sums, self.codes, matrix)
        return np.asarray(matrix - (sums / self.counts[:, None])[self.codes], dtype=np.float64)


def _labels(values: Labels, size: int, name: str) -> NDArray[np.object_]:
    """Return the labels as an object array of the expected length."""
    labels = np.empty(size, dtype=object)
    items = list(values)
    if len(items) != size:
        msg = f"{name} needs one label per run, got {len(items)} for {size} runs"
        raise ValueError(msg)
    labels[:] = items
    return labels


def _levels(labels: NDArray[np.object_]) -> list[Hashable]:
    """Return the distinct labels in sorted order when possible, otherwise in order of appearance."""
    distinct = list(dict.fromkeys(labels.tolist()))
    try:
        return sorted(distinct)
    except TypeError:
        return distinct


def _sum_coding(labels: NDArray[np.object_]) -> NDArray[np.float64]:
    """Return the sum-to-zero (effect) coding of a factor: one column per level but the last."""
    levels = _levels(labels)
    if len(levels) < 2:
        msg = "every factor needs at least two levels"
        raise ValueError(msg)
    coding = np.zeros((labels.size, len(levels) - 1))
    for k, level in enumerate(levels[:-1]):
        coding[labels == level, k] = 1.0
    coding[labels == levels[-1], :] = -1.0
    return coding


def _direction(summary: TSummary) -> int:
    """Return +1 if the two-sided interval is above zero, -1 if below, 0 if it holds zero."""
    low, high = summary.ci
    return 1 if low > 0 else -1 if high < 0 else 0


def _target_score(values: NDArray[np.float64], metric: Metric, target: str) -> float:
    """Return the score of a cell under the target rule, in the units of the metric."""
    return float(values.mean()) if target == "best_mean" else metric.best(values)


def _draw_means(
    values: NDArray[np.float64],
    n_runs: int,
    size: int,
    method: str,
    family: Family,
    ddof: int,
    generator: np.random.Generator,
    metric: Metric | None = None,
) -> NDArray[np.float64]:
    """Return ``size`` means of ``n_runs`` simulated runs of one cell.

    The runs are drawn by the same sampler as the misranking analyses, which also checks that a
    Monte Carlo fit has enough runs and that a lognormal fit has positive values.
    """
    sampler: Any = _draw
    simulated: NDArray[np.float64] = sampler(
        values, n_runs, size, method, family, ddof, generator, metric
    )
    return np.asarray(simulated.mean(axis=1))


def _argmax_breaking_ties(
    values: NDArray[np.float64],
    axis: int,
    generator: np.random.Generator,
    tie_tolerance: float = defaults.TIE_TOLERANCE,
) -> NDArray[np.intp]:
    """Index of the maximum along ``axis``, with ties broken uniformly at random.

    Bootstrap draws of a discrete metric tie often; ``np.argmax`` would give every tie to the
    level that comes first, and tilt the search toward it.
    """
    top = values >= values.max(axis=axis, keepdims=True) - tie_tolerance
    keys = np.where(top, generator.random(values.shape), -1.0)
    chosen: NDArray[np.intp] = np.argmax(keys, axis=axis)
    return chosen


def _tree(
    start: str,
    first: NDArray[np.intp],
    second: NDArray[np.intp],
    first_levels: Sequence[Hashable],
    second_levels: Sequence[Hashable],
    best: tuple[np.intp, ...],
    *,
    final_first: bool,
) -> AblationTree:
    """Return the decision tree of one start from the choices of each simulated search."""
    n = first.size
    first_choices = {str(level): float(np.mean(first == k)) for k, level in enumerate(first_levels)}
    if final_first:
        rows, cols = first, second
        row_levels, col_levels = first_levels, second_levels
    else:
        rows, cols = second, first
        row_levels, col_levels = second_levels, first_levels
    final_counts: dict[str, int] = {}
    path_counts: dict[str, dict[str, int]] = {str(level): {} for level in first_levels}
    for k, r, c in zip(first.tolist(), rows.tolist(), cols.tolist(), strict=True):
        key = f"({row_levels[r]}, {col_levels[c]})"
        final_counts[key] = final_counts.get(key, 0) + 1
        branch = path_counts[str(first_levels[k])]
        branch[key] = branch.get(key, 0) + 1
    finals = {key: count / n for key, count in final_counts.items()}
    reach = float(np.mean((rows == best[0]) & (cols == best[1])))
    paths = {
        level: {key: count / n for key, count in sorted(cells.items())}
        for level, cells in path_counts.items()
    }
    return AblationTree(start, first_choices, dict(sorted(finals.items())), reach, paths)

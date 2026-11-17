"""Cross-checks against independent implementations: SciPy, statsmodels, pingouin and R.

Each estimator implemented in the package is compared with a separate implementation of the same
quantity, never with the SciPy function that the package itself calls. The tests run when the
``crosscheck`` dependency group is installed; the comparison with R runs when ``Rscript`` is on the
path. Tolerances are those of floating-point arithmetic, except where the reference solves an
equation numerically or estimates by simulation, as stated in each test.
"""

import itertools
import shutil
import subprocess
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy import stats

from tetera import ablation, compare, components, describe, planning, ranking, reproducibility
from tetera.metric import Metric

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sm = pytest.importorskip("statsmodels.api")
    smf = pytest.importorskip("statsmodels.formula.api")
    pg = pytest.importorskip("pingouin")
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.contingency_tables import mcnemar
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.oneway import anova_oneway
    from statsmodels.stats.power import FTestPowerF2, NormalIndPower, TTestIndPower
    from statsmodels.stats.weightstats import CompareMeans, DescrStatsW, ttost_ind, ttost_paired

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")

SCORE = Metric("score", higher_is_better=True)
TIGHT = 1e-12


def _samples(seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Two independent samples of different spread and a third paired with the first."""
    generator = np.random.default_rng(seed)
    a = generator.normal(1.0, 1.0, 12)
    b = generator.normal(0.3, 2.0, 15)
    c = a + generator.normal(0.2, 0.5, 12)
    return a, b, c


def test_t_tests_against_scipy_statsmodels_and_pingouin() -> None:
    a, b, c = _samples(7)
    welch = compare.compare(a, b, SCORE)
    assert welch.summary.p_value == pytest.approx(
        stats.ttest_ind(a, b, equal_var=False).pvalue, rel=TIGHT
    )
    interval = CompareMeans(DescrStatsW(a), DescrStatsW(b)).tconfint_diff(usevar="unequal")
    assert welch.summary.ci == pytest.approx(interval, rel=TIGHT)
    assert welch.effect_size == pytest.approx(pg.compute_effsize(a, b, eftype="cohen"), rel=TIGHT)
    student = compare.compare(a, b, SCORE, test="student")
    assert student.summary.p_value == pytest.approx(stats.ttest_ind(a, b).pvalue, rel=TIGHT)
    paired = compare.compare(a, c, SCORE, paired=True)
    assert paired.summary.p_value == pytest.approx(stats.ttest_rel(a, c).pvalue, rel=TIGHT)
    assert paired.summary.ci == pytest.approx(DescrStatsW(a - c).tconfint_mean(), rel=TIGHT)


def test_tost_against_statsmodels_and_pingouin() -> None:
    a, b, c = _samples(7)
    welch = compare.equivalence(a, b, SCORE, margin=1.5)
    assert welch.p_tost == pytest.approx(ttost_ind(a, b, -1.5, 1.5, usevar="unequal")[0], rel=TIGHT)
    assert welch.p_tost == pytest.approx(
        pg.tost(a, b, bound=1.5, correction=True)["pval"].item(), rel=TIGHT
    )
    paired = compare.equivalence(a, c, SCORE, margin=0.5, paired=True)
    assert paired.p_tost == pytest.approx(ttost_paired(a, c, -0.5, 0.5)[0], rel=1e-9)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
@pytest.mark.parametrize("size", [15, 40])
def test_hodges_lehmann_against_r(size: int) -> None:
    differences = np.random.default_rng(size).normal(0.3, 1.0, size)
    result = compare.hodges_lehmann(differences)
    values = ",".join(f"{v:.17g}" for v in differences)
    script = (
        f"x <- c({values}); w <- wilcox.test(x, conf.int=TRUE, exact=TRUE); "
        "cat(sprintf('%.17g', c(w$estimate, w$conf.int)))"
    )
    output = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True, check=True)
    estimate, low, high = (float(v) for v in output.stdout.split())
    assert result.estimate == pytest.approx(estimate, rel=TIGHT)
    assert result.ci == pytest.approx((low, high), rel=TIGHT)


def test_sign_flip_against_scipy_permutation_test() -> None:
    differences = np.random.default_rng(15).normal(0.3, 1.0, 10)
    result = compare.sign_flip_test(differences)

    def mean(sample: NDArray[np.float64], axis: int = -1) -> NDArray[np.float64]:
        return np.asarray(np.mean(sample, axis=axis))

    reference = stats.permutation_test(
        (differences,),
        mean,
        permutation_type="samples",
        n_resamples=2**10,
        alternative="two-sided",
    )
    assert result.exact
    assert result.p_value == pytest.approx(reference.pvalue, rel=TIGHT)


def test_mcnemar_against_statsmodels() -> None:
    generator = np.random.default_rng(2)
    first = generator.integers(0, 2, 60)
    second = np.where(generator.random(60) < 0.8, first, 1 - first)
    table = [
        [np.sum((first == 1) & (second == 1)), np.sum((first == 1) & (second == 0))],
        [np.sum((first == 0) & (second == 1)), np.sum((first == 0) & (second == 0))],
    ]
    result = compare.paired_items(first, second)
    assert result.mcnemar_p == pytest.approx(mcnemar(table, exact=True).pvalue, rel=TIGHT)


def test_power_against_statsmodels_and_pingouin() -> None:
    t_power = planning.two_sample_power(1.0, 0.8, 10, method="t")
    assert t_power == pytest.approx(TTestIndPower().power(0.8, 10, 0.05, ratio=1), rel=1e-9)
    assert t_power == pytest.approx(pg.power_ttest(d=0.8, n=10), rel=1e-9)
    normal_power = planning.two_sample_power(1.0, 0.8, 10, method="normal")
    assert normal_power == pytest.approx(NormalIndPower().power(0.8, 10, 0.05, ratio=1), rel=1e-9)
    needed = TTestIndPower().solve_power(0.8, power=0.8, alpha=0.05, ratio=1)
    assert planning.n_runs_for_difference(1.0, 0.8, method="t").n_runs == int(np.ceil(needed))
    detectable = TTestIndPower().solve_power(None, nobs1=10, power=0.8, alpha=0.05, ratio=1)
    assert planning.min_detectable_difference(1.0, 10, method="t") == pytest.approx(
        detectable, rel=1e-6
    )


def test_anova_power_against_statsmodels_and_pingouin() -> None:
    eta2 = planning.min_detectable_eta2(2, 27)
    f2 = eta2 / (1 - eta2)
    assert FTestPowerF2().power(f2, 2, 27, 0.05, ncc=1) == pytest.approx(0.8, rel=1e-9)
    assert pg.power_anova(eta_squared=eta2, k=3, n=10) == pytest.approx(0.8, rel=1e-9)
    contrast = planning.contrast_power(0.5, 36, 0.25)
    noncentrality = 0.5**2 / 0.25
    assert contrast == pytest.approx(
        FTestPowerF2().power(noncentrality / 38, 1, 36, 0.05, ncc=1), rel=1e-9
    )


def _unbalanced() -> pd.DataFrame:
    """A two-way design with unequal cells, an interaction and some missing runs."""
    generator = np.random.default_rng(11)
    a = np.concatenate([np.repeat(["a1", "a2", "a3"], [9, 12, 7])] * 2)
    b = np.repeat(["b1", "b2"], len(a) // 2)
    y = generator.normal(0, 1, len(a)) + (a == "a2") * 0.8 + (b == "b2") * 0.5
    y = y + ((a == "a3") & (b == "b2")) * 0.9
    keep = generator.random(len(a)) > 0.2
    data: pd.DataFrame = pd.DataFrame({"y": y[keep], "a": a[keep], "b": b[keep]})
    return data


@pytest.mark.parametrize("ss_type", [2, 3])
def test_two_way_anova_against_statsmodels(ss_type: Literal[2, 3]) -> None:
    data = _unbalanced()
    table = ablation.two_way_anova(
        data["y"], data["a"].tolist(), data["b"].tolist(), ss_type=ss_type
    )
    reference = anova_lm(smf.ols("y ~ C(a, Sum) * C(b, Sum)", data=data).fit(), typ=ss_type)
    names = {
        "A": "C(a, Sum)",
        "B": "C(b, Sum)",
        "A:B": "C(a, Sum):C(b, Sum)",
        "residual": "Residual",
    }
    for ours, theirs in names.items():
        term = table.term(ours)
        assert term.ss == pytest.approx(reference.loc[theirs, "sum_sq"], rel=1e-10), ours
        if term.p_value is not None:
            assert term.p_value == pytest.approx(reference.loc[theirs, "PR(>F)"], rel=1e-9), ours
    if ss_type == 2:
        effects = pg.anova(data=data, dv="y", between=["a", "b"], ss_type=2, effsize="np2")
        assert [t.partial_eta2 for t in table.terms[:3]] == pytest.approx(
            effects["np2"][:3].tolist(), rel=1e-9
        )


def test_blocked_anova_against_statsmodels() -> None:
    generator = np.random.default_rng(5)
    rows = list(itertools.product(range(10), ["a1", "a2", "a3"], ["b1", "b2"]))
    data = pd.DataFrame(rows, columns=["s", "a", "b"])
    data["y"] = generator.normal(0, 1, len(data)) + data["s"] * 0.3 + (data["a"] == "a2") * 0.5
    table = ablation.two_way_anova(
        data["y"],
        data["a"].tolist(),
        data["b"].tolist(),
        block=data["s"].tolist(),
    )
    reference = anova_lm(smf.ols("y ~ C(a, Sum) * C(b, Sum) + C(s)", data=data).fit(), typ=2)
    for ours, theirs in {"A": "C(a, Sum)", "B": "C(b, Sum)", "A:B": "C(a, Sum):C(b, Sum)"}.items():
        assert table.term(ours).f == pytest.approx(reference.loc[theirs, "F"], rel=1e-9), ours


def test_icc_against_pingouin_and_the_exact_interval() -> None:
    generator = np.random.default_rng(11)
    matrix = (
        generator.normal(0, 0.7, (20, 1)) + generator.normal(0, 1, (20, 4)) + [0, 0.3, 0.1, -0.2]
    )
    result = ablation.icc_3_1(matrix)
    long = pd.DataFrame(
        [(i, j, matrix[i, j]) for i in range(20) for j in range(4)],
        columns=["seed", "condition", "value"],
    )
    reference = pg.intraclass_corr(long, targets="seed", raters="condition", ratings="value")
    row = reference.set_index("Type").loc["ICC(C,1)"]
    assert result.icc == pytest.approx(row["ICC"], rel=1e-9)
    assert result.f == pytest.approx(row["F"], rel=1e-9)
    df1, df2, k = 19, 57, 4
    low_f = row["F"] / stats.f.ppf(0.975, df1, df2)
    high_f = row["F"] * stats.f.ppf(0.975, df2, df1)
    assert result.ci[0] == pytest.approx((low_f - 1) / (low_f + k - 1), rel=1e-9)
    assert result.ci[1] == pytest.approx((high_f - 1) / (high_f + k - 1), rel=1e-9)


@pytest.mark.parametrize(
    ("ours", "theirs"), [("holm", "holm"), ("bonferroni", "bonferroni"), ("bh", "fdr_bh")]
)
def test_adjusted_p_values_against_statsmodels(ours: str, theirs: str) -> None:
    p_values = np.random.default_rng(1).uniform(0, 0.1, 9)
    result = ablation.adjust_pvalues(list(p_values), method=ours)  # type: ignore[arg-type]
    rejected, adjusted, _, _ = multipletests(p_values, method=theirs)
    assert list(result.adjusted) == pytest.approx(list(adjusted), abs=1e-15)
    assert list(result.rejected) == list(rejected)


def test_tukey_against_statsmodels() -> None:
    generator = np.random.default_rng(11)
    groups = {
        name: generator.normal(mean, 1, 15) for name, mean in (("x", 0.0), ("y", 0.6), ("z", 1.2))
    }
    result = ablation.tukey_hsd(groups)
    reference = pairwise_tukeyhsd(
        np.concatenate(list(groups.values())), np.repeat(list(groups), 15)
    )
    for pair, difference, p_value, (low, high) in zip(
        result.pairs, reference.meandiffs, reference.pvalues, reference.confint, strict=True
    ):
        assert pair.difference == pytest.approx(-difference, rel=1e-12)
        assert pair.p_value == pytest.approx(p_value, rel=1e-4)
        assert (pair.ci[0], pair.ci[1]) == pytest.approx((-high, -low), rel=1e-9)


def _two_by_two(seed: int, sizes: tuple[int, int, int, int]) -> pd.DataFrame:
    """A two-by-two design with the given cell sizes, two main effects and an interaction."""
    generator = np.random.default_rng(seed)
    cells = [("off", "low"), ("on", "low"), ("off", "high"), ("on", "high")]
    rows = [cell for cell, size in zip(cells, sizes, strict=True) for _ in range(size)]
    data: pd.DataFrame = pd.DataFrame(rows, columns=["a", "b"])
    data["y"] = (
        generator.normal(0, 1, len(data))
        + (data["a"] == "on") * 0.7
        + (data["b"] == "low") * 0.4
        + ((data["a"] == "on") & (data["b"] == "low")) * 0.6
    )
    return data


@pytest.mark.parametrize("sizes", [(5, 5, 5, 5), (4, 7, 6, 9)])
def test_effect_estimates_against_statsmodels_contrasts(sizes: tuple[int, int, int, int]) -> None:
    """Each estimate is a contrast of the coefficients of the full model, with its t interval."""
    data = _two_by_two(3, sizes)
    table = ablation.two_way_anova(data["y"], data["a"].tolist(), data["b"].tolist())
    fit = smf.ols("y ~ C(a, Sum) * C(b, Sum)", data=data).fit()
    names = list(fit.params.index)
    contrasts = {"A": (names[1], -2.0), "B": (names[2], -2.0), "A:B": (names[3], 4.0)}
    for term, (column, scale) in contrasts.items():
        vector = np.zeros(len(names))
        vector[names.index(column)] = scale
        reference = fit.t_test(vector)
        ours = table.term(term)
        assert ours.estimate == pytest.approx(float(reference.effect[0]), rel=1e-10), term
        assert ours.se == pytest.approx(float(reference.sd[0, 0]), rel=1e-10), term
        low, high = reference.conf_int(alpha=0.05)[0]
        assert ours.ci == pytest.approx((low, high), rel=1e-9), term


def test_blocked_effect_estimates_against_statsmodels() -> None:
    generator = np.random.default_rng(8)
    rows = list(itertools.product(range(12), ["off", "on"], ["low", "high"]))
    data = pd.DataFrame(rows, columns=["s", "a", "b"])
    data["y"] = generator.normal(0, 1, len(data)) + data["s"] * 0.2 + (data["a"] == "on") * 0.5
    data = data.drop(index=[3, 17, 30]).reset_index(drop=True)
    table = ablation.two_way_anova(
        data["y"], data["a"].tolist(), data["b"].tolist(), block=data["s"].tolist()
    )
    fit = smf.ols("y ~ C(a, Sum) * C(b, Sum) + C(s)", data=data).fit()
    names = list(fit.params.index)
    for term, column, scale in (
        ("A", "C(a, Sum)[S.off]", -2.0),
        ("A:B", "C(a, Sum)[S.off]:C(b, Sum)[S.high]", 4.0),
    ):
        vector = np.zeros(len(names))
        vector[names.index(column)] = scale
        reference = fit.t_test(vector)
        assert table.term(term).estimate == pytest.approx(float(reference.effect[0]), rel=1e-9)
        assert table.term(term).se == pytest.approx(float(reference.sd[0, 0]), rel=1e-9)


def test_generalized_eta2_against_pingouin_repeated_measures() -> None:
    """With one run per seed and cell, the block is the subject of a repeated-measures design."""
    generator = np.random.default_rng(4)
    rows = list(itertools.product(range(15), ["b16", "b32", "b64"], ["lr1", "lr2"]))
    data = pd.DataFrame(rows, columns=["seed", "batch", "lr"])
    data["score"] = (
        generator.normal(0, 1, len(data))
        + generator.normal(0, 1.5, 15)[data["seed"]]
        + (data["batch"] == "b64") * 0.8
        + (data["lr"] == "lr2") * 0.3
    )
    table = ablation.two_way_anova(
        data["score"],
        data["batch"].tolist(),
        data["lr"].tolist(),
        names=("batch", "lr"),
        block=data["seed"].tolist(),
    )
    reference = pg.rm_anova(
        data, dv="score", within=["batch", "lr"], subject="seed", effsize="ng2"
    ).set_index("Source")
    for ours, theirs in {"batch": "batch", "lr": "lr", "batch:lr": "batch * lr"}.items():
        assert table.term(ours).generalized_eta2 == pytest.approx(
            reference.loc[theirs, "ng2"], rel=1e-9
        ), ours


def _three_groups(seed: int) -> dict[str, NDArray[np.float64]]:
    """Three groups of different size and spread."""
    generator = np.random.default_rng(seed)
    return {
        "x": generator.normal(0.0, 1.0, 6),
        "y": generator.normal(1.0, 2.5, 9),
        "z": generator.normal(0.4, 0.5, 7),
    }


def test_one_way_anova_against_statsmodels_and_pingouin() -> None:
    groups = _three_groups(2)
    values = np.concatenate(list(groups.values()))
    labels = np.repeat(list(groups), [len(v) for v in groups.values()])
    for test, use_var in (("welch", "unequal"), ("fisher", "equal")):
        ours = ablation.one_way_anova(groups, test=test)  # type: ignore[arg-type]
        reference = anova_oneway(values, labels, use_var=use_var)
        assert ours.f == pytest.approx(reference.statistic, rel=1e-10), test
        assert ours.p_value == pytest.approx(reference.pvalue, rel=1e-9), test
        assert ours.df_den == pytest.approx(reference.df[1], rel=1e-10), test
    welch = pg.welch_anova(pd.DataFrame({"v": values, "g": labels}), dv="v", between="g")
    assert ablation.one_way_anova(groups).f == pytest.approx(welch["F"].iloc[0], rel=1e-10)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
def test_welch_anova_against_r() -> None:
    groups = _three_groups(6)
    values = ",".join(f"{v:.17g}" for v in np.concatenate(list(groups.values())))
    sizes = ",".join(str(len(v)) for v in groups.values())
    script = (
        f"y <- c({values}); g <- factor(rep(c('x','y','z'), c({sizes}))); "
        "w <- oneway.test(y ~ g, var.equal=FALSE); "
        "cat(sprintf('%.17g', c(w$statistic, w$parameter[2], w$p.value)))"
    )
    output = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True, check=True)
    f, df_den, p_value = (float(v) for v in output.stdout.split())
    result = ablation.one_way_anova(groups)
    assert result.f == pytest.approx(f, rel=1e-12)
    assert result.df_den == pytest.approx(df_den, rel=1e-12)
    assert result.p_value == pytest.approx(p_value, rel=1e-9)


def test_games_howell_against_pingouin() -> None:
    groups = _three_groups(9)
    long = pd.DataFrame(
        [(name, v) for name, values in groups.items() for v in values], columns=["g", "v"]
    )
    reference = pg.pairwise_gameshowell(long, dv="v", between="g")
    result = ablation.games_howell(groups)
    for pair, (_, row) in zip(result.pairs, reference.iterrows(), strict=True):
        assert (pair.first, pair.second) == (row["A"], row["B"])
        assert pair.difference == pytest.approx(row["diff"], rel=1e-12)
        assert pair.p_value == pytest.approx(row["pval"], rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("n_runs", [1, 5])
def test_misranking_of_means_against_the_closed_form(n_runs: int) -> None:
    generator = np.random.default_rng(3)
    a, b = generator.normal(1.0, 0.5, 30), generator.normal(0.8, 0.9, 25)
    result = ranking.misranking_exact(a, b, SCORE, n_runs, statistic="mean", method="montecarlo")
    spread = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / n_runs)
    assert result.p_switch == pytest.approx(
        stats.norm.cdf((b.mean() - a.mean()) / spread), rel=TIGHT
    )


def test_misranking_of_best_runs_against_enumeration() -> None:
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 2.5, 3.5])
    result = ranking.misranking_exact(a, b, SCORE, 2, statistic="best", method="bootstrap")
    draws = [
        (max(x), max(y))
        for x in itertools.product(a, repeat=2)
        for y in itertools.product(b, repeat=2)
    ]
    assert result.p_switch == pytest.approx(np.mean([y > x for x, y in draws]), rel=TIGHT)
    assert result.p_tie == pytest.approx(np.mean([y == x for x, y in draws]), abs=TIGHT)


def test_variance_components_against_a_reml_mixed_model() -> None:
    generator = np.random.default_rng(3)
    grid = (
        5
        + generator.normal(0, 1.0, (14, 1))
        + generator.normal(0, 0.7, (1, 12))
        + generator.normal(0, 0.5, (14, 12))
    )
    result = components.seed_factorial(grid, n_resamples=0).components
    data = pd.DataFrame(
        [(i, j, grid[i, j]) for i in range(14) for j in range(12)], columns=["init", "order", "y"]
    ).assign(group=1)
    fit = sm.MixedLM.from_formula(
        "y ~ 1",
        groups="group",
        vc_formula={"init": "0 + C(init)", "order": "0 + C(order)"},
        data=data,
    ).fit(reml=True)
    reml = dict(zip(fit.model.exog_vc.names, fit.vcomp, strict=True))
    assert result.row == pytest.approx(reml["init"], rel=1e-3)
    assert result.column == pytest.approx(reml["order"], rel=1e-3)
    assert result.interaction == pytest.approx(fit.scale, rel=1e-3)


@pytest.mark.parametrize("pearson", [0.1, 0.3, 0.6])
def test_upper_half_agreement_by_simulation(pearson: float) -> None:
    draws = np.random.default_rng(4).multivariate_normal(
        [0, 0], [[1, pearson], [pearson, 1]], 400_000
    )
    spearman = stats.spearmanr(draws[:, 0], draws[:, 1]).statistic
    upper = draws[:, 0] > 0
    assert reproducibility.upper_half_agreement(spearman) == pytest.approx(
        np.mean(draws[upper, 1] > 0), abs=0.004
    )


def test_fitted_quantiles_against_scipy_distributions() -> None:
    generator = np.random.default_rng(9)
    values = generator.normal(10, 2, 40)
    normal = stats.norm.ppf(0.9, values.mean(), values.std(ddof=1))
    assert describe.fitted_quantile(values, 0.9).value == pytest.approx(normal, rel=TIGHT)
    errors = generator.lognormal(0, 0.3, 40)
    logs = np.log(errors)
    lognormal = stats.lognorm.ppf(0.1, s=logs.std(ddof=1), scale=np.exp(logs.mean()))
    assert describe.fitted_quantile(errors, 0.1, family="lognormal").value == pytest.approx(
        lognormal, rel=TIGHT
    )


def test_standard_error_of_the_fitted_p90_by_simulation() -> None:
    generator = np.random.default_rng(10)
    values = generator.normal(10, 2, 40)
    analytical = planning.sampling_error(values, "quantile", 20, method="analytical").se[0]
    z = stats.norm.ppf(0.9)
    draws = generator.normal(10, values.std(ddof=1), (40_000, 20))
    simulated = np.std(draws.mean(axis=1) + z * draws.std(axis=1, ddof=1))
    assert analytical == pytest.approx(simulated, rel=0.03)

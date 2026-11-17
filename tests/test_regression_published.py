"""Regression tests against tables published in studies 06 and 08.

Each expected value is copied from the paper, with its location, and each computation uses the
deposited runs of that study (``tests/data``). The parameters that differ from the library
defaults are set explicitly and explained in each test.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from published import matches_printed

from tetera import Metric, defaults
from tetera.compare import compare, equivalence, seed_wins
from tetera.describe import family_check, fitted_quantile, summarize
from tetera.planning import (
    crossover_budget,
    exceedance_probability,
    min_detectable_difference,
    min_detectable_eta2,
    n_runs_for_difference,
    power_by_simulation,
    prob_at_least_one,
    runs_to_target,
)

MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))
PERCENT = Metric("percent", higher_is_better=True, bounds=(0.0, 100.0))

# Study 08, eeha_tex/07_suggestions.tex:32-38 (Table "Variance-aware reporting format").
# Columns: best (minimum), mean, sample SD, P10 of a fitted lognormal, check (% at or below P10).
TABLE_08 = [
    ("BEAST_GB", "0.551", "0.570", "0.007", "0.561", "9.3"),
    ("PsychForest", "0.734", "0.773", "0.013", "0.757", "9.5"),
    ("LinearLogistic", "0.795", "0.998", "0.067", "0.914", "9.9"),
    ("ContextDepNet", "0.704", "0.898", "0.071", "0.810", "9.1"),
    ("BourginMLP", "0.719", "1.009", "0.122", "0.860", "9.5"),
    ("SparseMLP", "0.744", "0.901", "0.065", "0.819", "9.1"),
]


@pytest.mark.parametrize(("model", "best", "mean", "sd", "p10", "check"), TABLE_08)
def test_reporting_table_of_study_08(
    cpc18_runs: dict[str, NDArray[np.float64]],
    model: str,
    best: str,
    mean: str,
    sd: str,
    p10: str,
    check: str,
) -> None:
    # Study 08 fits the lognormal by maximum likelihood, hence ddof=0 (the library default
    # is 1). The reported SD is the sample SD in both.
    summary = summarize(cpc18_runs[model], MSE, family="lognormal", ddof=0)
    assert summary.n_runs == 800
    assert matches_printed(summary.best, best)
    assert matches_printed(summary.mean, mean)
    assert matches_printed(summary.sd, sd)
    assert matches_printed(summary.quantile.value, p10)
    assert matches_printed(100 * summary.share_at_or_beyond, check)


# Study 06, eeha_tex/07_suggestions.tex:131-136 (best, N, mean, SD, P90 of mAP50, in %).
DETAIL_06 = [
    ("kaist_day_vths_v2", "74.694", 39, "73.662", "0.531", "74.342"),
    ("kaist_day_hsvt", "71.694", 35, "70.713", "0.669", "71.571"),
    ("LLVIP_VT_no_equalization", "97.380", 28, "96.582", "0.480", "97.198"),
    ("LLVIP_VTHS_no_equalization", "96.983", 20, "96.095", "0.660", "96.941"),
]


@pytest.mark.parametrize(("group", "best", "n_runs", "mean", "sd", "p90"), DETAIL_06)
def test_reporting_table_of_study_06(
    yolo06_runs: pd.DataFrame,
    group: str,
    best: str,
    n_runs: int,
    mean: str,
    sd: str,
    p90: str,
) -> None:
    # Study 06 reports the P90 of a normal fitted with the sample SD: the library defaults.
    values = 100 * yolo06_runs.loc[yolo06_runs["group"] == group, "mAP50"].to_numpy()
    summary = summarize(values, PERCENT)
    assert summary.n_runs == n_runs
    assert matches_printed(summary.best, best)
    assert matches_printed(summary.mean, mean)
    assert matches_printed(summary.sd, sd)
    assert matches_printed(summary.quantile.value, p90)
    assert not summary.quantile.clipped


# Study 06, eeha_tex/07_suggestions.tex:151-156 (P90 of P, R, mAP50 and mAP50-95, in %).
COMPACT_06 = [
    ("kaist_day_vths_v2", ("76.131", "68.800", "74.342", "32.679")),
    ("kaist_day_hsvt", ("73.674", "65.875", "71.571", "29.294")),
    ("LLVIP_VT_no_equalization", ("97.371", "92.457", "97.198", "67.526")),
    ("LLVIP_VTHS_no_equalization", ("96.444", "92.100", "96.941", "67.579")),
]


@pytest.mark.parametrize(("group", "printed"), COMPACT_06)
def test_p90_table_of_study_06(
    yolo06_runs: pd.DataFrame, group: str, printed: tuple[str, str, str, str]
) -> None:
    rows = yolo06_runs[yolo06_runs["group"] == group]
    for column, expected in zip(
        ("P_person", "R_person", "mAP50", "mAP50_95"), printed, strict=True
    ):
        p90 = fitted_quantile(100 * rows[column].to_numpy(), 0.9, metric=PERCENT)
        assert matches_printed(p90.value, expected), column


# Study 08, eeha_tex/04_replication_comparison.tex:66 and the paired tables that follow. The paired
# 90 % intervals use the normal quantile 1.645 in study 08, hence distribution="z" (the default is t).
CLOSE_PAIRS_08 = [
    ("ContextDepNet", "SparseMLP", ("-0.008", "0.003")),
    ("LinearLogistic", "BourginMLP", ("-0.019", "-0.003")),
]


@pytest.mark.parametrize(("model_a", "model_b", "interval"), CLOSE_PAIRS_08)
def test_paired_intervals_of_study_08(
    cpc18_by_seed: pd.DataFrame, model_a: str, model_b: str, interval: tuple[str, str]
) -> None:
    a, b = cpc18_by_seed[model_a].to_numpy(), cpc18_by_seed[model_b].to_numpy()
    result = compare(a, b, MSE, paired=True, distribution="z")
    assert matches_printed(result.summary.ci_tost[0], interval[0])
    assert matches_printed(result.summary.ci_tost[1], interval[1])


def test_equivalence_statements_of_study_08(cpc18_by_seed: pd.DataFrame) -> None:
    # "both pairs are equivalent at delta = 0.05; at delta = 0.01 only the first one is, and the
    # second shows a difference of 0.011 in favor of LinearLogistic".
    pairs = [
        (cpc18_by_seed[a].to_numpy(), cpc18_by_seed[b].to_numpy()) for a, b, _ in CLOSE_PAIRS_08
    ]
    coarse = [equivalence(a, b, MSE, margin=0.05, paired=True, distribution="z") for a, b in pairs]
    fine = [equivalence(a, b, MSE, margin=0.01, paired=True, distribution="z") for a, b in pairs]
    assert all(result.equivalent for result in coarse)
    assert [result.equivalent for result in fine] == [True, False]
    assert matches_printed(-fine[1].summary.estimate, "0.011")
    assert compare(*pairs[1], MSE, paired=True).favored == "a"


# Study 08, eeha_tex/04_replication_comparison.tex:97-115 (fraction of shared seeds won).
NETWORKS = ("LinearLogistic", "BourginMLP", "ContextDepNet", "SparseMLP")


def test_seed_wins_of_study_08(cpc18_by_seed: pd.DataFrame) -> None:
    def share(a: str, b: str) -> float:
        return seed_wins(cpc18_by_seed[a].to_numpy(), cpc18_by_seed[b].to_numpy(), MSE).share_a

    assert matches_printed(share("ContextDepNet", "SparseMLP"), "0.52")
    assert matches_printed(share("LinearLogistic", "BourginMLP"), "0.51")
    forest = [round(100 * share("PsychForest", m)) for m in NETWORKS]
    assert (min(forest), max(forest)) == (97, 100)
    cross = [
        round(100 * share(a, b))
        for a in ("ContextDepNet", "SparseMLP")
        for b in ("LinearLogistic", "BourginMLP")
    ]
    assert (min(cross), max(cross)) == (78, 84)


# Study 06, eeha_tex/03_informed_training.tex:33-37: CNN_14L, runs before the first one above its
# empirical P90 (99.56 %). Study 06 counted strictly and fitted the normal with ddof=0.
def test_runs_to_target_of_study_06(mnist06_runs: dict[str, NDArray[np.float64]]) -> None:
    accuracy = 100 * mnist06_runs["CNN_14L"]
    threshold = float(np.percentile(accuracy, 90))
    assert matches_printed(threshold, "99.56")
    fitted = exceedance_probability(accuracy, PERCENT, threshold, method="fitted", ddof=0)
    empirical = exceedance_probability(accuracy, PERCENT, threshold, strict=True)
    assert matches_printed(100 * fitted, "13.8")
    assert matches_printed(100 * empirical, "8.25")
    assert matches_printed(100 * exceedance_probability(accuracy, PERCENT, threshold), "12.25")
    by_fit, by_runs = runs_to_target(fitted), runs_to_target(empirical)
    assert matches_printed(by_fit.expected_failures_before_success, "6.3")
    assert matches_printed(by_fit.sd, "6.7")
    assert matches_printed(by_runs.expected_failures_before_success, "11.1")
    assert matches_printed(by_runs.sd, "11.6")


# Study 06, eeha_tex/07_suggestions.tex and 02_methodology.tex: the two-sample rule.
def test_planning_rule_of_study_06() -> None:
    assert n_runs_for_difference(1.0, 1.0).n_runs == 16
    assert n_runs_for_difference(1.0, 0.5).n_runs == 63
    assert matches_printed(n_runs_for_difference(1.0, 1.0).n_runs_unrounded, "15.7")
    assert matches_printed(min_detectable_difference(1.0, 400), "0.2")
    assert round(100 * prob_at_least_one(0.05, 13)) == 49
    assert round(100 * prob_at_least_one(0.02, 13)) == 23


# Study 08, eeha_tex/10_discussion.tex:15-20: trials per model to defend a difference Delta.
@pytest.mark.parametrize(
    ("sd", "expected"),
    [
        (0.007, ("8", None, None)),
        (0.013, ("27", None, None)),
        (0.07, ("770", "31", "8")),
        (0.12, ("2300", "91", "23")),
    ],
)
def test_trial_budget_table_of_study_08(sd: float, expected: tuple[str | None, ...]) -> None:
    for delta, printed in zip((0.01, 0.05, 0.10), expected, strict=True):
        if printed is None:
            continue
        result = n_runs_for_difference(sd, delta)
        if printed in ("770", "2300"):  # printed as approximate values
            assert abs(result.n_runs_unrounded - float(printed)) / float(printed) < 0.03
        else:
            assert result.n_runs == int(printed)


# Study 08, eeha_tex/10_discussion.tex:11: the budgets of that table, checked by resampling the
# trials and testing with Welch: power between 74 and 84 % and a false-positive rate of about 5 %.
BUDGETS_08 = [
    ("BEAST_GB", 0.01, 8),
    ("PsychForest", 0.01, 27),
    ("LinearLogistic", 0.05, 31),
    ("ContextDepNet", 0.05, 31),
    ("SparseMLP", 0.05, 31),
    ("LinearLogistic", 0.1, 8),
    ("BourginMLP", 0.05, 91),
    ("BourginMLP", 0.1, 23),
]


@pytest.mark.parametrize(("model", "delta", "n_runs"), BUDGETS_08)
def test_simulated_power_of_study_08(
    cpc18_runs: dict[str, NDArray[np.float64]], model: str, delta: float, n_runs: int
) -> None:
    runs = cpc18_runs[model]
    result = power_by_simulation(runs, runs, delta, n_runs, rng=n_runs)
    assert 0.725 <= result.power <= 0.855
    assert 0.038 <= result.false_positive_rate <= 0.062


# Study 08, eeha_tex/12_appendix.tex:155-160: minimum detectable partial eta squared.
def test_min_detectable_eta2_of_study_08() -> None:
    assert matches_printed(min_detectable_eta2(2, 7191), "0.0013")
    assert matches_printed(min_detectable_eta2(4, 7191), "0.0017")


# Study 08, eeha_tex/04_replication_comparison.tex:34: "BourginMLP's best-of-N value does not
# overtake PsychForest within N = 80".
def test_crossover_of_study_08(cpc18_runs: dict[str, NDArray[np.float64]]) -> None:
    assert (
        crossover_budget(cpc18_runs["BourginMLP"], cpc18_runs["PsychForest"], MSE, n_max=80) is None
    )


# Study 06, eeha_tex/12_appendix.tex:100-107 (normality of the main runs, in % accuracy): median,
# mean, SD, skewness, excess kurtosis, Shapiro-Wilk W, p and p without ties. Study 06 used the
# biased moments and its own generator with seed 0 for the noise. The p without ties is a median
# over 20,000 draws of that noise, printed with two figures (revision of 17 Nov 2026; before, 200
# draws and four decimals, which other seeds moved by 0.01). With other seeds it still moves by
# about 0.003, and CNN_3L, at 0.2661, sits on a rounding edge: its 0.27 holds with seed 0.
NORMALITY_06 = [
    (
        "HiddenLayerPerceptron",
        ("98.10", "98.096", "0.122", "-0.532", "1.1538", "0.9799", "< 0.001", "< 0.001"),
    ),
    ("CNN_3L", ("99.32", "99.324", "0.050", "0.096", "0.4590", "0.9920", "0.0297", "0.27")),
    ("CNN_4L", ("99.41", "99.409", "0.043", "-0.199", "0.1026", "0.9915", "0.0220", "0.38")),
    ("CNN_5L", ("99.58", "99.585", "0.039", "0.053", "0.0533", "0.9899", "0.0074", "0.30")),
    ("DNN_6L", ("98.25", "98.239", "0.156", "-0.589", "0.8228", "0.9792", "< 0.001", "< 0.001")),
    ("CNN_14L", ("99.49", "99.477", "0.076", "-1.066", "1.8599", "0.9385", "< 0.001", "< 0.001")),
]


N_JITTER_06 = 20_000
"""Noise draws of the p-value without ties of study 06."""


def _matches_p(value: float, printed: str) -> bool:
    return value < 0.001 if printed == "< 0.001" else matches_printed(value, printed)


@pytest.mark.parametrize(("model", "printed"), NORMALITY_06)
def test_normality_table_of_study_06(
    mnist06_runs: dict[str, NDArray[np.float64]], model: str, printed: tuple[str, ...]
) -> None:
    accuracy = 100 * mnist06_runs[model]
    summary = summarize(accuracy, PERCENT)
    # The rows printed as "< 0.001" are so with any number of draws; the default spares their time.
    n_jitter = N_JITTER_06 if printed[7] != "< 0.001" else defaults.N_JITTER
    report = family_check(accuracy, PERCENT, bias=True, n_jitter=n_jitter, rng=0)
    assert report.n_jitter == n_jitter
    computed = (
        summary.median,
        summary.mean,
        summary.sd,
        report.skewness,
        report.excess_kurtosis,
        report.shapiro_w,
    )
    for value, expected in zip(computed, printed[:6], strict=True):
        assert matches_printed(value, expected), expected
    assert _matches_p(report.shapiro_p, printed[6])
    assert _matches_p(report.shapiro_p_without_ties, printed[7])


# Study 08, eeha_tex/12_appendix.tex:37-42: % of trials at or below the P10 of the Gaussian (sample
# SD), the gamma and the lognormal (both maximum likelihood), and the log-likelihoods of the
# Gaussian and the gamma minus that of the lognormal.
FAMILIES_08 = [
    ("BEAST_GB", "9.1", "9.2", "9.2", "-0.9", "-0.3"),
    ("PsychForest", "9.1", "9.4", "9.5", "-0.6", "-0.2"),
    ("LinearLogistic", "9.8", "9.8", "9.9", "-2.8", "-0.4"),
    ("ContextDepNet", "8.6", "9.0", "9.1", "-10.1", "-2.6"),
    ("BourginMLP", "8.2", "9.2", "9.5", "-19.5", "-4.6"),
    ("SparseMLP", "8.0", "8.8", "9.1", "-8.8", "-2.3"),
]


@pytest.mark.parametrize(("model", "gauss", "gamma", "logn", "ll_gauss", "ll_gamma"), FAMILIES_08)
def test_family_table_of_study_08(
    cpc18_runs: dict[str, NDArray[np.float64]],
    model: str,
    gauss: str,
    gamma: str,
    logn: str,
    ll_gauss: str,
    ll_gamma: str,
) -> None:
    runs = cpc18_runs[model]
    gaussian_fit, gamma_fit = family_check(runs, MSE, families=("normal", "gamma"), rng=0).fits
    (lognormal_fit,) = family_check(runs, MSE, families=("lognormal",), ddof=0, rng=0).fits
    for fit, printed in ((gaussian_fit, gauss), (gamma_fit, gamma), (lognormal_fit, logn)):
        assert fit.coverage is not None
        assert matches_printed(100 * fit.coverage, printed), fit.family
    assert lognormal_fit.log_likelihood is not None
    assert gaussian_fit.log_likelihood is not None
    assert gamma_fit.log_likelihood is not None
    assert matches_printed(gaussian_fit.log_likelihood - lognormal_fit.log_likelihood, ll_gauss)
    assert matches_printed(gamma_fit.log_likelihood - lognormal_fit.log_likelihood, ll_gamma)

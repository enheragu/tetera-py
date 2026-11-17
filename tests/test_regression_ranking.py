"""Regression tests of the misranking probabilities against tables of studies 06 and 08.

The published values are Monte Carlo estimates with 40,000 resamples, and so are the values here,
with more resamples and a fixed seed. Both differ by their simulation errors, so each comparison
allows four standard errors of the difference plus half a unit of the last printed digit
(``published.matches_simulated``).
"""

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from published import matches_printed, matches_simulated

from tetera import Metric
from tetera.ranking import (
    Method,
    Statistic,
    misranking_exact,
    misranking_probability,
    misranking_uncertainty,
    ranking_stability,
    win_matrix,
)

PUBLISHED_RESAMPLES = 40_000
RESAMPLES = 200_000
ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
MAP50 = Metric("mAP50", higher_is_better=True, bounds=(0.0, 1.0))
MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))

# Study 06, eeha_tex/04_replication_comparison.tex. Columns: best of N by Monte Carlo and by
# Bootstrap, mean of N by Monte Carlo and by Bootstrap, in %.
COLUMNS_06: list[tuple[Statistic, Method]] = [
    ("best", "montecarlo"),
    ("best", "bootstrap"),
    ("mean", "montecarlo"),
    ("mean", "bootstrap"),
]
HLP_VS_DNN = {  # lines 17-21
    1: ("23.3", "21.6", "23.3", "21.6"),
    2: ("15.9", "12.8", "15.2", "14.5"),
    3: ("12.1", "8.7", "10.5", "10.1"),
    4: ("10.2", "6.4", "7.4", "7.0"),
    5: ("8.2", "5.1", "5.2", "5.1"),
}
FOUR_CNNS = {  # lines 39-43
    1: ("40.1", "30.6", "40.1", "30.6"),
    2: ("28.0", "17.2", "20.1", "17.7"),
    3: ("23.1", "12.6", "11.2", "10.7"),
    4: ("20.7", "10.5", "6.9", "7.0"),
    5: ("19.1", "9.4", "4.4", "5.0"),
}
VT_VS_VTHS = {  # lines 84-88
    1: ("26.8", "29.3", "26.8", "29.3"),
    2: ("27.9", "29.3", "19.5", "20.0"),
    3: ("28.1", "28.4", "14.7", "14.8"),
    4: ("28.2", "26.6", "10.9", "11.3"),
    5: ("28.5", "24.1", "8.4", "8.7"),
}


def _agrees_06(value: float, printed: str) -> bool:
    return matches_simulated(
        value,
        printed,
        n_resamples=RESAMPLES,
        n_resamples_published=PUBLISHED_RESAMPLES,
        scale=100.0,
    )


@pytest.mark.parametrize(("n_runs", "printed"), HLP_VS_DNN.items())
def test_06_hidden_layer_perceptron_against_dnn_6l(
    mnist06_runs: dict[str, NDArray[np.float64]], n_runs: int, printed: tuple[str, ...]
) -> None:
    # Study 06 draws its Monte Carlo runs from a normal with ddof=0 (the default here is 1).
    a, b = mnist06_runs["HiddenLayerPerceptron"], mnist06_runs["DNN_6L"]
    for (statistic, method), expected in zip(COLUMNS_06, printed, strict=True):
        result = misranking_probability(
            a,
            b,
            ACC,
            n_runs,
            statistic=statistic,
            method=method,
            ddof=0,
            n_resamples=RESAMPLES,
            rng=n_runs,
        )
        assert _agrees_06(result.p_switch, expected), (statistic, method)


@pytest.mark.parametrize(("n_runs", "printed"), FOUR_CNNS.items())
def test_06_order_of_four_cnns(
    mnist06_runs: dict[str, NDArray[np.float64]], n_runs: int, printed: tuple[str, ...]
) -> None:
    groups = {name: mnist06_runs[name] for name in ("CNN_3L", "CNN_4L", "CNN_5L", "CNN_14L")}
    for (statistic, method), expected in zip(COLUMNS_06, printed, strict=True):
        result = ranking_stability(
            groups,
            ACC,
            n_runs,
            statistic=statistic,
            method=method,
            ddof=0,
            n_resamples=RESAMPLES,
            rng=n_runs,
        )
        assert _agrees_06(result.p_order_changed, expected), (statistic, method)


@pytest.mark.parametrize(("n_runs", "printed"), VT_VS_VTHS.items())
def test_06_vt_against_vths_on_llvip(
    yolo06_runs: pd.DataFrame, n_runs: int, printed: tuple[str, ...]
) -> None:
    by_group = yolo06_runs.groupby("group")["mAP50"]
    a = by_group.get_group("LLVIP_VT_no_equalization").to_numpy()
    b = by_group.get_group("LLVIP_VTHS_no_equalization").to_numpy()
    for (statistic, method), expected in zip(COLUMNS_06, printed, strict=True):
        result = misranking_probability(
            a,
            b,
            MAP50,
            n_runs,
            statistic=statistic,
            method=method,
            ddof=0,
            n_resamples=RESAMPLES,
            rng=n_runs,
        )
        assert _agrees_06(result.p_switch, expected), (statistic, method)


# Study 08, eeha_tex/04_replication_comparison.tex:15-31, LinearLogistic against BourginMLP.
# Columns: best, mean and fitted P10 of N trials, each by lognormal Monte Carlo and Bootstrap.
COLUMNS_08: list[tuple[Statistic, Method]] = [
    ("best", "montecarlo"),
    ("best", "bootstrap"),
    ("mean", "montecarlo"),
    ("mean", "bootstrap"),
    ("quantile", "montecarlo"),
    ("quantile", "bootstrap"),
]
LINEAR_VS_BOURGIN = {
    1: ("0.519", "0.513", "0.481", "0.487", None, None),
    2: ("0.427", "0.418", "0.463", "0.468", None, None),
    3: ("0.360", "0.343", "0.454", "0.460", "0.347", "0.333"),
    5: ("0.283", "0.266", "0.434", "0.441", "0.272", "0.257"),
    10: ("0.176", "0.158", "0.403", "0.406", "0.170", "0.152"),
    20: ("0.096", "0.082", "0.366", "0.364", "0.077", "0.065"),
}


@pytest.mark.parametrize(("n_runs", "printed"), LINEAR_VS_BOURGIN.items())
def test_08_linear_logistic_against_bourgin_mlp(
    cpc18_runs: dict[str, NDArray[np.float64]], n_runs: int, printed: tuple[str | None, ...]
) -> None:
    # Study 08 fits the lognormal by maximum likelihood (ddof=0), both for the Monte Carlo draws
    # and for the P10 of each simulated set of trials.
    a, b = cpc18_runs["LinearLogistic"], cpc18_runs["BourginMLP"]
    for (statistic, method), expected in zip(COLUMNS_08, printed, strict=True):
        if expected is None:
            continue
        result = misranking_probability(
            a,
            b,
            MSE,
            n_runs,
            statistic=statistic,
            method=method,
            family="lognormal",
            ddof=0,
            n_resamples=RESAMPLES,
            rng=n_runs,
        )
        assert matches_simulated(
            result.p_switch,
            expected,
            n_resamples=RESAMPLES,
            n_resamples_published=PUBLISHED_RESAMPLES,
        ), (statistic, method)


# Study 08, eeha_tex/04_replication_comparison.tex:45-64: probability that the order of the means
# of N trials of the six models differs from the order of their population means.
SIX_MODELS = {
    1: ("0.835", "0.831"),
    2: ("0.775", "0.773"),
    3: ("0.742", "0.747"),
    5: ("0.714", "0.715"),
    10: ("0.683", "0.688"),
    20: ("0.652", "0.654"),
}


@pytest.mark.parametrize(("n_runs", "printed"), SIX_MODELS.items())
def test_08_order_of_the_six_models(
    cpc18_runs: dict[str, NDArray[np.float64]], n_runs: int, printed: tuple[str, str]
) -> None:
    methods: tuple[Method, Method] = ("montecarlo", "bootstrap")
    for method, expected in zip(methods, printed, strict=True):
        result = ranking_stability(
            cpc18_runs,
            MSE,
            n_runs,
            statistic="mean",
            method=method,
            family="lognormal",
            ddof=0,
            n_resamples=RESAMPLES,
            rng=n_runs,
        )
        assert matches_simulated(
            result.p_order_changed,
            expected,
            n_resamples=RESAMPLES,
            n_resamples_published=PUBLISHED_RESAMPLES,
        ), method


# Study 08, eeha_tex/12_appendix.tex:131-134: exact single-run misranking probability against the
# best-run order, by lognormal Monte Carlo (closed form, ddof=0) and Bootstrap (all pairs), with
# the half-width of its sampling uncertainty (double Bootstrap; 300 outer resamples in study 08,
# hence the tolerance of its verifier, 0.003).
PRECISION_08 = [
    ("BourginMLP", "PsychForest", ("0.984", "0.005", "0.992", "0.005")),
    ("LinearLogistic", "BourginMLP", ("0.518", "0.029", "0.511", "0.030")),
]


@pytest.mark.parametrize(("model_a", "model_b", "printed"), PRECISION_08)
def test_08_misranking_precision(
    cpc18_runs: dict[str, NDArray[np.float64]], model_a: str, model_b: str, printed: tuple[str, ...]
) -> None:
    a, b = cpc18_runs[model_a], cpc18_runs[model_b]
    cases: list[tuple[Method, str, str]] = [
        ("montecarlo", printed[0], printed[1]),
        ("bootstrap", printed[2], printed[3]),
    ]
    for method, p, half in cases:
        exact = misranking_exact(
            a, b, MSE, 1, method=method, family="lognormal", ddof=0, reference="best"
        )
        assert matches_printed(exact.p_switch, p), method
        spread = misranking_uncertainty(
            a,
            b,
            MSE,
            1,
            method=method,
            family="lognormal",
            ddof=0,
            reference="best",
            n_outer=2000,
            rng=12,
        )
        assert abs(spread.half_width - float(half)) <= 0.003, method


def test_08_separated_pair_has_the_rule_of_three(
    cpc18_runs: dict[str, NDArray[np.float64]],
) -> None:
    a, b = cpc18_runs["BourginMLP"], cpc18_runs["BEAST_GB"]
    result = misranking_uncertainty(
        a, b, MSE, 1, reference="best", n_outer=200, rng=0, method="bootstrap"
    )
    assert result.p_switch == 0.0
    assert result.rule_of_three is not None
    assert result.rule_of_three < 0.004


# Study 08, eeha_tex/04_replication_comparison.tex:107-112: share of the 800 shared seeds on which
# the row model has a lower MSE than the column model.
WINS_08 = {
    "LinearLogistic": ("--", "0.514", "0.158", "0.156", "0.000", "0.000"),
    "BourginMLP": ("0.486", "--", "0.219", "0.206", "0.010", "0.000"),
    "ContextDepNet": ("0.843", "0.781", "--", "0.522", "0.029", "0.000"),
    "SparseMLP": ("0.844", "0.794", "0.477", "--", "0.009", "0.000"),
    "PsychForest": ("1.000", "0.990", "0.971", "0.991", "--", "0.000"),
    "BEAST_GB": ("1.000", "1.000", "1.000", "1.000", "1.000", "--"),
}


def test_08_win_matrix(cpc18_by_seed: pd.DataFrame) -> None:
    order = list(WINS_08)
    result = win_matrix({name: cpc18_by_seed[name].to_numpy() for name in order}, MSE)
    for i, name in enumerate(order):
        for j, printed in enumerate(WINS_08[name]):
            share = result.shares[i][j]
            if printed == "--":
                assert share is None
            else:
                assert share is not None
                assert matches_printed(share, printed), (name, order[j])

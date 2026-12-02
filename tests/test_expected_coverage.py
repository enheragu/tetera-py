"""The share of runs expected at a fitted quantile with few runs, and the skewness on the log scale."""

import numpy as np
import pytest
from scipy import stats

from tetera import Metric, checks
from tetera.describe import expected_coverage, family_check

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
LAMR = Metric("LAMR", higher_is_better=False, bounds=(0.0, 1.0))
SCORE = Metric("score", higher_is_better=True)
Z90 = stats.norm.ppf(0.9)


def simulated_share(
    n_runs: int, metric: Metric, ddof: int, *, leave_one_out: bool, n_sets: int = 200_000
) -> float:
    """Share of normal runs at the reported quantile or better, by brute force."""
    z = stats.norm.ppf(metric.reported_level())
    runs = np.random.default_rng(n_runs * 10 + ddof).standard_normal((n_sets, n_runs))
    if leave_one_out:
        fitted, counted = runs[:, :-1], runs[:, -1]
        quantile = fitted.mean(axis=1) + z * fitted.std(axis=1, ddof=ddof)
    else:
        fitted, counted = runs, runs
        quantile = (fitted.mean(axis=1) + z * fitted.std(axis=1, ddof=ddof))[:, None]
    hits = counted >= quantile if metric.higher_is_better else counted <= quantile
    return float(hits.mean())


def test_expected_coverage_known_values() -> None:
    assert expected_coverage(5, ACC) == pytest.approx(
        0.5 * stats.beta.sf(Z90**2 * 5 / 16, 0.5, 1.5)
    )
    assert expected_coverage(5, ACC) == pytest.approx(0.0867, abs=1e-4)
    loo = expected_coverage(5, ACC, leave_one_out=True)
    assert loo == pytest.approx(stats.t.sf(Z90 / np.sqrt(1.25), 3))
    assert loo == pytest.approx(0.1674, abs=1e-4)
    assert expected_coverage(3, ACC) == 0.0
    assert expected_coverage(2, ACC) == 0.0
    assert expected_coverage(2, ACC, q=0.6) == 0.5
    assert expected_coverage(2, ACC, q=0.1) == 1.0
    assert expected_coverage(5, ACC, q=0.5) == pytest.approx(0.5)
    assert expected_coverage(5, ACC, q=0.1) == pytest.approx(1 - expected_coverage(5, ACC))
    assert expected_coverage(400, ACC) == pytest.approx(0.1, abs=1e-3)


@pytest.mark.parametrize("leave_one_out", [False, True])
@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("metric", [ACC, LAMR], ids=["P90", "P10"])
@pytest.mark.parametrize("n_runs", [3, 4, 5, 10])
def test_expected_coverage_matches_simulation(
    n_runs: int, metric: Metric, ddof: int, leave_one_out: bool
) -> None:
    expected = expected_coverage(n_runs, metric, ddof=ddof, leave_one_out=leave_one_out)
    simulated = simulated_share(n_runs, metric, ddof, leave_one_out=leave_one_out)
    assert simulated == pytest.approx(expected, abs=0.004)


def test_expected_coverage_is_the_same_for_every_family_on_a_normal_scale() -> None:
    for family in ("lognormal", "lognormal_to_bound", "logit_normal"):
        for metric in (ACC, LAMR):
            assert expected_coverage(5, metric, family=family) == expected_coverage(5, metric)


def test_expected_coverage_rejects_what_it_cannot_compute() -> None:
    for family in ("gamma", "gamma_to_bound", "beta"):
        with pytest.raises(ValueError, match="no closed form"):
            expected_coverage(5, ACC, family=family)
    with pytest.raises(ValueError, match="family must be one of"):
        expected_coverage(5, ACC, family="cauchy")  # type: ignore[arg-type]
    for n_runs in (1, True, 2.5, "5"):
        with pytest.raises(ValueError, match="at least 2"):
            expected_coverage(n_runs, ACC)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 3"):
        expected_coverage(2, ACC, leave_one_out=True)
    with pytest.raises(ValueError, match="ddof"):
        expected_coverage(3, ACC, ddof=2, leave_one_out=True)
    with pytest.raises(ValueError, match="q"):
        expected_coverage(5, ACC, q=1.0)


def test_family_check_reports_the_expected_coverage() -> None:
    rng = np.random.default_rng(3)
    groups = {f"g{i}": rng.normal(0.0, 1.0, 5) for i in range(400)}
    (fit,) = family_check(groups, SCORE, families=("normal",), n_resamples=99, rng=0).fits
    assert fit.expected_coverage == pytest.approx(expected_coverage(5, SCORE))
    assert fit.expected_coverage_loo == pytest.approx(
        expected_coverage(5, SCORE, leave_one_out=True)
    )
    assert fit.coverage == pytest.approx(fit.expected_coverage, abs=0.02)
    assert fit.coverage_loo == pytest.approx(fit.expected_coverage_loo, abs=0.03)
    assert fit.to_dict()["expected_coverage"] == fit.expected_coverage


def test_family_check_weighs_the_expected_coverage_by_the_runs_of_each_group() -> None:
    rng = np.random.default_rng(4)
    groups = {"a": rng.normal(0, 1, 3), "b": rng.normal(0, 1, 5), "c": rng.normal(0, 1, 10)}
    (fit,) = family_check(groups, SCORE, families=("normal",), n_resamples=99, rng=0).fits
    within = [expected_coverage(n, SCORE) for n in (3, 5, 10)]
    left_out = [expected_coverage(n, SCORE, leave_one_out=True) for n in (5, 10)]
    assert fit.expected_coverage == pytest.approx(
        (3 * within[0] + 5 * within[1] + 10 * within[2]) / 18
    )
    assert fit.expected_coverage_loo == pytest.approx((5 * left_out[0] + 10 * left_out[1]) / 15)


def test_family_check_expected_coverage_by_family() -> None:
    rng = np.random.default_rng(5)
    groups = {f"g{i}": rng.lognormal(-2.0, 0.3, 5) for i in range(20)}
    report = family_check(groups, LAMR, families=("lognormal", "gamma"), n_resamples=99, rng=0)
    fits = {fit.family: fit for fit in report.fits}
    assert fits["lognormal"].expected_coverage == pytest.approx(expected_coverage(5, LAMR))
    assert fits["gamma"].expected_coverage is None
    assert fits["gamma"].expected_coverage_loo is None
    assert report.expected_share == pytest.approx(0.1)


def test_family_check_skewness_on_the_log_scale() -> None:
    rng = np.random.default_rng(6)
    log_metric = Metric("log LAMR", higher_is_better=False)
    groups = {f"g{i}": rng.lognormal(-2.0, 0.5, 5) for i in range(30)}
    logs = {name: np.log(values) for name, values in groups.items()}
    report = family_check(groups, LAMR, families=("normal",), n_resamples=99, rng=0)
    on_logs = family_check(logs, log_metric, families=("normal",), n_resamples=99, rng=0)
    assert report.skewness_log == pytest.approx(on_logs.skewness)
    assert report.skewness_log != pytest.approx(report.skewness)
    single = family_check(groups["g0"], LAMR, families=("normal",), rng=0)
    assert single.skewness_log == pytest.approx(stats.skew(np.log(groups["g0"]), bias=False))
    with_zero = family_check([0.0, 0.1, 0.2, 0.3, 0.5], LAMR, families=("normal",), rng=0)
    assert with_zero.skewness_log is None
    assert "skewness_log" in report.to_dict()


def test_check_family_compares_with_the_coverage_expected_for_few_runs() -> None:
    rng = np.random.default_rng(7)
    triples = {f"g{i}": rng.normal(0.0, 1.0, 3) for i in range(100)}
    findings = checks.check_family(triples, SCORE, n_resamples=100, rng=0)
    assert not [f for f in findings if f.check == "family" and f.level == "warning"]


def test_check_family_warning_names_the_expected_and_the_nominal_share() -> None:
    pattern = np.array([0.5, 0.5, 0.5, 0.5, 0.6])
    groups = {f"g{i}": pattern + 0.01 * i for i in range(100)}
    (normal,) = [
        f for f in checks.check_family(groups, SCORE, n_resamples=100, rng=0) if f.check == "family"
    ]
    assert normal.level == "warning"
    assert "covers 20.0% of the runs, compared with 8.7% expected with these runs" in normal.message
    assert "(10% with many)" in normal.message
    assert normal.details["expected"] == pytest.approx(expected_coverage(5, SCORE))
    assert normal.details["nominal"] == pytest.approx(0.1)
    (gamma,) = [
        f
        for f in checks.check_family(groups, SCORE, family="gamma", n_resamples=100, rng=0)
        if f.check == "family"
    ]
    assert "compared with 10% expected." in gamma.message
    assert gamma.details["expected"] == gamma.details["nominal"] == pytest.approx(0.1)

"""The distribution families: fits against SciPy, quantiles, probabilities and their uses."""

import inspect
import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy import special, stats

from tetera import describe, families, planning, ranking
from tetera.metric import Metric

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
ERROR = Metric("error", higher_is_better=False, bounds=(0.0, None))
LOSS = Metric("loss", higher_is_better=False, bounds=(0.0, 5.0))
FREE = Metric("score", higher_is_better=True)
RUNS = np.random.default_rng(0).normal(0.95, 0.01, 50)
POSITIVE = np.exp(np.random.default_rng(1).normal(0.0, 0.3, 40))


def test_the_maximum_likelihood_fits_match_scipy() -> None:
    error = 1.0 - RUNS
    gamma = families.fit(error, "gamma")
    shape, _, scale = stats.gamma.fit(error, floc=0)
    assert gamma.params == pytest.approx((shape, scale), rel=1e-8)
    assert gamma.log_likelihood == pytest.approx(
        stats.gamma(shape, scale=scale).logpdf(error).sum(), rel=1e-10
    )
    beta = families.fit(RUNS, "beta", metric=ACC)
    a, b, _, _ = stats.beta.fit(RUNS, floc=0, fscale=1)
    assert beta.params == pytest.approx((a, b), rel=1e-6)
    assert beta.log_likelihood == pytest.approx(stats.beta(a, b).logpdf(RUNS).sum(), rel=1e-9)
    logit = families.fit(RUNS, "logit_normal", metric=ACC, ddof=0)
    z = special.logit(RUNS)
    expected = stats.norm(z.mean(), z.std()).logpdf(z).sum() - np.log(RUNS * (1 - RUNS)).sum()
    assert logit.log_likelihood == pytest.approx(expected, rel=1e-12)
    to_bound = families.fit(RUNS, "lognormal_to_bound", metric=ACC, ddof=0)
    logs = np.log(error)
    lognormal = stats.lognorm(logs.std(), scale=np.exp(logs.mean())).logpdf(error).sum()
    assert to_bound.log_likelihood == pytest.approx(lognormal, rel=1e-12)
    assert families.fit(error, "gamma_to_bound", metric=LOSS).family == "gamma_to_bound"


def test_the_beta_fit_also_holds_with_a_wide_spread() -> None:
    wide = np.random.default_rng(2).beta(2.0, 5.0, 60)
    a, b, _, _ = stats.beta.fit(wide, floc=0, fscale=1)
    assert families.fit(wide, "beta", metric=ACC).params == pytest.approx((a, b), rel=1e-6)


@pytest.mark.parametrize("family", families.FAMILIES)
def test_quantile_probability_and_draws_agree(family: families.Family) -> None:
    fitted = families.fit(RUNS, family, metric=ACC)
    for q in (0.1, 0.5, 0.9):
        assert fitted.cdf(fitted.quantile(q)) == pytest.approx(q, abs=1e-9)
    draws = fitted.sample(np.random.default_rng(3), (40_000,))
    assert np.mean(draws <= fitted.quantile(0.9)) == pytest.approx(0.9, abs=0.01)
    low, high = families._scale_of(family, ACC).support
    assert fitted.cdf(low - 1.0 if np.isfinite(low) else -1e300) == 0.0
    assert fitted.cdf(high + 1.0 if np.isfinite(high) else 1e300) == 1.0
    data = json.loads(json.dumps(fitted.to_dict()))
    assert data["aic"] == pytest.approx(4.0 - 2.0 * fitted.log_likelihood)


def test_a_lower_is_better_metric_flips_the_tail_to_its_bound() -> None:
    fitted = families.fit(POSITIVE, "lognormal_to_bound", metric=LOSS)
    distance = POSITIVE
    expected = np.exp(np.log(distance).mean() + special.ndtri(0.1) * np.log(distance).std(ddof=1))
    assert fitted.quantile(0.1) == pytest.approx(expected)


def test_the_candidates_follow_the_bounds_of_the_metric() -> None:
    assert families.candidates(RUNS, ACC) == families.FAMILIES
    assert families.candidates(POSITIVE, ERROR) == ("normal", "lognormal", "gamma")
    assert families.candidates(RUNS - 1.0, FREE) == ("normal",)
    assert families.candidates(np.append(RUNS, 1.0), ACC) == ("normal", "lognormal", "gamma")


@pytest.mark.parametrize(
    ("values", "family", "metric", "message"),
    [
        (RUNS, "weibull", ACC, "family must be one of"),
        (RUNS - 1.0, "gamma", None, "strictly positive"),
        (RUNS, "beta", None, "pass one"),
        (RUNS, "lognormal_to_bound", FREE, "bound in the direction of improvement"),
        (np.append(RUNS, 1.0), "gamma_to_bound", ACC, "strictly short of the bound"),
        (RUNS, "logit_normal", ERROR, "both bounds"),
        (np.append(RUNS, 0.0), "beta", ACC, "strictly inside"),
        ([0.9, 0.9, 0.9], "beta", ACC, "some spread"),
    ],
)
def test_a_family_that_does_not_suit_the_runs_is_refused(
    values: object, family: str, metric: Metric | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        families.fit(values, family, metric=metric)  # type: ignore[arg-type]


def test_ddof_must_leave_degrees_of_freedom() -> None:
    with pytest.raises(ValueError, match="ddof"):
        families.fit([0.9, 0.91], "logit_normal", metric=ACC, ddof=2)


@settings(max_examples=30, deadline=None)
@given(st.floats(0.05, 0.95), st.floats(0.005, 0.05))
def test_every_family_inverts_its_quantile(level: float, spread: float) -> None:
    runs = np.clip(np.random.default_rng(9).normal(0.9, spread, 30), 1e-6, 1 - 1e-6)
    for family in families.candidates(runs, ACC):
        fitted = families.fit(runs, family, metric=ACC)
        assert fitted.cdf(fitted.quantile(level)) == pytest.approx(level, abs=1e-7)


def test_describe_uses_every_family() -> None:
    quantile = describe.fitted_quantile(RUNS, 0.9, family="lognormal_to_bound", metric=ACC)
    assert quantile.value == pytest.approx(
        families.fit(RUNS, "lognormal_to_bound", metric=ACC).quantile(0.9)
    )
    summary = describe.summarize(RUNS, ACC, family="beta")
    assert summary.quantile.family == "beta"
    interval = describe.quantile_ci(RUNS, ACC, family="logit_normal", n_resamples=300, rng=0)
    assert interval.ci[0] < interval.estimate < interval.ci[1]
    with pytest.raises(ValueError, match="pass one"):
        describe.fitted_quantile(RUNS, 0.9, family="beta")


def test_family_check_explores_by_default_and_confirms_on_request(
    mnist06_runs: dict[str, NDArray[np.float64]],
) -> None:
    runs = mnist06_runs["CNN_14L"]
    explored = describe.family_check(runs, ACC, rng=0)
    fits = {fit.family: fit for fit in explored.fits}
    assert set(fits) == set(families.FAMILIES)
    assert fits["normal"].coverage == pytest.approx(0.0525)
    assert fits["lognormal_to_bound"].coverage == pytest.approx(0.0825)
    assert fits["lognormal_to_bound"].aic is not None
    assert fits["normal"].aic is not None
    assert fits["normal"].aic - fits["lognormal_to_bound"].aic > 40
    confirmed = describe.family_check(runs, ACC, families=("lognormal_to_bound",), rng=0)
    assert [fit.family for fit in confirmed.fits] == ["lognormal_to_bound"]
    both = {"a": runs, "b": np.append(runs[:10], 1.0)}
    assert "beta" not in {fit.family for fit in describe.family_check(both, ACC, rng=0).fits}
    mixed = describe.family_check(both, ACC, families=("normal", "beta"), rng=0)
    skipped = {fit.family: fit.n_skipped for fit in mixed.fits}
    assert skipped["beta"] == 11
    assert skipped["normal"] == 0
    with pytest.raises(ValueError, match="or 'auto'"):
        describe.family_check(runs, ACC, families="every")  # type: ignore[arg-type]


def test_family_fit_test_matches_scipy_and_breaks_ties() -> None:
    continuous = np.random.default_rng(4).normal(0.9, 0.01, 40)
    ours = describe.family_fit_test(continuous, ACC, "normal", n_resamples=199, rng=5)
    seeding = (
        "rng" if "rng" in inspect.signature(stats.goodness_of_fit).parameters else "random_state"
    )
    theirs = stats.goodness_of_fit(
        stats.norm,
        continuous,
        statistic="ad",
        n_mc_samples=199,
        **{seeding: np.random.default_rng(5)},  # type: ignore[arg-type]
    )
    assert ours.value == pytest.approx(theirs.statistic)
    assert ours.p_value == pytest.approx(theirs.pvalue)
    assert not ours.ties_broken
    tied = np.round(continuous, 2)
    jittered = describe.family_fit_test(tied, ACC, "beta", n_resamples=99, rng=0)
    assert jittered.ties_broken
    assert 0.0 < jittered.p_value <= 1.0
    gamma = describe.family_fit_test(POSITIVE, ERROR, "gamma", statistic="ks", n_resamples=99)
    assert gamma.statistic == "ks"
    assert json.loads(json.dumps(gamma.to_dict()))["family"] == "gamma"
    with pytest.raises(ValueError, match="strictly positive"):
        describe.family_fit_test(continuous - 1.0, FREE, "lognormal")
    with pytest.raises(ValueError, match="at least 3 runs"):
        describe.family_fit_test([0.9, 0.91], ACC, "normal")
    with pytest.raises(ValueError, match="n_resamples"):
        describe.family_fit_test(continuous, ACC, "normal", n_resamples=1)


def test_simulations_draw_from_any_family() -> None:
    a = 1.0 - np.random.default_rng(6).gamma(4.0, 0.01, 40)
    b = 1.0 - np.random.default_rng(7).gamma(4.0, 0.012, 40)
    result = ranking.misranking_probability(
        a, b, ACC, 3, statistic="quantile", family="lognormal_to_bound", n_resamples=2000, rng=0
    )
    assert 0.0 < result.p_switch < 0.5
    best = ranking.misranking_probability(a, b, ACC, 3, family="beta", n_resamples=2000, rng=0)
    assert 0.0 < best.p_switch < 0.5
    with pytest.raises(ValueError, match="no exact form"):
        ranking.misranking_exact(a, b, ACC, 3, family="beta")


def test_planning_uses_any_family() -> None:
    fitted = families.fit(RUNS, "beta", metric=ACC)
    probability = planning.exceedance_probability(RUNS, ACC, 0.96, method="fitted", family="beta")
    assert probability == pytest.approx(stats.beta(*fitted.params).sf(0.96), rel=1e-9)
    lower = planning.exceedance_probability(POSITIVE, LOSS, 0.8, method="fitted", family="gamma")
    assert lower == pytest.approx(families.fit(POSITIVE, "gamma").cdf(0.8))
    draws = fitted.sample(np.random.default_rng(8), (200_000, 3))
    expected = planning.expected_best_of_n(RUNS, ACC, 3, method="fitted", family="beta")
    assert expected == pytest.approx(draws.max(axis=1).mean(), abs=2e-4)
    lowest = planning.expected_best_of_n(POSITIVE, LOSS, 3, method="fitted", family="gamma")
    gamma_draws = families.fit(POSITIVE, "gamma").sample(np.random.default_rng(9), (200_000, 3))
    assert lowest == pytest.approx(gamma_draws.min(axis=1).mean(), rel=2e-3)
    error = planning.sampling_error(
        RUNS, "mean", 5, method="montecarlo", family="logit_normal", metric=ACC, n_resamples=500
    )
    assert error.family == "logit_normal"
    assert error.se[0] > 0

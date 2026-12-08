"""Which candidate families the runs can tell apart (data-informed parametric bootstrap)."""

import dataclasses
import json

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from tetera import checks, describe
from tetera.families import Family
from tetera.metric import Metric

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
ERROR = Metric("error", higher_is_better=False)
TWO: tuple[Family, ...] = ("normal", "lognormal")


def test_accuracies_with_a_small_spread_cannot_settle_the_family() -> None:
    runs = np.random.default_rng(3).normal(0.92, 0.0092, 20)
    pair = describe.family_discrimination(runs, ACC, families=TWO, n_resamples=4000, rng=0)
    assert pair.reading == "not_resolvable"
    assert 0.45 < pair.min_correct < 0.6
    assert pair.quantile_gap < min(pair.quantile_sd.values())
    assert pair.q == pytest.approx(0.9)
    every = describe.family_discrimination(runs, ACC, n_resamples=500, rng=0)
    assert len(every.families) == 7
    assert every.groups == (every.families,)


def test_a_skewed_error_with_enough_runs_settles_the_family() -> None:
    runs = np.exp(np.random.default_rng(3).normal(0.0, 0.5, 50))
    result = describe.family_discrimination(runs, ERROR, families=TWO, n_resamples=4000, rng=0)
    assert result.reading == "resolvable"
    assert result.observed_choice == "lognormal"
    assert result.min_correct > 0.9
    assert result.compatibility["normal"] < 0.01
    assert result.compatibility["lognormal"] > 0.05
    assert result.groups == (("normal",), ("lognormal",))
    assert result.q == pytest.approx(0.1)


def test_the_long_lower_tail_of_cnn_14l_separates_the_shapes(
    mnist_runs: dict[str, NDArray[np.float64]],
) -> None:
    """The MNIST study: with 400 runs, the families to the bound tell apart from the others."""
    runs = mnist_runs["CNN_14L"]
    result = describe.family_discrimination(runs, ACC, n_resamples=500, rng=0)
    assert result.reading == "partly_resolvable"
    assert set(map(frozenset, result.groups)) == {
        frozenset({"normal", "lognormal", "gamma"}),
        frozenset({"lognormal_to_bound", "gamma_to_bound", "logit_normal", "beta"}),
    }
    assert result.compatibility["normal"] < 0.05
    assert result.compatibility["lognormal_to_bound"] > 0.05
    assert result.group_correct["normal"] > 0.8
    assert result.quantile_gap > max(result.quantile_sd.values())


def test_the_result_is_consistent_reproducible_and_serializable() -> None:
    runs = np.exp(np.random.default_rng(5).normal(0.0, 0.2, 15))
    first = describe.family_discrimination(runs, ERROR, families=TWO, n_resamples=500, rng=7)
    second = describe.family_discrimination(runs, ERROR, families=TWO, n_resamples=500, rng=7)
    assert first == second
    for family, row in first.confusion.items():
        assert sum(row.values()) == pytest.approx(1.0)
        assert first.correct[family] == row[family]
        assert first.group_correct[family] >= first.correct[family]
    assert first.min_correct == min(first.correct.values())
    assert first.simulation_se == pytest.approx(
        np.sqrt(first.min_correct * (1 - first.min_correct) / 500)
    )
    data = json.loads(json.dumps(first.to_dict()))
    assert data["quantile_gap"] == pytest.approx(first.quantile_gap)
    assert data["families"] == list(TWO)
    assert data["reading"] == first.reading


def test_samples_that_go_below_zero_cannot_be_lognormal() -> None:
    runs = np.array([0.1, 0.5, 0.9, 1.3, 2.0])
    result = describe.family_discrimination(runs, ERROR, families=TWO, n_resamples=2000, rng=0)
    assert result.correct["normal"] > 0.5
    assert all(0.0 <= v <= 1.0 for v in result.compatibility.values())


def test_the_choices_match_an_independent_fit_with_scipy() -> None:
    """The closed-form likelihoods give the same choices as fitting both families with SciPy."""
    runs = np.exp(np.random.default_rng(11).normal(-0.3, 0.25, 12))
    n_resamples = 300
    result = describe.family_discrimination(
        runs, ERROR, families=TWO, n_resamples=n_resamples, rng=4
    )
    generator = np.random.default_rng(4)
    logs = np.log(runs)
    fits = {"normal": (runs.mean(), runs.std()), "lognormal": (logs.mean(), logs.std())}
    for family, (location, scale) in fits.items():
        draws = generator.normal(location, scale, (n_resamples, runs.size))
        samples = np.exp(draws) if family == "lognormal" else draws
        normal_wins = []
        for index in range(n_resamples):
            sample = [float(value) for value in samples[index]]
            if min(sample) <= 0:
                normal_wins.append(True)
                continue
            loc, sd = stats.norm.fit(sample)  # type: ignore[call-overload]
            shape, _, scale_ln = stats.lognorm.fit(sample, floc=0)
            normal_ll = stats.norm(loc, sd).logpdf(sample).sum()
            lognormal_ll = stats.lognorm(shape, loc=0, scale=scale_ln).logpdf(sample).sum()
            normal_wins.append(normal_ll > lognormal_ll)
        assert result.confusion[family]["normal"] == pytest.approx(np.mean(normal_wins), abs=1e-12)


@pytest.mark.parametrize(
    ("values", "options", "message"),
    [
        ([0.9, 0.91], {}, "at least 3 runs"),
        ([0.9, 0.0, 0.91], {"families": TWO}, "strictly positive"),
        ([0.9, 0.9, 0.9], {}, "no spread"),
        ([0.9, 0.91, 0.92], {"threshold": 0.4}, "threshold"),
        ([0.9, 0.91, 0.92], {"n_resamples": 1}, "n_resamples"),
        ([0.9, 0.91, 0.92], {"families": ("normal",)}, "at least two candidate"),
        ([0.9, 0.91, 0.92], {"families": "every"}, "or 'auto'"),
    ],
)
def test_family_discrimination_checks_its_input(
    values: list[float], options: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        describe.family_discrimination(values, ACC, **options)  # type: ignore[arg-type]


def test_the_family_check_says_when_the_runs_cannot_settle_the_family() -> None:
    generator = np.random.default_rng(2)
    groups = {"a": generator.normal(0.92, 0.009, 30), "b": generator.normal(0.90, 0.009, 30)}
    findings = [
        f for f in checks.check_family(groups, ACC, rng=0) if f.check == "family_resolution"
    ]
    assert len(findings) == 1
    assert "do not settle the family" in findings[0].message
    assert "in 2 conditions (a, b)" in findings[0].message
    assert "matters little" in findings[0].message
    with_constant = {"a": generator.normal(0.92, 0.009, 30), "flat": np.full(5, 0.9)}
    flat = [
        f for f in checks.check_family(with_constant, ACC, rng=0) if f.check == "family_resolution"
    ]
    assert "in 1 condition (a), so its runs" in flat[0].message
    single = checks.check_family(generator.normal(0.92, 0.009, 30), ACC, rng=0)
    assert any("With 30 runs, " in f.message for f in single)
    skewed = {"e": np.exp(generator.normal(0.0, 0.6, 80))}
    found = checks.check_family(skewed, ERROR, family="lognormal", rng=0)
    assert not [f for f in found if f.check == "family_resolution"]


def test_the_family_check_flags_a_choice_that_moves_the_quantile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wording when the fits of unsettled families move the quantile beyond its error.

    With these families that case seldom meets an unsettled family: when the fits move the
    quantile that much, the runs usually tell the shapes apart. The result is built by hand.
    """
    real = describe.family_discrimination

    def far_apart(*args: object, **kwargs: object) -> describe.FamilyDiscrimination:
        result = real(*args, **kwargs)  # type: ignore[arg-type]
        moved = {f: float(i) for i, f in enumerate(result.families)}
        spread = dict.fromkeys(result.families, 0.1)
        return dataclasses.replace(result, quantile=moved, quantile_sd=spread)

    monkeypatch.setattr(checks, "family_discrimination", far_apart)
    runs = {"few": np.array([1.0, 1.4, 2.6, 3.9])}
    (finding,) = [
        f for f in checks.check_family(runs, ERROR, rng=0) if f.check == "family_resolution"
    ]
    assert "consider reporting the quantiles of the shapes that differ" in finding.message
    assert "(few)" in finding.message

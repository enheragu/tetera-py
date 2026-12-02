"""Known-answer tests of results that the suite computed and never compared with a value.

Each of these results was executed by other tests, so its lines counted as covered, but an error
injected in it left every test passing. The expected values here come from a closed form, an
enumeration or SciPy, never from the function under test.
"""

import dataclasses
import hashlib
import importlib
import inspect
import itertools
import math
import platform
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from tetera import (
    ablation,
    checks,
    compare,
    components,
    describe,
    environment,
    epochs,
    families,
    io,
    planning,
    ranking,
    report,
    reproducibility,
    seeding,
)
from tetera._serialize import plain_dict
from tetera._validation import check_resamples, has_spread
from tetera.exceptions import TeteraWarning
from tetera.metric import Metric

ACC = Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
PERCENT = Metric("percent", higher_is_better=True, bounds=(0.0, 100.0))
MSE = Metric("mse", higher_is_better=False, bounds=(0.0, None))
LOSS = Metric("loss", higher_is_better=False, bounds=(0.0, None))
ACC_FREE = Metric("score", higher_is_better=True)
MSE_FREE = Metric("loss", higher_is_better=False)

# --- describe and families ------------------------------------------------------------------------


def test_tail_rate_counts_the_worse_side_of_each_orientation() -> None:
    values = [0.9, 1.0, 1.5, 2.0, 3.0, 4.0]
    # Lower is better: worse than 1.5 means above it. Higher is better: below it.
    assert describe.tail_rate(values, MSE, 1.5).n_beyond == 3
    assert describe.tail_rate(values, Metric("score", higher_is_better=True), 1.5).n_beyond == 2


def test_summarize_clips_the_fitted_quantile_to_the_bounds_by_default() -> None:
    runs = np.array([0.975, 0.985, 0.99, 0.995, 0.999, 0.97, 0.998, 0.9995])
    unclipped = float(runs.mean() + stats.norm.ppf(0.9) * runs.std(ddof=1))
    assert unclipped > 1.0
    assert describe.summarize(runs, ACC).quantile.value == 1.0
    assert describe.summarize(runs, ACC).quantile.clipped
    assert describe.summarize(runs, ACC, clip=False).quantile.value == pytest.approx(unclipped)


def test_likelihoods_of_bounded_families_include_the_width_of_the_bounds() -> None:
    """On a metric from 0 to 100 the density is 100 times lower than on its unit scale."""
    x = 100.0 * np.random.default_rng(0).normal(0.95, 0.01, 50)
    a, b, _, _ = stats.beta.fit(x, floc=0, fscale=100)
    beta = families.fit(x, "beta", metric=PERCENT).log_likelihood
    assert beta == pytest.approx(stats.beta(a, b, scale=100).logpdf(x).sum(), rel=1e-6)
    unit = x / 100.0
    z = special.logit(unit)
    expected = (
        stats.norm(z.mean(), z.std()).logpdf(z).sum()
        - np.log(unit * (1 - unit)).sum()
        - x.size * math.log(100.0)
    )
    logit = families.fit(x, "logit_normal", metric=PERCENT, ddof=0).log_likelihood
    assert logit == pytest.approx(expected, rel=1e-9)


# --- compare ----------------------------------------------------------------------------------------


def test_unit_contrast_standard_errors_of_both_estimands() -> None:
    matrix = np.random.default_rng(1).normal(1.0, 2.0, (6, 4))
    result = compare.unit_contrast(matrix)
    means = matrix.mean(axis=1)
    # Random units: the t over the six unit means.
    assert result.random.se == pytest.approx(means.std(ddof=1) / math.sqrt(6), rel=1e-12)
    assert result.random.p_value == pytest.approx(stats.ttest_1samp(means, 0.0).pvalue, rel=1e-9)
    # Fixed units: the pooled within-unit variance over all 24 runs, with 6 x 3 degrees of freedom.
    within = float(np.sum((matrix - means[:, None]) ** 2)) / (6 * 3)
    assert result.fixed is not None
    assert result.fixed.se == pytest.approx(math.sqrt(within / 24), rel=1e-12)
    assert result.fixed.df == 18


def test_heterogeneity_between_units_and_its_interval() -> None:
    """Variance of the unit means minus their seed noise, with the chi-square interval."""
    generator = np.random.default_rng(8)
    matrix = generator.normal(0.0, 1.0, (6, 4)) + 0.8 * np.arange(6)[:, None]
    means = matrix.mean(axis=1)
    var_means = float(means.var(ddof=1))
    noise = float(np.mean(matrix.var(axis=1, ddof=1) / 4))
    low = 5 * var_means / stats.chi2.ppf(0.975, 5) - noise
    high = 5 * var_means / stats.chi2.ppf(0.025, 5) - noise
    assert low > 0  # the units differ clearly, so the lower limit is not cut at zero
    result = compare.unit_contrast(matrix).heterogeneity
    assert result is not None
    assert result.var_unit_means == pytest.approx(var_means)
    assert result.noise == pytest.approx(noise)
    assert result.tau == pytest.approx(math.sqrt(var_means - noise))
    assert result.ci == pytest.approx((math.sqrt(low), math.sqrt(high)))


def test_a_tie_on_a_seed_is_a_win_for_neither_condition() -> None:
    a, b = [0.9, 0.8, 0.7, 0.6], [0.9, 0.7, 0.8, 0.6]
    wins = compare.seed_wins(a, b, ACC)
    assert (wins.wins_a, wins.wins_b, wins.ties, wins.share_a) == (1, 1, 2, 0.25)
    matrix = ranking.win_matrix({"a": a, "b": b}, ACC)
    assert matrix.shares == ((None, 0.25), (0.25, None))
    # With a lower-is-better metric the wins swap, and the ties stay ties.
    swapped = compare.seed_wins(a, b, MSE)
    assert (swapped.wins_a, swapped.wins_b, swapped.ties) == (1, 1, 2)
    assert compare.seed_wins([0.9, 0.8], [0.7, 0.9], MSE).wins_a == 1


# --- ranking ----------------------------------------------------------------------------------------


def test_misranking_of_the_fitted_p90_by_enumeration() -> None:
    """Every resample of three runs of each condition, with the P90 of the normal fit."""
    a, b = np.array([0.80, 0.81, 0.82]), np.array([0.74, 0.79, 0.85])
    z = float(stats.norm.ppf(0.9))

    def p90(sample: tuple[float, ...]) -> float:
        return min(1.0, float(np.mean(sample) + z * np.std(sample, ddof=1)))

    of_a = [p90(sample) for sample in itertools.product(a, repeat=3)]
    of_b = [p90(sample) for sample in itertools.product(b, repeat=3)]
    assert p90(tuple(b)) > p90(tuple(a))  # b is the better one by the P90 of all its runs
    exact = float(np.mean([x > y + 1e-9 for x in of_a for y in of_b]))
    result = ranking.misranking_probability(
        a, b, ACC, 3, statistic="quantile", method="bootstrap", n_resamples=200_000, rng=0
    )
    assert result.better_by_reference == "b"
    assert result.p_switch == pytest.approx(exact, abs=4 * math.sqrt(exact * (1 - exact) / 200_000))


# --- ablation and components ------------------------------------------------------------------------


def test_closest_pair_of_exactly_two_cells() -> None:
    pair = ablation.closest_pair({"p": [0.90, 0.92], "q": [0.80, 0.84]}, ACC)
    assert (pair.better, pair.other) == ("p", "q")
    assert pair.gap == pytest.approx(0.91 - 0.82)
    lower = ablation.closest_pair({"p": [0.90, 0.92], "q": [0.80, 0.84]}, MSE)
    assert (lower.better, lower.other) == ("q", "p")


def test_shares_of_the_sums_of_squares_are_not_the_component_shares() -> None:
    """A 2 x 2 grid by hand: SS of rows 9, columns 4 and residual 1; mean squares the same."""
    result = components.two_way_components([[1.0, 2.0], [3.0, 6.0]])
    assert result.ss_shares == pytest.approx((9 / 14, 4 / 14, 1 / 14))
    # Components from the expected mean squares: (9 - 1) / 2, (4 - 1) / 2 and 1.
    assert (result.row, result.column, result.interaction) == pytest.approx((4.0, 1.5, 1.0))
    assert result.row_share == pytest.approx(4.0 / 6.5)
    assert result.interaction_share == pytest.approx(1.0 / 6.5)


# --- reproducibility, seeding and io ---------------------------------------------------------------


def test_machine_shift_tests_match_scipy_on_the_paired_seeds() -> None:
    generator = np.random.default_rng(5)
    a = generator.normal(0.90, 0.01, 12)
    b = a + generator.normal(0.004, 0.003, 12)
    shift = reproducibility.machine_shift(a, b, ACC)
    assert shift.mean_shift == pytest.approx(float((b - a).mean()))
    assert shift.shift_in_seed_sd == pytest.approx(float((b - a).mean() / a.std(ddof=1)))
    assert shift.paired_t_p == pytest.approx(stats.ttest_rel(b, a).pvalue)
    # The same runs compared without pairing give a p-value many times larger.
    assert stats.ttest_ind(b, a).pvalue > 100 * shift.paired_t_p
    assert shift.wilcoxon_p == pytest.approx(stats.wilcoxon(b, a).pvalue)
    assert shift.ks_p == pytest.approx(stats.ks_2samp(a, b).pvalue)
    assert shift.mannwhitney_p == pytest.approx(stats.mannwhitneyu(a, b).pvalue)
    assert shift.levene_p == pytest.approx(stats.levene(a, b).pvalue)


@pytest.mark.parametrize("master_seed", [0, 7, 2**40])
def test_spawned_streams_are_the_children_of_the_seed_sequence(master_seed: int) -> None:
    seeds = seeding.spawn_streams(master_seed, names=("init", "order", "augment"))
    children = np.random.SeedSequence(master_seed).spawn(3)
    assert list(seeds) == ["init", "order", "augment"]
    assert list(seeds.values()) == [int(child.generate_state(1)[0]) for child in children]
    # Consecutive seeds are not independent streams, and the children are not consecutive.
    assert list(seeds.values()) != [master_seed + i for i in range(3)]
    assert len(set(seeds.values())) == 3


def test_paired_joins_the_conditions_by_seed_and_groups_keep_their_order() -> None:
    table = io.read_runs(
        pd.DataFrame(
            {
                "condition": ["z", "z", "z", "a", "a", "a"],
                "seed": [3, 1, 2, 2, 3, 1],  # each condition lists its seeds in another order
                "value": [0.3, 0.1, 0.2, 0.92, 0.93, 0.91],
            }
        )
    )
    wide = io.paired(table)
    assert wide.index.tolist() == [1, 2, 3]
    assert wide["z"].tolist() == [0.1, 0.2, 0.3]
    assert wide["a"].tolist() == [0.91, 0.92, 0.93]
    groups = io.groups(table)
    assert list(groups) == ["z", "a"]
    assert groups["z"].tolist() == [0.3, 0.1, 0.2]


# --- epochs -----------------------------------------------------------------------------------------


def test_early_stopping_when_the_first_epoch_is_the_best() -> None:
    """Two epochs without improvement after epoch 1 stop the run at epoch 3."""
    curves = pd.DataFrame(
        {
            "run_id": 1,
            "epoch": [1, 2, 3, 4, 5],
            "val_loss": [0.5, 0.6, 0.7, 0.8, 0.9],
            "test": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    (row,) = epochs.emulate_early_stopping(curves, "val_loss", LOSS, 2, value="test").to_dict(
        "records"
    )
    assert (row["best_epoch"], row["stop_epoch"], row["stopped"], row["value"]) == (1, 3, True, 0.1)
    (patient,) = epochs.emulate_early_stopping(curves, "val_loss", LOSS, 5).to_dict("records")
    assert (patient["best_epoch"], patient["stop_epoch"], patient["stopped"]) == (1, 5, False)


class _WandbRun:
    """A stand-in for a W&B run that logs the test metric only at its last step."""

    id, name, config = "w1", "run", {"seed": 1}

    def scan_history(self, keys: list[str]) -> list[dict[str, float]]:
        metric = keys[0]
        steps = {"val_acc": [0, 1, 2], "test_acc": [2]}[metric]
        return [{"_step": step, metric: 0.5 + step / 10} for step in steps]


class _WandbApi:
    def runs(self, path: str, filters: dict[str, Any] | None = None) -> list[_WandbRun]:
        assert (path, filters) == ("team/project", None)
        return [_WandbRun()]


def test_read_wandb_keeps_the_epochs_that_only_some_metrics_log() -> None:
    curves = epochs.read_wandb("team/project", ["val_acc", "test_acc"], api=_WandbApi())
    assert curves["epoch"].tolist() == [0, 1, 2]
    assert curves["val_acc"].tolist() == pytest.approx([0.5, 0.6, 0.7])
    assert curves["test_acc"].isna().tolist() == [True, True, False]
    assert curves["test_acc"].iloc[2] == pytest.approx(0.7)


# --- planning and the shared validators ------------------------------------------------------------


def test_runs_for_difference_does_not_overshoot_a_low_power() -> None:
    """The normal rule starts the search too high there: 19 runs give 6 % power, not 32."""
    result = planning.n_runs_for_difference(1.0, 0.1, power=0.06, method="t")
    assert planning.two_sample_power(1.0, 0.1, result.n_runs) >= 0.06
    assert planning.two_sample_power(1.0, 0.1, result.n_runs - 1) < 0.06
    assert result.n_runs < 25


def test_the_search_of_a_detectable_effect_gives_up_with_a_clear_error() -> None:
    with pytest.raises(ValueError, match="no effect reaches the target power"):
        planning._root_from_zero(lambda _: -1.0, 1.0)


def test_shared_validators() -> None:
    with pytest.raises(TypeError, match="n_resamples must be an integer"):
        check_resamples(2.5)
    with pytest.raises(TypeError, match="draws must be an integer"):
        check_resamples(True, name="draws")
    check_resamples(np.int64(3), minimum=2)
    assert not has_spread([0.7])
    assert not has_spread([0.7, math.nan])
    assert not has_spread([0.7, 0.7, 0.7])
    assert has_spread([0.7, 0.7000001])
    # Means that are equal up to their rounding: equal with a tolerance, not without it.
    means = [(0.1 + 0.2) / 2, (0.3 + 0.0) / 2]
    assert means[0] != means[1]
    assert not has_spread(means, tolerance=1e-12)
    with pytest.raises(ValueError, match="ddof must be zero or positive"):
        ranking.single_run_rank_changes([[0.9, 0.8], [0.7, 0.6]], ACC, [1, 2], ddof=-1)


def test_plain_dict_turns_numpy_values_into_python_ones_and_keeps_the_containers() -> None:
    data = plain_dict(
        {
            "n": np.int64(3),
            "share": np.float32(0.5),
            "flag": np.bool_(True),
            "ci": (np.float64(0.1), 0.2),
            "values": np.array([1.5, 2.5]),
            "nested": {np.int64(5): [np.int64(1), "text", None]},
        }
    )
    assert data == {
        "n": 3,
        "share": 0.5,
        "flag": True,
        "ci": (0.1, 0.2),
        "values": [1.5, 2.5],
        "nested": {5: [1, "text", None]},
    }
    assert [type(data[key]) for key in ("n", "share", "flag", "ci", "values")] == [
        int,
        float,
        bool,
        tuple,
        list,
    ]
    nested = data["nested"]
    assert isinstance(nested, dict)
    assert [type(key) for key in nested] == [int]


# --- every result is data: frozen, with plain values --------------------------------------------------

_MODULES = (
    "ablation",
    "checks",
    "compare",
    "components",
    "describe",
    "families",
    "metric",
    "planning",
    "ranking",
    "reproducibility",
    "seeding",
)
# Read through the table or the result that holds them, not on their own.
_WITHOUT_TO_DICT = {"Metric", "AnovaTerm"}


def _dataclasses() -> list[type]:
    found = []
    for name in _MODULES:
        module = importlib.import_module(f"tetera.{name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and dataclasses.is_dataclass(cls):
                found.append(cls)
    return found


@pytest.mark.parametrize("cls", _dataclasses(), ids=lambda cls: f"{cls.__module__}.{cls.__name__}")
def test_every_result_is_a_frozen_dataclass_with_plain_values(cls: type) -> None:
    assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
    if not cls.__name__.startswith("_") and cls.__name__ not in _WITHOUT_TO_DICT:
        assert callable(getattr(cls, "to_dict", None))


def test_a_result_cannot_be_changed_after_it_is_returned() -> None:
    summary = describe.summarize([0.90, 0.92, 0.91], ACC)
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.mean = 1.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ACC.higher_is_better = False  # type: ignore[misc]


def test_the_pool_checksum_by_hand_in_both_layouts() -> None:
    pools = {"mlp": [7, 8], "cnn": [3, 1, 2]}
    # Version 2: the pools in name order, as compact JSON.
    framed = hashlib.sha256(b'[["cnn",[3,1,2]],["mlp",[7,8]]]').hexdigest()[:16]
    assert seeding.pool_checksum(pools) == framed
    # Version 1, of study 06: each name followed by its seeds, with nothing between the pools.
    plain = hashlib.sha256(b"cnn" + b"3,1,2" + b"mlp" + b"7,8").hexdigest()[:16]
    assert seeding.pool_checksum(pools, version=1) == plain
    # A pool read back from a CSV file holds its seeds as floats.
    assert seeding.pool_checksum({"mlp": np.array([7.0, 8.0]), "cnn": [3.0, 1.0, 2.0]}) == framed
    assert seeding.pool_checksum({"cnn": [3, 1, 2], "mlp": [8, 7]}) != framed
    # Names that run into the seeds of another pool share version 1, and not version 2.
    first, second = {"a": [12, 3]}, {"a1": [2, 3]}
    assert seeding.pool_checksum(first, version=1) == seeding.pool_checksum(second, version=1)
    assert seeding.pool_checksum(first) != seeding.pool_checksum(second)
    with pytest.raises(ValueError, match="not a whole number"):
        seeding.pool_checksum({"cnn": [1.5]})
    with pytest.raises(ValueError, match="not a whole number"):
        seeding.pool_checksum({"cnn": [math.nan]})
    with pytest.raises(TypeError, match="not a number"):
        seeding.pool_checksum({"cnn": ["7"]})  # type: ignore[list-item]
    with pytest.raises(TypeError, match="must be strings"):
        seeding.pool_checksum({1: [7]})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="version must be 1 or 2"):
        seeding.pool_checksum(pools, version=3)  # type: ignore[arg-type]


# --- results that a second sample of injected errors left unpinned ---------------------------------


def test_the_rule_of_three_is_only_given_without_overlap() -> None:
    overlap = ranking.misranking_uncertainty(
        [3.0, 4.0, 5.0], [1.0, 2.0, 4.5], ACC_FREE, 1, method="bootstrap", rng=0, n_outer=50
    )
    assert overlap.p_switch > 0.0
    assert overlap.rule_of_three is None
    # A fitted family always overlaps: its estimate is not a count of zero events.
    fitted = ranking.misranking_uncertainty(
        [3.0, 4.0, 5.0], [1.0, 2.0, 2.5], ACC_FREE, 1, method="montecarlo", rng=0, n_outer=20
    )
    assert fitted.rule_of_three is None


def test_shape_of_several_groups_is_that_of_their_standardized_residuals() -> None:
    """Each group is centred on its own mean and scaled by its own SD before pooling."""
    generator = np.random.default_rng(6)
    groups = {
        "a": generator.gamma(2.0, 0.01, 30) + 0.2,
        "b": generator.gamma(2.0, 0.03, 40) + 0.6,
    }
    pooled = np.concatenate(
        [(values - values.mean()) / values.std(ddof=1) for values in groups.values()]
    )
    report = describe.family_check(groups, ACC, families=("normal",), rng=0)
    assert report.n_groups == 2
    assert report.skewness == pytest.approx(stats.skew(pooled, bias=False))
    assert report.excess_kurtosis == pytest.approx(stats.kurtosis(pooled, bias=False))
    assert report.shapiro_w == pytest.approx(stats.shapiro(pooled).statistic)
    assert report.skewness > 0.5  # the skew of the gamma runs, not of the gap between the groups


def test_mcnemar_needs_both_conditions_scored_as_right_or_wrong() -> None:
    right_or_wrong = [1, 1, 0, 1, 0, 0, 1, 1]
    partial_credit = [1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0]
    binary = compare.paired_items(right_or_wrong, [1, 0, 0, 1, 1, 0, 0, 1])
    # Discordant items: the second and the seventh, where only the first condition is right, and
    # the fifth, where only the second one is.
    assert binary.discordant == (2, 1)
    assert binary.mcnemar_p == pytest.approx(stats.binomtest(2, 3, 0.5).pvalue)
    for scores in ((right_or_wrong, partial_credit), (partial_credit, right_or_wrong)):
        graded = compare.paired_items(*scores)
        assert (graded.mcnemar_p, graded.discordant) == (None, None)
        assert graded.mean_difference == pytest.approx(float(np.mean(np.subtract(*scores))))


def test_read_wandb_returns_only_the_columns_it_documents() -> None:
    curves = epochs.read_wandb("team/project", ["val_acc", "test_acc"], api=_WandbApi())
    # The seed of the run configuration is read by default.
    assert curves.columns.tolist() == ["run_id", "epoch", "val_acc", "test_acc", "run_name", "seed"]
    assert curves["seed"].tolist() == [1, 1, 1]
    bare = epochs.read_wandb("team/project", ["val_acc"], config=(), api=_WandbApi())
    assert bare.columns.tolist() == ["run_id", "epoch", "val_acc", "run_name"]


def test_the_fitted_exceedance_of_a_lognormal_at_or_below_zero() -> None:
    """A lognormal has no values at or below zero, so every run is beyond such a threshold."""
    runs = [0.1, 0.2, 0.3, 0.25]
    for threshold in (0.0, -1.0):
        assert (
            planning.exceedance_probability(
                runs, MSE_FREE, threshold, method="fitted", family="lognormal"
            )
            == 0.0
        )
        assert (
            planning.exceedance_probability(
                runs, ACC_FREE, threshold, method="fitted", family="lognormal"
            )
            == 1.0
        )
    # A run at zero cannot come from a lognormal: that is an error, whatever the threshold.
    with pytest.raises(ValueError, match="strictly positive"):
        planning.exceedance_probability(
            [0.0, 0.2, 0.3, 0.25], MSE, 0.2, method="fitted", family="lognormal"
        )
    # Above zero it is the tail of the normal fitted to the logarithms.
    logs = np.log(runs)
    expected = stats.norm.cdf((math.log(0.15) - logs.mean()) / logs.std(ddof=1))
    assert planning.exceedance_probability(
        runs, MSE, 0.15, method="fitted", family="lognormal"
    ) == pytest.approx(expected)


def test_seed_pools_stay_within_32_bits() -> None:
    assert seeding.SEED_MAX == 2**32 - 1
    pool = seeding.seed_pool(20260729, "cnn", size=2000)
    assert len(set(pool)) == 2000
    assert 0 <= min(pool) <= max(pool) <= 2**32 - 1


# --- io, environment and metric: inputs that used to pass in silence -------------------------------


def _runs() -> pd.DataFrame:
    table: pd.DataFrame = pd.DataFrame(
        {"condition": ["a", "a", "b", "b"], "seed": [1, 2, 3, 4], "value": [0.1, 0.2, 0.3, 0.4]}
    )
    return table


def test_runs_without_a_shared_seed_cannot_be_paired() -> None:
    with pytest.raises(ValueError, match="no seed is shared"):
        io.paired(io.read_runs(_runs()))
    shared = io.paired(io.read_runs(_runs().assign(seed=[1, 2, 2, 3])))
    assert shared.index.tolist() == [2]
    assert shared.loc[2].tolist() == [0.2, 0.3]


def test_read_runs_rejects_tables_that_do_not_name_each_run_once() -> None:
    with pytest.raises(ValueError, match="run_id repeats"):
        io.read_runs(_runs().assign(run_id=[7, 8, 8, 9]))
    with pytest.raises(ValueError, match="no value of \\['seed'\\]"):
        io.read_runs(_runs().assign(seed=[np.nan, 2, 3, 4]))
    with pytest.raises(ValueError, match="has no runs"):
        io.read_runs(_runs().iloc[:0])
    twice = pd.DataFrame([[0.1, "a", "b"]], columns=["value", "condition", "condition"])
    with pytest.raises(ValueError, match="several columns named \\['condition'\\]"):
        io.read_runs(twice)
    kept = io.read_runs(_runs().assign(run_id=[7, 8, 9, 10]))
    assert kept.columns.tolist() == ["value", "condition", "seed", "run_id"]


def test_the_environment_records_the_cpu_model_where_the_system_gives_it() -> None:
    hardware = environment.record()["hardware"]
    assert isinstance(hardware, dict)
    model = environment._cpu_model()
    # On Linux the model comes from /proc/cpuinfo, not the architecture that the machine repeats.
    assert hardware["processor"] == (model or hardware["processor"])
    if model:
        assert hardware["processor"] != hardware["machine"]


def test_metric_levels_and_values_that_are_not_numbers() -> None:
    assert ACC.reported_level() == 0.9
    assert MSE.reported_level() == 0.1
    assert ACC.reported_level(upper=0.95) == 0.95
    with pytest.raises(ValueError, match="reported level"):
        ACC.reported_level(upper=1.5)
    with pytest.raises(ValueError, match="reported level"):
        MSE.reported_level(lower=0.0)
    value, clipped = ACC.clip(math.nan)
    assert math.isnan(value)
    assert clipped is False
    assert ACC.clip(1.2) == (1.0, True)
    assert ACC.clip(0.4) == (0.4, False)


# --- branches that the suite took in one direction only ---------------------------------------------

POSITIVE = Metric("x", higher_is_better=True, bounds=(0.0, None))


def test_simulated_sets_without_spread_are_their_own_quantile() -> None:
    """A resample that repeats one run has no family to fit: its quantile is that run."""
    constant = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    assert describe._quantile_or_value(constant, "gamma", 0.9, 1, POSITIVE).tolist() == [1.0, 2.0]
    statistic = ranking._oriented_statistic(constant, POSITIVE, "quantile", "gamma", 1, 0.9)
    assert statistic.tolist() == [1.0, 2.0]
    lower = Metric("x", higher_is_better=False, bounds=(0.0, None))
    oriented = ranking._oriented_statistic(constant, lower, "quantile", "gamma", 1, 0.1)
    assert oriented.tolist() == [-1.0, -2.0]


def test_the_spread_to_the_bound_leaves_out_a_group_on_the_bound() -> None:
    runs = {"a": [0.90, 0.92, 0.94, 0.91], "saturated": [1.0, 1.0, 1.0]}
    report = describe.family_check(runs, ACC, families=("normal",), rng=0)
    values = np.array(runs["a"])
    assert report.spread_to_bound == pytest.approx(values.std(ddof=1) / (1.0 - values.mean()))


def test_run_checks_with_one_condition_and_a_report_without_passed_checks() -> None:
    one = checks.run_checks(
        metric=ACC, groups={"a": np.random.default_rng(0).normal(0.9, 0.01, 30)}, rng=0
    )
    names = {finding.check for finding in one.findings} | set(one.passed)
    assert "unresolved_pairs" not in names
    assert "variance_homogeneity" not in names
    failed = checks.run_checks(protocol={"selection_data": "test"})
    assert failed.passed == ()
    text = report.findings_to_markdown(failed)
    assert "**error**" in text
    assert "Passed" not in text


class _RepeatingRandom:
    """A stand-in for ``random.Random`` that draws 5, 5, 7, 7, 9: every seed twice but the last."""

    def __init__(self, seed: int) -> None:
        assert seed >= 0
        self.draws = iter([5, 5, 7, 7, 9])

    def randint(self, low: int, high: int) -> int:
        assert (low, high) == (0, 2**32 - 1)
        return next(self.draws)


def test_a_seed_pool_draws_again_when_a_seed_repeats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tetera.seeding.random.Random", _RepeatingRandom)
    assert seeding.seed_pool(1, "cnn", size=3) == [5, 7, 9]


# --- smallest valid inputs, and results that do not depend on how the draws are blocked ------------


def test_the_environment_records_the_python_version() -> None:
    record = environment.record()
    assert record["python"] == platform.python_version()
    assert record["platform"] == platform.platform()


def test_the_smallest_valid_sizes_are_accepted() -> None:
    assert len(seeding.seed_pool(1, "cnn", size=1)) == 1
    one = ranking.misranking_probability([0.9, 0.8], [0.7, 0.6], ACC, 1, n_resamples=1, rng=0)
    assert one.p_switch in (0.0, 1.0)
    assert one.n_resamples == 1
    # Three runs are the fewest that Shapiro-Wilk takes, with and without ties.
    assert 0.0 < describe.shapiro_p_without_ties([0.1, 0.2, 0.4]) <= 1.0
    assert 0.0 < describe.shapiro_p_without_ties([0.1, 0.1, 0.4], n_jitter=5, rng=0) <= 1.0
    with pytest.raises(ValueError, match="at least 3 runs"):
        describe.shapiro_p_without_ties([0.1, 0.2])


def test_a_bootstrap_interval_is_the_same_in_one_block_or_in_several(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resamples are drawn in blocks to bound the memory; the last block is the remainder."""
    runs = np.random.default_rng(2).normal(0.9, 0.02, 12)
    whole = describe.quantile_ci(runs, ACC, n_resamples=50, rng=3)
    monkeypatch.setattr(
        "tetera.defaults.CHUNK_DRAWS", 12 * 16
    )  # blocks of 16 resamples: 16, 16, 16, 2
    blocked = describe.quantile_ci(runs, ACC, n_resamples=50, rng=3)
    assert blocked.ci == pytest.approx(whole.ci)
    assert blocked.n_resamples == 50


# --- what the library tells while it works: a warning that helps to decide, and its log ------------

TIED = [
    0.92, 0.87, 0.85, 0.82, 0.84, 0.86, 0.85, 0.84, 0.87, 0.88, 0.86, 0.87, 0.85, 0.92, 0.85,
    0.84, 0.88, 0.86, 0.81, 0.84, 0.86, 0.85, 0.86, 0.90, 0.86, 0.85, 0.87, 0.85, 0.86, 0.87,
]  # fmt: skip


def test_a_tie_broken_p_value_that_its_draws_do_not_settle_says_so() -> None:
    """With 60 draws the median lies on both sides of 0.05: the warning asks for more draws."""
    with pytest.warns(TeteraWarning, match="not settled by its 60 noise draws") as caught:
        p_value = describe.shapiro_p_without_ties(TIED, n_jitter=60, rng=0)
    assert 0.045 < p_value < 0.075
    assert "raise n_jitter" in str(caught[0].message)
    assert caught[0].filename == __file__  # it points at the call, not inside the library
    # With enough draws the median is settled on one side, and nothing is said.
    settled = describe.shapiro_p_without_ties(TIED, n_jitter=4000, rng=0)
    assert 0.05 < settled < 0.07
    # Too few draws give no interval of the median: the value comes without a judgement.
    assert 0.0 < describe.shapiro_p_without_ties(TIED, n_jitter=3, rng=0) < 1.0

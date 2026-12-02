"""Test items that come in sequences, test-set size, and orders compared over many resamples."""

import numpy as np
import pytest
from scipy import stats

from tetera import compare, components, planning, ranking


def ar1(n_items: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    """A sequence whose autocorrelation at lag k is phi**k."""
    values = np.empty(n_items)
    values[0] = rng.normal()
    for i in range(1, n_items):
        values[i] = phi * values[i - 1] + np.sqrt(1 - phi**2) * rng.normal()
    return values


def test_block_length_follows_the_autocorrelation() -> None:
    frames = np.repeat([0.2, 0.3, 0.8, 0.7, 0.1, 0.6], 4)
    assert components.block_length(frames) == 4
    long = ar1(20_000, 0.8, np.random.default_rng(0))
    assert components.block_length(long) == pytest.approx(11, abs=1)  # 0.8**11 < 0.1
    noise = np.random.default_rng(1).normal(size=(3, 500))
    assert components.block_length(noise) == 1
    assert components.block_length(np.ones(40)) == 10
    assert components.block_length(np.vstack([np.ones(40), frames.repeat(2)[:40]])) == (
        components.block_length(frames.repeat(2)[:40])
    )
    assert components.block_length([0.5]) == 1
    assert components.block_length(long[:100], max_fraction=0.05) == 5


def test_block_length_averages_the_autocorrelation_of_its_series() -> None:
    rng = np.random.default_rng(2)
    series = np.vstack([ar1(300, 0.6, rng), ar1(300, 0.9, rng)])
    centred = series - series.mean(axis=1, keepdims=True)
    max_lag = 75
    acf = [
        [np.dot(row[:-lag], row[lag:]) / np.dot(row, row) for lag in range(1, max_lag + 1)]
        for row in centred
    ]
    expected = int(np.flatnonzero(np.mean(acf, axis=0) < 0.1)[0] + 1)
    assert components.block_length(series) == expected


def test_block_length_rejects_what_it_cannot_read() -> None:
    for series in ([], np.ones((2, 2, 2)), [0.1, np.nan, 0.3]):
        with pytest.raises(ValueError, match="series"):
            components.block_length(series)
    for settings in ({"threshold": 0.0}, {"threshold": 1.0}, {"max_fraction": 0.0}):
        with pytest.raises(ValueError, match="threshold"):
            components.block_length([0.1, 0.2, 0.3], **settings)


def test_block_resamples_keep_each_group_and_its_blocks() -> None:
    videos = np.array(["b"] * 7 + ["a"] * 5)
    positions = components.block_resamples(videos, 3, n_resamples=200, rng=0)
    assert positions.shape == (200, 12)
    first, second = positions[:, :7], positions[:, 7:]
    assert set(first.ravel()) <= set(range(7))
    assert set(second.ravel()) <= set(range(7, 12))
    for row in first:
        for block in (row[0:3], row[3:6]):
            assert np.all(np.diff(block) == 1)
    single = components.block_resamples(videos, 1, n_resamples=2000, rng=1)
    assert np.unique(single[:, :7]).size == 7
    whole = components.block_resamples(videos, {"a": 9, "b": 2}, n_resamples=5, rng=2)
    assert np.all(whole[:, 7:] == np.arange(7, 12))
    again = components.block_resamples(videos, 3, n_resamples=200, rng=0)
    assert np.array_equal(positions, again)


def test_block_resamples_draw_like_moving_blocks() -> None:
    labels = np.repeat([0, 1], [5, 4])
    generator = np.random.default_rng(3)
    expected = []
    for positions, length in ((np.arange(5), 2), (np.arange(5, 9), 3)):
        n_blocks = -(-positions.size // length)
        starts = generator.integers(0, positions.size - length + 1, size=(4, n_blocks))
        rows = (starts[:, :, None] + np.arange(length)).reshape(4, -1)[:, : positions.size]
        expected.append(positions[rows])
    got = components.block_resamples(labels, {0: 2, 1: 3}, n_resamples=4, rng=3)
    assert np.array_equal(got, np.concatenate(expected, axis=1))


def test_block_resamples_reject_bad_groups_and_lengths() -> None:
    with pytest.raises(ValueError, match="one label"):
        components.block_resamples(np.array(["a", None, "b"], dtype=object), 2)
    with pytest.raises(ValueError, match="one label"):
        components.block_resamples([], 2)
    for length in (0, True, 2.5):
        with pytest.raises(ValueError, match="block length"):
            components.block_resamples(["a", "a"], length)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no length for group"):
        components.block_resamples(["a", "b"], {"a": 1})
    with pytest.raises(ValueError, match="n_resamples"):
        components.block_resamples(["a", "b"], 1, n_resamples=0)


def test_dependent_items_widen_the_sampling_error() -> None:
    rng = np.random.default_rng(4)
    videos = np.repeat(np.arange(10), 200)
    frames = np.concatenate([ar1(200, 0.8, rng) for _ in range(10)])
    per_item = np.vstack([frames, frames + rng.normal(0, 0.01, frames.size)])
    independent = components.item_sampling_error(per_item)
    blocks = components.block_resamples(videos, 20, n_resamples=2000, rng=5)
    dependent = components.item_sampling_error(per_item, method="bootstrap", resamples=blocks)
    assert dependent > 2 * independent
    profile = per_item.mean(axis=0)
    assert dependent == pytest.approx(profile[blocks].mean(axis=1).std(ddof=1))


def test_item_sampling_error_checks_the_resamples() -> None:
    per_item = np.arange(12.0).reshape(2, 6)
    good = np.zeros((3, 6), dtype=int)
    with pytest.raises(ValueError, match="method='bootstrap'"):
        components.item_sampling_error(per_item, resamples=good)
    for bad, message in (
        (np.zeros(6, dtype=int), "matrix"),
        (np.zeros((1, 6), dtype=int), "matrix"),
        (np.zeros((3, 6)), "integer positions"),
        (np.full((3, 6), 6), "outside"),
        (np.full((3, 6), -1), "outside"),
    ):
        with pytest.raises(ValueError, match=message):
            components.item_sampling_error(per_item, method="bootstrap", resamples=bad)


def test_paired_items_interval_over_given_resamples() -> None:
    rng = np.random.default_rng(6)
    a = rng.normal(0.6, 0.1, 40)
    b = a - 0.02 + rng.normal(0, 0.02, 40)
    videos = np.repeat(["v1", "v2", "v3", "v4"], 10)
    blocks = components.block_resamples(videos, 3, n_resamples=500, rng=7)
    result = compare.paired_items(a, b, resamples=blocks, alpha=0.1, n_resamples=100, rng=0)
    expected = np.percentile((a - b)[blocks].mean(axis=1), [5, 95])
    assert result.ci == pytest.approx(tuple(expected))
    assert result.level == pytest.approx(0.9)
    assert result.ci is not None
    assert result.to_dict()["ci"] == list(result.ci)
    plain = compare.paired_items(a, b, n_resamples=100, rng=0)
    assert (plain.ci, plain.level) == (None, None)
    assert plain.to_dict()["ci"] is None


def test_paired_items_interval_keeps_the_strata() -> None:
    d_a = np.array([1.0, 2.0, 3.0, 10.0, 20.0])
    zeros = np.zeros(5)
    strata = np.array(["x", "x", "x", "y", "y"])
    resamples = np.array([[0, 1, 2, 3, 4], [0, 0, 0, 0, 0], [3, 3, 4, 4, 1]])
    result = compare.paired_items(
        d_a, zeros, strata=strata, resamples=resamples, n_resamples=10, rng=0
    )
    by_row = [np.mean([2.0, 15.0]), 1.0, np.mean([2.0, 15.0])]
    assert result.mean_difference == pytest.approx(8.5)
    assert result.ci == pytest.approx(tuple(np.percentile(by_row, [2.5, 97.5])))


def test_item_subset_misranking_against_a_direct_simulation() -> None:
    rng = np.random.default_rng(8)
    scores = {
        name: rng.binomial(1, p, 60).astype(float)
        for name, p in (("a", 0.7), ("b", 0.6), ("c", 0.5))
    }
    result = planning.item_subset_misranking(scores, [10, 40], n_resamples=500, rng=9)
    values = np.column_stack(list(scores.values()))
    generator = np.random.default_rng(9)
    full = values.mean(axis=0)
    for s, size in enumerate((10, 40)):
        subsets = generator.integers(0, 60, size=(500, size))
        means = np.column_stack([values[subsets, j].mean(axis=1) for j in range(3)])
        for i in range(3):
            for j in range(3):
                if i == j:
                    assert np.isnan(result.p_switch[s, i, j])
                    continue
                reversed_order = np.sign(means[:, i] - means[:, j]) == -np.sign(full[i] - full[j])
                assert result.p_switch[s, i, j] == pytest.approx(reversed_order.mean())
                assert result.p_tie[s, i, j] == pytest.approx(np.mean(means[:, i] == means[:, j]))
    assert np.allclose(result.p_switch, result.p_switch.transpose(0, 2, 1), equal_nan=True)
    assert result.p_switch[1, 0, 2] < result.p_switch[0, 0, 2]
    assert result.sizes == (10, 40)
    assert result.full_means == pytest.approx(tuple(full))
    serialized = result.to_dict()["p_switch"]
    assert isinstance(serialized, list)
    assert len(serialized) == 2


def test_item_subset_misranking_shares_items_out_by_group() -> None:
    assert planning._proportional_allocation([5, 3, 2], 4, cap=True) == [2, 1, 1]
    assert planning._proportional_allocation([1, 9], 5, cap=True) == [1, 4]
    assert planning._proportional_allocation([1, 1], 4, cap=False) == [2, 2]
    groups = [np.arange(0, 6), np.arange(6, 8), np.arange(8, 10)]
    with_replacement = planning._item_subsets(groups, 5, 50, np.random.default_rng(0), replace=True)
    without = planning._item_subsets(groups, 5, 50, np.random.default_rng(0), replace=False)
    for subsets in (with_replacement, without):
        assert subsets.shape == (50, 5)
        assert np.all(subsets[:, :3] < 6)
        assert np.all((subsets[:, 3] >= 6) & (subsets[:, 3] < 8))
        assert np.all(subsets[:, 4] >= 8)
    assert all(np.unique(row[:3]).size == 3 for row in without)
    single = planning._item_subsets(groups, 1, 20, np.random.default_rng(1), replace=True)
    assert single.shape == (20, 1)
    assert np.all(single < 6)  # the two small groups get no item


def test_item_subset_misranking_edge_cases() -> None:
    scores = {"a": [1.0, 0.0, 1.0, 1.0], "b": [0.0, 1.0, 1.0, 0.0], "c": [1.0, 1.0, 0.0, 1.0]}
    whole = planning.item_subset_misranking(scores, 4, replace=False, n_resamples=50, rng=0)
    assert np.nanmax(whole.p_switch) == 0.0
    assert np.isnan(whole.p_switch[0, 0, 2])  # a and c tie on the full test set
    grouped = planning.item_subset_misranking(scores, [2], groups=["u", "u", "v", "v"], rng=0)
    assert grouped.p_switch.shape == (1, 3, 3)
    for kwargs, message in (
        ({"sizes": 0}, "at least 1"),
        ({"sizes": True}, "at least 1"),
        ({"sizes": [2, 2.5]}, "at least 1"),
        ({"sizes": 5, "replace": False}, "cannot exceed"),
        ({"sizes": 2, "groups": ["u", "v"]}, "one label"),
        ({"sizes": 2, "tie_tolerance": -1.0}, "tie_tolerance"),
    ):
        with pytest.raises(ValueError, match=message):
            planning.item_subset_misranking(scores, **kwargs)
    with pytest.raises(ValueError, match="two conditions"):
        planning.item_subset_misranking({"a": [1.0, 0.0]}, 1)
    with pytest.raises(ValueError, match="same items"):
        planning.item_subset_misranking({"a": [1.0, 0.0], "b": [1.0]}, 1)


def test_rank_correlations_match_scipy_with_ties() -> None:
    rng = np.random.default_rng(10)
    x = np.round(rng.normal(size=(30, 8)), 1)
    y = np.round(x + rng.normal(size=(30, 8)), 1)
    kendall = ranking.rank_correlations(x, y)
    spearman = ranking.rank_correlations(x, y, method="spearman")
    for row in range(30):
        assert kendall[row] == pytest.approx(stats.kendalltau(x[row], y[row]).statistic, abs=1e-14)
        assert spearman[row] == pytest.approx(stats.spearmanr(x[row], y[row]).statistic, abs=1e-14)
    single = ranking.rank_correlations([1, 2, 3], [3, 1, 2])
    assert single.shape == (1,)


def test_rank_correlations_of_constant_or_missing_rows_are_nan() -> None:
    x = np.array([[1.0, 1.0, 1.0], [1.0, np.nan, 3.0], [1.0, 2.0, 3.0]])
    y = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    for method in ("kendall", "spearman"):
        result = ranking.rank_correlations(x, y, method=method)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert result[2] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="same shape"):
        ranking.rank_correlations([[1, 2]], [[1, 2, 3]])
    with pytest.raises(ValueError, match="same shape"):
        ranking.rank_correlations([1], [1])
    with pytest.raises(ValueError, match="method"):
        ranking.rank_correlations([1, 2], [1, 2], method="pearson")  # type: ignore[arg-type]


def test_split_half_agreement_of_conditions_and_items() -> None:
    runs = {
        "a": [0.70, 0.72, 0.71, 0.73, 0.69],
        "b": [0.74, 0.75, 0.73, 0.76, 0.74],
        "c": [0.60, 0.63, 0.61, 0.62, 0.64],
    }
    settled = ranking.split_half_agreement(runs)
    assert (settled.k, settled.n_runs, settled.n_units, len(settled.correlations)) == (2, 5, 3, 10)
    assert settled.mean == settled.low == settled.high == 1.0
    per_item = np.random.default_rng(11).normal(size=(4, 50)) + np.linspace(0, 3, 50)
    items = ranking.split_half_agreement(per_item, method="spearman")
    assert len(items.correlations) == 3  # equal halves of 4 runs, each split once
    first = per_item[[0, 1]].mean(axis=0)
    second = per_item[[2, 3]].mean(axis=0)
    assert items.correlations[0] == pytest.approx(stats.spearmanr(first, second).statistic)
    assert items.to_dict()["method"] == "spearman"
    other = ranking.split_half_agreement(per_item, k=1)
    assert (other.k, len(other.correlations)) == (1, 4)


def test_split_half_agreement_skips_splits_without_an_order() -> None:
    runs = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    result = ranking.split_half_agreement(runs, k=1)
    assert np.isnan(result.correlations[0])
    assert result.mean == 1.0
    flat = ranking.split_half_agreement(np.ones((3, 4)))
    assert np.isnan(flat.mean)
    assert np.isnan(flat.low)
    assert np.isnan(flat.high)


def test_split_half_agreement_rejects_what_it_cannot_split() -> None:
    with pytest.raises(ValueError, match="same number of runs"):
        ranking.split_half_agreement({"a": [1.0, 2.0], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="at least 2 runs"):
        ranking.split_half_agreement({})
    with pytest.raises(ValueError, match="at least 2 runs"):
        ranking.split_half_agreement(np.ones((1, 3)))
    with pytest.raises(ValueError, match="finite"):
        ranking.split_half_agreement(np.array([[1.0, np.nan], [1.0, 2.0]]))
    for k in (0, 3, True):
        with pytest.raises(ValueError, match="k must be"):
            ranking.split_half_agreement(np.ones((3, 3)), k=k)

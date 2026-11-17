import json
import math

import numpy as np
import pytest

from tetera import Metric, reproducibility

SCORE = Metric("score", higher_is_better=True)
ERROR = Metric("error", higher_is_better=False, bounds=(0.0, None))
GENERATOR = np.random.default_rng(9)
SEEDS = GENERATOR.normal(0, 1, 60)


def _machines(noise: float, shift: float = 0.0) -> dict[str, np.ndarray]:
    return {f"m{k}": 10 + SEEDS + k * shift + GENERATOR.normal(0, noise, 60) for k in range(3)}


def test_identical_machines_transfer_every_statistic() -> None:
    result = reproducibility.compare_machines(
        {"a": SEEDS + 10, "b": SEEDS + 10}, SCORE, n_resamples=2000, rng=0
    )
    assert all(p == 1.0 for p in result.transfer_p.values())
    assert (result.spearman_median, result.spearman_min, result.spearman_max) == (1.0, 1.0, 1.0)
    assert result.inverted_share == 0.0
    assert result.upper_half_agreement == pytest.approx(1.0)


def test_a_shifted_machine_does_not_transfer_the_mean() -> None:
    result = reproducibility.compare_machines(
        _machines(0.1, shift=1.0), SCORE, n_resamples=2000, rng=0
    )
    assert result.transfer_p["mean"] < 0.01
    assert result.ranges["mean"] == pytest.approx(2.0, abs=0.2)


def test_seed_order_breaks_down_with_machine_noise() -> None:
    noisy = reproducibility.compare_machines(_machines(5.0), SCORE, n_resamples=500, rng=0)
    quiet = reproducibility.compare_machines(_machines(0.05), SCORE, n_resamples=500, rng=0)
    assert noisy.spearman_median < quiet.spearman_median
    assert noisy.inverted_share > quiet.inverted_share


def test_lower_is_better_best_and_percentiles() -> None:
    runs = {k: np.abs(v) for k, v in _machines(0.2).items()}
    result = reproducibility.compare_machines(
        runs, ERROR, statistics=("best", "q10", "q99.5"), n_resamples=200, rng=0
    )
    assert set(result.ranges) == {"best", "q10", "q99.5"}


@pytest.mark.parametrize(
    ("statistics", "message"),
    [
        (("median", "mode"), "unknown statistic 'mode'"),
        (("q150",), "percentile statistic out of range"),
    ],
)
def test_unknown_statistics_are_rejected(statistics: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        reproducibility.compare_machines(
            _machines(0.1), SCORE, statistics=statistics, n_resamples=10
        )


def test_compare_machines_checks_its_input() -> None:
    with pytest.raises(ValueError, match="at least 2 machines"):
        reproducibility.compare_machines({"a": SEEDS}, SCORE)
    with pytest.raises(ValueError, match="same seeds"):
        reproducibility.compare_machines({"a": SEEDS, "b": SEEDS[:10]}, SCORE)


@pytest.mark.parametrize(("rho", "expected"), [(0.0, 0.5), (1.0, 1.0), (-1.0, 0.0)])
def test_upper_half_agreement(rho: float, expected: float) -> None:
    assert reproducibility.upper_half_agreement(rho) == pytest.approx(expected, abs=1e-7)
    with pytest.raises(ValueError, match="rho must be in"):
        reproducibility.upper_half_agreement(1.5)


def test_machine_shift_with_equivalence() -> None:
    a = 10 + SEEDS
    b = a + 0.01 + GENERATOR.normal(0, 0.01, 60)
    result = reproducibility.machine_shift(a, b, SCORE, margin=0.05)
    assert result.mean_shift == pytest.approx(0.01, abs=0.005)
    assert result.equivalence is not None
    assert result.equivalence.equivalent
    assert result.shift_in_seed_sd == pytest.approx(result.mean_shift / a.std(ddof=1))
    identical = reproducibility.machine_shift(a, a, SCORE)
    assert (identical.wilcoxon_p, identical.equivalence) == (1.0, None)
    with pytest.raises(ValueError, match="same seeds, at least 3"):
        reproducibility.machine_shift(a, a[:5], SCORE)


def test_quantile_shift_against_its_noise() -> None:
    small = reproducibility.quantile_shift_floor(_machines(0.01), SCORE, rng=0, n_resamples=500)
    large = reproducibility.quantile_shift_floor(
        _machines(0.01, shift=3.0), SCORE, rng=0, n_resamples=500
    )
    assert small.within_floor
    assert not large.within_floor
    with pytest.raises(ValueError, match="at least 2 machines"):
        reproducibility.quantile_shift_floor({"a": SEEDS + 10}, SCORE)
    with pytest.raises(ValueError, match="reference 'z'"):
        reproducibility.quantile_shift_floor(_machines(0.01), SCORE, reference="z")


def test_bit_identity() -> None:
    hashes = {"a": {1: "x", 2: "y", 3: "z"}, "b": {1: "x", 2: "q"}, "c": {1: "x", 2: "y", 3: "z"}}
    result = reproducibility.bit_identity(hashes)
    assert result.pairs == {"a | b": (1, 2), "a | c": (3, 3), "b | c": (1, 2)}
    assert not result.all_identical
    with pytest.raises(ValueError, match="at least 2 machines"):
        reproducibility.bit_identity({"a": {}})


def test_results_are_json_serializable() -> None:
    results = [
        reproducibility.compare_machines(_machines(0.1), SCORE, n_resamples=50, rng=0),
        reproducibility.machine_shift(SEEDS + 10, SEEDS + 10.1, SCORE, margin=1.0),
        reproducibility.quantile_shift_floor(_machines(0.1), SCORE, n_resamples=50, rng=0),
        reproducibility.bit_identity({"a": {1: "x"}, "b": {1: "x"}}),
    ]
    for result in results:
        data = result.to_dict()  # type: ignore[attr-defined]
        assert json.loads(json.dumps(data)) == data
    assert not math.isnan(results[1].shift_in_seed_sd)  # type: ignore[attr-defined]

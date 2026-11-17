import math

import numpy as np
import pytest

from tetera import Metric

MAP50 = Metric("mAP50", higher_is_better=True, bounds=(0.0, 1.0))
MSE = Metric("MSE x100", higher_is_better=False, bounds=(0.0, None))


def test_orientation_and_bounds_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        Metric("mAP50", True)  # type: ignore[call-arg]


@pytest.mark.parametrize("name", [1, None, b"mAP50"])
def test_name_must_be_a_string(name: object) -> None:
    with pytest.raises(TypeError, match="name must be a string"):
        Metric(name, higher_is_better=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["", "   "])
def test_name_must_not_be_empty(name: str) -> None:
    with pytest.raises(ValueError, match="name must not be empty"):
        Metric(name, higher_is_better=True)


@pytest.mark.parametrize("orientation", [1, 0, "yes", None])
def test_orientation_must_be_a_bool(orientation: object) -> None:
    with pytest.raises(TypeError, match="higher_is_better must be a bool"):
        Metric("x", higher_is_better=orientation)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ((0.0,), "must be a pair"),
        ((0.0, 1.0, 2.0), "must be a pair"),
        ((math.inf, None), "lower bound must be finite"),
        ((None, math.nan), "upper bound must be finite"),
        ((1.0, 1.0), "below the upper bound"),
        ((2.0, 1.0), "below the upper bound"),
    ],
)
def test_invalid_bounds(bounds: tuple[float | None, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Metric("x", higher_is_better=True, bounds=bounds)  # type: ignore[arg-type]


def test_check_runs_returns_a_float_copy() -> None:
    values = [0.5, 0.6]
    array = MAP50.check_runs(values)
    assert array.dtype == np.float64
    array[0] = 0.0
    assert values == [0.5, 0.6]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([0.5, 1.2], "above the upper bound 1.0 of mAP50"),
        ([-0.1, 0.5], "below the lower bound 0.0 of mAP50"),
        ([0.5, math.nan], "not finite"),
        ([[0.5, 0.6]], "one-dimensional"),
        ([], "at least 1 runs"),
    ],
)
def test_check_runs_rejects_invalid_runs(values: list[object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MAP50.check_runs(values)


def test_unbounded_side_accepts_any_finite_value() -> None:
    assert MSE.check_runs([0.0, 1e6]).tolist() == [0.0, 1e6]


def test_best_and_worst_follow_the_orientation() -> None:
    values = [0.2, 0.9, 0.5]
    assert (MAP50.best(values), MAP50.worst(values)) == (0.9, 0.2)
    assert (MSE.best(values), MSE.worst(values)) == (0.2, 0.9)


def test_reported_level_is_the_demanding_tail() -> None:
    assert MAP50.reported_level() == 0.9
    assert MSE.reported_level() == 0.1
    assert MAP50.reported_level(upper=0.95) == 0.95


def test_at_or_better_is_inclusive() -> None:
    values = [0.4, 0.5, 0.6]
    assert MAP50.at_or_better(values, 0.5).tolist() == [False, True, True]
    assert MSE.at_or_better(values, 0.5).tolist() == [True, True, False]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.5, (0.5, False)), (1.3, (1.0, True)), (-0.2, (0.0, True))],
)
def test_clip(value: float, expected: tuple[float, bool]) -> None:
    assert MAP50.clip(value) == expected


def test_clip_leaves_an_unbounded_side() -> None:
    assert MSE.clip(1e6) == (1e6, False)

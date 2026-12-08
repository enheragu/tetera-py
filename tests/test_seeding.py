import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tetera import seeding

DATA = Path(__file__).parent / "data"


def test_streams_are_reproducible_and_distinct() -> None:
    streams = seeding.spawn_streams(42, names=("init", "order", "augment"))
    assert streams == seeding.spawn_streams(42, names=("init", "order", "augment"))
    assert len(set(streams.values())) == 3
    assert seeding.spawn_streams(43) != seeding.spawn_streams(42)


@pytest.mark.parametrize(
    ("seed", "names", "message"),
    [(-1, ("a",), "non-negative"), (1, ("a", "a"), "distinct"), (1, (), "non-empty")],
)
def test_streams_check_their_input(seed: int, names: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        seeding.spawn_streams(seed, names=names)


def test_seed_pools_extend_without_changing_and_never_repeat() -> None:
    short, long = seeding.seed_pool(1, "x", size=50), seeding.seed_pool(1, "x", size=500)
    assert long[:50] == short
    assert len(set(long)) == 500
    assert seeding.seed_pool(1, "y", size=50) != short
    with pytest.raises(ValueError, match="size must be at least 1"):
        seeding.seed_pool(1, "x", size=0)


def test_integer_pool_is_numpy_default_rng() -> None:
    expected = np.random.default_rng(5).integers(0, 2**32, size=10, dtype=np.uint64)
    assert seeding.integer_pool(5, size=10) == [int(v) for v in expected]
    with pytest.raises(ValueError, match="size must be at least 1"):
        seeding.integer_pool(5, size=0)


def test_keyed_rng_streams_are_stable() -> None:
    # The same three values come from an earlier, independent implementation (16 Nov 2026).
    values = seeding.keyed_rng(2026, "dataset_a", "pair_1", "accuracy").random(3)
    assert values.tolist() == pytest.approx(
        [0.8328408605143788, 0.04854568608795207, 0.7086683802578038], abs=0
    )


def test_duplicated_seeds_by_group() -> None:
    result = seeding.duplicated_seeds([1, 2, 1, 3, 3, 3], ["a", "a", "a", "b", "b", "c"])
    assert (result.n_runs, result.n_duplicated) == (6, 2)
    assert result.duplicates == {"a": (1,), "b": (3,)}
    assert seeding.duplicated_seeds([1, 2, 3]).n_duplicated == 0
    assert json.loads(json.dumps(result.to_dict())) == result.to_dict()
    with pytest.raises(ValueError, match="one label per run"):
        seeding.duplicated_seeds([1, 2], ["a"])


# MNIST study, cross-GPU runs: seed_pools.yaml of mnist-learning-playground (master seed 20260729,
# checksum 1042813f472a716f), and the seeds its cells trained.
POOLS_MNIST = {
    "SimplePerceptron": 200,
    "HiddenLayerPerceptron": 200,
    "CNN_3L": 100,
    "DNN_6L": 100,
    "CNN_14L": 100,
    "CNN_14L_B10": 50,
}


def test_seed_pools_of_the_mnist_study(gpu_runs: pd.DataFrame) -> None:
    pools = {
        name: seeding.seed_pool(20260729, name, size=size) for name, size in POOLS_MNIST.items()
    }
    # The checksum recorded in the deposit of the MNIST study, in the layout of that study.
    assert seeding.pool_checksum(pools, version=1) == "1042813f472a716f"
    for name, pool in pools.items():
        trained = set(gpu_runs.loc[gpu_runs["model"] == name, "seed"])
        assert trained <= set(pool), name


# CPC18 study: the trial pool and the data-order pool, as its verifier draws them.
def test_seed_pools_of_the_cpc18_study(
    cpc18_runs: dict[str, np.ndarray], cpc18_factorial: dict[str, np.ndarray]
) -> None:
    table = pd.read_csv(DATA / "cpc18_main_runs.csv")
    assert set(seeding.integer_pool(20260522, size=800)) == set(table["seed"])
    factorial = pd.read_csv(DATA / "cpc18_factorial_runs.csv")
    order = (
        factorial.drop_duplicates("order_index").sort_values("order_index")["order_seed"].tolist()
    )
    assert seeding.integer_pool(99999777, size=35) == order
    assert seeding.duplicated_seeds(seeding.integer_pool(20260522, size=800)).n_duplicated == 0
    assert len(cpc18_runs) == 6
    assert len(cpc18_factorial) == 4

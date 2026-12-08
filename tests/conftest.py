"""Shared fixtures: per-run values extracted from the deposits of the MNIST and CPC18 studies."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

DATA = Path(__file__).parent / "data"

_DATA_FIXTURES = {
    "cpc18_runs",
    "yolo_runs",
    "mnist_runs",
    "cpc18_by_seed",
    "cpc18_ablation",
    "cpc18_factorial",
    "cpc18_perproblem",
    "gpu_runs",
    "mnist_ablation",
}
_DATA_TESTS = {
    "test_examples.py",
    "test_regression_epochs.py",
    "test_seeding.py::test_seed_pools_of_the_cpc18_study",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip the tests that read the extracts of ``tests/data`` when a distribution leaves them out."""
    if (DATA / "README.md").exists():
        return
    skip = pytest.mark.skip(reason="the data extracts of tests/data are not in this distribution")
    for item in items:
        name = item.path.name
        needs_fixture = bool(_DATA_FIXTURES & set(getattr(item, "fixturenames", ())))
        if needs_fixture or name in _DATA_TESTS or f"{name}::{item.name}" in _DATA_TESTS:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def cpc18_runs() -> dict[str, NDArray[np.float64]]:
    """Test MSE x 100 of the 800 main runs of each model of the CPC18 study, by model name."""
    table = pd.read_csv(DATA / "cpc18_main_runs.csv")
    return {
        str(model): rows["mse_x100"].to_numpy(dtype=np.float64)
        for model, rows in table.groupby("model")
    }


@pytest.fixture(scope="session")
def yolo_runs() -> pd.DataFrame:
    """YOLOv8 runs of the four groups of the reporting tables of the MNIST study."""
    return pd.read_csv(DATA / "yolov8_runs.csv")


@pytest.fixture(scope="session")
def mnist_runs() -> dict[str, NDArray[np.float64]]:
    """Test accuracy of the 400 main runs of each model of the MNIST misranking tables."""
    table = pd.read_csv(DATA / "mnist_main_runs.csv")
    return {
        str(model): rows["accuracy"].to_numpy(dtype=np.float64)
        for model, rows in table.groupby("model")
    }


@pytest.fixture(scope="session")
def cpc18_by_seed() -> pd.DataFrame:
    """The same runs of the CPC18 study as a (seed, model) table, so that models are paired by seed."""
    table = pd.read_csv(DATA / "cpc18_main_runs.csv")
    wide: pd.DataFrame = table.pivot(index="seed", columns="model", values="mse_x100")  # noqa: PD010
    return wide


@pytest.fixture(scope="session")
def cpc18_ablation() -> pd.DataFrame:
    """The two ablation grids of the CPC18 study, one row per run."""
    return pd.read_csv(DATA / "cpc18_ablation_runs.csv")


@pytest.fixture(scope="session")
def mnist_ablation() -> pd.DataFrame:
    """The ablation of the MNIST study: 300 seeds, each trained in the nine cells of the grid."""
    return pd.read_csv(DATA / "mnist_ablation_runs.csv")


@pytest.fixture(scope="session")
def cpc18_factorial() -> dict[str, NDArray[np.float64]]:
    """The 35 x 35 initialization-by-order grids of the CPC18 study, by network, in its order."""
    table = pd.read_csv(DATA / "cpc18_factorial_runs.csv")
    grids = {}
    for model, rows in table.groupby("model"):
        wide = rows.pivot(index="init_index", columns="order_index", values="mse_x100")  # noqa: PD010
        grids[str(model)] = wide.to_numpy(dtype=np.float64)
    return grids


@pytest.fixture(scope="session")
def cpc18_perproblem() -> dict[str, NDArray[np.float64]]:
    """(seed, problem) matrices of per-problem test errors of the CPC18 study, by model."""
    table = pd.read_csv(DATA / "cpc18_perproblem.csv")
    matrices = {}
    for model, rows in table.groupby("model"):
        wide = rows.pivot(index="seed", columns="problem_id", values="mse_x100")  # noqa: PD010
        matrices[str(model)] = wide.to_numpy(dtype=np.float64)
    return matrices


@pytest.fixture(scope="session")
def gpu_runs() -> pd.DataFrame:
    """The cross-GPU runs of the MNIST study."""
    return pd.read_csv(DATA / "cross_gpu_runs.csv")

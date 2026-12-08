"""Extract the regression-test fixtures from the deposits of the MNIST and CPC18 studies.

Run once, from the repository root, with the paths of the two deposits::

    python tests/data/extract_fixtures.py <cpc18 deposit dir> <mnist deposit dir>

Each source file is checked against the SHA-256 recorded below before anything is read, so a fixture
always comes from the deposited version. The selection of runs reproduces the one of the verifiers
of each study, which check the published tables against these files.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

SOURCES = {
    "cpc18 trials.csv": "d76c7a5e2b0438643322413eb261fa6683146af5fe7f56bd86e6785fa6dec582",
    "mnist yolo_runs.csv": "83acc7fec0f7f09a4fe2ef54c442f5374294d1f223603c86442d81073cb7bd14",
    "mnist yolo_groups.csv": "bdf2da0bd190dbb01dc33bf393a0f9d116fd51ba1372485d50130fa26db7c39c",
    "cpc18 perproblem_errors_stable.csv": "7e609ae06963bbe578718afc95b45bdafdef9d09b6190820639cefb42f323df1",
    "cpc18 perproblem_errors.csv": "5238fee885951ec4b16bba81eafa57d0368ee74edae1569d79ead928becdc1cf",
    "mnist gpu_trials.csv": "a6ef3d88764c89e099c6a54a81bfde33debced4330ddbe260debc127b909bc4c",
    "mnist mnist_trials.csv": "ac5fb74715e1aff730729d5eba5a0d410ae8501b955b1b7d5fc89f0f54a7e600",
    "mnist mnist_curves.jsonl.gz": "52538a926b706cc46fa3dfa75cbd0aed6b1aeb5eb9a2e2f9d67895a899915f17",
}

NETWORKS = ["LinearLogistic", "BourginMLP", "ContextDepNet", "SparseMLP"]
TREES = ["PsychForest", "BEAST_GB"]
RUNS_PER_MODEL = 800

YOLO_GROUPS = [
    "kaist_day_vths_v2",
    "kaist_day_hsvt",
    "LLVIP_VT_no_equalization",
    "LLVIP_VTHS_no_equalization",
]
YOLO_COLUMNS = ["run_id", "group", "seed", "P_person", "R_person", "mAP50", "mAP50_95"]

MNIST_MODELS = ["HiddenLayerPerceptron", "DNN_6L", "CNN_3L", "CNN_4L", "CNN_5L", "CNN_14L"]
MNIST_RUNS_PER_MODEL = 400
ABLATION_CELLS = 9
ABLATION_ITERATIONS = 300


def checked(path: Path, key: str) -> Path:
    """Return ``path`` after checking its SHA-256 against the recorded one."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCES[key]:
        msg = f"{path}: SHA-256 {digest} differs from the recorded {SOURCES[key]}"
        raise SystemExit(msg)
    return path


def cpc18_main_runs(deposit: Path) -> pd.DataFrame:
    """Return the 800 main-run test errors of the six models, as in the CPC18 study.

    The networks come from the stable protocol (machines M00 and M01), and the two tree models from
    the original protocol on M00, since they do not depend on the network configuration.
    """
    trials = pd.read_csv(checked(deposit / "trials.csv", "cpc18 trials.csv"), low_memory=False)
    stable = trials[
        (trials["protocol"] == "stable")
        & trials["machine_id"].isin(["M00", "M01"])
        & (trials["experiment"] == "main")
    ]
    original = trials[
        (trials["protocol"] == "original")
        & (trials["machine_id"] == "M00")
        & (trials["experiment"] == "main")
    ]
    # pivot, unlike pivot_table, fails on a duplicated (seed, model) instead of averaging it.
    networks = stable.pivot(index="seed", columns="condition", values="mse_x100")[NETWORKS]  # noqa: PD010
    trees = original.pivot(index="seed", columns="condition", values="mse_x100")[TREES]  # noqa: PD010
    wide = pd.concat([networks, trees], axis=1)
    if len(wide) != RUNS_PER_MODEL or wide.isna().any().any():
        msg = f"expected {RUNS_PER_MODEL} shared seeds with no gaps, got {len(wide)} rows"
        raise SystemExit(msg)
    long = wide.reset_index().melt(id_vars="seed", var_name="model", value_name="mse_x100")
    result: pd.DataFrame = long[["model", "seed", "mse_x100"]].sort_values(
        ["model", "seed"], ignore_index=True
    )
    return result


def yolo_runs(deposit: Path) -> pd.DataFrame:
    """Return the YOLOv8 runs of the four groups of the reporting tables of the MNIST study."""
    runs = pd.read_csv(checked(deposit / "yolo_runs.csv", "mnist yolo_runs.csv"))
    groups = pd.read_csv(checked(deposit / "yolo_groups.csv", "mnist yolo_groups.csv"))
    expected = groups.set_index("group")["n_runs"]
    selected = runs[runs["group"].isin(YOLO_GROUPS)][YOLO_COLUMNS]
    for group, rows in selected.groupby("group"):
        if len(rows) != expected[group] or rows["seed"].duplicated().any():
            msg = f"{group}: number of runs or seeds do not match the deposit"
            raise SystemExit(msg)
    result: pd.DataFrame = selected.sort_values(["group", "run_id"], ignore_index=True)
    return result


def cpc18_ablation_runs(deposit: Path) -> pd.DataFrame:
    """Return the two ablation grids of the CPC18 study (stable protocol), as in its verifier.

    Ablation BourginMLP crosses batch size and learning rate; the three learning rates of the main
    table are kept (1e-4, 1e-3, 1e-2). Ablation SparseMLP crosses sparsity and learning rate.
    Every cell holds the 800 seeds of the pool.
    """
    trials = pd.read_csv(checked(deposit / "trials.csv", "cpc18 trials.csv"), low_memory=False)
    stable = trials[(trials["protocol"] == "stable") & trials["machine_id"].isin(["M00", "M01"])]
    frames = []
    for experiment, factor in (
        ("ablation_bourginmlp", "batch_size"),
        ("ablation_sparsemlp", "epsilon"),
    ):
        rows = stable[stable["experiment"] == experiment].copy()
        rows["factor"] = rows[factor].astype(float)
        rows["lr"] = rows["learning_rate"].round(6)
        rows = rows[rows["lr"].isin([1e-4, 1e-3, 1e-2])]
        sizes = rows.groupby(["factor", "lr"]).size()
        if len(sizes) != 9 or (sizes != RUNS_PER_MODEL).any():
            msg = f"{experiment}: expected 9 cells of {RUNS_PER_MODEL} seeds, got {sizes.to_dict()}"
            raise SystemExit(msg)
        frames.append(rows[["experiment", "factor", "lr", "seed", "mse_x100"]])
    result: pd.DataFrame = pd.concat(frames).sort_values(
        ["experiment", "factor", "lr", "seed"], ignore_index=True
    )
    return result


def cpc18_factorial_runs(deposit: Path) -> pd.DataFrame:
    """Return the 35 x 35 initialization-by-order grids of the four networks of the CPC18 study.

    The rows are the first 35 seeds of the trial pool and the columns the 35 seeds of the order
    pool, both in the order in which the study draws them, kept as ``init_index`` and
    ``order_index`` (the diagonal pairs the i-th of each).
    """
    pool = (
        np.random.default_rng(20260522)
        .integers(0, 2**32, size=800, dtype=np.uint64)
        .astype(np.int64)
    )
    order_pool = (
        np.random.default_rng(99999777)
        .integers(0, 2**32, size=35, dtype=np.uint64)
        .astype(np.int64)
    )
    trials = pd.read_csv(checked(deposit / "trials.csv", "cpc18 trials.csv"), low_memory=False)
    grid = trials[
        (trials["protocol"] == "stable")
        & trials["machine_id"].isin(["M00", "M01"])
        & (trials["experiment"] == "factorial_init_order")
    ]
    init_index = {int(seed): i for i, seed in enumerate(pool[:35])}
    order_index = {int(seed): j for j, seed in enumerate(order_pool)}
    rows = grid[grid["condition"].isin(NETWORKS)].copy()
    rows["init_index"] = rows["init_seed"].map(init_index)
    rows["order_index"] = rows["order_seed"].map(order_index)
    if rows[["init_index", "order_index"]].isna().any().any() or len(rows) != 4 * 35 * 35:
        msg = "factorial grids: unexpected seeds or size"
        raise SystemExit(msg)
    rows["model"] = rows["condition"]
    columns = ["model", "init_index", "order_index", "init_seed", "order_seed", "mse_x100"]
    result: pd.DataFrame = rows[columns].sort_values(
        ["model", "init_index", "order_index"], ignore_index=True
    )
    return result


def cpc18_perproblem(deposit: Path) -> pd.DataFrame:
    """Return the per-problem test errors of the first 50 seeds, for the six models of the CPC18 study.

    The networks come from the stable configuration and the two tree models from version 1.0 of
    the file, as in the verifier: the trees do not depend on the network configuration.
    """
    stable = pd.read_csv(
        checked(deposit / "perproblem_errors_stable.csv", "cpc18 perproblem_errors_stable.csv")
    )
    original = pd.read_csv(
        checked(deposit / "perproblem_errors.csv", "cpc18 perproblem_errors.csv")
    )
    original["model"] = original["model"].str.replace("BEAST-GB", "BEAST_GB")
    rows = pd.concat(
        [stable[stable["model"].isin(NETWORKS)], original[original["model"].isin(TREES)]]
    )
    sizes = rows.groupby("model").size()
    if sorted(sizes.index) != sorted(NETWORKS + TREES) or (sizes != 50 * 60).any():
        msg = f"per-problem errors: expected 50 x 60 values per model, got {sizes.to_dict()}"
        raise SystemExit(msg)
    rows = rows.rename(columns={"mean_sq_error_x100": "mse_x100"})
    result: pd.DataFrame = rows[["model", "seed", "problem_id", "mse_x100"]].sort_values(
        ["model", "seed", "problem_id"], ignore_index=True
    )
    return result


def gpu_runs(deposit: Path) -> pd.DataFrame:
    """Return the cross-GPU runs of the MNIST study: one row per cell, model and seed, with the hash of the final weights."""
    trials = pd.read_csv(checked(deposit / "gpu_trials.csv", "mnist gpu_trials.csv"))
    columns = ["cell", "model", "seed", "accuracy", "final_weights_sha256"]
    result: pd.DataFrame = trials[columns].sort_values(["model", "cell", "seed"], ignore_index=True)
    return result


def mnist_runs(deposit: Path) -> pd.DataFrame:
    """Return the test accuracy of the main runs of the six models of the MNIST misranking tables."""
    trials = pd.read_csv(checked(deposit / "mnist_trials.csv", "mnist mnist_trials.csv"))
    main = trials[(trials["experiment"] == "main") & trials["model"].isin(MNIST_MODELS)]
    counts = main.groupby("model").size()
    if sorted(counts.index) != sorted(MNIST_MODELS) or (counts != MNIST_RUNS_PER_MODEL).any():
        msg = f"expected {MNIST_RUNS_PER_MODEL} main runs per model, got {counts.to_dict()}"
        raise SystemExit(msg)
    result: pd.DataFrame = main[["trial_id", "model", "accuracy"]].sort_values(
        ["model", "trial_id"], ignore_index=True
    )
    return result


def mnist_ablation_runs(deposit: Path) -> pd.DataFrame:
    """Return the ablation of the MNIST study: the iterations trained in all nine conditions.

    As in the analysis of the MNIST study, an iteration counts only when its seed was trained with the
    three batch sizes and the three learning rates.
    """
    trials = pd.read_csv(checked(deposit / "mnist_trials.csv", "mnist mnist_trials.csv"))
    ablation = trials[trials["experiment"] == "ablation"]
    complete = ablation.groupby("iteration").filter(lambda rows: len(rows) == ABLATION_CELLS)
    if complete["iteration"].nunique() != ABLATION_ITERATIONS:
        msg = f"expected {ABLATION_ITERATIONS} complete iterations, got {complete['iteration'].nunique()}"
        raise SystemExit(msg)
    columns = ["iteration", "seed", "batch_size", "learning_rate", "accuracy"]
    result: pd.DataFrame = (
        complete[columns]
        .astype({"iteration": "int64", "seed": "int64"})
        .sort_values(["iteration", "batch_size", "learning_rate"], ignore_index=True)
    )
    return result


def mnist_curves(deposit: Path) -> list[dict[str, object]]:
    """Return the per-epoch test accuracy of the main MNIST runs that logged it, with their model.

    These are the runs of the sensitivity table of the MNIST study (selected against last epoch, and the
    patience emulated on the stored curves): 50 runs of seven models and 400 of one.
    """
    trials = pd.read_csv(checked(deposit / "mnist_trials.csv", "mnist mnist_trials.csv"))
    model = trials[trials["experiment"] == "main"].set_index("trial_id")["model"].to_dict()
    path = checked(deposit / "mnist_curves.jsonl.gz", "mnist mnist_curves.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    kept = [
        {
            "trial_id": r["trial_id"],
            "model": model[r["trial_id"]],
            "test_accuracy": r["test_accuracy"],
        }
        for r in records
        if r["trial_id"] in model
    ]
    return sorted(kept, key=lambda r: (str(r["model"]), int(str(r["trial_id"]))))


def write_jsonl_gz(records: list[dict[str, object]], path: Path) -> None:
    """Write JSON Lines compressed without a timestamp, so that two exports are byte-identical."""
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle,
    ):
        handle.write(text.encode("utf-8"))


def main() -> None:
    """Write the fixture files next to this script."""
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    cpc18 = cpc18_main_runs(Path(sys.argv[1]))
    yolo = yolo_runs(Path(sys.argv[2]))
    cpc18.to_csv(HERE / "cpc18_main_runs.csv", index=False, float_format="%.17g")
    yolo.to_csv(HERE / "yolov8_runs.csv", index=False, float_format="%.17g")
    ablation = cpc18_ablation_runs(Path(sys.argv[1]))
    ablation.to_csv(HERE / "cpc18_ablation_runs.csv", index=False, float_format="%.17g")
    factorial = cpc18_factorial_runs(Path(sys.argv[1]))
    factorial.to_csv(HERE / "cpc18_factorial_runs.csv", index=False, float_format="%.17g")
    perproblem = cpc18_perproblem(Path(sys.argv[1]))
    perproblem.to_csv(HERE / "cpc18_perproblem.csv", index=False, float_format="%.17g")
    gpu = gpu_runs(Path(sys.argv[2]))
    gpu.to_csv(HERE / "cross_gpu_runs.csv", index=False, float_format="%.17g")
    mnist = mnist_runs(Path(sys.argv[2]))
    mnist.to_csv(HERE / "mnist_main_runs.csv", index=False, float_format="%.17g")
    mnist_ablation = mnist_ablation_runs(Path(sys.argv[2]))
    mnist_ablation.to_csv(HERE / "mnist_ablation_runs.csv", index=False, float_format="%.17g")
    curves = mnist_curves(Path(sys.argv[2]))
    write_jsonl_gz(curves, HERE / "mnist_main_curves.jsonl.gz")
    print(
        f"cpc18: {len(cpc18)}; ablation: {len(ablation)}; yolo: {len(yolo)}; mnist: {len(mnist)} rows;"
        f" mnist curves: {len(curves)} runs"
    )


if __name__ == "__main__":
    main()

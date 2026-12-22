"""Worked examples: a variance-aware evaluation of the per-run results of two studies.

The examples replicate analyses of the two studies cited in the README from their per-run results,
so nothing is trained. They read the data extracts of tests/data, or the folder given in the
environment variable TETERA_DATA, and they run in under a minute. A table and a figure are written
to the working directory; the figure needs matplotlib.

Each "# %%" line starts a cell that editors with cell support can run on its own, in order. Cells
marked "hidden" prepare the data, write the table and the figure, or add a secondary check.
"""

# %% setup hidden
import os
from pathlib import Path

data = Path(os.environ.get("TETERA_DATA", Path(__file__).parents[1] / "tests" / "data"))

# %% load
import pandas as pd

import tetera as tt

acc = tt.Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
runs = tt.io.read_runs(data / "mnist_main_runs.csv",
    columns={"value": "accuracy", "condition": "model"})
groups = tt.io.groups(runs)
table = tt.report.summary_table(groups, acc)
print(tt.report.to_text(table, decimals=4))

# %% families
fits = tt.describe.family_check(groups["CNN_14L"], acc, rng=0).fits
for f in fits:
    print(f"{f.family:>18}: covers {f.coverage:.3f}, AIC {f.aic:.0f}")

# %% misranking
a, b = groups["CNN_5L"], groups["CNN_14L"]
cases = [(1, "best"), (5, "best"), (20, "best"), (5, "mean"),
    (5, "quantile"), (20, "quantile")]
draws = [("montecarlo", "normal"), ("montecarlo", "lognormal_to_bound"),
    ("bootstrap", "normal")]
for n, stat in cases:
    mc, tb, bs = (tt.ranking.misranking_probability(a, b, acc, n,
        statistic=stat, method=m, family=f, rng=1).p_switch
        for m, f in draws)
    print(f"{stat:>8} of {n:>2}: MC normal {mc:.3f}, "
          f"to bound {tb:.3f}, Bootstrap {bs:.3f}")

# %% figure hidden
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

colors = {"CNN_5L": "#0171ba", "CNN_14L": "#78b01c"}
fig, ax = plt.subplots(figsize=(6.0, 2.3))
bins = np.arange(0.99145, 0.99756, 0.0002)
grid = np.linspace(bins[0], bins[-1], 400)
for name, color in colors.items():
    v = groups[name]
    ax.hist(v, bins=bins, density=True, color=color, alpha=0.45, label=f"{name} runs")
    mu, sd = v.mean(), v.std(ddof=1)
    ax.plot(grid, stats.norm.pdf(grid, mu, sd), color=color, lw=1.4,
            label=f"{name} normal fit")
    p90 = tt.describe.fitted_quantile(v, 0.9).value
    ax.axvline(p90, color=color, ls="--", lw=1.2, label=f"{name} P90")
ax.set_xlabel("Test accuracy", fontsize=9)
ax.set_ylabel("Density", fontsize=9)
ax.tick_params(labelsize=8)
ax.grid(True, linestyle="--", linewidth=0.5)
ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.tight_layout()
fig.savefig("fig_mnist_runs.pdf")
plt.close(fig)

# %% detection
map50 = tt.Metric("mAP50", higher_is_better=True, bounds=(0.0, 1.0))
det = tt.io.groups(tt.io.read_runs(data / "yolov8_runs.csv",
    columns={"value": "mAP50", "condition": "group"}))
vt = det["LLVIP_VT_no_equalization"]
vths = det["LLVIP_VTHS_no_equalization"]
res = tt.compare.compare(vt, vths, map50)
est, (low, high) = res.summary.estimate, res.summary.ci
print(f"{res.label}: {est:.4f} [{low:.4f}, {high:.4f}]")
eq = tt.compare.equivalence(vt, vths, map50, margin=0.01)
print(f"margin 0.01: {eq.reading}, TOST p = {eq.p_tost:.3f}")

# %% paired
mse = tt.Metric("MSE x 100", higher_is_better=False, bounds=(0.0, None))
cpc = tt.io.read_runs(data / "cpc18_main_runs.csv",
    columns={"value": "mse_x100", "condition": "model"})
pair = tt.io.paired(cpc, conditions=["BourginMLP", "ContextDepNet"])
x, y = pair["BourginMLP"], pair["ContextDepNet"]
res = tt.compare.compare(x, y, mse, paired=True)
hl = tt.compare.hodges_lehmann(x - y)
wins = tt.compare.seed_wins(x, y, mse)
print(f"{res.label}, favors {res.favored}, d = {res.effect_size:.2f}")
print(f"mean difference {res.summary.estimate:.3f}")
low, high = hl.ci
print(f"Hodges-Lehmann {hl.estimate:.3f} [{low:.3f}, {high:.3f}]")
print(f"ContextDepNet better on {wins.wins_b} of {wins.n_seeds} seeds")

# %% table hidden
from pathlib import Path

summary = tt.report.summary_table(tt.io.groups(cpc), mse,
    family="lognormal")
tex = tt.report.to_latex(summary, decimals={"check": 1},
    percent=["check"])
Path("cpc18_summary.tex").write_text(tex)

# %% planning
sd = float(groups["CNN_14L"].std(ddof=1))
mdd = tt.planning.min_detectable_difference(sd, 5, method="t")
need = tt.planning.n_runs_for_difference(sd, 0.0005, method="t")
print(f"5 runs resolve {mdd:.5f}; 0.0005 needs {need.n_runs} runs")
p90 = lambda v: tt.describe.fitted_quantile(v, 0.9).value
study = tt.planning.subsample_study(groups["CNN_14L"], p90,
    [5, 10, 20, 50], rng=0)
for r in study.rows:
    print(f"{r.n_runs:>3} runs: SD {r.sd:.5f}, bias {r.bias:+.5f}")

# %% ablation
grid = pd.read_csv(data / "cpc18_ablation_runs.csv")
grid = grid[grid.experiment == "ablation_bourginmlp"]
anova = tt.ablation.two_way_anova(grid.mse_x100, grid.factor.tolist(),
    grid.lr.tolist(), names=("bs", "lr"))
for t in anova.terms[:3]:
    print(f"{t.name:<5} F = {t.f:5.1f}, p = {t.p_value:.3f}, "
          f"partial eta2 = {t.partial_eta2:.3f}")
cells = {key: rows.mse_x100.to_numpy()
         for key, rows in grid.groupby(["factor", "lr"])}
for n in (1, 5):
    risk = tt.ablation.sequential_ablation_risk(cells, mse, n,
        family="lognormal", names=("bs", "lr"), rng=0)
    if n == 1:
        print("target:", risk.target)
        print("starts:", ", ".join(risk.reach))
    reach = ", ".join(f"{p:.2f}" for p in risk.reach.values())
    print(f"runs per cell = {n}: reach {reach}")

# %% components
fac = pd.read_csv(data / "cpc18_factorial_runs.csv")
grid = fac[fac.model == "BourginMLP"].pivot(
    index="init_index", columns="order_index", values="mse_x100")
c = tt.components.seed_factorial(grid, rng=0).components
print(f"initialization {c.row_share:.2f}, order {c.column_share:.2f}, "
      f"interaction {c.interaction_share:.2f}")
item = pd.read_csv(data / "cpc18_perproblem.csv")
per_item = item[item.model == "BourginMLP"].pivot(
    index="seed", columns="problem_id", values="mse_x100")
bourgin = tt.io.groups(cpc)["BourginMLP"]
st = tt.components.seed_vs_test(bourgin, per_item)
print(f"seed {st.sigma_seed:.3f}, test {st.sigma_test:.3f}, "
      f"larger: {st.dominant}")

# %% items
import numpy as np

context = item[item.model == "ContextDepNet"].pivot(
    index="seed", columns="problem_id", values="mse_x100")
resamples = tt.components.block_resamples(np.zeros(60), 1, rng=0)

def on_items(errors):
    """Return the error of each run on each resample of the problems."""
    return np.stack([run[resamples].mean(axis=1)
        for run in errors.to_numpy()], axis=1)

both = tt.components.runs_items_ci(per_item.mean(axis=1),
    on_items(per_item), reference=context.mean(axis=1),
    reference_resampled=on_items(context))
lo, hi = both.summary.ci
print(f"difference {both.summary.estimate:.3f} [{lo:.3f}, {hi:.3f}]")
print(f"se runs {both.se_runs:.3f}, se items {both.se_items:.3f}")

# %% machines
gpu = pd.read_csv(data / "cross_gpu_runs.csv")
cnn = gpu[gpu.model == "CNN_14L"]
wide = cnn.pivot(index="seed", columns="cell",
    values="accuracy").dropna()
res = tt.reproducibility.compare_machines(
    {cell: wide[cell].to_numpy() for cell in wide}, acc, rng=0)
print(f"{wide.shape[1]} cells, {res.n_seeds} seeds, "
      f"seed SD {res.seed_sd:.5f}")
for stat, p in res.transfer_p.items():
    print(f"{stat:>6}: range {res.ranges[stat]:.5f}, p = {p:.3f}")
print(f"median Spearman {res.spearman_median:.2f}, "
      f"upper half kept {res.upper_half_agreement:.2f}")

# %% identity hidden
sha = cnn.pivot(index="seed", columns="cell",
    values="final_weights_sha256")
same = tt.reproducibility.bit_identity(
    {cell: sha[cell].to_dict() for cell in sha})
print("most identical weights in a pair of cells:",
      max(n for n, _ in same.pairs.values()))

# %% curves
curves = tt.epochs.read_curves(data / "mnist_main_curves.jsonl.gz",
    run_id="trial_id").rename(columns={"model": "condition"})
gap = tt.epochs.selection_gap(curves, "test_accuracy", acc)
table = 100 * gap[["mean_selected", "mean_last", "mean_gap"]]
table.columns = ["selected", "last", "gap"]
table.insert(0, "runs", gap["n_runs"])
print(tt.report.to_text(table, decimals=2))
after = gap["mean_epochs_after"].unique()
print("epochs from the selected to the last:", after)

# %% checks
import textwrap

yolo = pd.read_csv(data / "yolov8_runs.csv")
report = tt.checks.run_checks(metric=map50, groups=det,
    seeds=yolo.seed.tolist(), seed_groups=yolo.group.tolist(), rng=0)
for f in report.findings:
    print(textwrap.fill(f"{f.level}: {f.message}", 66))
print("passed:", ", ".join(report.passed))
for f in tt.checks.check_selection({"selection_data": "test"}):
    print(textwrap.fill(f"{f.level}: {f.message}", 66))

# Changelog

All notable changes to this project are documented in this file. The format follows the spirit of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/): an `[Unreleased]` section plus
versioned, dated entries in reverse-chronological order (SemVer), with changes listed as
flat bullets prefixed by type (`Bugfix:`, `Feature:`, …) rather than grouped into
Added/Changed/Fixed sections. Each release links to its git tag.

Entries should be compact: one bullet per topic, saying what changed and, briefly,
why. The detail of each function is in its docstring.

Note: the version of the code is the one in [src/tetera/__init__.py](src/tetera/__init__.py).
[CITATION.cff](CITATION.cff) states the latest tagged version; between two tags the code carries the
next one with a `.dev0` suffix, so only the tagged commit reports a tagged version.

Versioning note: minor releases mark visible feature jumps; patch releases cover bugfixes and
maintenance updates, including docs polish that does not change behavior. Pre-releases are written
as Python packaging requires (`0.1.0a1` for the first alpha of 0.1.0).

## [Unreleased]

- Docs: acknowledgments in the README, with the projects that fund the work (PID2023-149575OB-I00 and CIPROM/2024/8), the research group where it is developed, and a strip with the project periods and logos, as the funders ask for in the dissemination of results.
- Docs: the affiliations in the citation metadata are in Spanish, as both universities ask for in publications.
- Docs: links to PyPI and to the DOI of the library in the README, and the DOI in the citation metadata.
- Docs: the worked example also gives one interval over new runs and new test items (`components.runs_items_ci`), for the difference between two CPC18 networks, so that the example shows what an interval of the runs alone leaves out.
- Docs: the two studies are cited by their arXiv preprints (arXiv:2612.38964 and arXiv:2612.38976) in the README, the notes of the test data, the docstrings, the citation metadata, and `.zenodo.json`; the README no longer says that their data deposits are still to be published.

## [0.1.0](https://github.com/enheragu/tetera-py/releases/tag/v0.1.0) - 2026-12-08

First public release, on PyPI and archived in Zenodo.

- Feature: intervals that cover both new runs and new test items (`components.runs_items_ci`), also for statistics that are not a mean over items, such as the mAP or the F1. An interval of the runs alone, or of the items alone, is too narrow for a claim about both.
- Feature: test items that come in sequences, such as the frames of a video, are resampled in blocks (`components.block_resamples`), because drawn one by one they understate the sampling error.
- Feature: how large a test set has to be for the order of two conditions to hold (`planning.item_subset_misranking`).
- Feature: agreement between rankings, as rank correlations of many orders at once and between two halves of the runs (`ranking`).
- Feature: the risk of misranking can be read against the order of a fitted quantile, such as a table of P90s, and its uncertainty is computed several times faster.
- Feature: fitted quantiles of many sets of runs at once, and the share of runs expected beyond a fitted quantile, which with few runs is not the nominal one: a P90 fitted to 5 runs leaves 8.7 % of them above it, not 10 % (`describe`).
- Bugfix: the automated check of the distribution family takes that expected share as its reference; against the nominal one, it was biased with few runs.
- API: the module of per-epoch training curves is now `epochs`. Its old name, `logs`, read as the logging of the library.
- Docs: a worked example of a complete evaluation, on the per-run results of the two studies, and clearer findings in the automated checks.

## [0.1.0a1](https://github.com/enheragu/tetera-py/releases/tag/v0.1.0a1) - 2026-11-17

First version of the library, which brings together in one package the variance-aware evaluation
methods of the two studies cited in the README. It is tagged as an alpha so that the studies that
adopt the library can state the exact code they compute with; the API may still change before 0.1.0.

- Feature: `Metric`, the specification every analysis takes. Its orientation and bounds are always explicit, never inferred from its name, so an error and an accuracy go through the same code.
- Feature: `describe` and `families`: the summary of the runs of a condition (mean, SD, best run and a fitted quantile such as the P90, with its coverage check), its intervals, and distribution families grouped by shape, to explore which suit the runs or confirm one stated beforehand, and to tell whether N runs can settle the family.
- Feature: `compare`: whether an improvement is separated from the seed noise (Welch, Student or paired t tests), equivalence within a margin (TOST), Hodges-Lehmann, sign-flip tests, and contrasts over evaluation units with nested seeds.
- Feature: `ranking`: how often conditions trained N times come out in the wrong order, by Monte Carlo, Bootstrap or exact forms, with its uncertainty, and the rank changes that a single-run study would publish.
- Feature: `planning`: the runs needed for a difference, minimum detectable effects and power, the runs to reach a target, the expected best of N runs, and the sampling error of any statistic with N runs.
- Feature: `ablation`: two-way ANOVA with classical, partial and generalized eta squared and, for two-level factors, each effect with its interval; one-way ANOVA (Welch's by default), Tukey and Games-Howell comparisons, ICC(3,1), corrections for multiple comparisons, and the risk of a one-pass sequential ablation.
- Feature: `components` and `reproducibility`: the variance of initialization, data order and test items, and the comparison of the same seeds across machines.
- Feature: `seeding`: independent random streams from one master seed, reproducible seed pools, and the detection of repeated seeds.
- Feature: `logs`: readers of per-epoch curves from Keras, PyTorch Lightning, Hugging Face, Ultralytics, TensorBoard, MLflow and Weights & Biases, and an explicit rule for the epoch each run is read at.
- Feature: `checks`, `report`, `io` and `environment`: automated checks of the reporting checklist of the two studies, reporting tables in text, Markdown, LaTeX and CSV, readers of tables of runs, and a record of the software and hardware.
- Feature: a log of what each analysis does, through the standard `logging` and silent until asked for (`logging.getLogger("tetera").setLevel(logging.INFO)`): what is computed, with which method and sizes, and what explains the result, such as the runs left out or the ties broken; the detail of the simulations at the debug level.
- Feature: something to drink while the runs train; on a terminal, a steaming cup counts down.
- Tests: regression tests that reproduce the published tables of the two studies from extracts of their data deposits, cross-checks against SciPy, statsmodels, pingouin, R and closed forms, and property-based tests.
- Docs: README, coding standards, `CITATION.cff`, `.zenodo.json`, and the logo with its lockups, banner and icons.

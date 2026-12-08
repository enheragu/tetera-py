# Changelog

All notable changes to this project are documented in this file. The format follows the spirit of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/): an `[Unreleased]` section plus
versioned, dated entries in reverse-chronological order (SemVer), with changes listed as
flat bullets prefixed by type (`Bugfix:`, `Feature:`, …) rather than grouped into
Added/Changed/Fixed sections. Each release links to its git tag.

Note: the version of the code is the one in [src/tetera/__init__.py](src/tetera/__init__.py).
[CITATION.cff](CITATION.cff) states the latest tagged version; between two tags the code carries the
next one with a `.dev0` suffix, so only the tagged commit reports a tagged version.

Versioning note: minor releases mark visible feature jumps; patch releases cover bugfixes and
maintenance updates, including docs polish that does not change behavior. Pre-releases are written
as Python packaging requires (`0.1.0a1` for the first alpha of 0.1.0).

## [Unreleased]

- Feature: `components.runs_items_ci` gives one interval of the mean of some runs, or of the difference between two conditions, that covers both new runs and new test items, after the multireader multicase analysis of Obuchowski and Rockette. It takes the statistic of each run on resamples of the items, so it also serves those that are not a mean over items, such as the mAP or the F1. An interval of the items alone, or of the runs alone, is too narrow for a claim about both.
- Feature: `describe.fitted_quantiles` fits the quantile of each row of a matrix of runs, for the many sets of a resampling study or the points of a curve measured in every run, such as the P90 of the precision at each recall. `fitted_quantile` takes one set, so each analysis had to write the formula again for its resamples.
- Docs: the README, the references of `describe` and `ranking`, and the note on the test data cite study 08 by its current title and authors.
- Feature: `components.block_resamples` draws Bootstrap resamples of test items that come in sequences, such as the frames of a video, by moving blocks within each group, and `components.block_length` proposes a block length from the autocorrelation of the items, a stated convention to be checked with half and twice the length. Items drawn one by one understate the sampling error when consecutive items are alike.
- Feature: `components.item_sampling_error` and `compare.paired_items` take item resamples given by the caller, such as those blocks; `paired_items` then reports the percentile interval of its statistic (`ci`, `level`), to be read instead of its sign-flip test when the items are not independent.
- Feature: `planning.item_subset_misranking` estimates how often a smaller test set, drawn in proportion to the groups of the items, orders two conditions the other way from the full test set: how large a test set has to be for its order to hold.
- Feature: `ranking.rank_correlations` computes Kendall's tau-b or Spearman's correlation row by row, for the many orders of a resampling study at once, and `ranking.split_half_agreement` measures how well two disjoint halves of the runs agree on the order of the conditions or on the scores of the test items.
- Feature: the misranking functions take `reference="quantile"`, which orders the conditions by the quantile of `family` fitted to all their runs, at level `q`: the order of a table of P90s, for example, while the simulated conditions are summarized by single runs. `misranking_exact` and `misranking_uncertainty` take `q` for it.
- Performance: `misranking_uncertainty` computes the exact probability of all its outer resamples at once instead of one pair at a time, about eight times faster with five runs per condition; the resamples, and so the results for a seed, do not change. The best of several runs drawn from two fitted families still needs a numerical integral per resample.
- Feature: `describe.expected_coverage` gives the share of runs expected at a fitted quantile or better for the runs of a condition, counted on the runs it was fitted to or leaving each run out, in closed form for the four families fitted as a normal. With few runs it is not the nominal share: a P90 fitted to 5 runs covers 8.7 % of them, and 16.7 % of runs left out, instead of 10 %. `FamilyFit` reports it next to each coverage, as `expected_coverage` and `expected_coverage_loo`.
- Bugfix: `checks.check_family` compares the coverage with the share expected for the runs of each condition instead of the nominal one, which with few runs leaned the warning towards a coverage too low; the docstring of `FamilyFit.coverage` no longer says that it should be close to the nominal share.
- Feature: `FamilyReport.skewness_log` gives the skewness on the logarithm of the runs, the scale on which a lognormal is normal, which needed a second `family_check` on the logarithms.
- Docs: worked examples in `examples/` replicate analyses of the two studies from their per-run results, from the summary of a condition to the automated checks. A test runs them on the data extracts, so that they keep working as the API changes.
- API: the module `tetera.logs` is now `tetera.epochs`, with the same functions. Its old name read as the logging of the library, while the module reads per-epoch training curves and fixes the epoch at which each run is reported. The extra `logs`, which installs the readers of the training logs of other tools, keeps its name.
- Bugfix: the findings of `checks` agree in number with their counts, as in "1 run repeats a seed of its condition", "1 condition does not keep its first runs" and "its order" for a single pair; a single case read "1 runs repeat" or "1 conditions do not keep".
- Docs: clearer wording in several findings of `checks`. The selection error suggests also reporting the results without that selection; the family findings speak of conditions and of the sampling error, as the rest of the package does; runs that are all identical are no longer called deterministic; and the advice on the number of runs and on seeding the data loader reads in one pass.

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

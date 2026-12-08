# Coding standards

The library follows two layers of rules:

- **A. Public standards** for scientific Python libraries. Each one has a tool or a written checklist that audits it.
- **B. Project rules** specific to variance-aware analysis.

When the two conflict, layer A wins unless a rule in B states why it departs.

The audit commands are in section C. A change is ready when all of them pass.

## A. Public standards

| Area | Standard | How it is audited |
|---|---|---|
| Code style, import order | [PEP 8](https://peps.python.org/pep-0008/) | `ruff format --check`, `ruff check` (rule sets in `pyproject.toml`) |
| Docstrings | [PEP 257](https://peps.python.org/pep-0257/) and the [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html) format | `ruff check` (`D` rules, numpy convention) |
| Type hints | [PEP 484](https://peps.python.org/pep-0484/), [PEP 561](https://peps.python.org/pep-0561/) (`py.typed`) | `mypy` in strict mode |
| Packaging | [Python Packaging User Guide](https://packaging.python.org/) (PyPA): `pyproject.toml` metadata (PEP 621), license expression (PEP 639), `src` layout | `python -m build`, `twine check dist/*` |
| Repository layout and configuration | [Scientific Python Library Development Guide](https://learn.scientific-python.org/development/) | `sp-repo-review .` |
| Random number generation | [SPEC 7](https://scientific-python.org/specs/spec-0007/): one `rng` keyword, normalized with `numpy.random.default_rng` | review and tests |
| Supported Python and dependency versions | [SPEC 0](https://scientific-python.org/specs/spec-0000/) | `requires-python`, test matrix |
| Logging | [Python logging HOWTO](https://docs.python.org/3/howto/logging.html#configuring-logging-for-a-library), "Configuring Logging for a Library" | review and test (`NullHandler`) |
| Versions and change log | [Semantic Versioning](https://semver.org/), with pre-releases spelled as the Python [version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/) require (`0.1.0a1`); [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), written as flat bullets prefixed by type | review, `tests/test_package.py` |
| Before release 1.0 and before a software paper | [pyOpenSci](https://www.pyopensci.org/software-peer-review/) peer-review checklist; author guide of the target journal | manual |

## B. Project rules

1. **Functional core.** Statistical modules are pure functions on arrays:
   - no file access, no printing, no plotting and no global state;
   - reading files lives in `io`, and report formatting in `report`;
   - table-level functions are thin adapters over the array functions.
2. **One calculation, one place.**
   - Each statistic is implemented once.
   - Code ported from the experiment repositories replaces the old version. It is never wrapped to keep both alive.
   - If a tested function already exists, it is reused.
3. **Explicit metric orientation and bounds.**
   - Every function that ranks or compares takes `higher_is_better`.
   - Every function that chooses a distribution family takes the metric `bounds`.
   - Neither is ever inferred from a column name.
4. **Randomness.**
   - Functions that draw random numbers take `rng` (SPEC 7).
   - The library never touches global state (`numpy.random.seed`, `random.seed`, framework seeds), and no function has a default seed: without `rng` each call draws new numbers.
   - A function that makes several simulations takes one generator for all of them, so that they do not share their numbers.
   - Independent streams, such as initialization and data order, are derived with `numpy.random.SeedSequence.spawn`.
   - Monte Carlo and Bootstrap results record their number of resamples.
5. **Results as data.**
   - Results with more than one value are frozen dataclasses, not bare tuples.
   - Each has a `to_dict()` method that returns plain, JSON- and YAML-serializable types, also when the arguments were NumPy scalars.
6. **Fail fast.**
   - Inputs are validated on entry. Invalid input raises `ValueError` or `TypeError` with a message that names the argument.
   - Valid but risky situations, such as very few runs or a poor family fit, emit the library's own warning classes, defined in `exceptions.py`.
   - There are no silent default values.
7. **Defaults.**
   - Named constants, such as the 0.9 quantile, numbers of resamples and thresholds, live in `defaults.py`.
   - Functions expose them as keyword arguments.
   - There is no global mutable configuration and no re-export of constants.
8. **Logging.**
   - A module that logs uses `logger = logging.getLogger(__name__)`, and the package installs a `NullHandler`. A module that logs nothing declares no logger.
   - `INFO` says what a call computes and what explains its result: sizes, the method chosen, what was left out, ties broken, values clipped. `DEBUG` holds the detail: the blocks of a simulation, the steps of a search. Nothing is logged inside a loop over resamples.
   - Log calls format lazily (`logger.info("%d runs", n)`), in lower case and without a final period.
   - The library never configures handlers, and its analyses never print or use colors. The one exception is the tea timer (`_teatime`), which exists to write to the terminal and takes no part in the analyses.
   - Advice for the user goes through warnings or the report, not the log. A warning is for something in the call at hand that the user can act on, such as a simulated value that its draws do not settle; it is not emitted on every ordinary call.
   - The console helpers of the experiment repositories (colored output, table printing) are not ported.
9. **Names.**
   - Code uses `snake_case`, and classes use `CapWords`.
   - Statistical names follow the literature (`p90`, `misranking_probability`, `icc_3_1`).
   - The documentation and the papers use the same names.
   - Result labels use the vocabulary of the papers. A difference that the data do not resolve is *not separated* or *unresolved*. It is called *equivalent* only when an equivalence test supports it (Shadish, Cook and Campbell 2002, p. 44).
   - One execution of the training pipeline is a *run*, and the set of runs of one condition is a *replication*. Arguments and fields follow it (`n_runs`, `run_id`); *trial* appears only when citing the CPC18 study, which uses that word.
10. **Size.**
    - One module per topic, split when it stops having a single topic.
    - Functions do one thing.
    - The aim is a middle ground between huge files and many tiny ones.
11. **No legacy, no dead code.** Unused code is removed. When an interface changes, every reference to the old one goes with it.
12. **Tests.**
    - Every public function has unit tests with known answers (synthetic data, closed forms).
    - Every ported function has regression tests that reproduce values already verified in published or deposited work.
    - Every bug fix comes with a test.
    - Warnings are errors in the test run.
13. **Dependencies.**
    - Required: NumPy, SciPy and pandas.
    - Anything else goes in an optional extra.
    - Deep learning frameworks are never imported at module level. Recording the environment detects them at run time.
14. **One function per question, `method=` for how it is answered.**
    - When the same question can be answered analytically or by simulation, with the same kind of result, the choice is a `method=` argument (`"analytical"`, `"montecarlo"`, `"bootstrap"`, `"subsample"`), as in SciPy, NumPy and pandas. The result records which method was used.
    - No aliases such as `*_analytical()` that duplicate a function.
    - A separate function only when the alternative takes different arguments or covers fewer cases, as `ranking.misranking_exact`, which has no random generator and exists only for some combinations.
15. **References in docstrings.** Each public function states its assumptions. The classical references and the manuscript sections are listed once, in the docstring of their module, and the functions that implement them cite them from there.

## C. Audit commands

Run from the repository root, in an environment with the package and the `dev` dependency group installed (`pip install -e . --group dev`, pip 25.1 or later):

```bash
ruff format --check .
ruff check .
mypy
pytest
python -m build && twine check dist/*
sp-repo-review .
```

`nox` runs the first five in isolated environments (sessions `lint`, `tests` and `build`). `sp-repo-review` runs separately, because it reads the repository itself. `pre-commit install` adds the style checks to every commit.

Some `sp-repo-review` checks are expected to fail until the continuous-integration workflows and pre-commit.ci are set up.

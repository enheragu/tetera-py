<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/enheragu/tetera-py/main/docs/_static/tetera-banner-dark.png" />
    <img
      src="https://raw.githubusercontent.com/enheragu/tetera-py/main/docs/_static/tetera-banner.png"
      alt="tetera, variance-aware evaluation of machine learning models. The logo: a teapot full of mixed blue and yellow runs pours them out, and they fall sorted onto two normal curves."
      width="80%"
    />
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/tetera/"><img src="https://img.shields.io/pypi/v/tetera?color=0171ba" alt="Latest version on PyPI" /></a>
  <a href="https://doi.org/10.5281/zenodo.24971686"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24971686.svg" alt="DOI 10.5281/zenodo.24971686" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-0171ba" alt="Python 3.10 or later" /></a>
  <a href="https://github.com/enheragu/tetera-py/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-f6ae2d" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>T</b>oolkit for <b>E</b>valuating <b>T</b>raining <b>E</b>ffects, <b>R</b>andomness and <b>A</b>blations<br />
  <sub><em>“Brew several cups before you judge the tea”</em></sub>
</p>

With the same leaves and the same recipe, every cup of tea comes out a little different. Training a model works the same way: each run, with its own seed, is one sample from a distribution of possible outcomes, shaped by the initialization, the data order and the rest of the training randomness. A single cup says little about the tea, and a single run says little about the model. tetera describes those distributions, compares models through them, and helps plan how many runs an experiment needs.

**Status: 0.1.0, first public release.** Every module is implemented and tested. The API may still change
before 1.0.0, and every change is listed in the [changelog](https://github.com/enheragu/tetera-py/blob/main/CHANGELOG.md).

## 📄 Studies and data

The library implements, as one reusable toolkit, the methods of two studies. The code cites them as the MNIST study,
which also covers YOLOv8 detectors, and the CPC18 study:

> **The MNIST study.** Heredia-Aguado, E., Rujano, A., Ballesta, M., Valiente, D., & Gil, A. *The Impact of Performance
> Variability on Neural Network Evaluation and its Implications for Model Design*. Preprint,
> arXiv:2612.38964,
> [doi.org/10.48550/arXiv.2612.38964](https://doi.org/10.48550/arXiv.2612.38964).

> **The CPC18 study.** Heredia-Aguado, E., Rujano, A., Valiente, D., Gil, A., & Payá, L. *Training Variability as a
> Threat to Conclusion Validity: A Variance-Aware Evaluation Methodology Illustrated on the CPC18 Choice
> Prediction Benchmark*. Preprint, arXiv:2612.38976,
> [doi.org/10.48550/arXiv.2612.38976](https://doi.org/10.48550/arXiv.2612.38976).

- **Code of the studies:** [mnist-learning-playground](https://github.com/enheragu/mnist-learning-playground)
  ([doi.org/10.5281/zenodo.24003004](https://doi.org/10.5281/zenodo.24003004)) and
  [cpc18-learning-playground](https://github.com/enheragu/cpc18-learning-playground)
  ([doi.org/10.5281/zenodo.24013058](https://doi.org/10.5281/zenodo.24013058)).
- **Data deposits:** the results of every run of the two studies are archived in Zenodo at
  [doi.org/10.5281/zenodo.23977922](https://doi.org/10.5281/zenodo.23977922) and
  [doi.org/10.5281/zenodo.23978015](https://doi.org/10.5281/zenodo.23978015),
  under the CC BY 4.0 license.
- **Regression tests:** small extracts of both deposits, in [tests/data](https://github.com/enheragu/tetera-py/blob/main/tests/data/README.md), let the tests
  reproduce the published tables of the two studies. The cross-checks give the same values as independent
  implementations in SciPy, statsmodels, pingouin and R.

## 🧰 Modules

| Over a cup of tea | In practice | Module |
|---|---|---|
| What does this tea taste like, cup to cup? | How do I summarize a set of runs, which distribution family fits them, and can this many runs tell? | `describe` |
| Is it one kind of tea or another? | Which distribution families suit the runs and the bounds of the metric: normal, skewed upward, or skewed toward the bound | `families` |
| How many cups do I need to taste? | How many runs do I need, how precise is an estimate with N runs, and how large a test set does an order need? | `planning` |
| Is this tea really better, or was it one good cup? | Is an improvement real or seed noise? Are two conditions equivalent? | `compare` |
| Which tea is best, and how sure am I? | Which condition is best, and how sure is that? | `ranking` |
| Does changing the recipe really help? | Does an ablation conclusion hold, and which of several conditions differ? | `ablation` |
| Is it the leaves, the water or the cup? | Where does the variance come from, and how sure is a result for new runs and new test items? | `components` |
| Does it taste the same in another kitchen? | Does the result carry over to another machine? | `reproducibility` |
| Write the recipe down | Independent streams, seed pools and repeated seeds | `seeding` |
| The tasting sheet | Automated checks of the reporting checklist, and tables in text, Markdown, LaTeX and CSV | `checks`, `report` |
| Which cup was tasted, and when? | At which epoch is each run reported, and how much does choosing it on the test set inflate the result? Reading per-epoch curves from the training logs of Keras, PyTorch Lightning, Hugging Face, Ultralytics, TensorBoard, MLflow and Weights & Biases | `epochs` |
| | Reading tables of runs, and recording the environment | `io`, `environment` |

## 🚀 Installation

```
pip install tetera            # NumPy, SciPy and pandas only
pip install "tetera[logs]"    # also the readers of TensorBoard, MLflow, W&B and Ultralytics args.yaml
```

The extras `yaml`, `tensorboard`, `mlflow` and `wandb` can also be installed one by one. The readers of Keras, PyTorch Lightning and Hugging Face logs need no extra.

## ▶️ Usage

Ten runs of two models, each run with its own seed:

```python
import numpy as np
import tetera as tt

accuracy = tt.Metric("accuracy", higher_is_better=True, bounds=(0.0, 1.0))
rng = np.random.default_rng(0)
a = rng.normal(0.912, 0.004, 10)  # ten runs of model A, one per seed
b = rng.normal(0.915, 0.004, 10)  # ten runs of model B

summary = tt.describe.summarize(b, accuracy)
print(f"B: mean {summary.mean:.4f}, SD {summary.sd:.4f}, P90 {summary.quantile.value:.4f}")
# B: mean 0.9132, SD 0.0037, P90 0.9179

result = tt.compare.compare(a, b, accuracy)
print(result.label)  # not_separated: ten runs do not tell the two models apart

risk = tt.ranking.misranking_probability(a, b, accuracy, 1, rng=0)
print(f"one run each: the order is wrong {risk.p_switch:.0%} of the time")  # 43%

need = tt.planning.n_runs_for_difference(summary.sd, 0.002)
print(f"runs per model to resolve 0.002: {need.n_runs}")  # 53
```

[examples/](https://github.com/enheragu/tetera-py/tree/main/examples) works through a complete variance-aware evaluation on the per-run results of the two
studies above: summaries and families, the risk of misranking, comparisons, planning, ablations, sources of the
variance, transfer between machines, the epoch each run is read at, and the automated checks.

## 📚 Extra documentation

- [docs/CODING_STANDARDS.md](https://github.com/enheragu/tetera-py/blob/main/docs/CODING_STANDARDS.md): the public standards the code follows and the commands
  that audit it.
- [tests/data/README.md](https://github.com/enheragu/tetera-py/blob/main/tests/data/README.md): the extracts of the data deposits that the regression tests read,
  and how they are built.
- [docs/_static/README.md](https://github.com/enheragu/tetera-py/blob/main/docs/_static/README.md): the logo and its versions, colours and typefaces.
- [CHANGELOG.md](https://github.com/enheragu/tetera-py/blob/main/CHANGELOG.md): history of the project, version by version.

## 📝 How to cite

If you use the library, please cite it: the metadata are in [`CITATION.cff`](https://github.com/enheragu/tetera-py/blob/main/CITATION.cff), and GitHub's *Cite this
repository* button exports them as APA or BibTeX. The DOI [10.5281/zenodo.24971686](https://doi.org/10.5281/zenodo.24971686) always resolves to the
latest release; each release also has its own DOI (v0.1.0: [10.5281/zenodo.24971687](https://doi.org/10.5281/zenodo.24971687)), which is the one to
cite when reporting results obtained with that version. Please also cite the studies above.

## 🤝 Acknowledgments

This work is part of the project PID2023-149575OB-I00, funded by MICIU/AEI/10.13039/501100011033 and by FEDER,
UE. It is also part of the project CIPROM/2024/8, funded by Generalitat Valenciana, Conselleria de Educación,
Cultura, Universidades y Empleo (program PROMETEO 2025). It is developed at the Automation, Robotics and Computer
Vision research group (ARVC) of the Instituto de Investigación en Ingeniería de Elche (I3E), Universidad Miguel
Hernández.

<p align="center">
  <img src="https://raw.githubusercontent.com/enheragu/tetera-py/main/docs/_static/funding.png"
       alt="Funding: project PID2023-149575OB-I00 (MICIU/AEI and FEDER, UE, 2024-2027) and project CIPROM/2024/8 (Generalitat Valenciana, PROMETEO 2025, 2025-2029). Developed at the ARVC group of the I3E, Universidad Miguel Hernández."
       width="100%" />
</p>

## ⚖️ License

The code in this repository is released under the [MIT License](https://github.com/enheragu/tetera-py/blob/main/LICENSE). The extracts in `tests/data` keep the
CC BY 4.0 license of their deposits.

## 🐛 Bug reports & Contact

If you find a bug or have a question, please
[open an issue](https://github.com/enheragu/tetera-py/issues) or contact the maintainer via
[email](mailto:e.heredia@umh.es).

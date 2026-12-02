<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/tetera-banner-dark.png" />
    <img
      src="docs/_static/tetera-banner.png"
      alt="tetera, variance-aware evaluation of machine learning models. The logo: a teapot full of mixed blue and yellow runs pours them out, and they fall sorted onto two normal curves."
      width="80%"
    />
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-0171ba" alt="Python 3.10 or later" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-f6ae2d" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>T</b>oolkit for <b>E</b>valuating <b>T</b>raining <b>E</b>ffects, <b>R</b>andomness and <b>A</b>blations<br />
  <sub><em>“Brew several cups before you judge the tea”</em></sub>
</p>

With the same leaves and the same recipe, every cup of tea comes out a little different. Training a model works the same way: each run, with its own seed, is one sample from a distribution of possible outcomes, shaped by the initialization, the data order and the rest of the training randomness. A single cup says little about the tea, and a single run says little about the model. tetera describes those distributions, compares models through them, and helps plan how many runs an experiment needs.

**Status: alpha (0.1.0a1).** Every module is implemented and tested, and the API may still change
before 0.1.0; the documentation site, the worked examples and the first release on PyPI are still
to come.

## 📄 Studies and data

The library implements, as one reusable toolkit, the methods of two studies, cited in the code as studies 06 and 08:

> **Study 06.** Heredia-Aguado, E., Rujano, A., Ballesta, M., Valiente, D., & Gil, A. *The Impact of Performance
> Variability on Neural Network Evaluation and its Implications for Model Design*. Manuscript
> submitted for publication.

> **Study 08.** Heredia-Aguado, E., Rujano, A., Valiente, D., Gil, A., & Payá, L. *Training Variability as a
> Threat to Conclusion Validity: A Variance-Aware Evaluation Methodology Illustrated on the CPC18 Choice
> Prediction Benchmark*. Manuscript submitted for publication.

- **Code of the studies:** [mnist-learning-playground](https://github.com/enheragu/mnist-learning-playground)
  ([doi.org/10.5281/zenodo.24003004](https://doi.org/10.5281/zenodo.24003004)) and
  [cpc18-learning-playground](https://github.com/enheragu/cpc18-learning-playground)
  ([doi.org/10.5281/zenodo.24013058](https://doi.org/10.5281/zenodo.24013058)).
- **Data deposits:** the results of every run of the two studies are archived in Zenodo at
  [doi.org/10.5281/zenodo.23977922](https://doi.org/10.5281/zenodo.23977922) and
  [doi.org/10.5281/zenodo.23978015](https://doi.org/10.5281/zenodo.23978015), public once the articles are
  published, under the CC BY 4.0 license.
- **Regression tests:** small extracts of both deposits, in [tests/data](tests/data/README.md), let the tests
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
| Is it the leaves, the water or the cup? | Where does the variance come from? | `components` |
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

[examples/](examples/) works through a complete variance-aware evaluation on the per-run results of the two
studies above: summaries and families, the risk of misranking, comparisons, planning, ablations, sources of the
variance, transfer between machines, the epoch each run is read at, and the automated checks.

## 📚 Extra documentation

- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md): the public standards the code follows and the commands
  that audit it.
- [tests/data/README.md](tests/data/README.md): the extracts of the data deposits that the regression tests read,
  and how they are built.
- [docs/_static/README.md](docs/_static/README.md): the logo and its versions, colours and typefaces.
- [CHANGELOG.md](CHANGELOG.md): history of the project, version by version.

## 📝 How to cite

If you use the library, please cite it: the metadata are in [`CITATION.cff`](CITATION.cff), and GitHub's *Cite this
repository* button exports them as APA or BibTeX. Each release will be archived in Zenodo with a DOI, listed here.
When reporting results, please also cite the studies above.

## ⚖️ License

The code in this repository is released under the [MIT License](LICENSE). The extracts in `tests/data` keep the
CC BY 4.0 license of their deposits.

## 🐛 Bug reports & Contact

If you find a bug or have a question, please
[open an issue](https://github.com/enheragu/tetera-py/issues) or contact the maintainer via
[email](mailto:e.heredia@umh.es).

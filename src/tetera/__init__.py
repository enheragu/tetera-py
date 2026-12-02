"""Variance-aware evaluation of machine learning models.

Each training run of a model is one sample from a distribution of outcomes. This package
describes those distributions, compares models through them and helps plan how many runs an
experiment needs.

The analyses live in modules named after the question they answer, for example
``tetera.describe``. The :class:`Metric` that all of them take is available here.
"""

import logging

from tetera import (
    ablation,
    checks,
    compare,
    components,
    describe,
    environment,
    epochs,
    exceptions,
    families,
    io,
    planning,
    ranking,
    report,
    reproducibility,
    seeding,
)
from tetera._teatime import black_tea as black_tea
from tetera._teatime import green_tea as green_tea
from tetera._teatime import herbal_tea as herbal_tea
from tetera._teatime import oolong_tea as oolong_tea
from tetera._teatime import print_teapot as print_teapot
from tetera._teatime import red_tea as red_tea
from tetera._teatime import white_tea as white_tea
from tetera.metric import Metric

__version__ = "0.1.0a2.dev0"

__all__ = [
    "Metric",
    "__version__",
    "ablation",
    "checks",
    "compare",
    "components",
    "describe",
    "environment",
    "epochs",
    "exceptions",
    "families",
    "io",
    "planning",
    "ranking",
    "report",
    "reproducibility",
    "seeding",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())

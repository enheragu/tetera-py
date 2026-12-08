"""Named defaults shared by the analyses.

Each constant is exposed as a keyword argument of the functions that use it, so a default is
changed per call and never through global state.
"""

UPPER_QUANTILE = 0.9
"""Quantile reported for a higher-is-better metric: the P90 of the MNIST and CPC18 studies."""

LOWER_QUANTILE = 0.1
"""Quantile reported for a lower-is-better metric: the P10 of the CPC18 study."""

DDOF = 1
"""Delta degrees of freedom of the scale of fitted distributions."""

MIN_RUNS_FITTED_QUANTILE = 3
"""Below this number of runs, a fitted quantile comes with a ``SmallSampleWarning``."""

N_RESAMPLES = 40_000
"""Resamples of a misranking simulation, as in the MNIST and CPC18 studies."""

ROUNDING = 1e-12
"""A sum of squares or a range of computed means below this share of its scale is rounding."""

TIE_TOLERANCE = 1e-9
"""Two statistics closer than this count as tied: it absorbs floating-point rounding only."""

CHUNK_DRAWS = 2_000_000
"""Values drawn per group and per block of resamples, which bounds the memory of a simulation."""

ALPHA = 0.05
"""Significance level of the tests and intervals."""

POWER = 0.8
"""Target power of the planning functions: a convention, like the level, that the user states."""

MAX_BUDGET = 100
"""Largest number of runs per condition that a crossover of two conditions is searched up to."""

SHAPIRO_EXACT_MAX = 5_000
"""Beyond this many runs the Shapiro-Wilk p-value is approximate, and the library says so."""

WILCOXON_EXACT_MAX = 50
"""Up to this many nonzero differences the Wilcoxon signed-rank test uses its exact distribution."""

SIGN_FLIP_EXACT_MAX = 16
"""Up to this many values a sign-flip test enumerates every pattern; beyond it, it samples them."""

HODGES_LEHMANN_EXACT_MAX = 300
"""Up to this many differences the Hodges-Lehmann interval uses the exact signed-rank distribution."""

N_RESAMPLES_INTERVAL = 5_000
"""Bootstrap resamples of the interval of a fitted quantile and of its shift between machines."""

N_RESAMPLES_COMPONENTS = 20_000
"""Bootstrap resamples of the intervals of variance components and of item sampling errors."""

N_RESAMPLES_POWER = 20_000
"""Simulated experiments of a power estimated by simulation."""

N_RESAMPLES_EQUIVALENCE = 200_000
"""Monte Carlo draws of the probability that a unit-level study declares equivalence."""

N_RESAMPLES_HODGES_LEHMANN = 2_000
"""Bootstrap resamples of the Hodges-Lehmann interval, when it is not the exact one."""

N_OUTER = 2_000
"""Outer Bootstrap resamples of the uncertainty of a misranking probability."""

N_RESAMPLES_SUBSAMPLE = 2_000
"""Subsamples per number of runs in a subsampling study."""

N_RESAMPLES_SCREENING = 4_000
"""Random subgrids per size in a factorial screening."""

N_JITTER = 200
"""Draws of the tie-breaking noise of a Shapiro-Wilk test on values with ties."""

MIN_RUNS_LEAVE_ONE_OUT = 4
"""From this number of runs, the family check also refits each family leaving one run out."""

CHANCE_QUANTILE = 0.999
"""Quantile of the binomial below which an accuracy is compatible with guessing."""

N_RESAMPLES_DISCRIMINATION = 2_000
"""Simulated samples per family when checking whether the families can be told apart."""

MIN_CORRECT_SELECTION = 0.8
"""Chance of choosing right between two families from which the runs tell them apart; a
convention, like a target power, that the user states."""

N_RESAMPLES_DISCRIMINATION_CHECK = 1_000
"""Simulated samples per family of the discrimination finding of the automated checks."""

N_RESAMPLES_FIT_TEST = 999
"""Samples of the Monte Carlo null of a goodness-of-fit test of one family."""

N_JITTER_FIT_TEST = 25
"""Draws of the tie-breaking noise of a goodness-of-fit test, each of which runs the whole test."""

BLOCK_ACF_THRESHOLD = 0.1
"""Autocorrelation below which items of a sequence count as independent, for the block length; a
convention, not an optimal choice."""

BLOCK_MAX_FRACTION = 0.25
"""Largest block of a block Bootstrap, as a fraction of its sequence."""

N_RESAMPLES_ITEM_SUBSETS = 2_000
"""Smaller test sets drawn per size when simulating how a test-set size orders two conditions."""

"""Comparison of computed values with values printed in a paper."""

import math
from decimal import Decimal


def matches_printed(value: float, printed: str) -> bool:
    """Return whether ``value`` rounds to the ``printed`` string.

    The tolerance is half a unit of the last printed digit, so the check accepts both rounding
    half up (the verifiers of the MNIST and CPC18 studies) and rounding half to even (Python's format).

    Parameters
    ----------
    value : float
        The computed value.
    printed : str
        The value as printed in the paper, for example ``"0.914"`` or ``"9.9"``.
    """
    number = Decimal(printed)
    if not number.is_finite():
        msg = f"not a finite number: {printed!r}"
        raise ValueError(msg)
    half_unit = 0.5 * 10.0 ** int(number.as_tuple().exponent)
    return abs(value - float(printed)) <= half_unit + 1e-12


def matches_simulated(
    value: float,
    printed: str,
    *,
    n_resamples: int,
    n_resamples_published: int,
    scale: float = 1.0,
    z: float = 4.0,
) -> bool:
    """Return whether a simulated probability agrees with a published simulated one.

    Both are Monte Carlo estimates of the same probability, so they differ by their simulation
    errors. The tolerance is ``z`` standard errors of the difference, ``sqrt(p (1 - p) (1/R + 1/R'))``
    with ``p`` the published value, plus half a unit of the last printed digit.

    Parameters
    ----------
    value : float
        The probability computed here.
    printed : str
        The probability as printed, for example ``"0.519"``, or ``"23.3"`` with ``scale=100``.
    n_resamples : int
        Resamples of the computation here.
    n_resamples_published : int
        Resamples of the published computation.
    scale : float, default 1.0
        100 when the printed value is a percentage.
    z : float, default 4.0
        Number of standard errors allowed.
    """
    p = float(printed) / scale
    se = math.sqrt(p * (1.0 - p) * (1.0 / n_resamples + 1.0 / n_resamples_published))
    half_unit = 0.5 * 10.0 ** int(Decimal(printed).as_tuple().exponent) / scale
    return abs(value - p) <= z * se + half_unit + 1e-12

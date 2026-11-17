"""Warning classes of the library.

Invalid input raises the standard ``ValueError`` or ``TypeError``. The warnings below mark input
that is valid but risky, so that a caller can filter or escalate them by class.
"""

__all__ = [
    "SmallSampleWarning",
    "TeteraWarning",
]


class TeteraWarning(UserWarning):
    """Base class of every warning emitted by the library."""


class SmallSampleWarning(TeteraWarning):
    """A statistic was computed from fewer runs than it needs to be reliable."""

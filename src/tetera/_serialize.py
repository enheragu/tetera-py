"""Plain values for the ``to_dict()`` of the results."""

import math
from collections.abc import Mapping

import numpy as np


def plain_dict(data: Mapping[str, object]) -> dict[str, object]:
    """Return the mapping with NumPy scalars and arrays replaced by Python values.

    A result echoes arguments such as ``n_runs`` or ``alpha``, and a caller that sweeps them with
    ``numpy.arange`` passes NumPy scalars, which JSON and YAML do not write. Tuples, lists and
    nested mappings keep their type, with their values converted.

    A value that is not finite becomes ``None``: JSON has no NaN and no infinity, and a strict
    reader, such as a browser, rejects the whole text for one of them. The result itself keeps
    the value; an infinite statistic and one that is not defined are told apart there, or in the
    exported text by the fields beside them, such as an infinite F by its p-value of 0.

    Parameters
    ----------
    data : mapping of str to object
        The fields of a result.

    Returns
    -------
    dict of str to object
    """
    return {key: _plain(value) for key, value in data.items()}


def _plain(value: object) -> object:
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {_plain(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value

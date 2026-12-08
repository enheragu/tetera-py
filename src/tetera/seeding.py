"""Seeding: independent random streams, reproducible seed pools and duplicated seeds.

A variance-aware study needs to know which randomness each seed controls and to train the same
seeds wherever it runs:

- separate streams for the initialization and the data order, so that their variance can be
  attributed (:func:`spawn_streams`);
- seed pools that every machine regenerates identically and that can be extended without changing
  the seeds already used (:func:`seed_pool`, :func:`integer_pool`, :func:`pool_checksum`);
- one generator per analysis unit, so that a value does not change when other units are added
  (:func:`keyed_rng`);
- a check for seeds repeated within a condition (:func:`duplicated_seeds`).

The library itself never seeds global generators; these helpers return seeds and generators for
the training and analysis code to use explicitly.

Reproducible analyses
---------------------
Every function of the library that simulates takes ``rng``. Without it each call draws new
numbers, so its result changes within the simulation error that it reports. To repeat an analysis:

- pass a seed, ``rng=2026``, to a single call;
- for several calls, give each its own generator from one seed and a label,
  ``rng=keyed_rng(2026, "misranking", "A", "B")``. The same seed in every call would give all of
  them the same random numbers, and their simulation errors would move together.

No seed is fixed by default and none is global: a default would repeat the same numbers in every
analysis, and a global one would make a result depend on what was computed before it.
"""

import hashlib
import json
import numbers
import random
import zlib
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from tetera._serialize import plain_dict

__all__ = [
    "DuplicatedSeeds",
    "duplicated_seeds",
    "integer_pool",
    "keyed_rng",
    "pool_checksum",
    "seed_pool",
    "spawn_streams",
]

SEED_MAX = 2**32 - 1


@dataclass(frozen=True)
class DuplicatedSeeds:
    """Seeds repeated within a group.

    Attributes
    ----------
    n_runs : int
        Runs examined.
    n_duplicated : int
        Runs whose seed already appeared in their group.
    duplicates : dict of str to tuple of int
        For each group with repeats, the repeated seeds.
    """

    n_runs: int
    n_duplicated: int
    duplicates: dict[str, tuple[int, ...]]

    def to_dict(self) -> dict[str, object]:
        """Return the fields as plain, JSON- and YAML-serializable values."""
        return plain_dict(
            {
                "n_runs": self.n_runs,
                "n_duplicated": self.n_duplicated,
                "duplicates": {k: list(v) for k, v in self.duplicates.items()},
            }
        )


def spawn_streams(master_seed: int, *, names: Sequence[str] = ("init", "order")) -> dict[str, int]:
    """Return one independent 32-bit seed per random stream, derived from one master seed.

    The streams come from :meth:`numpy.random.SeedSequence.spawn`, so they are statistically
    independent. Use, for example, the ``"init"`` seed for the weight initialization and the
    ``"order"`` seed for a dedicated generator of the data loader, never the global one.

    Parameters
    ----------
    master_seed : int
        The seed of the run, non-negative.
    names : sequence of str, default ("init", "order")
        One name per stream, distinct.

    Returns
    -------
    dict of str to int

    Examples
    --------
    >>> streams = spawn_streams(7)
    >>> sorted(streams), streams == spawn_streams(7)
    (['init', 'order'], True)
    """
    if master_seed < 0:
        msg = f"master_seed must be non-negative, got {master_seed}"
        raise ValueError(msg)
    if isinstance(names, str):
        msg = f"names must be a sequence of stream names, not one string, got {names!r}"
        raise TypeError(msg)
    if not names or len(set(names)) != len(names):
        msg = "names must be a non-empty sequence of distinct stream names"
        raise ValueError(msg)
    children = np.random.SeedSequence(master_seed).spawn(len(names))
    return {
        name: int(child.generate_state(1, dtype=np.uint32)[0])
        for name, child in zip(names, children, strict=True)
    }


def seed_pool(master_seed: int, name: str, *, size: int) -> list[int]:
    """Return the seed pool of one condition, without repeats, reproducible with the same Python.

    The pool of a condition depends only on the master seed and on its name, not on its position
    among the conditions; asking for more seeds extends it without changing the first ones. The
    construction is the one of the cross-GPU runs of the MNIST study: a ``random.Random`` seeded
    with the first 64 bits of ``sha256(f"{master_seed}:{name}")``, drawing integers in ``[0, 2^32 - 1]``.
    Python documents a stable sequence only for ``random()``, not for ``randint``; the pool has
    been the same on every version tested (3.10 to 3.13, and a test pins its first values), and a
    stored pool remains the record of the seeds that were used.

    Parameters
    ----------
    master_seed : int
        The master seed of the study.
    name : str
        The condition.
    size : int
        Seeds in the pool, at least 1.

    Returns
    -------
    list of int
    """
    if size < 1:
        msg = f"size must be at least 1, got {size}"
        raise ValueError(msg)
    for label, value in (("master_seed", master_seed), ("size", size)):
        given: object = value
        if isinstance(given, bool | np.bool_) or not isinstance(given, int | np.integer):
            msg = f"{label} must be a whole number, got {value!r}"
            raise TypeError(msg)
    sub_seed = int(hashlib.sha256(f"{master_seed}:{name}".encode()).hexdigest()[:16], 16)
    generator = random.Random(sub_seed)
    seen: set[int] = set()
    seeds: list[int] = []
    while len(seeds) < size:
        seed = generator.randint(0, SEED_MAX)
        if seed not in seen:
            seen.add(seed)
            seeds.append(seed)
    return seeds


def pool_checksum(pools: Mapping[str, Iterable[float]], *, version: Literal[1, 2] = 2) -> str:
    """Return a short checksum of several seed pools, to record on each machine.

    Parameters
    ----------
    pools : mapping of str to sequence of int
        The pool of each condition. Whole numbers stored as floats, as a pool read back from a
        table can hold them, count as the integers they are.
    version : {2, 1}, default 2
        The layout of what is digested. Version 2 keeps each name apart from its seeds, so two
        different sets of pools never share what is digested. Version 1 is the layout of the MNIST
        study, the name followed by its seeds with nothing between one pool and the next; it is kept
        to verify the checksums recorded with that study, and pools whose names run into the
        seeds of another can share it.

    Returns
    -------
    str
        The first 16 hexadecimal digits of a SHA-256 over the pools in name order.

    Raises
    ------
    TypeError
        If a name is not a string or a seed is not a number.
    ValueError
        If a seed is not a whole number, or ``version`` is neither 1 nor 2.
    """
    if version not in (1, 2):
        msg = f"version must be 1 or 2, got {version!r}"
        raise ValueError(msg)
    ordered: list[tuple[str, list[int]]] = []
    for name in sorted(pools):
        given: object = name
        if not isinstance(given, str):
            msg = f"the names of the pools must be strings, got {given!r}"
            raise TypeError(msg)
        ordered.append((name, [_whole(seed, name) for seed in pools[name]]))
    if version == 1:
        text = "".join(name + ",".join(map(str, seeds)) for name, seeds in ordered)
    else:
        text = json.dumps(ordered, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _whole(seed: object, name: str) -> int:
    """Return a seed as an integer; a pool read back from a table can hold them as floats."""
    if isinstance(seed, bool | np.bool_) or not isinstance(seed, int | float | np.number):
        msg = f"pool {name!r} holds a seed that is not a number: {seed!r}"
        raise TypeError(msg)
    if not float(seed).is_integer():
        msg = f"pool {name!r} holds a seed that is not a whole number: {seed!r}"
        raise ValueError(msg)
    return int(seed)


def integer_pool(master_seed: int, *, size: int) -> list[int]:
    """Return ``size`` seeds drawn uniformly in ``[0, 2^32)`` from ``numpy.random.default_rng``.

    This is the construction of the trial and data-order pools of the CPC18 study. Unlike
    :func:`seed_pool`, it can repeat a seed, which :func:`duplicated_seeds` detects.

    Parameters
    ----------
    master_seed : int
        The master seed.
    size : int
        Seeds in the pool, at least 1.

    Returns
    -------
    list of int
    """
    if size < 1:
        msg = f"size must be at least 1, got {size}"
        raise ValueError(msg)
    values = np.random.default_rng(master_seed).integers(0, 2**32, size=size, dtype=np.uint64)
    return [int(v) for v in values]


def keyed_rng(seed: int, *keys: Hashable) -> np.random.Generator:
    """Return a generator for one analysis unit, such as a pair of conditions and a metric.

    It is ``numpy.random.default_rng`` of the seed and the CRC-32 of each key, so each unit has its
    own stream and its values do not change when other units are added or removed.

    Parameters
    ----------
    seed : int
        Seed of the analysis.
    *keys : hashable
        Labels of the unit, turned into text.

    Returns
    -------
    numpy.random.Generator
    """
    given: object = seed
    if isinstance(given, bool | np.bool_) or not isinstance(given, int | np.integer) or given < 0:
        msg = f"seed must be a whole number of zero or more, got {seed!r}"
        raise ValueError(msg)
    labels = [str(key) for key in keys]
    if "" in labels:
        # The checksum of an empty key is zero, which the seed sequence does not tell from no key.
        msg = "keys must not be empty: an empty key would give the stream of one key fewer"
        raise ValueError(msg)
    return np.random.default_rng(
        [int(seed)] + [zlib.crc32(label.encode("utf-8")) for label in labels]
    )


def duplicated_seeds(
    seeds: Sequence[float], groups: Sequence[Hashable] | None = None
) -> DuplicatedSeeds:
    """Find seeds repeated within a group of runs.

    Repeated seeds make two runs of one condition a single draw of the training randomness, which
    understates the spread and breaks the pairing by seed.

    Parameters
    ----------
    seeds : sequence of int
        The seed of each run; floats with an integer value, as tables often hold, are accepted.
    groups : sequence, optional
        The condition of each run; by default every run belongs to one group.

    Returns
    -------
    DuplicatedSeeds
    """
    for seed in seeds:
        if not _is_whole_number(seed):
            msg = f"every seed must be an integer, got {seed!r}"
            raise ValueError(msg)
    labels = ["all"] * len(seeds) if groups is None else [str(g) for g in groups]
    if len(labels) != len(seeds):
        msg = f"groups needs one label per run, got {len(labels)} for {len(seeds)} runs"
        raise ValueError(msg)
    seen: dict[str, set[int]] = {}
    repeated: dict[str, list[int]] = {}
    n_duplicated = 0
    for seed, label in zip(seeds, labels, strict=True):
        group = seen.setdefault(label, set())
        if int(seed) in group:
            n_duplicated += 1
            repeated.setdefault(label, []).append(int(seed))
        group.add(int(seed))
    return DuplicatedSeeds(len(seeds), n_duplicated, {k: tuple(v) for k, v in repeated.items()})


def _is_whole_number(value: object) -> bool:
    """Whether a seed is an integer, or a float with an integer value as tables often hold."""
    if isinstance(value, bool | np.bool_):
        return False
    if isinstance(value, numbers.Integral):
        return True
    return isinstance(value, float | np.floating) and float(value).is_integer()

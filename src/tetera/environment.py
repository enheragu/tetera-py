"""Recording the environment of the runs.

Runs trained on other hardware or software can differ, so a variance-aware report states the
software versions and the hardware of each run. :func:`record` collects them from the real
environment. Deep learning frameworks are never imported at module level; their versions are read
from the installed package metadata, and importing them for device details is an option.
"""

import importlib
import importlib.metadata
import os
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

__all__ = [
    "DEFAULT_PACKAGES",
    "record",
]

DEFAULT_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "tetera",
    "torch",
    "torchvision",
    "tensorflow",
    "tensorflow-cpu",
    "tensorflow-macos",
    "keras",
    "jax",
    "jaxlib",
    "lightning",
    "pytorch-lightning",
    "transformers",
    "ultralytics",
)
"""Packages whose installed version is recorded when present."""


def record(
    *,
    packages: Sequence[str] = DEFAULT_PACKAGES,
    framework_details: bool = False,
) -> dict[str, object]:
    """Return a record of the software and hardware of this environment.

    Parameters
    ----------
    packages : sequence of str, default numpy, scipy, pandas, tetera and frameworks
        Distributions whose installed version is recorded; those not installed are skipped.
    framework_details : bool, default False
        Also import PyTorch, if installed, to record its CUDA version, the visible devices and the
        CPU capability it was built for (the "arithmetic path" of the CPC18 study). Importing it
        is slow, so it is off by default.

    Returns
    -------
    dict
        ``python``, ``platform``, ``packages`` (name to version) and ``hardware`` (machine,
        processor and CPU count), plus ``torch`` with ``framework_details``.

    Examples
    --------
    >>> sorted(record())
    ['hardware', 'packages', 'platform', 'python']
    """
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    data: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "hardware": {
            "machine": platform.machine(),
            "processor": _cpu_model() or platform.processor(),
            "cpu_count": os.cpu_count(),
        },
    }
    if framework_details:
        data["torch"] = _torch_details()
    return data


def _torch_details() -> dict[str, object] | None:
    """Return the CUDA version, devices and CPU capability of PyTorch, or ``None`` if absent."""
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError):  # not installed, or installed without the libraries it loads
        return None
    cuda = torch.cuda.is_available()
    devices = (
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []
    )
    config = torch.__config__.show()
    capability = next(
        (line.split(":", 1)[1].strip() for line in config.splitlines() if "CPU capability" in line),
        None,
    )
    return {
        "version": str(torch.__version__),
        "cuda": torch.version.cuda,
        "devices": devices,
        "cpu_capability": capability,
    }


def _cpu_model() -> str:
    """Return the CPU model from ``/proc/cpuinfo``; elsewhere, an empty string.

    On Linux ``platform.processor()`` gives the architecture, such as ``x86_64``, which the record
    already holds as the machine.
    """
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in text.splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""

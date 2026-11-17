import logging
import pkgutil

import tetera


def test_version_is_a_string() -> None:
    assert isinstance(tetera.__version__, str)


def test_library_installs_only_a_null_handler() -> None:
    handlers = logging.getLogger("tetera").handlers
    assert handlers
    assert all(isinstance(handler, logging.NullHandler) for handler in handlers)


def test_every_public_module_is_exported() -> None:
    # metric holds Metric, which the package exports by name; defaults holds the constants that
    # each function exposes as a keyword argument, changed per call and never as global state
    modules = {
        info.name
        for info in pkgutil.iter_modules(tetera.__path__)
        if not info.name.startswith("_") and info.name not in {"metric", "defaults"}
    }
    assert modules <= set(tetera.__all__)
    for name in modules:
        assert getattr(tetera, name).__name__ == f"tetera.{name}"

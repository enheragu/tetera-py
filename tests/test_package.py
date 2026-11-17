import logging
import pkgutil
import re
from pathlib import Path

import tetera

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_a_string() -> None:
    assert isinstance(tetera.__version__, str)


def test_version_is_a_release_a_pre_release_or_a_development_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?", tetera.__version__)


def test_the_citation_file_and_the_changelog_name_the_same_tagged_version() -> None:
    # between two tags the code carries the next version with a .dev suffix, and the two files
    # keep the latest tagged one; on the tagged commit the three agree
    citation = re.search(
        r"^version: (\S+)$", (ROOT / "CITATION.cff").read_text("utf-8"), re.MULTILINE
    )
    changelog = re.search(
        r"^## \[(\d[^\]]*)\]", (ROOT / "CHANGELOG.md").read_text("utf-8"), re.MULTILINE
    )
    assert citation is not None
    assert changelog is not None
    assert citation.group(1) == changelog.group(1)
    if ".dev" not in tetera.__version__:
        assert tetera.__version__ == citation.group(1)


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

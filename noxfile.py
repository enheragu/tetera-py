#!/usr/bin/env python3
"""Audit sessions: run with ``nox`` (lint, tests and build)."""

# /// script
# dependencies = ["nox>=2025.2.9"]
# ///

import nox

nox.needs_version = ">=2025.2.9"
nox.options.default_venv_backend = "venv"

PYPROJECT = nox.project.load_toml("pyproject.toml")


@nox.session(default=True)
def lint(session: nox.Session) -> None:
    session.install("-e", ".", *nox.project.dependency_groups(PYPROJECT, "dev"))
    session.run("ruff", "format", "--check", ".")
    session.run("ruff", "check", ".")
    session.run("mypy")


@nox.session(default=True)
def tests(session: nox.Session) -> None:
    session.install("-e", ".", *nox.project.dependency_groups(PYPROJECT, "test"))
    session.run("pytest", *session.posargs)


MINIMUM_VERSIONS = ("numpy==1.24.4", "scipy==1.13.1", "pandas==2.0.3")
"""The oldest releases of the declared minimums, tested with the oldest supported Python."""


@nox.session(python="3.10")
def tests_min(session: nox.Session) -> None:
    session.install("-e", ".", *nox.project.dependency_groups(PYPROJECT, "test"))
    session.install(*MINIMUM_VERSIONS)
    session.run("pytest", "--no-cov", *session.posargs)


@nox.session(python=["3.10", "3.13"])
def tests_python(session: nox.Session) -> None:
    session.install("-e", ".", *nox.project.dependency_groups(PYPROJECT, "test"))
    session.run("pytest", "--no-cov", *session.posargs)


@nox.session(default=True)
def build(session: nox.Session) -> None:
    session.install("build", "twine")
    session.run("python", "-m", "build")
    session.run("twine", "check", "dist/*")


if __name__ == "__main__":
    nox.main()

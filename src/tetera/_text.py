"""Text helpers: escaping of labels for the formats of the results, and plurals for the messages."""

_LATEX_SPECIALS = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)


def latex_escape(text: str) -> str:
    """Escape the LaTeX special characters of a label or a text cell, each one once."""
    return text.translate(_LATEX_SPECIALS)


def dot_escape(text: str) -> str:
    """Escape a label for a double-quoted Graphviz DOT string."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def count(n: int, noun: str) -> str:
    """Return ``n`` with the noun in singular or plural, as in "1 run" and "5 runs"."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"

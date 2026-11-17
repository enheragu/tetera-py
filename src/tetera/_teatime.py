"""Something to drink while the runs train.

Each tea waits for its usual steeping time and then says that it is ready; ``minutes`` changes the
wait. On a terminal, a steaming cup counts down; elsewhere (a notebook, a log) the tea just
waits. Times and temperatures are the usual guidance on tea packets, and every tea is a matter of
taste. Which red tea is meant depends on where you ask: pu-erh in Spain, rooibos in South Africa
and black tea in China; this one is pu-erh.
"""

import math
import os
import sys
import time

_RESET = "\033[0m"
_STEAM_COLOR = "\033[37m"
_FRAME_SECONDS = 0.5
_CUP_WIDTH = 17
_STEAM = (
    ("      (   )  (    ", "       ) (    )   ", "      (   )  (    "),
    ("       ) (    )   ", "      (   )  (    ", "       ) (    )   "),
    ("        (  )  (   ", "       )  (  )    ", "        (  )  (   "),
    ("       (  )  (    ", "        )  (  )   ", "       (  )  (    "),
)

_TEAS = {
    "green": (3.0, 70, "\033[32m"),
    "white": (4.0, 80, "\033[37m"),
    "black": (4.0, 95, "\033[90m"),
    "red": (4.0, 95, "\033[31m"),
    "oolong": (4.0, 90, "\033[33m"),
    "herbal": (6.0, 100, "\033[35m"),
}

_CAPTION = (
    "Toolkit for Evaluating Training Effects, Randomness and Ablations",
    "\u201cBrew several cups before you judge the tea\u201d",
)


def _on_a_terminal() -> bool:
    """Whether there is a standard output and it is a terminal."""
    return sys.stdout is not None and sys.stdout.isatty()


def _use_color() -> bool:
    """Color only on a terminal, and never when ``NO_COLOR`` is set."""
    return _on_a_terminal() and "NO_COLOR" not in os.environ


def _say(text: str) -> None:
    """Write a line now, with the characters that the output cannot encode replaced.

    A program without a console has no standard output, and one in the C locale writes ASCII: the
    degree sign and the quotation marks must not stop the tea. The line is flushed, so that it is
    seen before the wait and not after it.
    """
    stream = sys.stdout
    if stream is None:
        return
    encoding = getattr(stream, "encoding", None) or "utf-8"
    stream.write(text.encode(encoding, "replace").decode(encoding) + "\n")
    stream.flush()


def _paint(text: str, color: str) -> str:
    return f"{color}{text}{_RESET}" if _use_color() else text


def _brew(tea: str, minutes: float | None) -> None:
    default, celsius, color = _TEAS[tea]
    wait = default if minutes is None else float(minutes)
    if not (math.isfinite(wait) and wait >= 0):
        msg = f"minutes must be zero or more, and finite, got {minutes}"
        raise ValueError(msg)
    name = _paint(f"{tea} tea", color)
    _say(f"Brewing {name}: {wait:g} min at {celsius} °C.")
    if _animate():
        _steep_in_a_cup(tea, 60.0 * wait)
    else:
        time.sleep(60.0 * wait)
    _say(f"Your {name} is ready. Enjoy it while your training keeps rolling.")


def _animate() -> bool:
    """Animate only on a terminal that can move the cursor."""
    return _on_a_terminal() and os.environ.get("TERM") != "dumb"


def _steep_in_a_cup(tea: str, seconds: float) -> None:
    """Redraw a steaming cup with its countdown in place until the tea is ready.

    The cursor is hidden while the cup is drawn and shown again at the end, also when the wait is
    interrupted with Ctrl+C, which then goes on as usual.
    """
    start = time.monotonic()
    drawn = 0
    sys.stdout.write("\033[?25l")
    try:
        while True:
            elapsed = time.monotonic() - start
            remaining = max(seconds - elapsed, 0.0)
            frame = _cup(tea, remaining, seconds, int(elapsed / _FRAME_SECONDS))
            if drawn:
                sys.stdout.write(f"\033[{drawn}F")
            sys.stdout.write("".join(f"\033[2K{line}\n" for line in frame))
            sys.stdout.flush()
            drawn = len(frame)
            if remaining <= 0.0:
                break
            time.sleep(min(_FRAME_SECONDS, remaining))
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()


def _cup(tea: str, remaining: float, seconds: float, tick: int) -> list[str]:
    """One frame: the steam, the cup with the name of the tea and the time left, and a bar."""
    color = _TEAS[tea][2]
    width = _CUP_WIDTH
    if remaining > 0.0:
        minutes, secs = divmod(math.ceil(remaining), 60)
        clock = f"{minutes:02d}:{secs:02d}"
    else:
        clock = "ready"
    done = 1.0 if seconds <= 0.0 else 1.0 - remaining / seconds
    filled = round(done * (width - 2))
    bar = "   [" + _paint("=" * filled, color) + "." * (width - 2 - filled) + "]"
    return [*_cup_drawing(tick, _paint("~" * width, color), f"{tea} tea", clock), bar]


def _cup_drawing(tick: int, tea: str, label: str, middle: str) -> list[str]:
    """Draw the steam and the cup, with a line of tea and two lines of text inside."""
    width = _CUP_WIDTH
    steam = [_paint(line, _STEAM_COLOR) for line in _STEAM[tick % len(_STEAM)]]
    return [
        *steam,
        "  ." + "-" * width + ".",
        "  |" + tea + "|__",
        "  |" + " " * width + "|  \\",
        "  |" + label.center(width) + "|  |",
        "  |" + middle.center(width) + "|__/",
        "  \\" + " " * width + "/",
        "   `" + "-" * (width - 2) + "'",
    ]


def green_tea(minutes: float | None = None) -> None:
    """Steep a green tea, 3 minutes by default."""
    _brew("green", minutes)


def white_tea(minutes: float | None = None) -> None:
    """Steep a white tea, 4 minutes by default."""
    _brew("white", minutes)


def black_tea(minutes: float | None = None) -> None:
    """Steep a black tea, 4 minutes by default."""
    _brew("black", minutes)


def red_tea(minutes: float | None = None) -> None:
    """Steep a red tea (pu-erh), 4 minutes by default."""
    _brew("red", minutes)


def oolong_tea(minutes: float | None = None) -> None:
    """Steep an oolong, 4 minutes by default."""
    _brew("oolong", minutes)


def herbal_tea(minutes: float | None = None) -> None:
    """Steep an herbal infusion, 6 minutes by default."""
    _brew("herbal", minutes)


def print_teapot() -> None:
    """Print a cup of tetera, with what its name stands for.

    Its tea is a line of blue and yellow, the runs of the logo, mixed.
    """
    tea = "".join(_paint("~", "\033[34m" if k % 2 == 0 else "\033[33m") for k in range(_CUP_WIDTH))
    cup = _cup_drawing(0, tea, "tetera", "")
    first = 5
    for index, line in enumerate(cup):
        caption = _CAPTION[index - first] if first <= index < first + len(_CAPTION) else ""
        _say(f"{line}{' ' * 4}{caption}".rstrip())

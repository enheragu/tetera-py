"""The teas wait their steeping time and say when they are ready."""

import sys

import pytest

import tetera


@pytest.mark.parametrize(
    ("brew", "minutes"),
    [
        (tetera.green_tea, 3.0),
        (tetera.white_tea, 4.0),
        (tetera.black_tea, 4.0),
        (tetera.red_tea, 4.0),
        (tetera.oolong_tea, 4.0),
        (tetera.herbal_tea, 6.0),
    ],
)
def test_each_tea_steeps_for_its_time(
    brew: object,
    minutes: float,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    waited: list[float] = []
    monkeypatch.setattr("tetera._teatime.time.sleep", waited.append)
    assert callable(brew)
    brew()
    assert waited == [60.0 * minutes]
    assert "is ready" in capsys.readouterr().out


def test_a_tea_can_be_quick_and_never_negative(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    waited: list[float] = []
    monkeypatch.setattr("tetera._teatime.time.sleep", waited.append)
    tetera.green_tea(minutes=0.5)
    assert waited == [30.0]
    with pytest.raises(ValueError, match="zero or more"):
        tetera.green_tea(minutes=-1)
    capsys.readouterr()


def test_the_teas_stay_out_of_the_public_list() -> None:
    assert "green_tea" not in tetera.__all__
    assert "print_teapot" not in tetera.__all__


def test_the_teapot_has_its_name_and_color_only_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tetera.print_teapot()
    plain = capsys.readouterr().out
    assert "Toolkit for Evaluating Training Effects, Randomness and Ablations" in plain
    assert "\033[" not in plain
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    tetera.print_teapot()
    assert "\033[" in capsys.readouterr().out
    monkeypatch.setenv("NO_COLOR", "1")
    tetera.print_teapot()
    assert "\033[" not in capsys.readouterr().out


class _Clock:
    """A clock that moves only when the code sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _on_a_terminal(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr("tetera._teatime.time.monotonic", clock.monotonic)
    monkeypatch.setattr("tetera._teatime.time.sleep", clock.sleep)


def test_on_a_terminal_a_cup_steams_while_it_counts_down(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _Clock()
    _on_a_terminal(monkeypatch, clock)
    monkeypatch.delenv("NO_COLOR", raising=False)
    tetera.green_tea(minutes=0.05)
    out = capsys.readouterr().out
    assert sum(clock.sleeps) == pytest.approx(3.0)
    assert len(clock.sleeps) == 6
    for shown in ("green tea", "00:03", "00:01", "ready", "[" + "=" * 15 + "]"):
        assert shown in out.replace("\033[32m", "").replace("\033[0m", "")
    assert out.count("\033[11F") == 6  # every later frame is drawn over the previous one
    assert "\033[?25l" in out
    assert out.index("\033[?25h") < out.index("is ready")
    assert "\033[32m" in out


def test_the_cup_has_no_color_with_no_color_and_is_ready_at_once_with_no_wait(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _Clock()
    _on_a_terminal(monkeypatch, clock)
    monkeypatch.setenv("NO_COLOR", "1")
    tetera.herbal_tea(minutes=0)
    out = capsys.readouterr().out
    assert clock.sleeps == []
    assert "ready" in out
    assert "\033[35m" not in out
    assert "\033[37m" not in out


def test_ctrl_c_stops_the_cup_and_shows_the_cursor_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _on_a_terminal(monkeypatch, _Clock())

    def interrupt(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("tetera._teatime.time.sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        tetera.black_tea()
    out = capsys.readouterr().out
    assert out.endswith("\033[?25h")
    assert "is ready" not in out


def test_a_terminal_that_cannot_move_the_cursor_just_waits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _Clock()
    _on_a_terminal(monkeypatch, clock)
    monkeypatch.setenv("TERM", "dumb")
    tetera.oolong_tea(minutes=1)
    assert clock.sleeps == [60.0]
    assert "\033[?25l" not in capsys.readouterr().out


def test_the_cup_of_tetera_holds_the_runs_of_the_logo(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    tetera.print_teapot()
    out = capsys.readouterr().out
    assert "tetera" in out
    assert "\033[34m~" in out  # blue and yellow runs, mixed, as the tea of the cup
    assert "\033[33m~" in out
    assert "\u201cBrew several cups before you judge the tea\u201d" in out


def test_a_tea_waits_a_finite_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tetera._teatime.time.sleep", lambda _: None)
    for minutes in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="zero or more, and finite"):
            tetera.green_tea(minutes=minutes)


class _AsciiStream:
    """A standard output that only encodes ASCII, as in the C locale."""

    encoding = "ascii"

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.flushed = 0

    def write(self, text: str) -> None:
        text.encode(self.encoding)  # raises as a real ASCII stream does
        self.lines.append(text)

    def flush(self) -> None:
        self.flushed += 1

    def isatty(self) -> bool:
        return False


def test_the_tea_is_served_where_the_output_is_ascii_or_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tetera._teatime.time.sleep", lambda _: None)
    stream = _AsciiStream()
    monkeypatch.setattr(sys, "stdout", stream)
    tetera.green_tea(minutes=0)
    tetera.print_teapot()
    assert "Brewing green tea: 0 min at 70 ?C.\n" in stream.lines
    assert any("Brew several cups" in line for line in stream.lines)
    # Each line is flushed, so that it is read before the wait and not after it.
    assert stream.flushed == len(stream.lines)
    monkeypatch.setattr(sys, "stdout", None)
    tetera.green_tea(minutes=0)

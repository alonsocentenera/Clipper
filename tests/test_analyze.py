import pytest

from src.analyze import _snap_to_words

WORDS = [
    {"word": "hola", "start": 10.0, "end": 10.4},
    {"word": "mundo", "start": 10.5, "end": 11.0},
    {"word": "final", "start": 12.0, "end": 12.6},
]


def test_snap_to_words_pads_nearest_boundaries() -> None:
    start, end = _snap_to_words(10.45, 12.05, WORDS)
    assert start == pytest.approx(10.4)
    assert end == pytest.approx(12.75)


def test_snap_to_words_with_no_words_keeps_input() -> None:
    assert _snap_to_words(3.0, 9.5, []) == (3.0, 9.5)


def test_snap_to_words_clamps_start_at_zero() -> None:
    words = [{"word": "inicio", "start": 0.05, "end": 0.5}]
    start, end = _snap_to_words(0.0, 0.5, words)
    assert start == 0.0
    assert end == pytest.approx(0.65)

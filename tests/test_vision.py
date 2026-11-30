import pytest

from src.vision import _even


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (10, 10),
        (11, 10),
        (2, 2),
        (3, 2),
        (0, 2),
        (1, 2),
        (-1, 2),
        (-4, 2),
    ],
)
def test_even_returns_lower_even_value_with_floor_of_two(value: int, expected: int) -> None:
    assert _even(value) == expected

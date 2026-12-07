"""The pause policy for rate-limited provider requests."""

import pytest

from clipforge.services.rate_limits import rate_limit_delay


def test_without_a_hint_the_pause_grows_then_stays_at_one_minute() -> None:
    assert [rate_limit_delay(None, waits) for waits in range(7)] == [
        5.0,
        10.0,
        20.0,
        40.0,
        60.0,
        60.0,
        60.0,
    ]


@pytest.mark.parametrize(
    ("hint", "expected"),
    [(0.0, 1.0), (0.4, 1.0), (1.0, 1.0), (2.5, 2.5), (120.0, 120.0)],
)
def test_a_usable_hint_is_followed_with_a_one_second_minimum(hint: float, expected: float) -> None:
    assert rate_limit_delay(hint, 0) == expected
    assert rate_limit_delay(hint, 4) == expected


@pytest.mark.parametrize("hint", [120.1, 900.0, 86_400.0])
def test_a_hint_over_two_minutes_means_stop(hint: float) -> None:
    assert rate_limit_delay(hint, 0) is None

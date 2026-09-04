"""Unit tests for how the filter bar's date and time boxes become one bound.

filters._bound is a pure function taking the two widget values, deliberately:
reading st.session_state inside it would make this a Streamlit test for
arithmetic that has nothing to do with Streamlit. The widgets themselves are
covered by the AppTest suites.
"""
import datetime

import filters


def test_no_date_is_no_bound():
    assert filters._bound(None, None) is None


def test_a_time_without_a_date_is_not_a_bound():
    """A time of day does not name an instant without a day to sit in. The
    filter bar says so in a caption rather than discarding it silently."""
    assert filters._bound(None, datetime.time(14, 0)) is None


def test_a_date_alone_stays_a_date():
    """Which is what keeps the whole-day fallback in db._bound_epoch reachable
    and every pre-existing filter returning the rows it always did."""
    assert filters._bound(datetime.date(2026, 9, 1), None) == datetime.date(2026, 9, 1)


def test_a_date_and_a_time_combine_into_an_instant():
    assert filters._bound(
        datetime.date(2026, 9, 1), datetime.time(14, 30)
    ) == datetime.datetime(2026, 9, 1, 14, 30)


def test_midnight_is_a_time_like_any_other():
    """time(0, 0) is truthy in Python 3 but a falsiness check somewhere in the
    chain would drop it, silently turning "the 1st at midnight" into "the
    whole of the 1st" -- which for an upper bound is a day's difference."""
    assert filters._bound(
        datetime.date(2026, 9, 1), datetime.time(0, 0)
    ) == datetime.datetime(2026, 9, 1, 0, 0)

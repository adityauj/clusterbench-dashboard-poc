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


def _selection(**overrides):
    """A selection in the shape filters.get_selection returns, cut down to the
    keys the guard reads."""
    base = {"date_from": None, "date_to": None, "exclude_jobs_error": None}
    base.update(overrides)
    return base


def test_an_open_ended_window_is_not_a_problem():
    assert filters.selection_problem(_selection()) is None
    assert filters.selection_problem(
        _selection(date_from=datetime.date(2026, 1, 1))
    ) is None


def test_a_reversed_window_is_reported_in_the_reader_s_words():
    problem = filters.selection_problem(
        _selection(
            date_from=datetime.date(2026, 6, 1),
            date_to=datetime.date(2026, 1, 1),
        )
    )
    assert problem == "From must be on or before To."


def test_a_reversed_same_day_window_is_reported_too():
    """The message no longer says "date": with times in the bar, the dates can
    be equal and only the clock reversed, and the old wording described a
    condition that held."""
    problem = filters.selection_problem(
        _selection(
            date_from=datetime.datetime(2026, 1, 1, 18, 0),
            date_to=datetime.datetime(2026, 1, 1, 9, 0),
        )
    )
    assert problem == filters.DATE_ORDER_PROBLEM


def test_a_stored_parse_error_is_reported_when_the_window_is_fine():
    assert filters.selection_problem(
        _selection(exclude_jobs_error="Can't read that.")
    ) == "Can't read that."


def test_the_date_window_is_reported_before_a_parse_error():
    """Only one message is shown, so the order is a decision rather than an
    accident: the window is the filter the reader is more likely to be
    holding wrong, and it is the one that was there first."""
    assert filters.selection_problem(
        _selection(
            date_from=datetime.date(2026, 6, 1),
            date_to=datetime.date(2026, 1, 1),
            exclude_jobs_error="Can't read that.",
        )
    ) == filters.DATE_ORDER_PROBLEM


def test_a_selection_without_the_exclusion_key_is_still_answerable():
    """Nine of the ten pages call this before the exclusion box gives the
    selection that field at all; a KeyError here would blank every page."""
    assert filters.selection_problem(
        {"date_from": None, "date_to": None}
    ) is None

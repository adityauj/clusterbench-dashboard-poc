"""Unit tests for jobs.py -- the exclusion box's parse and filter.

No database and no Streamlit: parse takes a string and exclude takes a frame,
which is the reason they live in a module of their own rather than inside
filters.py.
"""
import pandas as pd

import jobs


def test_a_blank_box_excludes_nothing():
    assert jobs.parse("") == ((), None)
    assert jobs.parse("   ") == ((), None)
    assert jobs.parse(None) == ((), None)


def test_a_single_id_becomes_a_one_wide_range():
    """One shape reaches the filter, so there is no second code path for a
    lone id."""
    assert jobs.parse("2300") == (((2300, 2300),), None)


def test_a_range_and_a_single_id_together():
    assert jobs.parse("2100-2200,2300") == (((2100, 2200), (2300, 2300)), None)


def test_whitespace_around_tokens_and_hyphens_is_ignored():
    assert jobs.parse(" 2100 - 2200 , 2300 ") == (
        ((2100, 2200), (2300, 2300)), None
    )


def test_empty_tokens_are_ignored():
    """A doubled or trailing comma cannot hide a row, so it is not worth
    blocking a reader mid-edit over."""
    assert jobs.parse("2100,,2300,") == (((2100, 2100), (2300, 2300)), None)


def test_overlapping_ranges_are_merged():
    """Left overlapping, the excluded-row count would be honest but the
    excluded-*job* count would double-count the ids in the overlap."""
    assert jobs.parse("2100-2150,2140-2200") == (((2100, 2200),), None)


def test_adjacent_ranges_are_merged():
    assert jobs.parse("2100-2150,2151-2200") == (((2100, 2200),), None)


def test_ranges_are_sorted_however_they_were_typed():
    assert jobs.parse("2400,2100-2200") == (((2100, 2200), (2400, 2400)), None)


def test_a_range_that_counts_down_is_refused():
    ranges, error = jobs.parse("2200-2100")
    assert ranges == ()
    assert error == (
        '"2200-2100" counts down — write the lower id first.'
        " Charts unchanged until it's fixed."
    )


def test_an_en_dash_is_refused_by_name():
    """The trap case. A range pasted out of a chat window or a PDF arrives
    with an en dash, and a parser that skipped the token would draw
    unfiltered rows under a filled-in exclusion box."""
    ranges, error = jobs.parse("2100–2200")
    assert ranges == ()
    assert error == (
        'Can\'t read "2100–2200" as a job id or range.'
        " Charts unchanged until it's fixed."
    )


def test_zero_is_not_a_job_id():
    ranges, error = jobs.parse("0")
    assert ranges == ()
    assert error == (
        '"0" is not a job id — ids start at 1.'
        " Charts unchanged until it's fixed."
    )


def test_a_negative_number_is_unreadable_rather_than_out_of_range():
    """"-5" has no leading digits, so it never reaches the bounds check."""
    ranges, error = jobs.parse("-5")
    assert ranges == ()
    assert error.startswith('Can\'t read "-5" as a job id or range.')


def test_a_half_written_range_is_refused():
    """No open-ended ranges: "everything from 2100 onwards" is what the date
    window is for, and inventing a second syntax for it here would be a
    second thing to explain."""
    assert jobs.parse("2100-")[0] == ()
    assert jobs.parse("2100-")[1].startswith('Can\'t read "2100-"')


def test_letters_are_refused_by_name():
    assert jobs.parse("21OO")[1].startswith('Can\'t read "21OO"')


def test_the_first_bad_token_is_the_one_reported():
    """Left to right, so the message points at the same token the reader's eye
    reaches first."""
    error = jobs.parse("2100-2200,21OO,2200-2100")[1]
    assert '"21OO"' in error


def test_one_bad_token_discards_the_whole_list():
    """Half a filter is the failure mode worth avoiding: applying the readable
    tokens would draw a chart that is filtered, but not the way the box
    says."""
    assert jobs.parse("2100-2200,21OO")[0] == ()

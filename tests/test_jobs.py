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


def _frame(job_ids):
    """A frame with the one column the exclusion reads."""
    return pd.DataFrame({"job_id": job_ids, "benchmark_score": range(len(job_ids))})


def test_no_ranges_returns_the_frame_untouched():
    frame = _frame([1, 2, 3])
    kept, excluded = jobs.exclude(frame, ())
    assert list(kept["job_id"]) == [1, 2, 3]
    assert excluded == jobs.Excluded(rows=0, jobs=0, requested=False)


def test_a_range_drops_its_rows_inclusively():
    """Both endpoints belong to the range: "2100-2200" reads as a batch, and a
    reader who meant to keep 2200 would have written 2199."""
    kept, excluded = jobs.exclude(
        _frame([2099, 2100, 2150, 2200, 2201]), ((2100, 2200),)
    )
    assert list(kept["job_id"]) == [2099, 2201]
    assert excluded.rows == 3
    assert excluded.jobs == 3


def test_several_ranges_are_applied_together():
    kept, _ = jobs.exclude(
        _frame([1, 2100, 2300, 2450, 9999]),
        ((2100, 2200), (2300, 2300), (2400, 2500)),
    )
    assert list(kept["job_id"]) == [1, 9999]


def test_the_job_count_is_the_ids_present_not_the_width_of_the_range():
    """Excluding a hundred-wide range when nine of those jobs ran must report
    nine. The width of the range is not information about this selection."""
    _kept, excluded = jobs.exclude(_frame([2100, 2100, 2105]), ((2100, 2200),))
    assert excluded.rows == 3
    assert excluded.jobs == 2


def test_ranges_that_match_nothing_are_still_a_request():
    """Which is how the caption can say the ranges missed rather than saying
    nothing at all and leaving a filled-in box looking effective."""
    kept, excluded = jobs.exclude(_frame([1, 2]), ((2100, 2200),))
    assert list(kept["job_id"]) == [1, 2]
    assert excluded == jobs.Excluded(rows=0, jobs=0, requested=True)


def test_an_exclusion_can_empty_the_frame():
    kept, excluded = jobs.exclude(_frame([2100, 2101]), ((2100, 2200),))
    assert kept.empty
    assert excluded.rows == 2


def test_an_already_empty_frame_is_handled():
    """Powercap can hand over an empty frame, and a page that raised here
    would replace the whole selection with a traceback."""
    kept, excluded = jobs.exclude(_frame([]), ((2100, 2200),))
    assert kept.empty
    assert excluded == jobs.Excluded(rows=0, jobs=0, requested=True)


def test_the_counts_are_plain_ints():
    """A numpy integer formats the same but compares oddly and would reach a
    caption's ":," format as something to be trusted rather than checked."""
    _kept, excluded = jobs.exclude(_frame([2100]), ((2100, 2200),))
    assert type(excluded.rows) is int
    assert type(excluded.jobs) is int

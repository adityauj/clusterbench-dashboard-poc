"""Unit tests for panels.exclusion_note's wording.

The caption is drawn by Streamlit, so the drawing itself is covered by the
AppTest suites; what is worth pinning here is the text, because a count with
the wrong noun beside it is how a reader mistrusts the number.
"""
import jobs
import panels


def _drawn(monkeypatch, excluded):
    """The captions exclusion_note draws for one Excluded, in order."""
    captions = []
    monkeypatch.setattr(panels.st, "caption", captions.append)
    panels.exclusion_note(excluded)
    return captions


def test_an_empty_box_draws_nothing(monkeypatch):
    """A caption reading "0 rows excluded" under every chart on every page
    would be furniture, not information."""
    assert _drawn(monkeypatch, jobs.Excluded(0, 0, requested=False)) == []


def test_ranges_that_matched_nothing_say_so(monkeypatch):
    """Otherwise a filled-in box that missed sits there looking effective."""
    assert _drawn(monkeypatch, jobs.Excluded(0, 0, requested=True)) == [
        "No rows matched the excluded job ids."
    ]


def test_the_counts_are_reported_with_thousands_separators(monkeypatch):
    assert _drawn(monkeypatch, jobs.Excluded(1412, 37, requested=True)) == [
        "37 jobs, 1,412 rows excluded"
    ]


def test_one_job_and_one_row_are_singular(monkeypatch):
    assert _drawn(monkeypatch, jobs.Excluded(1, 1, requested=True)) == [
        "1 job, 1 row excluded"
    ]


def test_one_job_can_carry_several_rows(monkeypatch):
    """The common case: measured 2026-09-04, results.db averages four or five
    rows per job."""
    assert _drawn(monkeypatch, jobs.Excluded(5, 1, requested=True)) == [
        "1 job, 5 rows excluded"
    ]

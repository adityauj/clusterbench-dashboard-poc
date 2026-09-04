"""The CSV export button every page carries.

One button, one file shape, on all nine pages: the rows behind what is on
screen, written with results.db's own column names in results.db's own order
(db.ROW_COLUMNS). Anything a page added for its own drawing is dropped -- the
Histograms `group` label, the Interconnect `node_a`/`node_b`/`link` split --
because the file is meant to load back against the table it came from rather
than to mirror one page's internals.

Which rows a page hands over is the frame its charts are built from:

  * after the exclusions a page makes because the data cannot be read -- the
    Powercap rows whose cap level is ambiguous, the Interconnect rows that do
    not name exactly two nodes. Those are already off the screen and already
    reported in a warning, and a file holding rows the page has just told the
    reader it threw away would be a second, contradictory answer.
  * before Top X, "Rank by" and "Show zeros". Those three narrow or reorder
    what is *drawn* from a selection that has already been made; none of them
    is a filter, so none of them changes the file. The button's help text says
    so, because "Top 10" beside an export button plainly invites the other
    reading.

Streamlit's download_button wants the bytes up front -- there is no callback
that produces them on click -- so the CSV is encoded on every rerun of a page
that has data. Measured 2026-08-08 against the real results.db: the widest
selection the dashboard can make, every partition crossed with every benchmark
(69,251 rows), encodes in 0.23 s and weighs 5.9 MB, and the widest single
(partition, benchmark) pair is a fifth of that. Caching would mean hashing the
frame on every rerun to discover whether it had changed, which is not
obviously cheaper than re-encoding it.
"""
import datetime

import streamlit as st

import db

# What a filename may contain; everything else becomes "_". Partition, node
# and benchmark names come out of the database, so the set is a whitelist
# rather than a list of characters to strip: a name carrying a slash would
# otherwise reach the browser's save dialog as a path.
SAFE_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789-_."
)

# How many selected values the filename spells out before it summarises the
# rest as a count. A multiselect holding forty nodes would otherwise build a
# filename longer than a filesystem will accept.
MAX_NAMED_VALUES = 3

# Which filters the filename records, in the order the filter bar shows them:
# what machine, what benchmark, which node. Cap level and the date window are
# appended after these by filename().
NAMED_FILTERS = ("partition", "benchmark", "node")

PREFIX = "clusterbench"

LABEL = "Export CSV"

HELP = (
    "Downloads the rows behind this page as they are stored in results.db — "
    "same column names, same order. The filter bar decides what is in the "
    "file; Top X, Rank by and Show zeros do not, because they change what is "
    "drawn rather than what was selected."
)


def _clean(value):
    """One value as a filename fragment."""
    return "".join(
        character if character in SAFE_CHARACTERS else "_"
        for character in str(value)
    ).strip("_")


def _as_values(value):
    """A selection as a list, whatever shape the widget stored it in.

    Mirrors filters._as_list: a single-select page stores a scalar and a
    multi-select page stores a tuple, and this module is handed both. Empty
    strings are dropped alongside None -- gpu_id aside, a filter value is
    never legitimately blank, and a blank one would contribute a bare "_" to
    the filename.
    """
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [item for item in value if item is not None and item != ""]
    return [value]


def _fragment(value):
    """The filename fragment for one filter, or None when it is unset.

    A filter holding more values than MAX_NAMED_VALUES names the first few and
    counts the rest, so the fragment stays bounded however wide the selection
    is. The named ones are the first in the stored order, which is the order
    the reader picked them in.
    """
    values = _as_values(value)
    if not values:
        return None
    named = [_clean(item) for item in values[:MAX_NAMED_VALUES]]
    remaining = len(values) - len(named)
    if remaining:
        named.append(f"and{remaining}more")
    return "-".join(part for part in named if part)


def _bound_text(value):
    """One date bound as a filename fragment.

    A bare date reads as the day it is. A bound carrying a time of day reads
    as the instant, with a "T" between the two halves and a hyphen inside the
    clock: a colon is illegal in a Windows filename, and str(datetime) would
    reach _clean as a space and two colons and come back as underscores.

    datetime is tested for first because it is a subclass of date -- the
    other order would format every instant as a bare day.
    """
    if isinstance(value, datetime.datetime):
        return value.strftime("%Y-%m-%dT%H-%M")
    return value.strftime("%Y-%m-%d")


def _dates(selection):
    """The date window as a filename fragment, or None when neither bound is
    set. An open end reads "start" or "end" rather than being omitted, so that
    a file bounded on one side cannot be mistaken for one bounded on the
    other."""
    date_from = selection.get("date_from")
    date_to = selection.get("date_to")
    if date_from is None and date_to is None:
        return None
    lower = _bound_text(date_from) if date_from is not None else "start"
    upper = _bound_text(date_to) if date_to is not None else "end"
    return f"{lower}_to_{upper}"


def _excluded(selection):
    """The job-id exclusion as a filename fragment, or None when there is none.

    Ranges read the way they were typed -- "2100-2200", a lone id bare -- and
    are joined with underscores, since the hyphen is already spoken for
    inside a range.

    Bounded like every other filter fragment: past MAX_NAMED_VALUES ranges it
    names the first few and counts the rest, so a reader excluding twenty
    batches still gets a name a filesystem will accept.
    """
    ranges = selection.get("exclude_jobs") or ()
    if not ranges:
        return None
    named = [
        str(lower) if lower == upper else f"{lower}-{upper}"
        for lower, upper in ranges[:MAX_NAMED_VALUES]
    ]
    remaining = len(ranges) - len(named)
    if remaining:
        named.append(f"and{remaining}more")
    return "excl" + "_".join(named)


def filename(page, selection):
    """What the downloaded file is called.

    Built from the selection rather than from a clock: two exports of the same
    filtered view produce the same name, which is what lets a reader tell
    whether they already have the file, and what makes this testable at all.
    The browser is left to disambiguate a genuine repeat download, which it
    does by suffixing a counter.

    The page name leads because it is what distinguishes two files whose
    filters read identically but whose rows do not: cap mode is declared in a
    page's Spec rather than by a widget, so it is nowhere in the selection,
    and only "powercap" in the name separates the capped slice from the
    uncapped one. The chosen cap levels are spelled out after the widgets that
    do appear, since they are the one filter whose bare integers say nothing
    on their own.

    The exclusion comes last because it is the one filter that says what is
    *not* in the file, and reading it after the window that says what is
    keeps the name in the order the bar is in.
    """
    parts = [PREFIX, _clean(page)]
    for name in NAMED_FILTERS:
        fragment = _fragment(selection.get(name))
        if fragment:
            parts.append(fragment)
    cap_fragment = _fragment(selection.get("power_cap"))
    if cap_fragment:
        parts.append(f"cap{cap_fragment}W")
    dates = _dates(selection)
    if dates:
        parts.append(_clean(dates))
    excluded = _excluded(selection)
    if excluded:
        parts.append(_clean(excluded))
    return "-".join(parts) + ".csv"


def to_csv(frame):
    """The frame as CSV bytes, carrying results.db's columns and no others.

    Selected by db.ROW_COLUMNS rather than by "whichever columns are present",
    so a page handing over something that is not a get_rows result raises here
    instead of silently writing a file missing a column. The index is not
    written: it is a pandas row number, not data, and a page that filtered
    rows out would export a gappy one.

    Nothing is reformatted on the way out. DuckDB returns the two cap columns
    as pandas' nullable Int32, so a NULL cap writes as an empty field and a
    real one as a bare integer -- reformatting them as floats or filling them
    with a sentinel would make the file disagree with the table it claims to
    mirror.
    """
    return frame[list(db.ROW_COLUMNS)].to_csv(index=False).encode("utf-8")


def button(page, frame, selection, key=None):
    """Renders the export button for one page.

    `key` defaults to the page name, which is unique across the app -- the
    pages are separate scripts and only one runs at a time, but Streamlit keys
    live in one session-wide namespace, so a shared literal would collide the
    moment two of them were ever rendered together.
    """
    st.download_button(
        LABEL,
        data=to_csv(frame),
        file_name=filename(page, selection),
        mime="text/csv",
        key=key or f"export_{page}",
        help=HELP,
    )

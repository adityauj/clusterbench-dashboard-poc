"""Unit tests for export.py, against constructed frames.

The CSV shaping and the filename are pure functions with no database and no
Streamlit, so the frames here are written by hand in the manner of
test_pairs.py. export.button itself is a Streamlit widget and is covered by
the AppTest suites, which exercise it on the real pages against the real
results.db.
"""
import csv
import datetime
import io

import pandas as pd
import pytest

import db
import export


def _row(**overrides):
    """One results.db row, with every column the pages read.

    Built from db.ROW_COLUMNS rather than from a literal dict, so a column
    added to the query cannot leave this fixture silently one column short of
    the thing under test.
    """
    row = {name: 1 for name in db.ROW_COLUMNS}
    row.update(
        partition="a100",
        node_name="a0121",
        benchmark_name="HPL",
        gpu_id="",
    )
    row.update(overrides)
    return row


def _frame(rows=1, **overrides):
    return pd.DataFrame([_row(**overrides) for _ in range(rows)])


def _read(payload):
    """The exported bytes back as a header row plus data rows."""
    return list(csv.reader(io.StringIO(payload.decode("utf-8"))))


# --- the columns ---


def test_the_header_is_the_results_db_columns_in_order():
    """The one promise the file makes: it loads back against the table it came
    from. A different name or a different order breaks that silently."""
    header, *_ = _read(export.to_csv(_frame()))
    assert header == list(db.ROW_COLUMNS)


def test_columns_a_page_added_for_its_own_drawing_are_dropped():
    """Histograms assigns `group`, Interconnect assigns node_a/node_b/link.
    Neither is a column of results.db, so neither belongs in the file."""
    frame = _frame().assign(group="a100 · HPL", node_a="a", node_b="b", link="a ↔ b")
    header, *_ = _read(export.to_csv(frame))
    assert header == list(db.ROW_COLUMNS)


def test_a_frame_missing_a_results_db_column_raises():
    """Loud rather than a file that is quietly one column short. Every page
    hands over a get_rows result, so this cannot happen without a bug."""
    frame = _frame().drop(columns=["temperature_c"])
    with pytest.raises(KeyError):
        export.to_csv(frame)


def test_the_pandas_index_is_not_written():
    """A page that filtered rows out -- Powercap, Interconnect -- carries a
    gappy index, and writing it would put row numbers in the first column."""
    frame = _frame(rows=3).iloc[[0, 2]]
    header, *rows = _read(export.to_csv(frame))
    assert len(header) == len(db.ROW_COLUMNS)
    assert all(len(row) == len(db.ROW_COLUMNS) for row in rows)


def test_every_row_of_the_frame_is_written():
    _header, *rows = _read(export.to_csv(_frame(rows=4)))
    assert len(rows) == 4


# --- the values ---


def test_a_null_cap_writes_an_empty_field_and_a_real_one_writes_a_bare_integer():
    """DuckDB returns the cap columns as pandas' nullable Int32. A NULL cap is
    the uncapped era and must not become 0, and a real cap must not gain a
    ".0" -- both would make the file disagree with the table."""
    frame = _frame(rows=2)
    frame["cpu_power_cap"] = pd.array([None, 0], dtype="Int32")
    frame["gpu_power_cap"] = pd.array([None, 600], dtype="Int32")

    _header, first, second = _read(export.to_csv(frame))
    columns = list(db.ROW_COLUMNS)
    assert first[columns.index("cpu_power_cap")] == ""
    assert first[columns.index("gpu_power_cap")] == ""
    assert second[columns.index("cpu_power_cap")] == "0"
    assert second[columns.index("gpu_power_cap")] == "600"


def test_a_comma_joined_node_name_survives_as_one_field():
    """The Interconnect page exports pair rows, whose node_name holds both
    endpoints separated by the character the file is delimited with."""
    frame = _frame(node_name="f0122,f0123")
    _header, row = _read(export.to_csv(frame))
    assert row[list(db.ROW_COLUMNS).index("node_name")] == "f0122,f0123"


# --- the filename ---


def _selection(**overrides):
    """A selection in the shape filters.get_selection returns."""
    base = {
        "partition": None, "benchmark": None, "node": None, "power_cap": None,
        "date_from": None, "date_to": None, "exclude_jobs": (),
    }
    base.update(overrides)
    return base


def test_the_filename_names_the_page_and_the_chosen_filters():
    name = export.filename(
        "node", _selection(partition="a100", benchmark="HPL", node="a0121")
    )
    assert name == "clusterbench-node-a100-HPL-a0121.csv"


def test_an_unset_filter_leaves_nothing_behind_in_the_filename():
    """A page without a Node widget stores None, and an empty multiselect
    stores an empty tuple. Neither may contribute a stray separator."""
    name = export.filename(
        "timeline", _selection(partition="a100", benchmark="HPL", node=())
    )
    assert name == "clusterbench-timeline-a100-HPL.csv"


def test_a_multiselect_names_several_values():
    name = export.filename(
        "histograms",
        _selection(partition=("a100", "a40"), benchmark=("HPL",)),
    )
    assert name == "clusterbench-histograms-a100-a40-HPL.csv"


def test_a_wide_selection_is_summarised_rather_than_spelled_out():
    """Forty selected nodes would otherwise build a filename no filesystem
    accepts."""
    name = export.filename(
        "correlation",
        _selection(
            partition="a100", benchmark="HPL",
            node=tuple(f"a{i:04d}" for i in range(40)),
        ),
    )
    assert name.endswith("-and37more.csv")
    assert len(name) < 100


def test_the_cap_levels_are_labelled_with_their_unit():
    """Bare integers in a filename say nothing about what they measure."""
    name = export.filename(
        "powercap",
        _selection(partition="h100", benchmark="GPU_DGEMM", power_cap=(300, 600)),
    )
    assert name == "clusterbench-powercap-h100-GPU_DGEMM-cap300-600W.csv"


def test_the_date_window_is_in_the_filename():
    name = export.filename(
        "timeline",
        _selection(
            partition="a100", benchmark="HPL",
            date_from=datetime.date(2026, 1, 1),
            date_to=datetime.date(2026, 1, 31),
        ),
    )
    assert name.endswith("-2026-01-01_to_2026-01-31.csv")


def test_a_half_open_window_names_the_open_end():
    """Omitting it would make a file bounded below indistinguishable from one
    bounded above."""
    below = export.filename(
        "timeline", _selection(date_from=datetime.date(2026, 1, 1))
    )
    above = export.filename(
        "timeline", _selection(date_to=datetime.date(2026, 1, 1))
    )
    assert below.endswith("-2026-01-01_to_end.csv")
    assert above.endswith("-start_to_2026-01-01.csv")
    assert below != above


def test_a_filter_value_cannot_put_a_path_separator_in_the_filename():
    """Partition and node names come out of the database, so the filename
    sanitises rather than trusts them."""
    name = export.filename("node", _selection(partition="a/../b", node="x y"))
    assert "/" not in name
    assert " " not in name
    assert name.endswith(".csv")


def test_the_same_selection_always_produces_the_same_filename():
    """Built from the selection, not from a clock: a reader re-exporting an
    unchanged view should be able to tell they already have the file."""
    selection = _selection(partition="a100", benchmark="HPL")
    assert export.filename("node", selection) == export.filename("node", selection)


def test_two_pages_over_one_selection_do_not_collide():
    """Powercap reads the capped slice and Timeline the uncapped one. Cap mode
    lives in a page's Spec rather than in the selection, so the page name is
    the only thing separating the two files."""
    selection = _selection(partition="h100", benchmark="GPU_DGEMM")
    assert export.filename("powercap", selection) != export.filename(
        "timeline", selection
    )


def test_a_time_of_day_is_in_the_filename():
    """Two exports of the same filtered view must still produce the same
    name, and a window narrowed to an afternoon is a different view."""
    name = export.filename(
        "timeline",
        _selection(
            date_from=datetime.datetime(2026, 1, 1, 14, 0),
            date_to=datetime.datetime(2026, 1, 31, 18, 30),
        ),
    )
    assert name.endswith("-2026-01-01T14-00_to_2026-01-31T18-30.csv")


def test_the_time_is_written_without_a_colon():
    """A colon is illegal in a Windows filename, and a name a reader cannot
    keep defeats the point of building it from the selection."""
    name = export.filename(
        "timeline", _selection(date_from=datetime.datetime(2026, 1, 1, 14, 0))
    )
    assert ":" not in name


def test_a_window_can_be_dated_on_one_side_and_timed_on_the_other():
    """The bar allows it: a date with its time box blank stays a date."""
    name = export.filename(
        "timeline",
        _selection(
            date_from=datetime.date(2026, 1, 1),
            date_to=datetime.datetime(2026, 1, 31, 18, 30),
        ),
    )
    assert name.endswith("-2026-01-01_to_2026-01-31T18-30.csv")


def test_the_exclusion_is_in_the_filename():
    """Two exports of the same filtered view produce the same name, and a
    view with a batch excluded is a different view."""
    name = export.filename(
        "timeline",
        _selection(
            partition="a100", benchmark="HPL",
            exclude_jobs=((2100, 2200), (2300, 2300)),
        ),
    )
    assert name == "clusterbench-timeline-a100-HPL-excl2100-2200_2300.csv"


def test_no_exclusion_leaves_nothing_behind_in_the_filename():
    name = export.filename("timeline", _selection(partition="a100"))
    assert "excl" not in name


def test_a_wide_exclusion_names_the_first_few_and_counts_the_rest():
    """Bounded like every other filter fragment: twenty batches would
    otherwise build a name longer than a filesystem accepts."""
    name = export.filename(
        "timeline",
        _selection(
            exclude_jobs=(
                (1, 2), (10, 20), (30, 40), (50, 60), (70, 80),
            ),
        ),
    )
    assert name.endswith("-excl1-2_10-20_30-40_and2more.csv")

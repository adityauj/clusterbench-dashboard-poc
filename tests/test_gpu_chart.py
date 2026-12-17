"""Coverage for charts.build_gpu_timeline, one cell of the GPU page's grid.

Synthetic frames, for the reason test_gpu.py gives: each case here is a rule
about what the cell draws, and a frame built to state the rule states it more
clearly than a live selection that happens to contain it.

Traces are identified by name rather than by index. Adding the reference line
or the flag markers shifts every index, and an index-based assertion would
then fail somewhere unrelated to what changed.
"""
import pandas as pd
import pytest

import charts


def frame(rows):
    return pd.DataFrame(
        rows,
        columns=["node_name", "job_id", "epoch_timestamp", "gpu_id", "metric"],
    )


def two_clean_runs():
    """One node, two GPUs, two runs, nothing more than 5% out."""
    return frame([
        ("n1", 1, 100, "GPU0", 100.0), ("n1", 1, 100, "GPU1", 101.0),
        ("n1", 2, 200, "GPU0", 100.0), ("n1", 2, 200, "GPU1", 102.0),
    ])


def named(fig, name):
    return [t for t in fig.data if t.name == name]


def test_one_trace_per_gpu():
    fig = charts.build_gpu_timeline(
        two_clean_runs(), "metric", "Metric", ["GPU0", "GPU1"]
    )
    assert named(fig, "GPU0") and named(fig, "GPU1")


def test_a_gpu_keeps_its_colour_across_two_cells():
    """The grid puts five cells in a row and ten rows on a page, and a colour
    that meant GPU0 in one cell and GPU2 in the next would make the whole
    grid unreadable. The palette is keyed on the page-wide gpu_ids list, so a
    node missing a GPU must not shift the remaining colours."""
    order = ["GPU0", "GPU1", "GPU2"]
    full = charts.build_gpu_timeline(frame([
        ("n1", 1, 100, "GPU0", 100.0), ("n1", 1, 100, "GPU1", 101.0),
        ("n1", 1, 100, "GPU2", 102.0),
    ]), "metric", "Metric", order)
    missing = charts.build_gpu_timeline(frame([
        ("n2", 1, 100, "GPU0", 100.0), ("n2", 1, 100, "GPU2", 102.0),
    ]), "metric", "Metric", order)
    assert (
        named(full, "GPU2")[0].line.color == named(missing, "GPU2")[0].line.color
    )


def test_the_reference_line_follows_the_per_run_median():
    fig = charts.build_gpu_timeline(frame([
        ("n1", 1, 100, "GPU0", 10.0), ("n1", 1, 100, "GPU1", 30.0),
        ("n1", 2, 200, "GPU0", 50.0), ("n1", 2, 200, "GPU1", 70.0),
    ]), "metric", "Metric", ["GPU0", "GPU1"])
    assert list(named(fig, charts.REFERENCE_NAME)[0].y) == [20.0, 60.0]


def test_a_typed_reference_draws_a_flat_line():
    fig = charts.build_gpu_timeline(
        frame([
            ("n1", 1, 100, "GPU0", 10.0), ("n1", 2, 200, "GPU0", 50.0),
        ]),
        "metric", "Metric", ["GPU0"], reference=40.0,
    )
    assert list(named(fig, charts.REFERENCE_NAME)[0].y) == [40.0, 40.0]


def test_the_band_spans_the_threshold_either_side_of_the_reference():
    """Out along the upper edge and back along the lower, one closed polygon
    -- the shape charts._band_runs already uses for the Node page's band."""
    fig = charts.build_gpu_timeline(
        frame([("n1", 1, 100, "GPU0", 100.0)]),
        "metric", "Metric", ["GPU0"], reference=100.0, threshold_pct=10.0,
    )
    band = named(fig, charts.BAND_NAME)[0]
    # approx, not equality: 100 * (1 + 10/100) is 110.00000000000001 in
    # binary floating point, and pinning the artefact would make this test
    # about IEEE 754 rather than about the band.
    assert sorted(band.y) == pytest.approx([90.0, 110.0])


def test_a_deviating_gpu_gets_a_flag_marker_at_its_own_value():
    fig = charts.build_gpu_timeline(frame([
        ("n1", 1, 100, "GPU0", 100.0), ("n1", 1, 100, "GPU1", 100.0),
        ("n1", 1, 100, "GPU2", 130.0),
    ]), "metric", "Metric", ["GPU0", "GPU1", "GPU2"])
    flags = named(fig, charts.FLAG_NAME)[0]
    assert list(flags.y) == [130.0]
    assert flags.mode == "markers"


def test_a_clean_selection_draws_no_flag_trace():
    """An empty marker trace would still put an entry in the hover and imply
    a finding the data does not carry."""
    fig = charts.build_gpu_timeline(
        two_clean_runs(), "metric", "Metric", ["GPU0", "GPU1"]
    )
    assert named(fig, charts.FLAG_NAME) == []


def test_an_all_zero_metric_gives_the_labelled_empty_panel():
    """A blank cell and a broken cell look identical on screen. Memory power
    reads zero on whole partitions here, so this is the common case."""
    fig = charts.build_gpu_timeline(frame([
        ("n1", 1, 100, "GPU0", 0.0), ("n1", 1, 100, "GPU1", 0.0),
    ]), "metric", "Metric", ["GPU0", "GPU1"])
    assert fig.data == ()
    assert charts.NO_DATA_TEXT in fig.layout.annotations[0].text


def test_rows_with_no_timestamp_are_not_drawn_at_the_epoch():
    """epoch_timestamp = 0 is a capture bug. Plotted, it would put a point at
    1970 and stretch every cell on the page across fifty-six years."""
    fig = charts.build_gpu_timeline(frame([
        ("n1", 1, 0, "GPU0", 100.0), ("n1", 1, 0, "GPU1", 101.0),
        ("n1", 2, 200, "GPU0", 100.0), ("n1", 2, 200, "GPU1", 101.0),
    ]), "metric", "Metric", ["GPU0", "GPU1"])
    assert len(named(fig, "GPU0")[0].x) == 1


def test_hide_zeros_leaves_the_traces_unchanged():
    """usable() drops the zero from the traces as well as the statistics, so
    the toggle changes nothing on this page's cells. That is the point worth
    pinning: a future edit that started plotting zeros here would break this
    test rather than quietly put a dive to the axis in fifty panels."""
    with_zero = frame([
        ("n1", 1, 100, "GPU0", 100.0), ("n1", 1, 100, "GPU1", 101.0),
        ("n1", 2, 200, "GPU0", 0.0), ("n1", 2, 200, "GPU1", 101.0),
    ])
    shown = charts.build_gpu_timeline(
        with_zero, "metric", "Metric", ["GPU0", "GPU1"], hide_zeros=False
    )
    hidden = charts.build_gpu_timeline(
        with_zero, "metric", "Metric", ["GPU0", "GPU1"], hide_zeros=True
    )
    assert len(named(shown, "GPU0")[0].x) == len(named(hidden, "GPU0")[0].x) == 1


def test_the_cell_carries_no_legend():
    """Eight legend entries would swamp a 260-pixel chart. The page prints one
    colour key instead."""
    fig = charts.build_gpu_timeline(
        two_clean_runs(), "metric", "Metric", ["GPU0", "GPU1"]
    )
    assert fig.layout.showlegend is False


def test_the_cell_is_a_fixed_height():
    fig = charts.build_gpu_timeline(
        two_clean_runs(), "metric", "Metric", ["GPU0", "GPU1"]
    )
    assert fig.layout.height == charts.GPU_CELL_HEIGHT


def test_the_value_axis_starts_at_zero():
    """Left to fit its data, a stable node's half-percent of drift would fill
    the cell and read as a collapse -- the reason build_timeline anchors too."""
    fig = charts.build_gpu_timeline(
        two_clean_runs(), "metric", "Metric", ["GPU0", "GPU1"]
    )
    assert fig.layout.yaxis.rangemode == "tozero"

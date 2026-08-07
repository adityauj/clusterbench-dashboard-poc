import pandas as pd

import charts

# Two GPUs reporting at three timestamps. GPU0's last reading is a zero --
# a sensor that reported nothing, which stays on the chart but must not move
# the median.
GPU_ROWS = pd.DataFrame({
    "epoch_timestamp": [100, 100, 200, 200, 300, 300],
    "gpu_id": ["GPU0", "GPU1", "GPU0", "GPU1", "GPU0", "GPU1"],
    "temperature_c": [50.0, 52.0, 51.0, 55.0, 0.0, 54.0],
})

# A CPU benchmark: gpu_id is an empty string, one row per timestamp.
CPU_ROWS = pd.DataFrame({
    "epoch_timestamp": [100, 200, 300, 400],
    "gpu_id": ["", "", "", ""],
    "temperature_c": [40.0, 42.0, 41.0, 43.0],
})


def _named(fig):
    return [t.name for t in fig.data]


def test_one_trace_per_gpu_plus_the_rolling_median():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    assert "GPU0" in _named(fig)
    assert "GPU1" in _named(fig)
    assert any("rolling median" in (n or "") for n in _named(fig))


def test_gpu_traces_are_lines_with_markers():
    # Some nodes contribute a handful of runs; a six-point line without
    # markers reads as a continuous signal it is not.
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    gpu_traces = [t for t in fig.data if t.name in ("GPU0", "GPU1")]
    assert len(gpu_traces) == 2
    for trace in gpu_traces:
        assert trace.mode == "lines+markers"


def test_gpu_colours_come_from_viridis():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    by_name = {t.name: t for t in fig.data}
    assert by_name["GPU0"].line.color == "rgb(68, 1, 84)"
    assert by_name["GPU1"].line.color == "rgb(253, 231, 37)"


def test_median_toggle_collapses_the_gpus_to_one_trace_and_a_band():
    fig = charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature", gpu_median=True
    )
    assert "GPU0" not in _named(fig)
    assert "median across GPUs" in _named(fig)
    band = [t for t in fig.data if t.fill == "toself"]
    assert len(band) == 1


def test_the_band_spans_the_per_timestamp_min_and_max():
    fig = charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature", gpu_median=True
    )
    band = next(t for t in fig.data if t.fill == "toself")
    # One closed polygon: out along the per-timestamp minima and back along
    # the maxima in reverse. At t=300 GPU0's 0.0 is a dead sensor, not a
    # reading, so the real minimum and maximum there are both 54 (GPU1's
    # value) -- not 0 and 54, which is what a zero-contaminated min would
    # give.
    assert list(band.y) == [50.0, 51.0, 54.0, 54.0, 55.0, 52.0]
    times = [t.x for t in fig.data if t.name == "median across GPUs"][0]
    assert list(band.x) == list(times) + list(times)[::-1]


def test_a_cpu_benchmark_draws_a_single_trace():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    data_traces = [t for t in fig.data if "rolling" not in (t.name or "")]
    assert len(data_traces) == 1
    assert data_traces[0].mode == "lines+markers"


def test_a_cpu_benchmark_hides_the_legend():
    # One line needs no key; the GPU case does.
    assert charts.build_timeline(
        CPU_ROWS, "temperature_c", "Temperature"
    ).layout.showlegend is False
    assert charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature"
    ).layout.showlegend is True


def test_the_median_line_is_horizontal_dashed_and_ignores_zeros():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    # Non-zero values are 50, 52, 51, 55, 54 -> median 52.
    assert len(fig.layout.shapes) == 1
    shape = fig.layout.shapes[0]
    assert shape.y0 == 52.0
    assert shape.y1 == 52.0
    assert shape.line.dash == "dash"


def test_the_median_line_is_labelled():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    assert "median = 52.0" in [a.text for a in fig.layout.annotations]


def test_no_median_line_when_every_reading_is_zero():
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 200],
        "gpu_id": ["", ""],
        "temperature_c": [0.0, 0.0],
    })
    fig = charts.build_timeline(frame, "temperature_c", "Temperature")
    assert len(fig.layout.shapes) == 0
    # The zeros are still drawn: they are real rows.
    assert list(fig.data[0].y) == [0.0, 0.0]


def test_the_x_axis_is_utc_time():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    assert fig.layout.xaxis.title.text == "Time (UTC)"
    assert str(fig.data[0].x[0]).startswith("1970-01-01")


def test_the_axes_and_title_carry_the_metric_label():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    assert fig.layout.title.text == "Temperature"
    assert fig.layout.yaxis.title.text == "Temperature"


def test_it_uses_the_light_plotly_template():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    assert fig.layout.template.layout.plot_bgcolor == "white"


def test_rows_are_drawn_in_time_order_whatever_order_they_arrive_in():
    shuffled = CPU_ROWS.iloc[[2, 0, 3, 1]].reset_index(drop=True)
    fig = charts.build_timeline(shuffled, "temperature_c", "Temperature")
    assert list(fig.data[0].y) == [40.0, 42.0, 41.0, 43.0]


def test_the_median_across_gpus_excludes_dead_sensor_zeros():
    # At t=300 GPU0 reports 0.0 (no reading) and GPU1 reports 54.0. Including
    # the zero gives median(0.0, 54.0) = 27.0 -- a value no GPU reported, and
    # half what the horizontal median line in the same figure says.
    fig = charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature", gpu_median=True
    )
    mid = next(t for t in fig.data if t.name == "median across GPUs")
    assert list(mid.y) == [51.0, 53.0, 54.0]


def test_the_band_excludes_dead_sensor_zeros():
    # A single timestamp where one GPU is dead (0.0) and the other reports
    # normally: the band's lo and hi must both be the real reading, not the
    # zero. A fixture of its own, distinct from GPU_ROWS (used by the shape
    # test below), so the two tests do not pin a byte-identical list for two
    # different reasons.
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 100],
        "gpu_id": ["GPU0", "GPU1"],
        "temperature_c": [0.0, 42.0],
    })
    fig = charts.build_timeline(frame, "temperature_c", "Temperature", gpu_median=True)
    band = next(t for t in fig.data if t.fill == "toself")
    assert list(band.y) == [42.0, 42.0]


def test_the_rolling_median_excludes_dead_sensor_zeros():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    rolling = next(t for t in fig.data if "rolling median" in (t.name or ""))
    assert list(rolling.y) == [51.0, 52.0, 53.0]


def test_a_timestamp_with_no_reading_at_all_becomes_a_gap():
    # Every GPU silent at one timestamp: no median to draw, so the line breaks
    # rather than diving to zero and back. The band must break there too --
    # bridging it (one polygon spanning both timestamps) would draw a spread
    # for t=200, which was never measured. With only t=100 having a median,
    # there is exactly one run of one timestamp: a zero-width polygon at
    # t=100's own x-coordinate.
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 100, 200, 200],
        "gpu_id": ["GPU0", "GPU1", "GPU0", "GPU1"],
        "temperature_c": [50.0, 52.0, 0.0, 0.0],
    })
    fig = charts.build_timeline(
        frame, "temperature_c", "Temperature", gpu_median=True
    )
    mid = next(t for t in fig.data if t.name == "median across GPUs")
    assert list(mid.y) == [51.0, None]

    bands = [t for t in fig.data if t.fill == "toself"]
    assert len(bands) == 1
    t100 = mid.x[0]
    assert list(bands[0].x) == [t100, t100]
    assert list(bands[0].y) == [50.0, 52.0]


def test_per_gpu_traces_still_plot_their_zeros():
    # The policy is "zeros stay in the charts, excluded from every statistic".
    # The per-GPU lines are the chart.
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    gpu0 = next(t for t in fig.data if t.name == "GPU0")
    assert list(gpu0.y) == [50.0, 51.0, 0.0]


def test_gpu_ids_are_matched_after_normalising_the_column():
    # A non-string gpu_id column used to produce a full legend with empty
    # traces: the id list was stringified, the row filter was not.
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 100, 200, 200],
        "gpu_id": [0, 1, 0, 1],
        "temperature_c": [1.0, 2.0, 3.0, 4.0],
    })
    fig = charts.build_timeline(frame, "temperature_c", "Temperature")
    by_name = {t.name: t for t in fig.data}
    assert list(by_name["0"].y) == [1.0, 3.0]
    assert list(by_name["1"].y) == [2.0, 4.0]


def test_whitespace_only_gpu_ids_do_not_become_a_trace():
    # Regression guard, not coverage of the dtype-normalisation fix: this
    # gpu_id column is already all-whitespace strings, which the pre-fix
    # `_gpu_ids` (guarding with `if v.strip()`) also excluded correctly -- see
    # test_gpu_ids_are_matched_after_normalising_the_column for a column that
    # actually exercises the int-vs-str normalisation.
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 200],
        "gpu_id": ["  ", "  "],
        "temperature_c": [1.0, 2.0],
    })
    fig = charts.build_timeline(frame, "temperature_c", "Temperature")
    # No GPU reported, so this is the single-line CPU shape.
    assert fig.layout.showlegend is False


def test_the_rolling_median_gaps_where_the_median_line_gaps():
    # t=200 is all-zero, so the median at that timestamp is None (a gap).
    # Unmasked, .rolling(min_periods=1) would still produce a value there
    # (median of the surrounding non-null points, 51.0), plotting a point at
    # a timestamp where nothing was measured while the median line right
    # beside it shows a break.
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 100, 200, 200, 300, 300],
        "gpu_id": ["GPU0", "GPU1", "GPU0", "GPU1", "GPU0", "GPU1"],
        "temperature_c": [50.0, 52.0, 0.0, 0.0, 52.0, 54.0],
    })
    fig = charts.build_timeline(
        frame, "temperature_c", "Temperature", gpu_median=True
    )
    mid = next(t for t in fig.data if t.name == "median across GPUs")
    assert list(mid.y) == [51.0, None, 53.0]

    rolling = next(t for t in fig.data if "rolling median" in (t.name or ""))
    assert list(rolling.y) == [51.0, None, 52.0]


def test_a_blank_gpu_id_row_is_excluded_from_every_aggregate():
    # A frame that does have real GPU ids (GPU0, GPU1) also carries one row
    # whose gpu_id is blank -- it doesn't say which GPU it came from, so it
    # must not reach any drawn trace or any aggregate (the rolling median, the
    # horizontal median line). An obviously out-of-range value on that row
    # makes a leak into either unmistakable.
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 100, 100, 200, 200],
        "gpu_id": ["GPU0", "GPU1", "", "GPU0", "GPU1"],
        "temperature_c": [50.0, 52.0, 9999.0, 51.0, 53.0],
    })
    fig = charts.build_timeline(frame, "temperature_c", "Temperature")

    for trace in fig.data:
        if trace.y is not None:
            assert 9999.0 not in list(trace.y)

    # Non-blank rows only: t=100 -> median(50, 52) = 51; t=200 -> median(51,
    # 53) = 52. Rolling median over [51, 52] is [51, 51.5].
    rolling = next(t for t in fig.data if "rolling median" in (t.name or ""))
    assert list(rolling.y) == [51.0, 51.5]

    # Horizontal line: median of the four non-blank values (50, 52, 51, 53) is
    # 51.5, not shifted by the blank row's 9999.0.
    assert fig.layout.shapes[0].y0 == 51.5

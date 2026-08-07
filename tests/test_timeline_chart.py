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
    # One closed polygon: out along the per-timestamp minima (50, 51, 0) and
    # back along the maxima in reverse (54, 55, 52).
    assert list(band.y) == [50.0, 51.0, 0.0, 54.0, 55.0, 52.0]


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

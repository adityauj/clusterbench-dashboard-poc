import pandas as pd

import charts


def _sample_df():
    return pd.DataFrame({
        "benchmark_score": [1.0, 2.0, 3.0, 4.0],
        "cluster": ["a", "a", "h", "h"],
    })


def test_build_histogram_without_color_produces_one_trace():
    fig = charts.build_histogram(_sample_df(), "benchmark_score", "Benchmark Score")
    assert len(fig.data) == 1
    assert fig.data[0].type == "histogram"
    assert list(fig.data[0].x) == [1.0, 2.0, 3.0, 4.0]
    assert fig.layout.title.text == "Benchmark Score"


def test_build_histogram_with_color_produces_one_trace_per_category():
    fig = charts.build_histogram(
        _sample_df(), "benchmark_score", "Benchmark Score", color_column="cluster"
    )
    assert len(fig.data) == 2
    names = {trace.name for trace in fig.data}
    assert names == {"a", "h"}


def test_build_histogram_with_color_overlays_rather_than_stacks():
    # The point of "Color by" is comparing each group's distribution shape
    # against the others, which requires overlapping (semi-transparent) bars
    # rather than Plotly's stacking default (barmode="relative").
    fig = charts.build_histogram(
        _sample_df(), "benchmark_score", "Benchmark Score", color_column="cluster"
    )
    assert fig.layout.barmode == "overlay"
    for trace in fig.data:
        assert trace.opacity is not None and trace.opacity < 1.0


def _dist_df(values):
    return pd.DataFrame({"temperature_c": values})


# Non-zero values 10, 20, 20, 20, 30 -> median 20, min 10, max 30, so the
# fluctuation is 10/20 = 50.0% and two of the seven rows are zero readings.
SAMPLE = [0.0, 0.0, 10.0, 20.0, 20.0, 20.0, 30.0]


def test_build_distribution_colours_bars_by_their_own_count():
    # This is the whole reason for hand-binning instead of px.histogram:
    # marker.color is the per-bin count, so a tall bin lands at the bright end
    # of viridis and a sparse bin at the dark end.
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    assert len(fig.data) == 1
    trace = fig.data[0]
    assert trace.type == "bar"
    assert list(trace.marker.color) == list(trace.y)
    assert trace.marker.colorscale[0][1] == "#440154"
    assert trace.marker.colorscale[-1][1] == "#fde725"
    # The colourbar is redundant furniture: bar height already says "count".
    assert trace.marker.showscale is False


def test_build_distribution_keeps_zero_rows_in_the_bars():
    # Zeros are real rows and stay visible, even though the statistics skip
    # them. All seven values must be binned.
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert sum(fig.data[0].y) == 7


def test_build_distribution_uses_fifty_bins():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert len(fig.data[0].y) == charts.BIN_COUNT


def test_build_distribution_draws_a_dashed_median_line_ignoring_zeros():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    # add_vline draws a layout shape, not a trace.
    assert len(fig.layout.shapes) == 1
    assert fig.layout.shapes[0].x0 == 20.0
    assert fig.layout.shapes[0].line.dash == "dash"


def test_build_distribution_labels_the_median_value():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert "median = 20.0" in [a.text for a in fig.layout.annotations]


def test_build_distribution_puts_the_fluctuation_badge_top_right():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    # The badge is the paper-anchored annotation; the median label is anchored
    # to the x axis, so xref tells them apart.
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    assert badges[0].text == "±50.0%"
    assert badges[0].x == 1
    assert badges[0].y == 1
    assert badges[0].xanchor == "right"


def test_build_distribution_reports_na_and_draws_no_line_when_all_zero():
    fig = charts.build_distribution(_dist_df([0.0, 0.0, 0.0]), "temperature_c", "Temperature")

    assert len(fig.layout.shapes) == 0
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert [b.text for b in badges] == ["N/A"]
    # The zero spike is still drawn -- three rows, all in one bin.
    assert sum(fig.data[0].y) == 3


def test_build_distribution_uses_the_light_plotly_template():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.template.layout.plot_bgcolor == "white"


def test_build_distribution_titles_and_labels_the_axes():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.title.text == "Temperature"
    assert fig.layout.xaxis.title.text == "Temperature"
    assert fig.layout.yaxis.title.text == "Count"


def test_build_distribution_hides_the_legend_for_a_single_distribution():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.showlegend is False

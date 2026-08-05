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

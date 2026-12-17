import math
import re

import pandas as pd
import pytest

import charts
import stats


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


def test_bin_count_is_the_square_root_clamped_to_the_bounds():
    # ceil(sqrt(n)), so ten values give a handful of bins rather than ten
    # count-1 bars in a fifty-bin picket fence.
    assert charts.bin_count(100) == 10
    assert charts.bin_count(2401) == 49
    assert charts.bin_count(2500) == charts.BIN_COUNT


def test_bin_count_rounds_up_rather_than_down():
    # Every other n asserted here is a perfect square or lands outside the
    # clamp, where ceil and floor agree -- so without this case, changing
    # math.ceil to math.floor would leave the whole suite green while the bin
    # count came out one short for every n that is not a perfect square.
    # sqrt(101) is 10.05: ceil gives 11, floor gives 10, and neither clamp
    # fires.
    assert charts.bin_count(101) == 11


def test_bin_count_never_goes_below_the_floor():
    assert charts.bin_count(1) == charts.MIN_BIN_COUNT
    assert charts.bin_count(0) == charts.MIN_BIN_COUNT


def test_bin_count_never_goes_above_fifty():
    assert charts.bin_count(5000) == charts.BIN_COUNT
    assert charts.bin_count(10_000_000) == charts.BIN_COUNT


def test_build_distribution_bins_a_small_sample_at_the_floor():
    # SAMPLE has seven values: ceil(sqrt(7)) is 3, below the floor.
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert len(fig.data[0].y) == charts.MIN_BIN_COUNT


def test_build_distribution_bins_a_large_sample_at_fifty():
    values = [float(v % 97) + 1.0 for v in range(3000)]
    fig = charts.build_distribution(_dist_df(values), "temperature_c", "Temperature")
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


def test_build_distribution_puts_the_fluctuation_badge_top_left():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    # The badge is the paper-anchored annotation; the median label is anchored
    # to the x axis, so xref tells them apart.
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    assert badges[0].text == "±50.0%"
    assert badges[0].x == 0
    assert badges[0].y == 1
    assert badges[0].xanchor == "left"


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


def _grouped_df(pairs):
    """pairs: list of (group_name, value)."""
    return pd.DataFrame(
        {"group": [p[0] for p in pairs], "temperature_c": [p[1] for p in pairs]}
    )


TWO_GROUPS = (
    [("a100 · HPL", v) for v in [10.0, 20.0, 20.0, 30.0]]
    + [("a40 · HPL", v) for v in [40.0, 50.0, 50.0, 60.0]]
)


def test_build_distribution_overlays_one_trace_per_group():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.data) == 2
    assert [t.name for t in fig.data] == ["a100 · HPL", "a40 · HPL"]
    assert fig.layout.barmode == "overlay"
    for trace in fig.data:
        assert trace.opacity is not None and trace.opacity < 1.0


def test_build_distribution_groups_share_bin_edges():
    """Without shared edges the overlaid bars differ in width and offset per
    group, which defeats the point of overlaying them."""
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    first, second = fig.data
    assert list(first.x) == list(second.x)
    assert list(first.width) == list(second.width)


def test_build_distribution_group_colours_come_from_viridis():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    # Two groups sample the ends of the scale: dark purple and bright yellow.
    assert fig.data[0].marker.color == "rgb(68, 1, 84)"
    assert fig.data[1].marker.color == "rgb(253, 231, 37)"


def test_build_distribution_draws_one_median_line_per_group():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.layout.shapes) == 2
    assert [s.x0 for s in fig.layout.shapes] == [20.0, 50.0]
    for shape in fig.layout.shapes:
        assert shape.line.dash == "dash"
    # Each line takes its group's colour so the legend identifies it.
    assert [s.line.color for s in fig.layout.shapes] == [
        "rgb(68, 1, 84)", "rgb(253, 231, 37)"
    ]


def test_build_distribution_lists_per_group_stats_in_one_block():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    # Group medians are 20 (dev 10 -> 50%) and 50 (dev 10 -> 20%).
    assert badges[0].text == (
        "a100 · HPL   med 20.0   ±50.0%<br>a40 · HPL   med 50.0   ±20.0%"
    )
    # Same corner as the single-group badge, so the readout does not move
    # when a second group is added to the selection.
    assert (badges[0].x, badges[0].xanchor) == (0, "left")
    assert badges[0].align == "left"


def test_build_distribution_does_not_label_medians_on_the_lines_when_grouped():
    """Per-group labels collide once the distributions overlap, so the block is
    the only place group medians are written."""
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    assert [a.text for a in fig.layout.annotations if a.xref != "paper"] == []


def test_build_distribution_shows_the_legend_when_grouped():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )
    assert fig.layout.showlegend is True


def test_build_distribution_reports_na_per_group_for_all_zero_groups():
    pairs = (
        [("a100 · HPL", v) for v in [10.0, 20.0, 30.0]]
        + [("a40 · HPL", 0.0), ("a40 · HPL", 0.0)]
    )
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    # Only the group with a median gets a line.
    assert len(fig.layout.shapes) == 1
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert badges[0].text == "a100 · HPL   med 20.0   ±50.0%<br>a40 · HPL   N/A"


def test_build_distribution_keeps_the_density_path_for_one_group():
    """A group column with a single distinct value is not an overlay: it is one
    distribution, so it keeps the per-bar density colouring."""
    pairs = [("a100 · HPL", v) for v in [0.0, 0.0, 10.0, 20.0, 20.0, 20.0, 30.0]]
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.data) == 1
    assert fig.data[0].marker.colorscale[0][1] == "#440154"
    assert list(fig.data[0].marker.color) == list(fig.data[0].y)
    assert fig.layout.showlegend is False


def test_build_distribution_omits_the_stats_block_past_six_groups():
    """Seven or more annotation lines overflow the plot area, so the block is
    dropped -- the lines stay, and the page-level caption tells the reader to
    narrow the filters."""
    pairs = [(f"p{i} · HPL", float(10 * (i + 1))) for i in range(7)]
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.data) == 7
    assert len(fig.layout.shapes) == 7
    assert [a for a in fig.layout.annotations if a.xref == "paper"] == []


def test_build_distribution_keeps_the_stats_block_at_exactly_six_groups():
    pairs = [(f"p{i} · HPL", float(10 * (i + 1))) for i in range(6)]
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    assert badges[0].text.count("<br>") == 5


# --- build_correlation_heatmap ---


def _corr_df(**columns):
    return pd.DataFrame(columns)


CORR_METRICS = [("A", "a"), ("B", "b")]


def test_the_heatmap_is_one_trace_over_every_metric_pair():
    fig = charts.build_correlation_heatmap(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 4.0, 6.0]), CORR_METRICS
    )
    assert len(fig.data) == 1
    assert list(fig.data[0].x) == ["A", "B"]
    assert list(fig.data[0].y) == ["A", "B"]


def test_the_heatmap_diagonal_is_one():
    fig = charts.build_correlation_heatmap(
        _corr_df(a=[1.0, 2.0, 3.0], b=[3.0, 1.0, 2.0]), CORR_METRICS
    )
    assert fig.data[0].z[0][0] == pytest.approx(1.0)
    assert fig.data[0].z[1][1] == pytest.approx(1.0)


def test_the_heatmap_scale_is_pinned_to_the_full_range_of_a_correlation():
    """A matrix whose strongest pair is r = 0.3 must not colour that pair as
    if it were 1.0."""
    fig = charts.build_correlation_heatmap(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 4.0, 6.0]), CORR_METRICS
    )
    assert (fig.data[0].zmin, fig.data[0].zmid, fig.data[0].zmax) == (-1, 0, 1)


def test_a_constant_metric_leaves_its_heatmap_cells_uncoloured_but_labelled():
    """The cells that need an explanation must not be the only blank ones: a
    NaN cell draws no text of its own, so every cell is annotated explicitly.
    """
    fig = charts.build_correlation_heatmap(
        _corr_df(a=[1.0, 2.0, 3.0], b=[5.0, 5.0, 5.0]), CORR_METRICS
    )
    assert math.isnan(fig.data[0].z[1][1])
    texts = [a.text for a in fig.layout.annotations]
    assert texts.count(charts.NO_DATA_TEXT) == 3
    assert "1.00" in texts


def test_every_heatmap_cell_carries_an_annotation():
    metrics_list = [("A", "a"), ("B", "b"), ("C", "c")]
    fig = charts.build_correlation_heatmap(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 5.0, 4.0], c=[9.0, 1.0, 4.0]),
        metrics_list,
    )
    assert len(fig.layout.annotations) == len(metrics_list) ** 2


# --- build_scatter ---


def test_the_scatter_rescales_both_axes_to_zero_and_one():
    fig = charts.build_scatter(
        _corr_df(a=[10.0, 20.0, 30.0], b=[5.0, 15.0, 25.0]), "A", "a", "B", "b"
    )
    assert list(fig.data[0].x) == [0.0, 0.5, 1.0]
    assert list(fig.data[0].y) == [0.0, 0.5, 1.0]


def test_the_scatter_keeps_zero_rows_as_points():
    """A point is a chart, not a statistic. The r in the corner is what
    excludes the zeros."""
    fig = charts.build_scatter(
        _corr_df(a=[0.0, 10.0, 20.0], b=[0.0, 10.0, 20.0]), "A", "a", "B", "b"
    )
    assert len(fig.data[0].x) == 3


def test_the_scatter_reports_r_from_the_raw_columns_not_the_plotted_ones():
    """normalise maps the minimum to 0.0 and correlation reads 0 as "never
    read", so computing r from the coordinates would silently drop each
    column's minimum row -- see the matching test in test_stats.py. The two
    give different coefficients, which is what this can tell apart.
    """
    df = _corr_df(a=[3.0, 9.0, 4.0, 7.0, 5.0], b=[200.0, 900.0, 100.0, 400.0, 550.0])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    raw_r, raw_n = stats.correlation(df["a"], df["b"])
    plotted_r, _ = stats.correlation(
        stats.normalise(df["a"]), stats.normalise(df["b"])
    )
    assert raw_n == 5
    assert plotted_r != pytest.approx(raw_r)
    assert fig.layout.annotations[0].text == f"r = {raw_r:.2f}"


def test_the_scatter_of_a_constant_metric_says_so_and_plots_nothing():
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0, 3.0], b=[5.0, 5.0, 5.0]), "A", "a", "B", "b"
    )
    assert len(fig.data) == 0
    assert charts.NO_DATA_TEXT in fig.layout.annotations[0].text
    assert "B" in fig.layout.annotations[0].text


def test_the_scatter_reads_na_when_no_row_has_both_metrics():
    """Distinct from a constant column: both metrics vary, so the panel is
    still plottable -- there is simply no row where the two were read
    together."""
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0, 0.0, 0.0], b=[0.0, 0.0, 3.0, 4.0]), "A", "a", "B", "b"
    )
    assert len(fig.data) == 1
    assert "r = N/A" in fig.layout.annotations[0].text


def test_the_scatter_keeps_its_r_block_on_the_right():
    """Deliberately the opposite corner from the distributions' fluctuation
    badge: the scatter panels are read as a grid three wide, and a left-hand
    annotation would sit under the previous row's x-axis label."""
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 4.0, 7.0]), "A", "a", "B", "b"
    )
    block = fig.layout.annotations[0]
    assert (block.x, block.xanchor) == (1, "right")


def test_the_scatter_does_not_use_the_webgl_renderer():
    """Regression: the Correlation page draws fifteen panels at once, and
    fifteen Scattergl traces meant fifteen WebGL contexts on one page. Browsers
    cap how many they keep alive, so the panels past the cap rendered as
    Plotly's "context lost" sad face -- with their r annotation and hover data
    intact, because neither is WebGL. SVG plus a point cap replaces it."""
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0], b=[3.0, 4.0]), "A", "a", "B", "b"
    )
    assert fig.data[0].type == "scatter"


def test_the_scatter_draws_every_point_when_it_is_under_the_cap():
    values = list(range(charts.SCATTER_POINT_LIMIT))
    fig = charts.build_scatter(
        _corr_df(a=[float(v) for v in values], b=[float(v) * 2 for v in values]),
        "A", "a", "B", "b",
    )
    assert len(fig.data[0].x) == charts.SCATTER_POINT_LIMIT
    assert re.fullmatch(r"r = -?\d\.\d\d", fig.layout.annotations[0].text)


def test_the_scatter_thins_a_frame_over_the_cap_without_saying_so():
    """The drawn-of-total line was removed at the reader's request: it is
    bookkeeping about the query rather than a finding about the metrics. Safe
    only because r is computed over every usable row either way, which
    test_thinning_does_not_move_the_coefficient pins."""
    over = charts.SCATTER_POINT_LIMIT * 3
    values = [float(v) for v in range(over)]
    fig = charts.build_scatter(
        _corr_df(a=values, b=[v * 2 for v in values]), "A", "a", "B", "b"
    )
    assert len(fig.data[0].x) == charts.SCATTER_POINT_LIMIT
    # The readout is the coefficient and nothing else. Asserted as a whole
    # rather than as "does not contain 'points drawn'" -- no code path produces
    # that string, so such a check could never fail.
    assert re.fullmatch(r"r = -?\d\.\d\d", fig.layout.annotations[0].text)


def test_thinning_spans_the_whole_frame_rather_than_taking_a_slice():
    """Evenly spaced picks, so every period of the selection is represented.
    A head slice would draw only the oldest runs and call it the shape."""
    over = charts.SCATTER_POINT_LIMIT * 3
    values = [float(v) for v in range(over)]
    fig = charts.build_scatter(
        _corr_df(a=values, b=[v * 2 for v in values]), "A", "a", "B", "b"
    )
    drawn = list(fig.data[0].x)
    # Normalised, so the first and last rows sit at 0 and 1.
    assert drawn[0] == pytest.approx(0.0)
    assert drawn[-1] == pytest.approx(1.0)


def test_thinning_is_reproducible_across_calls():
    """No RNG and no seed: two renders of an unchanged selection must not
    reshuffle which points are on screen."""
    over = charts.SCATTER_POINT_LIMIT * 2
    values = [float(v) for v in range(over)]
    df = _corr_df(a=values, b=[(v * 7) % 13 for v in values])
    first = charts.build_scatter(df, "A", "a", "B", "b")
    second = charts.build_scatter(df, "A", "a", "B", "b")
    assert list(first.data[0].x) == list(second.data[0].x)


def test_thinning_does_not_move_the_coefficient():
    """Only the drawing is capped. r is computed over every usable row, so a
    thinned panel and an unthinned one report the same relationship."""
    over = charts.SCATTER_POINT_LIMIT * 3
    values = [float(v) for v in range(1, over + 1)]
    df = _corr_df(a=values, b=[v * 2 for v in values])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    expected_r, expected_n = stats.correlation(df["a"], df["b"])
    assert expected_n == over
    assert fig.layout.annotations[0].text == f"r = {expected_r:.2f}"


# --- build_ranking ---


RANKED = [
    {"name": "worst", "value": 30.0, "samples": 5},
    {"name": "middle", "value": 20.0, "samples": 4},
    {"name": "best", "value": 10.0, "samples": 3},
]


def test_the_ranking_draws_the_widest_entry_at_the_top():
    """Plotly draws a horizontal bar chart's first category at the bottom, so
    the ranking's own order is not the drawing order."""
    fig = charts.build_ranking(RANKED, "T")
    assert list(fig.data[0].y) == ["best", "middle", "worst"]
    assert fig.data[0].orientation == "h"


def test_the_ranking_labels_each_bar_with_its_value_and_unit():
    fig = charts.build_ranking(RANKED, "T", value_suffix="%")
    assert list(fig.data[0].text) == ["10.0%", "20.0%", "30.0%"]


def test_the_ranking_carries_the_reading_count_and_true_value_for_the_hover():
    """The true value rides in customdata rather than being read off x,
    because a clipped bar's x is the axis edge and not what was measured."""
    fig = charts.build_ranking(RANKED, "T")
    assert [list(row) for row in fig.data[0].customdata] == [
        [3, 10.0], [4, 20.0], [5, 30.0]
    ]


def test_a_signed_ranking_keeps_the_direction_on_the_label():
    signed = [
        {"name": "slow", "value": -40.0, "samples": 2},
        {"name": "fast", "value": 12.0, "samples": 2},
    ]
    fig = charts.build_ranking(signed, "T", value_suffix=" W", signed=True)
    assert list(fig.data[0].text) == ["+12.0 W", "-40.0 W"]


def test_a_signed_ranking_draws_a_zero_line_and_an_unsigned_one_does_not():
    signed = charts.build_ranking(RANKED, "T", signed=True)
    unsigned = charts.build_ranking(RANKED, "T")
    assert len(signed.layout.shapes) == 1
    assert len(unsigned.layout.shapes) == 0


def test_an_empty_ranking_keeps_its_slot_and_says_it_is_empty():
    """A missing panel and a broken one look identical on screen."""
    fig = charts.build_ranking([], "T")
    assert len(fig.data) == 0
    assert [a.text for a in fig.layout.annotations] == [charts.NO_DATA_TEXT]


def test_a_ranking_of_all_zero_deviations_does_not_divide_by_zero():
    flat = [{"name": "a", "value": 0.0, "samples": 2}]
    fig = charts.build_ranking(flat, "T", signed=True)
    assert list(fig.data[0].x) == [0.0]


# --- build_cap_violin ---


def _cap_df(levels, values):
    return pd.DataFrame({"_cap": levels, "total_power_w": values})


def test_the_violin_draws_one_trace_per_cap_level():
    fig = charts.build_cap_violin(
        _cap_df([200, 200, 300], [1.0, 2.0, 3.0]), "total_power_w", "Power", "_cap"
    )
    assert len(fig.data) == 2
    assert all(trace.type == "violin" for trace in fig.data)


def test_the_violin_axis_holds_only_real_cap_levels():
    """The uncapped baseline was removed on 2026-08-08: this page answers "what
    did each cap level do", and an uncapped violin on the same axis is a
    different question wearing the same shape."""
    fig = charts.build_cap_violin(
        _cap_df([300, 200, 700], [1.0, 2.0, 3.0]),
        "total_power_w", "Power", "_cap",
    )
    assert list(fig.layout.xaxis.categoryarray) == [200, 300, 700]


def test_the_violin_axis_sorts_cap_levels_numerically_not_as_text():
    """A widened sweep must not put 1000 W before 200 W the way a string sort
    would."""
    fig = charts.build_cap_violin(
        _cap_df([1000, 200, 700], [1.0, 2.0, 3.0]),
        "total_power_w", "Power", "_cap",
    )
    assert list(fig.layout.xaxis.categoryarray) == [200, 700, 1000]


def test_the_violin_renders_a_sweep_with_no_uncapped_baseline():
    fig = charts.build_cap_violin(
        _cap_df([200, 300], [1.0, 2.0]), "total_power_w", "Power", "_cap"
    )
    assert list(fig.layout.xaxis.categoryarray) == [200, 300]


def test_the_violin_keeps_zero_rows_because_a_violin_is_a_distribution():
    fig = charts.build_cap_violin(
        _cap_df([200, 200], [0.0, 5.0]), "total_power_w", "Power", "_cap"
    )
    assert list(fig.data[0].y) == [0.0, 5.0]


# --- build_multi_node_timeline ---


def _node_df(rows):
    return pd.DataFrame(
        rows, columns=["node_name", "epoch_timestamp", "benchmark_score"]
    )


TIMELINE_ROWS = [
    ("n1", 1735689600, 10.0), ("n1", 1735689660, 12.0),
    ("n2", 1735689600, 50.0), ("n2", 1735689660, 52.0),
    ("n3", 1735689600, 90.0),
]


def test_the_multi_node_timeline_draws_only_the_nodes_it_was_given():
    fig = charts.build_multi_node_timeline(
        _node_df(TIMELINE_ROWS), "benchmark_score", "Score", ["n1", "n2"]
    )
    assert [trace.name for trace in fig.data] == ["n1", "n2"]


def test_the_multi_node_timeline_baseline_spans_the_nodes_it_does_not_draw():
    """The dashed line is what the drawn nodes are unusual against, so
    restricting it to them would move the baseline towards whatever was
    already picked as extreme."""
    df = _node_df(TIMELINE_ROWS)
    fig = charts.build_multi_node_timeline(df, "benchmark_score", "Score", ["n1"])
    expected = stats.metric_stats(df["benchmark_score"].to_numpy())["median"]
    assert fig.layout.shapes[0].y0 == pytest.approx(expected)


def test_the_multi_node_timeline_collapses_several_rows_at_one_timestamp():
    rows = [("n1", 1735689600, 10.0), ("n1", 1735689600, 20.0)]
    fig = charts.build_multi_node_timeline(
        _node_df(rows), "benchmark_score", "Score", ["n1"]
    )
    assert list(fig.data[0].y) == [15.0]


def test_the_multi_node_timeline_gaps_where_nothing_was_read():
    """A zero means no reading, so the line breaks rather than diving to the
    axis -- the same rule the Node page's timeline follows."""
    rows = [
        ("n1", 1735689600, 10.0),
        ("n1", 1735689660, 0.0),
        ("n1", 1735689720, 20.0),
    ]
    fig = charts.build_multi_node_timeline(
        _node_df(rows), "benchmark_score", "Score", ["n1"]
    )
    assert list(fig.data[0].y) == [10.0, None, 20.0]


def test_the_multi_node_timeline_with_no_ranked_nodes_says_so():
    fig = charts.build_multi_node_timeline(
        _node_df(TIMELINE_ROWS), "benchmark_score", "Score", []
    )
    assert len(fig.data) == 0
    assert [a.text for a in fig.layout.annotations] == [charts.NO_DATA_TEXT]


# --- the value axis starts at zero on the time plots ---


def test_the_node_timeline_anchors_its_value_axis_at_zero():
    """Left to fit its data, the axis zooms into whatever narrow band a stable
    node occupies and half a percent of drift fills the panel."""
    rows = [("n1", 1735689600, 1000.0), ("n1", 1735689660, 1005.0)]
    df = pd.DataFrame(
        rows, columns=["node_name", "epoch_timestamp", "benchmark_score"]
    ).assign(gpu_id="")
    fig = charts.build_timeline(df, "benchmark_score", "Score")
    assert fig.layout.yaxis.rangemode == "tozero"


def test_the_multi_node_timeline_anchors_its_value_axis_at_zero():
    fig = charts.build_multi_node_timeline(
        _node_df(TIMELINE_ROWS), "benchmark_score", "Score", ["n1"]
    )
    assert fig.layout.yaxis.rangemode == "tozero"


def test_the_time_axis_is_not_anchored_at_zero():
    """A date has no zero worth showing -- 1970 is not a baseline."""
    fig = charts.build_multi_node_timeline(
        _node_df(TIMELINE_ROWS), "benchmark_score", "Score", ["n1"]
    )
    assert fig.layout.xaxis.rangemode != "tozero"


def test_the_histograms_do_not_anchor_their_value_axis():
    """Only the time plots changed. A histogram's y axis is a count and
    already starts at zero; pinning it here would be noise."""
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.yaxis.rangemode != "tozero"


# --- the shared plot config ---


def test_double_click_resets_the_axes():
    """The only way back from a zoom or a pan, on every chart in the app."""
    assert charts.PLOT_CONFIG["doubleClick"] == "reset+autosize"


# --- the fitted line on a scatter panel ---


def _fit_trace(fig):
    return next((t for t in fig.data if t.mode == "lines"), None)


def test_the_scatter_draws_the_fitted_line():
    df = _corr_df(a=[1.0, 2.0, 3.0, 4.0], b=[2.0, 4.0, 6.0, 8.0])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    line = _fit_trace(fig)
    assert line is not None
    assert line.line.dash == "dash"
    assert len(line.x) == 2


def test_the_fitted_line_shares_the_points_scale():
    """Fitted in the metrics' own units, then mapped onto the 0-1 axes with
    the same bounds as the points -- otherwise the line floats off the cloud
    it is meant to describe."""
    df = _corr_df(a=[1.0, 2.0, 3.0, 4.0], b=[2.0, 4.0, 6.0, 8.0])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    line = _fit_trace(fig)
    # A perfect y = 2x fit over a full-span x: the line runs corner to corner.
    assert list(line.x) == pytest.approx([0.0, 1.0])
    assert list(line.y) == pytest.approx([0.0, 1.0])


def test_the_fitted_line_is_not_fitted_to_the_normalised_coordinates():
    """normalise sends the smallest value to exactly 0.0 and 0 means "never
    read", so fitting the plotted coordinates would silently drop each
    column's minimum row -- see the matching test in test_stats.py."""
    values = [3.0, 9.0, 4.0, 7.0, 5.0]
    partner = [200.0, 900.0, 100.0, 400.0, 550.0]
    df = _corr_df(a=values, b=partner)
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    slope, intercept, lo, hi = stats.fit_line(values, partner)
    x_lo, x_hi = stats.bounds(values)
    y_lo, y_hi = stats.bounds(partner)
    expected_y = [
        (slope * end + intercept - y_lo) / (y_hi - y_lo) for end in (lo, hi)
    ]
    assert list(_fit_trace(fig).y) == pytest.approx(expected_y)


def test_the_fitted_line_spans_only_the_rows_it_was_fitted_over():
    """Extending it across a region with no usable readings would extrapolate
    a relationship nothing measured."""
    df = _corr_df(a=[0.0, 2.0, 3.0, 4.0], b=[9.0, 4.0, 6.0, 8.0])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    # The a = 0 row is unusable, so the fit starts at a = 2, which is not the
    # left edge of the axis (that is a = 0, the row still plotted).
    assert _fit_trace(fig).x[0] > 0.0


def test_a_panel_with_no_fittable_line_still_draws_its_points():
    """A constant x has an infinite slope. The points are still a chart."""
    df = _corr_df(a=[2.0, 2.0, 2.0, 5.0], b=[1.0, 5.0, 9.0, 0.0])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    assert _fit_trace(fig) is None
    assert len(fig.data[0].x) == 4


def test_the_fitted_line_slopes_the_way_r_says():
    df = _corr_df(a=[1.0, 2.0, 3.0, 4.0], b=[8.0, 6.0, 4.0, 2.0])
    fig = charts.build_scatter(df, "A", "a", "B", "b")

    r, _n = stats.correlation(df["a"], df["b"])
    line = _fit_trace(fig)
    assert r < 0
    assert line.y[1] < line.y[0]


# --- hide_zeros ---


def test_hiding_zeros_drops_them_from_the_histogram_bars():
    shown = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "T")
    hidden = charts.build_distribution(
        _dist_df(SAMPLE), "temperature_c", "T", hide_zeros=True
    )
    assert sum(shown.data[0].y) == len(SAMPLE)
    assert sum(hidden.data[0].y) == len([v for v in SAMPLE if v != 0])


def test_hiding_zeros_does_not_move_the_histogram_statistics():
    """The statistics already excluded them, so the badge must read the same
    in both modes -- otherwise the toggle would silently change the numbers."""
    shown = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "T")
    hidden = charts.build_distribution(
        _dist_df(SAMPLE), "temperature_c", "T", hide_zeros=True
    )
    badge = lambda fig: [a.text for a in fig.layout.annotations if a.xref == "paper"]
    assert badge(shown) == badge(hidden) == ["±50.0%"]


def test_hiding_zeros_rebins_over_what_is_left():
    """Keeping the old edges would leave the chart mostly empty space where
    the zero spike used to be."""
    values = [0.0] * 20 + [100.0, 101.0, 102.0]
    hidden = charts.build_distribution(
        _dist_df(values), "temperature_c", "T", hide_zeros=True
    )
    assert min(hidden.data[0].x) > 50.0


def test_hiding_zeros_on_an_all_zero_metric_says_so():
    fig = charts.build_distribution(
        _dist_df([0.0, 0.0]), "temperature_c", "T", hide_zeros=True
    )
    assert len(fig.data) == 0
    assert charts.NO_DATA_TEXT in fig.layout.annotations[0].text


def test_hiding_zeros_drops_them_from_a_timeline_trace():
    """The per-GPU traces are the only part of a timeline that plots zeros;
    every aggregate already excluded them."""
    rows = [
        ("n1", 1735689600, 10.0), ("n1", 1735689660, 0.0),
        ("n1", 1735689720, 20.0),
    ]
    df = pd.DataFrame(
        rows, columns=["node_name", "epoch_timestamp", "benchmark_score"]
    ).assign(gpu_id="")
    shown = charts.build_timeline(df, "benchmark_score", "Score")
    hidden = charts.build_timeline(df, "benchmark_score", "Score", hide_zeros=True)
    assert list(shown.data[0].y) == [10.0, 0.0, 20.0]
    assert list(hidden.data[0].y) == [10.0, 20.0]


def test_hiding_zeros_drops_them_from_a_violin():
    df = _cap_df([200, 200, 200], [0.0, 5.0, 7.0])
    shown = charts.build_cap_violin(df, "total_power_w", "P", "_cap")
    hidden = charts.build_cap_violin(
        df, "total_power_w", "P", "_cap", hide_zeros=True
    )
    assert list(shown.data[0].y) == [0.0, 5.0, 7.0]
    assert list(hidden.data[0].y) == [5.0, 7.0]


def test_a_cap_level_read_entirely_as_zero_leaves_the_axis_when_hidden():
    """Nothing is left to draw for it, and an empty slot would read as a level
    that was swept and scored nothing."""
    df = _cap_df([200, 200, 300], [0.0, 0.0, 5.0])
    hidden = charts.build_cap_violin(
        df, "total_power_w", "P", "_cap", hide_zeros=True
    )
    assert list(hidden.layout.xaxis.categoryarray) == [300]


def test_hiding_zeros_drops_a_scatter_row_where_either_metric_read_zero():
    """The same pairwise rule r uses, so the points and the coefficient
    describe the same rows."""
    df = _corr_df(a=[1.0, 2.0, 0.0, 4.0], b=[2.0, 4.0, 6.0, 0.0])
    shown = charts.build_scatter(df, "A", "a", "B", "b")
    hidden = charts.build_scatter(df, "A", "a", "B", "b", hide_zeros=True)
    assert len(shown.data[0].x) == 4
    assert len(hidden.data[0].x) == 2


def test_hiding_zeros_does_not_move_the_coefficient():
    df = _corr_df(a=[1.0, 2.0, 0.0, 4.0], b=[2.0, 4.0, 6.0, 0.0])
    shown = charts.build_scatter(df, "A", "a", "B", "b")
    hidden = charts.build_scatter(df, "A", "a", "B", "b", hide_zeros=True)
    readout = lambda fig: fig.layout.annotations[0].text
    assert readout(shown) == readout(hidden)


def test_showing_zeros_is_the_default_for_every_builder():
    """The toggle defaults to on, and so must the builders behind it -- a page
    that forgot to pass the flag must not silently start hiding rows."""
    assert sum(charts.build_distribution(
        _dist_df(SAMPLE), "temperature_c", "T"
    ).data[0].y) == len(SAMPLE)
    assert list(charts.build_cap_violin(
        _cap_df([200, 200], [0.0, 5.0]), "total_power_w", "P", "_cap"
    ).data[0].y) == [0.0, 5.0]


# --- the frame around every plot area ---


def _is_framed(fig):
    return (
        fig.layout.xaxis.showline
        and fig.layout.yaxis.showline
        and fig.layout.xaxis.mirror
        and fig.layout.yaxis.mirror
        and fig.layout.xaxis.linecolor == charts.PLOT_BORDER_COLOR
        and fig.layout.yaxis.linecolor == charts.PLOT_BORDER_COLOR
    )


def test_every_builder_frames_its_plot_area():
    """One list, so a builder added later is covered by being listed rather
    than by someone remembering to write its own assertion."""
    timeline_df = pd.DataFrame(
        TIMELINE_ROWS, columns=["node_name", "epoch_timestamp", "benchmark_score"]
    ).assign(gpu_id="")
    corr_df = _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 5.0, 4.0])

    built = {
        "distribution": charts.build_distribution(
            _dist_df(SAMPLE), "temperature_c", "T"
        ),
        "grouped distribution": charts.build_distribution(
            _grouped_df(TWO_GROUPS), "temperature_c", "T", group_column="group"
        ),
        "heatmap": charts.build_correlation_heatmap(corr_df, CORR_METRICS),
        "scatter": charts.build_scatter(corr_df, "A", "a", "B", "b"),
        "ranking": charts.build_ranking(RANKED, "T"),
        "violin": charts.build_cap_violin(
            _cap_df([200, 300], [1.0, 2.0]), "total_power_w", "P", "_cap"
        ),
        "timeline": charts.build_timeline(timeline_df, "benchmark_score", "S"),
        "multi-node timeline": charts.build_multi_node_timeline(
            _node_df(TIMELINE_ROWS), "benchmark_score", "S", ["n1"]
        ),
    }
    unframed = [name for name, fig in built.items() if not _is_framed(fig)]
    assert unframed == []


def test_an_empty_panel_is_framed_too():
    """An unframed empty panel in a row of framed ones reads as a rendering
    failure rather than as a measurement that was never taken."""
    fig = charts.build_ranking([], "T")
    assert _is_framed(fig)
    # ...but carries no ticks or gridlines, since there is nothing to scale.
    assert fig.layout.xaxis.showticklabels is False
    assert fig.layout.xaxis.showgrid is False


def test_the_frame_is_not_drawn_as_a_layout_shape():
    """It is built from the axis lines on purpose: a paper-anchored rectangle
    would land in layout.shapes, which is where the median lines live, and
    every "one dashed median line" assertion counts that list."""
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "T")
    assert len(fig.layout.shapes) == 1


# --- the pinned correlation square ---


def test_the_scatter_axes_are_pinned_to_the_unit_square():
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 5.0, 4.0]), "A", "a", "B", "b"
    )
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        assert list(axis.range) == [0, 1]


def test_the_scatter_axes_cannot_be_panned_outside_the_square():
    """range alone only sets the opening view -- minallowed/maxallowed are
    what stop a drag wandering into the empty space outside the data."""
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 5.0, 4.0]), "A", "a", "B", "b"
    )
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        assert axis.minallowed == 0
        assert axis.maxallowed == 1


def test_the_scatter_axes_are_titled_without_restating_the_scale():
    fig = charts.build_scatter(
        _corr_df(a=[1.0, 2.0, 3.0], b=[2.0, 5.0, 4.0]), "A", "a", "B", "b"
    )
    assert fig.layout.xaxis.title.text == "A"
    assert fig.layout.yaxis.title.text == "B"


def test_other_charts_are_not_pinned_to_a_square():
    """The unit square belongs to the normalised scatter panels alone."""
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "T")
    assert fig.layout.xaxis.maxallowed is None


# --- the shared fluctuation axis ---


OVER_THE_TOP = [
    {"name": "absurd", "value": 1.3e13, "samples": 4},
    {"name": "ordinary", "value": 7.5, "samples": 9},
]


def test_a_ranking_without_a_range_still_fits_its_data():
    fig = charts.build_ranking(RANKED, "T")
    assert fig.layout.xaxis.range is None


def test_a_ranged_ranking_pins_its_value_axis():
    """So bars mean the same width on every metric and every page."""
    fig = charts.build_ranking(RANKED, "T", value_range=(0, 100))
    assert list(fig.layout.xaxis.range) == [0, 100]


def test_a_bar_past_the_range_is_drawn_to_the_edge():
    """Fluctuation is a percentage of the group's own median, so a near-zero
    median sends it to absurd heights -- 1.3e13% on real data. An axis fitted
    to that renders every other bar as one pixel."""
    fig = charts.build_ranking(OVER_THE_TOP, "T", value_range=(0, 100))
    drawn = list(fig.data[0].x)
    assert max(drawn) == 100
    assert 7.5 in drawn


def test_a_clipped_bar_keeps_its_true_value_on_the_label():
    fig = charts.build_ranking(
        OVER_THE_TOP, "T", value_suffix="%", value_range=(0, 100)
    )
    assert any("13,000,000,000,000.0%" == text for text in fig.data[0].text)


def test_a_clipped_bar_keeps_its_true_value_in_the_hover():
    """x is the axis edge for a clipped bar, so the hover must not read it."""
    fig = charts.build_ranking(OVER_THE_TOP, "T", value_range=(0, 100))
    true_values = [row[1] for row in fig.data[0].customdata]
    assert 1.3e13 in true_values
    assert "customdata[1]" in fig.data[0].hovertemplate


def test_a_ranged_ranking_scales_its_colours_to_the_range():
    """Otherwise the shades would be relative to whatever the widest bar
    happened to be, and two charts sharing an axis would still not be
    comparable by colour."""
    modest = charts.build_ranking(
        [{"name": "a", "value": 5.0, "samples": 2}], "T", value_range=(0, 100)
    )
    full = charts.build_ranking(
        [{"name": "a", "value": 100.0, "samples": 2}], "T", value_range=(0, 100)
    )
    assert modest.data[0].marker.color != full.data[0].marker.color


def test_a_clipped_bar_does_not_overflow_the_colour_scale():
    """A value past the range would otherwise sample the scale beyond 1.0."""
    fig = charts.build_ranking(OVER_THE_TOP, "T", value_range=(0, 100))
    assert len(fig.data[0].marker.color) == 2


def _bin_frame():
    """Twelve values over three nodes, spread widely enough to land in
    different bins: twelve values give ceil(sqrt(12)) = 4 bins."""
    return pd.DataFrame({
        "temperature_c": [
            1.0, 2.0, 3.0,      # low bin
            40.0, 41.0, 42.0,   # mid
            80.0, 81.0, 82.0,   # mid-high
            100.0, 100.0, 0.0,  # top, plus one unreported reading
        ],
        "node_name": [
            "a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c",
        ],
        "group": ["one"] * 6 + ["two"] * 6,
    })


def test_bin_edges_are_what_the_bars_were_drawn_on():
    """The click handler and the builder have to agree on where a bar starts,
    so they read the same function rather than each binning for themselves."""
    frame = _bin_frame()
    edges = charts.bin_edges(frame, "temperature_c")

    assert len(edges) == charts.bin_count(len(frame)) + 1
    fig = charts.build_distribution(frame, "temperature_c", "Temperature")
    # Centres, so one fewer than the edges, and each mid-way between two.
    assert len(fig.data[0].x) == len(edges) - 1
    assert fig.data[0].x[0] == pytest.approx((edges[0] + edges[1]) / 2)


def test_bin_rows_returns_the_readings_under_one_bar():
    frame = _bin_frame()
    rows = charts.bin_rows(frame, "temperature_c", 0)

    # Bin 0 spans 0..25 on this frame: the zero and the three low values.
    assert sorted(rows["temperature_c"]) == [0.0, 1.0, 2.0, 3.0]


def test_bin_rows_last_bar_owns_its_right_edge():
    """numpy's own histogram closes the final bin, and the bars come from
    numpy -- so the largest reading in the selection has to belong to the bar
    it was drawn in rather than to no bar at all."""
    frame = _bin_frame()
    last = charts.bin_count(len(frame)) - 1
    rows = charts.bin_rows(frame, "temperature_c", last)

    # 100.0 is the frame's maximum and so sits exactly on the final edge. Half
    # -open bins everywhere would place it in no bar at all.
    assert list(rows["temperature_c"]).count(100.0) == 2
    assert charts.bin_edges(frame, "temperature_c")[-1] == 100.0


def test_bin_rows_outside_the_bins_is_empty_rather_than_an_error():
    """A selection surviving a filter change is a normal state on a rerun."""
    frame = _bin_frame()

    assert charts.bin_rows(frame, "temperature_c", 99).empty
    assert charts.bin_rows(frame, "temperature_c", -1).empty


def test_bin_rows_narrows_to_the_clicked_overlay():
    """With groups overlaid, one bar belongs to one of them."""
    frame = _bin_frame()
    both = charts.bin_rows(frame, "temperature_c", 0)
    one = charts.bin_rows(
        frame, "temperature_c", 0, group_column="group", group_name="one"
    )

    assert sorted(both["node_name"]) == ["a", "b", "c", "c"]
    assert sorted(one["node_name"]) == ["a", "b", "c"]


def test_bin_rows_rebins_when_zeros_are_hidden():
    """The bars are recomputed over what remains when zeros are hidden (see
    build_distribution), so the rows behind a bar have to be too -- otherwise
    the panel lists the nodes of a bar that is not on screen."""
    frame = _bin_frame()
    rows = charts.bin_rows(frame, "temperature_c", 0, hide_zeros=True)

    assert 0.0 not in list(rows["temperature_c"])


def test_build_distribution_tags_each_overlaid_bar_with_its_group():
    """What a click reads to know which overlay it hit. Without it the page
    would have to infer the group from the trace's position in the figure,
    which is a second silent copy of _groups' sort order."""
    fig = charts.build_distribution(
        _bin_frame(), "temperature_c", "Temperature", "group"
    )

    assert len(fig.data) == 2
    assert set(fig.data[0].customdata) == {"one"}
    assert set(fig.data[1].customdata) == {"two"}


def test_build_distribution_leaves_a_single_distribution_untagged():
    """None means "this chart has one distribution", which is what
    charts.bin_rows reads as "every group"."""
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    assert fig.data[0].customdata is None


def _spread_rows():
    return [
        {"name": "a", "value": 10.0, "lo": 8.0, "hi": 30.0, "samples": 5},
        {"name": "b", "value": 20.0, "lo": 19.0, "hi": 21.0, "samples": 3},
    ]


def test_build_node_bars_whiskers_run_to_the_real_min_and_max():
    """Asymmetric on purpose: lo and hi are readings, not an interval around
    the median, and a median rarely sits half-way between them."""
    fig = charts.build_node_bars(_spread_rows(), "Temperature")

    bar = fig.data[0]
    assert bar.error_y.symmetric is False
    assert list(bar.error_y.array) == [20.0, 1.0]        # hi - median
    assert list(bar.error_y.arrayminus) == [2.0, 1.0]    # median - lo


def test_build_node_bars_draws_the_order_it_was_given():
    """Five charts sorting themselves independently would put one node in five
    places and make reading down a column meaningless."""
    rows = list(reversed(_spread_rows()))
    fig = charts.build_node_bars(rows, "Temperature")

    assert list(fig.data[0].x) == ["b", "a"]


def test_build_node_bars_axis_starts_at_zero():
    fig = charts.build_node_bars(_spread_rows(), "Temperature")

    assert fig.layout.yaxis.rangemode == "tozero"
    # Node names are strings like "h31-01"; a numeric axis would reorder them.
    assert fig.layout.xaxis.type == "category"


def test_build_node_bars_with_nothing_to_draw_keeps_a_labelled_panel():
    fig = charts.build_node_bars([], "Temperature")

    texts = [a.text for a in fig.layout.annotations]
    assert charts.NO_DATA_TEXT in texts


def test_build_pair_heatmap_hover_names_both_ends_of_the_link():
    fig = charts.build_pair_heatmap(["a"], ["b"], [[1.5]], "Power Draw", " W")

    trace = fig.data[0]
    assert trace.type == "heatmap"
    assert "%{x}" in trace.hovertemplate and "%{y}" in trace.hovertemplate
    assert " W" in trace.hovertemplate
    # An unmeasured cell must not offer a hover at all: "no link here" is not
    # the same statement as "this link measured 0".
    assert trace.hoverongaps is False


def test_build_pair_heatmap_labels_a_small_grid_and_not_a_large_one():
    names = [f"n{i:03d}" for i in range(charts.HEATMAP_TICK_LIMIT + 1)]
    small = charts.build_pair_heatmap(["a"], ["b"], [[1.0]], "Power Draw")
    large = charts.build_pair_heatmap(
        names, names, [[None] * len(names) for _ in names], "Power Draw"
    )

    assert small.layout.xaxis.showticklabels is True
    assert large.layout.xaxis.showticklabels is False


def test_build_pair_heatmap_with_no_measured_cell_says_why():
    fig = charts.build_pair_heatmap([], [], [], "Temperature")

    texts = [a.text for a in fig.layout.annotations]
    assert any(charts.NO_DATA_TEXT in text for text in texts)

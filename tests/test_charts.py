import pandas as pd

import charts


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

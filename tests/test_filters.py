"""Unit tests for the filter spec's pure parts.

render() needs a Streamlit script context, so it is exercised end to end by
the AppTest suites instead. Everything here -- readiness, selection shape and
the pruning rule -- is testable by writing st.session_state directly.
"""
import pytest
import streamlit as st

import filters
import health


@pytest.fixture(autouse=True)
def _clear_state():
    st.session_state.clear()
    yield
    st.session_state.clear()


MULTI = filters.Spec(
    partition="multi", benchmark="multi", dates=True,
    required=("partition", "benchmark"),
)
SINGLE = filters.Spec(
    partition="single", node="single", benchmark="single", dates=True,
    gpu_median_toggle=True,
    required=("partition", "node", "benchmark"),
)


def test_spec_defaults_to_the_uncapped_slice():
    assert filters.Spec().cap_mode == "no_cap"


def test_is_ready_is_false_until_every_required_widget_is_set():
    assert filters.is_ready(MULTI) is False
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    assert filters.is_ready(MULTI) is False
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    assert filters.is_ready(MULTI) is True


def test_is_ready_ignores_widgets_the_spec_does_not_require():
    # The Node page requires a node; the Histograms page does not, and must
    # not be gated on one.
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    assert filters.is_ready(MULTI) is True
    assert filters.is_ready(SINGLE) is False


def test_is_ready_treats_an_empty_multiselect_as_unset():
    st.session_state[filters.PARTITION_KEY] = []
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    assert filters.is_ready(MULTI) is False


def test_selection_returns_tuples_for_multi_widgets():
    # Tuples, not lists: these go straight into st.cache_data-decorated
    # queries, which hash their arguments.
    st.session_state[filters.PARTITION_KEY] = ["a100", "a40"]
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    selection = filters.get_selection(MULTI)
    assert selection["partition"] == ("a100", "a40")
    assert selection["benchmark"] == ("HPL",)


def test_selection_returns_scalars_for_single_widgets():
    st.session_state[filters.PARTITION_KEY] = "a100"
    st.session_state[filters.NODE_KEY] = "a0121"
    st.session_state[filters.BENCHMARK_KEY] = "HPL"
    selection = filters.get_selection(SINGLE)
    assert selection["partition"] == "a100"
    assert selection["node"] == "a0121"
    assert selection["benchmark"] == "HPL"


def test_selection_is_none_for_widgets_the_spec_omits():
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    selection = filters.get_selection(MULTI)
    assert selection["node"] is None


def test_selection_reports_the_gpu_median_toggle():
    assert filters.get_selection(SINGLE)["gpu_median"] is False
    st.session_state[filters.GPU_MEDIAN_KEY] = True
    assert filters.get_selection(SINGLE)["gpu_median"] is True


def test_prune_drops_a_multi_value_that_is_no_longer_an_option():
    # Cascading means an option list can shrink under a stored selection:
    # pick a partition that never ran the benchmark you had chosen and that
    # benchmark disappears. Left alone, Streamlit keeps the stale value and
    # the page queries for rows that cannot exist.
    st.session_state[filters.BENCHMARK_KEY] = ["HPL", "GPU_SGEMM"]
    filters.prune(MULTI, {"benchmark": ["HPL", "STREAM"]})
    assert st.session_state[filters.BENCHMARK_KEY] == ["HPL"]


def test_prune_leaves_a_still_valid_multi_value_alone():
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    filters.prune(MULTI, {"benchmark": ["HPL", "STREAM"]})
    assert st.session_state[filters.BENCHMARK_KEY] == ["HPL"]


def test_prune_clears_a_single_value_that_is_no_longer_an_option():
    st.session_state[filters.NODE_KEY] = "a0121"
    filters.prune(SINGLE, {"node": ["h22-04"]})
    assert st.session_state[filters.NODE_KEY] is None


def test_prune_ignores_widgets_with_no_option_list_this_run():
    # A DB read failure leaves some option lists absent entirely; pruning
    # against a missing list would wipe a selection the user can still use
    # once the database comes back.
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    filters.prune(MULTI, {})
    assert st.session_state[filters.PARTITION_KEY] == ["a100"]


def test_prune_keeps_the_still_valid_part_of_a_narrowed_selection():
    # Streamlit itself discards the ENTIRE multiselect value when any one
    # element is missing from the new options list -- not just the missing
    # element. With HPL and GPU_SGEMM selected, narrowing the partition to
    # one that never ran GPU_SGEMM would leave st.session_state[BENCHMARK_KEY]
    # == [] once st.multiselect runs, silently dropping the still-valid HPL
    # too. prune() must run first and write the surviving subset into
    # session_state before the widget is constructed, which is what this
    # test proves end to end.
    st.session_state[filters.BENCHMARK_KEY] = ["HPL", "GPU_SGEMM"]
    filters.prune(MULTI, {"benchmark": ["HPL"]})
    assert st.session_state[filters.BENCHMARK_KEY] == ["HPL"]


def test_selected_is_empty_when_the_spec_omits_the_widget():
    # A page that shows no Node box must not filter by a node left behind by
    # a page that did -- it would narrow a cascade by a dimension the reader
    # cannot see or clear.
    st.session_state[filters.NODE_KEY] = "a0121"
    assert filters.selected(filters.NODE_KEY, None) == []


def test_selected_normalises_a_scalar_left_by_a_single_select_page():
    # The bug this guards: list("a100") is ['a', '1', '0', '0'], which reaches
    # DuckDB as four one-character partition names and returns nothing.
    st.session_state[filters.PARTITION_KEY] = "a100"
    assert filters.selected(filters.PARTITION_KEY, "multi") == ["a100"]


def test_selected_normalises_a_list_left_by_a_multi_select_page():
    st.session_state[filters.PARTITION_KEY] = ["a100", "a40"]
    assert filters.selected(filters.PARTITION_KEY, "single") == ["a100", "a40"]


def test_prune_converts_a_multi_selection_to_a_scalar_for_a_single_page():
    # Histograms stores a list; the Node page reads the same key as a scalar.
    st.session_state[filters.PARTITION_KEY] = ["a100", "a40"]
    filters.prune(SINGLE, {"partition": ["a100", "a40"]})
    assert st.session_state[filters.PARTITION_KEY] == "a100"


def test_prune_converts_a_scalar_selection_to_a_list_for_a_multi_page():
    st.session_state[filters.PARTITION_KEY] = "a100"
    filters.prune(MULTI, {"partition": ["a100", "a40"]})
    assert st.session_state[filters.PARTITION_KEY] == ["a100"]


def test_prune_clears_a_single_widget_when_nothing_carried_over_survives():
    st.session_state[filters.PARTITION_KEY] = ["a100", "a40"]
    filters.prune(SINGLE, {"partition": ["h100"]})
    assert st.session_state[filters.PARTITION_KEY] is None


def test_selection_of_a_multi_widget_survives_a_scalar_from_another_page():
    st.session_state[filters.PARTITION_KEY] = "a100"
    st.session_state[filters.BENCHMARK_KEY] = "HPL"
    selection = filters.get_selection(MULTI)
    assert selection["partition"] == ("a100",)
    assert selection["benchmark"] == ("HPL",)


def test_selection_of_a_single_widget_survives_a_list_from_another_page():
    st.session_state[filters.PARTITION_KEY] = ["a100", "a40"]
    st.session_state[filters.NODE_KEY] = ["a0121"]
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    selection = filters.get_selection(SINGLE)
    assert selection["partition"] == "a100"
    assert selection["node"] == "a0121"
    assert selection["benchmark"] == "HPL"


# --- the node picker ---


def test_node_note_is_silent_while_the_list_has_options():
    assert filters.node_note(["a0121", "a0122"], benchmark_chosen=True) is None


def test_node_note_is_silent_before_a_benchmark_is_chosen():
    """An empty list before then is the cascade waiting for input, not a
    benchmark that measures links."""
    assert filters.node_note([], benchmark_chosen=False) is None


def test_node_note_explains_an_empty_list_under_a_chosen_benchmark():
    """A benchmark that only ever measured links between two machines offers
    no single nodes, and an empty dropdown beside a chosen benchmark reads as
    a broken filter."""
    note = filters.node_note([], benchmark_chosen=True)
    assert note is not None
    assert "Interconnect" in note


def test_seed_writes_the_widget_keys():
    filters.seed(partition="multinode", node="f0122", benchmark="HPL")
    assert st.session_state[filters.PARTITION_KEY] == "multinode"
    assert st.session_state[filters.NODE_KEY] == "f0122"
    assert st.session_state[filters.BENCHMARK_KEY] == "HPL"


def test_seed_leaves_unnamed_keys_alone():
    st.session_state[filters.BENCHMARK_KEY] = "STREAM"
    filters.seed(partition="cpu")
    assert st.session_state[filters.PARTITION_KEY] == "cpu"
    assert st.session_state[filters.BENCHMARK_KEY] == "STREAM"


# --- the Powercap and ranking widgets ---


POWERCAP = filters.Spec(
    cap_mode="capped", partition="single", node="multi", benchmark="single",
    power_cap="multi", dates=True,
    required=("partition", "benchmark"),
)
RANKING = filters.Spec(
    partition="single", benchmark="single", dates=True, top_x=True,
    required=("partition", "benchmark"),
)


def test_the_power_cap_selection_comes_back_as_a_tuple():
    st.session_state[filters.POWER_CAP_KEY] = [200, 300]
    assert filters.get_selection(POWERCAP)["power_cap"] == (200, 300)


def test_a_page_without_the_power_cap_widget_reads_none():
    """A cap left in session state by the Powercap page must not silently
    filter a page that shows no cap widget."""
    st.session_state[filters.POWER_CAP_KEY] = [200]
    assert filters.get_selection(RANKING)["power_cap"] is None


def test_a_stale_power_cap_is_pruned_when_the_sweep_no_longer_covers_it():
    st.session_state[filters.POWER_CAP_KEY] = [200, 999]
    filters.prune(POWERCAP, {"power_cap": [200, 300]})
    assert st.session_state[filters.POWER_CAP_KEY] == [200]


def test_the_power_cap_widget_is_left_alone_when_its_options_are_missing():
    """A DB read failure must not wipe a selection the reader can still use."""
    st.session_state[filters.POWER_CAP_KEY] = [200]
    filters.prune(POWERCAP, {})
    assert st.session_state[filters.POWER_CAP_KEY] == [200]


def test_top_x_falls_back_to_the_default_before_the_widget_is_drawn():
    """get_selection runs on the first script run too, before the number
    input has rendered once and written its value into session state."""
    assert filters.get_selection(RANKING)["top_x"] == filters.TOP_X_DEFAULT


def test_top_x_reads_the_widget_once_it_holds_a_value():
    st.session_state[filters.TOP_X_KEY] = 25
    assert filters.get_selection(RANKING)["top_x"] == 25


def test_a_page_without_the_ranking_widget_reads_no_top_x():
    st.session_state[filters.TOP_X_KEY] = 25
    assert filters.get_selection(MULTI)["top_x"] is None


def test_top_x_is_never_required_because_it_always_has_a_value():
    """is_ready reads KEYS, and a count with a default can never be the thing
    that gates a page -- so it must not be listed as required anywhere."""
    assert "top_x" not in filters.KEYS


# --- the zero toggle ---


ZEROS = filters.Spec(
    partition="multi", benchmark="multi", dates=True, zero_toggle=True,
    required=("partition", "benchmark"),
)


def test_zeros_are_shown_by_default():
    """Preserves the behaviour every chart had before the toggle existed, and
    is the safer way round: a chart quietly missing rows looks complete."""
    assert filters.get_selection(ZEROS)["show_zeros"] is True


def test_the_zero_toggle_is_read_once_it_holds_a_value():
    st.session_state[filters.SHOW_ZEROS_KEY] = False
    assert filters.get_selection(ZEROS)["show_zeros"] is False


def test_a_page_without_the_zero_toggle_always_shows_zeros():
    """The session-state keys are shared, so a page with no toggle must not
    inherit whatever the last page with one left behind."""
    st.session_state[filters.SHOW_ZEROS_KEY] = False
    assert filters.get_selection(MULTI)["show_zeros"] is True


def test_the_zero_toggle_is_never_required():
    assert "show_zeros" not in filters.KEYS


# --- the cohort radio ---


COHORT = filters.Spec(
    partition="single", benchmark="single", dates=True, cohort_toggle=True,
    required=("partition", "benchmark"),
)


def test_the_cohort_falls_back_to_pooled_before_the_widget_is_drawn():
    """get_selection runs on the first script run too, before the radio has
    rendered once and written its value into session state."""
    assert filters.get_selection(COHORT)["cohort"] == health.POOLED


def test_the_cohort_is_read_once_the_radio_holds_a_value():
    st.session_state[filters.COHORT_KEY] = health.BUCKETED
    assert filters.get_selection(COHORT)["cohort"] == health.BUCKETED


def test_a_page_without_the_cohort_radio_reads_none():
    """The session-state keys are shared, so a page with no cohort to choose
    must not inherit whatever the Health page left behind."""
    st.session_state[filters.COHORT_KEY] = health.BUCKETED
    assert filters.get_selection(MULTI)["cohort"] is None


def test_the_cohort_is_never_required_because_it_always_has_a_value():
    assert "cohort" not in filters.KEYS


# --- decoding a selection on a chart ---


def _selection(points):
    return {"selection": {"points": points}}


def test_selected_categories_reads_the_node_names_off_the_x_axis():
    """The Cluster page's bars are vertical, so a node name is on x -- unlike
    the ranking bars clicked_category reads, which are horizontal."""
    event = _selection([{"x": "h31-02", "y": 1.0}, {"x": "h31-01", "y": 2.0}])

    assert filters.selected_categories(event) == ["h31-01", "h31-02"]


def test_selected_categories_names_a_node_once_however_many_bars_were_dragged():
    event = _selection([{"x": "a"}, {"x": "a"}, {"x": "b"}])

    assert filters.selected_categories(event) == ["a", "b"]


def test_selected_categories_is_empty_on_a_rerun_that_was_not_a_selection():
    """The normal state of every chart on the page."""
    assert filters.selected_categories(None) == []
    assert filters.selected_categories({}) == []
    assert filters.selected_categories(_selection([])) == []


def test_selected_categories_can_read_the_other_axis():
    event = _selection([{"y": "a"}])

    assert filters.selected_categories(event, axis="y") == ["a"]


def test_selected_bins_reads_the_bar_index_and_its_overlay():
    """point_index is the bar's position, which is the bin's position -- so
    nothing has to match a click's x against a bin centre."""
    event = _selection([
        {"point_index": 4, "customdata": ["cpu · HPL"]},
        {"point_index": 3, "customdata": ["cpu · HPL"]},
    ])

    assert filters.selected_bins(event) == [
        (3, "cpu · HPL"), (4, "cpu · HPL")
    ]


def test_selected_bins_reads_a_bare_customdata_as_well_as_a_wrapped_one():
    """Plotly hands customdata back as the value itself for a scalar trace and
    as a list for a per-point one; both mean the same overlay here."""
    event = _selection([{"point_index": 0, "customdata": "one"}])

    assert filters.selected_bins(event) == [(0, "one")]


def test_selected_bins_reports_no_group_for_a_single_distribution():
    """None means "this chart has one distribution", which charts.bin_rows
    reads as "every group" rather than as "unknown"."""
    event = _selection([{"point_index": 2}])

    assert filters.selected_bins(event) == [(2, None)]


def test_selected_bins_ignores_a_point_that_names_no_bar():
    event = _selection([{"x": 1.0}, {"point_index": 1}])

    assert filters.selected_bins(event) == [(1, None)]


def test_selected_bins_is_empty_when_nothing_is_selected():
    assert filters.selected_bins(None) == []
    assert filters.selected_bins(_selection([])) == []


def test_spec_defaults_gpu_only_to_false():
    """Nine existing pages must be unaffected by a new narrowing flag."""
    assert filters.Spec().gpu_only is False


def test_gpu_only_spec_narrows_the_partition_options(monkeypatch):
    """_options passes the flag down rather than filtering afterwards.

    Filtering in Python after an unnarrowed read would work today and break
    the moment the option list is cached under a key that does not include
    the flag -- the cascade already caches per (cap_mode, pairs_only).
    """
    seen = {}

    def fake_partitions(cap_mode, pairs_only=False, gpu_only=False):
        seen["partitions"] = (cap_mode, pairs_only, gpu_only)
        return ["p"]

    def fake_benchmarks(cap_mode, partitions=(), pairs_only=False, gpu_only=False):
        seen["benchmarks"] = (cap_mode, tuple(partitions), pairs_only, gpu_only)
        return ["b"]

    monkeypatch.setattr(filters.db, "get_partitions", fake_partitions)
    monkeypatch.setattr(filters.db, "get_benchmarks", fake_benchmarks)

    spec = filters.Spec(
        partition="single", benchmark="single", gpu_only=True,
    )
    filters._options(spec)

    assert seen["partitions"] == ("no_cap", False, True)
    assert seen["benchmarks"][0] == "no_cap"
    assert seen["benchmarks"][2:] == (False, True)


def test_pairs_only_spec_still_passes_gpu_only_false(monkeypatch):
    """The Interconnect page's own flag is not disturbed by the new one."""
    seen = {}

    def fake_partitions(cap_mode, pairs_only=False, gpu_only=False):
        seen["partitions"] = (cap_mode, pairs_only, gpu_only)
        return ["p"]

    monkeypatch.setattr(filters.db, "get_partitions", fake_partitions)
    filters._options(filters.Spec(partition="single", pairs_only=True))
    assert seen["partitions"] == ("no_cap", True, False)

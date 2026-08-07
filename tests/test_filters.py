"""Unit tests for the filter spec's pure parts.

render() needs a Streamlit script context, so it is exercised end to end by
the AppTest suites instead. Everything here -- readiness, selection shape and
the pruning rule -- is testable by writing st.session_state directly.
"""
import pytest
import streamlit as st

import filters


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


NODES = [f"n{i:04d}" for i in range(120)] + ["h22-04", "h22-05"]


def test_visible_nodes_caps_the_rendered_list():
    shown, total = filters.visible_nodes(NODES, search="")
    assert len(shown) == filters.NODE_OPTION_LIMIT
    assert total == len(NODES)


def test_visible_nodes_filters_by_a_case_insensitive_substring():
    shown, total = filters.visible_nodes(NODES, search="H22")
    assert shown == ["h22-04", "h22-05"]
    assert total == 2


def test_visible_nodes_returns_everything_when_it_fits():
    shown, total = filters.visible_nodes(["a", "b"], search="")
    assert shown == ["a", "b"]
    assert total == 2


def test_visible_nodes_always_keeps_the_current_selection():
    # Streamlit raises if a widget's stored value is absent from its options,
    # so the cap must never be allowed to hide the selection itself.
    shown, _total = filters.visible_nodes(NODES, search="", selected="h22-05")
    assert "h22-05" in shown


def test_visible_nodes_ignores_a_selection_that_is_not_a_real_node():
    # A stale hand-off names a node from another partition. prune() clears it;
    # this makes sure it is not resurrected into the option list first.
    shown, _total = filters.visible_nodes(NODES, search="", selected="gone")
    assert "gone" not in shown


def test_visible_nodes_ignores_surrounding_whitespace_in_the_search():
    shown, _total = filters.visible_nodes(NODES, search="  h22-04  ")
    assert shown == ["h22-04"]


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


def test_visible_nodes_keeps_a_selection_the_search_excludes():
    # Reinsertion must not depend on WHY the selection is missing. If it were
    # guarded on the cap alone, typing a search term that does not match the
    # current node would hand the widget an options list without its own
    # stored value, which raises.
    shown, total = filters.visible_nodes(NODES, search="n00", selected="h22-05")
    assert "h22-05" in shown
    assert total == len([n for n in NODES if "n00" in n])


def test_visible_nodes_keeps_every_value_of_a_multi_select_node_widget():
    # A page that declares the Node widget "multi" stores a list. Comparing
    # that list against the node names never matches, so before normalising,
    # the selection was dropped and the widget raised on its own value.
    shown, _total = filters.visible_nodes(
        NODES, search="", selected=["h22-04", "h22-05"]
    )
    assert "h22-04" in shown
    assert "h22-05" in shown

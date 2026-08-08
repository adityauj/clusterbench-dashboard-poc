"""AppTest coverage for the Health page and its Cohort filter.

Uses tests/dbshapes.py to find a live (partition, benchmark) rather than
naming one: which combinations exist changes as the cluster is re-benchmarked.

Every selection is pinned before anything downstream is asserted. AppTest's
.select() and .set_value() silently do nothing when the value is absent from
the widget's options -- they do not raise -- so a widget test can pass or fail
for a reason that never surfaces. This repo has been bitten by that twice.
"""
import pytest
from streamlit.testing.v1 import AppTest

import db
import dbshapes
import health


# Bucketed mode over the widest partition is the slowest thing the page does,
# so the runs that switch modes get more room than the default.
SLOW = 180


def wide_combination():
    """A (partition, benchmark) with enough nodes for a cohort to exist.

    MIN_PEERS + 2 rather than + 1: every node needs MIN_PEERS peers after
    leave-one-out, and one node over that leaves the table with something to
    rank rather than a single scored row.
    """
    return dbshapes.combination(min_nodes=health.MIN_PEERS + 2)


def pinned(partition, benchmark, timeout=60):
    """The page with both filters chosen, each pinned before it is used."""
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=timeout)
    at.selectbox(key="filter_partitions").select(partition)
    at.run(timeout=timeout)
    assert at.selectbox(key="filter_partitions").value == partition
    at.selectbox(key="filter_benchmarks").select(benchmark)
    at.run(timeout=timeout)
    assert at.selectbox(key="filter_benchmarks").value == benchmark
    return at


def test_the_cohort_radio_offers_exactly_the_two_modes():
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)

    assert len(at.radio) == 1
    assert list(at.radio[0].options) == list(health.COHORT_MODES)


def test_the_cohort_radio_defaults_to_pooled():
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)

    assert at.radio[0].value == health.POOLED


def test_the_page_asks_for_a_selection_before_querying():
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)

    assert at.title[0].value == "Health"
    assert any("Select" in info.value for info in at.info)
    assert not at.dataframe


def test_the_table_renders_for_a_live_selection():
    partition, benchmark = wide_combination()

    at = pinned(partition, benchmark)

    assert len(at.dataframe) == 1
    table = at.dataframe[0].value
    assert "Node" in table.columns
    assert len(table) > 0


def test_switching_to_bucketed_keeps_the_table_rendering():
    partition, benchmark = wide_combination()

    at = pinned(partition, benchmark, timeout=SLOW)
    at.radio(key="filter_cohort").set_value(health.BUCKETED)
    at.run(timeout=SLOW)
    assert at.radio(key="filter_cohort").value == health.BUCKETED

    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) > 0


def test_the_worst_gpu_column_appears_only_for_a_gpu_benchmark():
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            nodes = db.get_nodes(
                "no_cap", (partition,), (benchmark,), singles_only=True
            )
            if len(nodes) <= health.MIN_PEERS + 1:
                continue
            has_gpus = bool(
                db.get_gpu_ids("no_cap", (partition,), (benchmark,))
            )

            at = pinned(partition, benchmark)

            columns = at.dataframe[0].value.columns
            assert ("Worst GPU" in columns) == has_gpus, (
                f"{partition}/{benchmark} reports gpu ids={has_gpus} but the "
                f"table columns are {list(columns)}"
            )
            return
    pytest.skip(
        f"no (partition, benchmark) has more than {health.MIN_PEERS + 1} nodes"
    )


def test_a_partition_too_small_to_score_says_so_instead_of_ranking():
    """Peer-relative health is undefined for a handful of machines, and the
    page must say that rather than print numbers computed from two peers."""
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            nodes = db.get_nodes(
                "no_cap", (partition,), (benchmark,), singles_only=True
            )
            if not 0 < len(nodes) <= health.MIN_PEERS:
                continue

            at = pinned(partition, benchmark)

            captions = [caption.value for caption in at.caption]
            assert any("peers" in text for text in captions), captions
            return
    pytest.skip(
        f"every (partition, benchmark) has more than {health.MIN_PEERS} nodes"
    )


def test_the_caption_names_the_metric_the_persistence_count_describes():
    partition, benchmark = wide_combination()

    at = pinned(partition, benchmark)

    ranked_by = at.selectbox(key="health_sort_metric").value
    assert any(ranked_by in caption.value for caption in at.caption)


def test_no_cell_renders_an_infinity_or_a_bare_nan():
    partition, benchmark = wide_combination()

    at = pinned(partition, benchmark)

    text = at.dataframe[0].value.astype(str).to_numpy().ravel()
    for value in text:
        assert value not in ("inf", "-inf", "nan", "None"), value

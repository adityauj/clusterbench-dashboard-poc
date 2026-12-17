"""AppTest coverage for the export button, on all nine pages at once.

export.py's own shaping is unit-tested in test_export.py against constructed
frames. What this file pins is the wiring: that every page renders the button,
that none renders it before there is anything to export, and above all that
each page hands over the rows it is actually showing -- which is the one thing
a per-page reading of the source cannot guarantee stays true, since seven
pages each choose their own frame.

The rows are read back by replacing export.button with a recorder rather than
by reading the widget: AppTest's DownloadButton exposes its label and help but
not its file_name or its bytes -- the proto carries only a hashed media URL --
so the frame is caught at the seam instead. The button-is-rendered assertions
use the real button, so the recorder never stands in for it entirely.

Run against the real results.db (read-only); see tests/dbshapes.py for why
nothing here is hardcoded.
"""
# Imported before any AppTest runs, and that ordering is load-bearing.
# AppTest.from_file puts the page script's own directory on sys.path, and
# views/health.py shadows the root health.py that filters.py imports -- so a
# page script that is the first thing to pull `filters` in raises
# "partially initialized module" on the shadowed import. Importing the root
# modules here at collection time puts the right ones in sys.modules first.
#
# views/gpu.py shadows the root gpu.py the same way, and charts.py imports
# that one. The failure is louder and later than health's: the page renders,
# then charts.build_gpu_timeline reaches for gpu.DEFAULT_THRESHOLD_PCT on the
# page script and raises AttributeError, because a Streamlit page module has
# no such constant. Two collisions is a pattern rather than an accident --
# every page named after the module it drives will do this.
import db
import export
import filters
import gpu  # noqa: F401  -- imported for the shadowing reason above
import health  # noqa: F401  -- imported for the shadowing reason above
import metrics
import pairs
import stats

import datetime

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import dbshapes

# Written out rather than imported from views/powercap.py -- a page module is
# a Streamlit script and executes its whole body on import, so its constants
# are not reachable from here. These are what identify one run of one GPU, and
# the expectation this file checks is that the page drops the groups holding
# more rows than cap levels (see stats.unfanned).
POWERCAP_RUN_KEYS = ("partition", "benchmark_name", "job_id", "node_name", "gpu_id")
CAP_COLUMN = "gpu_power_cap"


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


@pytest.fixture
def recorded(monkeypatch):
    """Records every export.button call instead of rendering one.

    The pages call export.button by attribute on the module they imported, so
    patching the attribute is picked up on the next script run. The last entry
    is what the current render would have exported.
    """
    calls = []

    def _record(page, frame, selection, key=None):
        calls.append({"page": page, "frame": frame, "selection": selection})

    monkeypatch.setattr(export, "button", _record)
    return calls


def _as_list(value):
    """A session-state value as a list, whichever widget shape stored it."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _choose(at, key, value, timeout=60):
    """Chooses one value in whichever widget shape this page gave the key.

    The same session-state key is a selectbox on one page and a multiselect on
    another -- filters.Spec decides -- so the widget is found by key rather
    than by type. The choice is pinned afterwards because .select() on a value
    that is not among the options is a silent no-op in AppTest, which would
    leave a later assertion failing for a reason that never raised.
    """
    try:
        widget = at.selectbox(key=key)
    except KeyError:
        widget = at.multiselect(key=key)
    widget.select(value)
    at.run(timeout=timeout)
    assert value in _as_list(at.session_state[key]), (
        f"{value!r} is not among the options offered for {key}"
    )
    return at


# --- what each page needs chosen, and what it should then export ---
#
# One entry per page. `setup` makes the page's selection and `expected`
# rebuilds, from the database alone, the frame that page ought to hand over --
# deliberately by a separate route from the page's own, so the two agreeing is
# evidence rather than a tautology.


def _combination_with_a_single_node():
    """A (partition, benchmark, node) the Node page can actually select.

    dbshapes.combination counts every node name, including the comma-joined
    ones that name a link; the Node widget offers only single machines, so a
    combination whose nodes are all pairs would leave .select() a no-op.
    """
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            nodes = db.get_nodes(
                "no_cap", (partition,), (benchmark,), singles_only=True
            )
            if nodes:
                return partition, benchmark, nodes[0]
    pytest.skip("no (partition, benchmark) in results.db names a single node")


def _swept_combination():
    """A capped (partition, benchmark) with rows whose cap level is usable.

    Most of the sweep is dropped by stats.unfanned, and a combination where
    all of it is leaves the page on its warning branch with no button to find.
    """
    for partition in dbshapes.partitions("capped"):
        for benchmark in db.get_benchmarks("capped", (partition,)):
            kept, _dropped, _total = stats.unfanned(
                db.get_rows("capped", (partition,), (benchmark,)),
                POWERCAP_RUN_KEYS, CAP_COLUMN,
            )
            if not kept.empty:
                return partition, benchmark
    pytest.skip(
        "every capped row in results.db has an ambiguous cap level, so the "
        "Powercap page has nothing to export"
    )


def _setup_histograms(at):
    partition, benchmark = dbshapes.combination()
    _choose(at, filters.PARTITION_KEY, partition)
    _choose(at, filters.BENCHMARK_KEY, benchmark)
    return {"partition": partition, "benchmark": benchmark}


def _setup_node(at):
    partition, benchmark, node = _combination_with_a_single_node()
    _choose(at, filters.PARTITION_KEY, partition)
    _choose(at, filters.BENCHMARK_KEY, benchmark)
    _choose(at, filters.NODE_KEY, node)
    return {"partition": partition, "benchmark": benchmark, "node": node}


def _setup_gpu(at):
    """The GPU page's own subject matter: a combination reporting GPU ids.

    _setup_histograms' combination would do for most pages, but this one
    narrows its option lists to db.GPU_ROWS, and _choose asserts the value it
    picked actually landed -- so a CPU benchmark chosen here would fail on the
    selection rather than on the export.
    """
    partition, benchmark = dbshapes.combination(gpu_only=True)
    _choose(at, filters.PARTITION_KEY, partition)
    _choose(at, filters.BENCHMARK_KEY, benchmark)
    return {"partition": partition, "benchmark": benchmark}


def _setup_pairs(at):
    partition, benchmark = dbshapes.combination(pairs_only=True)
    _choose(at, filters.PARTITION_KEY, partition)
    _choose(at, filters.BENCHMARK_KEY, benchmark)
    return {"partition": partition, "benchmark": benchmark}


def _setup_swept(at):
    partition, benchmark = _swept_combination()
    _choose(at, filters.PARTITION_KEY, partition)
    _choose(at, filters.BENCHMARK_KEY, benchmark)
    return {"partition": partition, "benchmark": benchmark}


def _uncapped_rows(chosen):
    return db.get_rows(
        "no_cap", (chosen["partition"],), (chosen["benchmark"],),
        nodes=(chosen["node"],) if chosen.get("node") else None,
    )


def _swept_rows(chosen):
    kept, _dropped, _total = stats.unfanned(
        db.get_rows("capped", (chosen["partition"],), (chosen["benchmark"],)),
        POWERCAP_RUN_KEYS, CAP_COLUMN,
    )
    return kept


def _pair_rows(chosen):
    return pairs.split(_uncapped_rows(chosen))


PAGES = [
    ("histograms", _setup_histograms, _uncapped_rows),
    ("cluster", _setup_histograms, _uncapped_rows),
    ("node", _setup_node, _uncapped_rows),
    ("correlation", _setup_histograms, _uncapped_rows),
    ("timeline", _setup_histograms, _uncapped_rows),
    ("powercap", _setup_swept, _swept_rows),
    ("interconnect", _setup_pairs, _pair_rows),
    ("heatmap", _setup_pairs, _pair_rows),
    ("health", _setup_histograms, _uncapped_rows),
    ("gpu", _setup_gpu, _uncapped_rows),
]

PAGE_NAMES = [name for name, _setup, _expected in PAGES]


def _run(page):
    at = AppTest.from_file(f"../views/{page}.py")
    at.run(timeout=60)
    return at


# --- the button is there, on every page ---


@pytest.mark.parametrize("page,setup,_expected", PAGES, ids=PAGE_NAMES)
def test_every_page_offers_one_export_button(page, setup, _expected):
    at = _run(page)
    setup(at)

    assert not at.exception
    assert len(at.download_button) == 1
    assert at.download_button[0].label == export.LABEL


@pytest.mark.parametrize("page,setup,_expected", PAGES, ids=PAGE_NAMES)
def test_the_button_says_what_the_file_holds(page, setup, _expected):
    """The help text carries the part a reader cannot infer from a button
    labelled "Export CSV": that Top X, Rank by and Show zeros are not in it."""
    at = _run(page)
    setup(at)

    assert at.download_button[0].help == export.HELP


@pytest.mark.parametrize("page", PAGE_NAMES)
def test_no_export_button_before_there_is_anything_to_export(page):
    """Every page gates on its filters. A button on the gate message would
    download an empty file, or a file of whatever the last page selected."""
    at = _run(page)

    assert not at.exception
    assert not at.download_button


def test_no_export_button_when_the_selection_matches_no_rows():
    """A selection can be complete and still empty. A date window predating
    the dataset is the route to that which stays empty as the database grows
    forward -- cascading means an offered partition and benchmark always have
    rows between them."""
    at = _run("histograms")
    _setup_histograms(at)
    assert at.download_button

    at.date_input(key=filters.DATE_FROM_KEY).set_value(datetime.date(2020, 1, 1))
    at.run(timeout=60)
    at.date_input(key=filters.DATE_TO_KEY).set_value(datetime.date(2020, 12, 31))
    at.run(timeout=60)

    # st.date_input has no min_value here, so Streamlit's floor is today minus
    # ten years and it slides forward. A date below it is coerced to None with
    # no exception, which would leave this test passing for the wrong reason.
    assert at.date_input(key=filters.DATE_FROM_KEY).value == datetime.date(2020, 1, 1)
    assert at.date_input(key=filters.DATE_TO_KEY).value == datetime.date(2020, 12, 31)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]
    assert not at.download_button


# --- it exports the rows the page is showing ---


@pytest.mark.parametrize("page,setup,expected", PAGES, ids=PAGE_NAMES)
def test_each_page_exports_the_rows_it_is_showing(page, setup, expected, recorded):
    at = _run(page)
    chosen = setup(at)

    assert not at.exception
    assert recorded, f"the {page} page never offered an export"

    exported = recorded[-1]["frame"]
    wanted = expected(chosen)
    assert not wanted.empty, "this fixture selection exports nothing"
    assert len(exported) == len(wanted)
    assert list(exported["node_name"]) == list(wanted["node_name"])


@pytest.mark.parametrize("page,setup,_expected", PAGES, ids=PAGE_NAMES)
def test_every_page_exports_the_results_db_columns(page, setup, _expected, recorded):
    """The promise the file makes is the same on all nine pages, so it is
    asserted on all nine rather than on the one that happens to add columns."""
    at = _run(page)
    setup(at)

    header = export.to_csv(recorded[-1]["frame"]).split(b"\n")[0].decode("utf-8")
    assert header.split(",") == list(db.ROW_COLUMNS)


@pytest.mark.parametrize("page,setup,_expected", PAGES, ids=PAGE_NAMES)
def test_each_page_names_its_file_after_itself_and_its_own_selection(
    page, setup, _expected, recorded
):
    """What reaches export.filename, rather than what it makes of it -- the
    naming rules are pinned in test_export.py against a literal selection.
    The page name is asserted because it is the only thing separating two
    files whose filters read identically: cap mode is declared in a page's
    Spec, so it is nowhere in the selection.
    """
    at = _run(page)
    chosen = setup(at)

    call = recorded[-1]
    assert call["page"] == page
    assert chosen["benchmark"] in _as_list(call["selection"]["benchmark"])
    assert chosen["partition"] in _as_list(call["selection"]["partition"])

    name = export.filename(call["page"], call["selection"])
    assert name.startswith(f"{export.PREFIX}-{page}-")
    assert name.endswith(".csv")


# --- the exclusions each page makes are in the file too ---


def test_powercap_exports_only_the_rows_whose_cap_level_is_usable(recorded):
    """The page drops the runs holding the cross product of every cap with
    every measurement and says so in a warning. A file carrying them back
    would be a second, contradictory answer to the same question."""
    at = _run("powercap")
    chosen = _setup_swept(at)

    everything = db.get_rows(
        "capped", (chosen["partition"],), (chosen["benchmark"],)
    )
    kept = _swept_rows(chosen)
    if len(kept) == len(everything):
        pytest.skip("this selection has no ambiguous cap rows to exclude")

    assert len(recorded[-1]["frame"]) == len(kept) < len(everything)


def test_interconnect_exports_only_the_rows_that_name_two_nodes(recorded):
    at = _run("interconnect")
    chosen = _setup_pairs(at)

    exported = recorded[-1]["frame"]
    assert len(exported) == len(_pair_rows(chosen))
    assert exported["node_name"].str.contains(pairs.SEPARATOR).all()


def test_the_interconnect_file_keeps_node_name_as_results_db_stores_it(recorded):
    """The page splits node_name into node_a, node_b and link to rank on. None
    of the three is a column of results.db, and the comma-joined original is,
    so the file must carry the original and not the split."""
    at = _run("interconnect")
    _setup_pairs(at)

    frame = recorded[-1]["frame"]
    assert {pairs.NODE_A, pairs.NODE_B, pairs.LINK} <= set(frame.columns), (
        "the page handed over an unsplit frame, so this proves nothing"
    )

    header, first = export.to_csv(frame).decode("utf-8").split("\n")[:2]
    assert pairs.NODE_A not in header
    assert pairs.LINK not in header
    assert pairs.SEPARATOR in first


# --- display controls are not filters ---


def test_top_x_does_not_change_what_the_timeline_exports(recorded):
    """Top X narrows the ranking, not the selection. A file that shrank with
    it would be a trap for anyone recomputing a partition-wide figure from it.
    """
    at = _run("timeline")
    _setup_histograms(at)
    before = len(recorded[-1]["frame"])

    at.number_input(key=filters.TOP_X_KEY).set_value(1)
    at.run(timeout=60)

    assert not at.exception
    assert at.number_input(key=filters.TOP_X_KEY).value == 1
    assert len(recorded[-1]["frame"]) == before


def test_hiding_zeros_does_not_change_what_is_exported(recorded):
    """Show zeros changes what the charts draw. The rows were still selected,
    and the statistics ignored them either way."""
    at = _run("histograms")
    _setup_histograms(at)
    before = len(recorded[-1]["frame"])

    at.toggle(key=filters.SHOW_ZEROS_KEY).set_value(False)
    at.run(timeout=60)

    assert not at.exception
    assert at.toggle(key=filters.SHOW_ZEROS_KEY).value is False
    assert len(recorded[-1]["frame"]) == before


def test_the_health_export_is_runs_and_not_the_computed_table(recorded):
    """The z scores, the recent count and the span are this page's arithmetic
    over peers, not columns of results.db. Exporting the table would break the
    one promise the button makes everywhere else."""
    at = _run("health")
    chosen = _setup_histograms(at)

    exported = recorded[-1]["frame"]
    assert list(exported.columns) == list(db.ROW_COLUMNS)
    assert len(exported) == len(_uncapped_rows(chosen))
    # None of the table's own columns is in the file. Asserted by name because
    # health.node_table builds them from the metric list, so a metric added
    # later brings a new z column with it and this stays honest.
    computed = {"peers", "width_days", "worst_gpu_id", "bad", "total"} | {
        f"z_{column}" for _label, column in metrics.METRICS
    }
    assert not computed & set(exported.columns)


def test_the_health_export_ignores_the_rank_by_selectbox(recorded):
    """"Rank by" reorders the table. It selects nothing."""
    at = _run("health")
    _setup_histograms(at)
    before = len(recorded[-1]["frame"])

    other = metrics.METRICS[-1][0]
    at.selectbox(key="health_sort_metric").set_value(other)
    at.run(timeout=60)

    assert not at.exception
    assert at.selectbox(key="health_sort_metric").value == other
    assert len(recorded[-1]["frame"]) == before

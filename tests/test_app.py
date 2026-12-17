"""AppTest-based coverage for app.py, the st.navigation router.

Nothing else exercises this file: `make check` only byte-compiles it, so a
bad `st.Page` path (a typo'd file, a page removed without updating the list)
would fail at `st.navigation` construction while `make smoke` still returns
HTTP 200 for the shell -- the app boots, but every request into it 500s.

AppTest.from_file runs the module through Streamlit's real ScriptRunner. It
executes app.py, which builds the navigation and immediately runs the
selected page's script inline -- there is no separate "navigation" element in
the resulting tree (position="top" renders as part of the app shell, not as
a testable widget), so the *tab list* itself is not reachable through
AppTest. What is reachable is which page's body actually rendered, via
at.title.

AppTest.switch_page does NOT consult st.navigation's registered page list --
read from streamlit/testing/v1/app_test.py on this pinned Streamlit (1.61.0),
it only checks that the given path resolves to a file relative to the main
script (Path.is_file(), raising ValueError if not) and then hashes the
page's name from that path. Pointing it at a real file that is not one of
app.py's registered st.Page entries does not raise either: confirmed by
probing a throwaway unregistered page file, the follow-up run silently falls
back to the default page instead of erroring. So the proof that
views/node.py's path is correctly registered comes entirely from the title
assertion after the follow-up run below, not from switch_page itself -- a
bad or missing st.Page path would leave the title reading "Histograms" (the
default) instead of "Node".
"""
import pytest
from streamlit.testing.v1 import AppTest

from authfixture import ready_admin, sign_in, use_temp_store


@pytest.fixture(autouse=True)
def _signed_in_store(monkeypatch, tmp_path):
    # app.py signs a visitor in before any page runs. These tests are about
    # the router and the pages, so each one starts signed in as an admin
    # against a throwaway account store. They still read the real results.db.
    use_temp_store(monkeypatch, tmp_path)


def _signed_in_app():
    return sign_in(AppTest.from_file("../app.py"), ready_admin())


# Every page, so the filter-bar assertions below cover the shared code on all
# of them at once -- a per-page override of a bar that is supposed to look the
# same everywhere would be exactly the regression.
PAGE_PATHS = [
    "views/histograms.py",
    "views/cluster.py",
    "views/node.py",
    "views/correlation.py",
    "views/timeline.py",
    "views/powercap.py",
    "views/interconnect.py",
    "views/heatmap.py",
    "views/health.py",
    "views/gpu.py",
]

# What lives on the second filter row: the switches that change how a
# selection is drawn rather than what it holds.
SWITCHES = {"toggle", "radio"}


def _filter_rows(page):
    """The filter bar's rows, as lists of the widget types each one holds.

    Every column container on the page, which is the filter bar and nothing
    else *provided no selection has been made* -- the chart grids are columns
    too, and they only exist once a page has data. So these assertions run on
    a freshly switched-to page, before any filter is chosen.
    """
    rows = []
    for block in page.main.children.values():
        columns = [
            child for child in getattr(block, "children", {}).values()
            if getattr(child, "type", None) == "column"
        ]
        if not columns:
            continue
        rows.append(columns)
    return rows


def _widget_types(columns):
    return [
        getattr(element, "type", None)
        for column in columns
        for element in getattr(column, "children", {}).values()
    ]


def _page(at, path):
    page = at.switch_page(path)
    page.run(timeout=60)
    assert not page.exception, f"{path} raised on boot"
    return page


def test_app_boots_to_histograms_by_default():
    at = _signed_in_app()
    at.run(timeout=30)

    assert not at.exception
    assert [t.value for t in at.title] == ["Histograms"]


def test_the_node_page_is_reachable_through_navigation():
    """Proves views/node.py's st.Page path is valid and the page itself
    boots -- the exact failure mode (a bad st.Page path) that no other test
    catches.
    """
    at = _signed_in_app()
    at.run(timeout=30)

    at = at.switch_page("views/node.py")
    at.run(timeout=30)

    assert not at.exception
    assert [t.value for t in at.title] == ["Node"]


def test_every_registered_page_is_reachable_through_navigation():
    """One assertion per st.Page entry, for the failure mode described above:
    a typo'd path leaves switch_page silently on the default page, so the
    title is the only evidence the entry resolved.

    The titles are written out rather than derived from app.py, because
    deriving them from the same list under test would pass just as happily if
    that list were empty.
    """
    at = _signed_in_app()
    at.run(timeout=30)

    for path, title in [
        ("views/histograms.py", "Histograms"),
        ("views/node.py", "Node"),
        ("views/correlation.py", "Correlation"),
        ("views/timeline.py", "Timeline"),
        ("views/powercap.py", "Powercap"),
        ("views/interconnect.py", "Interconnect"),
    ]:
        page = at.switch_page(path)
        page.run(timeout=60)
        assert not page.exception, f"{path} raised on boot"
        assert [t.value for t in page.title] == [title]


def test_every_chart_on_every_page_passes_the_shared_plot_config():
    """A source scan, not a render.

    Double-click-to-reset is the only way back from a zoom, and it is opt-in
    per chart because Streamlit takes the Plotly config per call rather than
    globally. Nothing about a page that forgot it looks broken until someone
    zooms in and cannot get out, so the invariant is checked structurally --
    a seventh page added later is covered without anyone remembering to.

    Parsed rather than grepped so that `config` inside a comment or a string
    cannot satisfy it.
    """
    import ast
    import pathlib

    views = sorted(pathlib.Path(__file__).parent.parent.glob("views/*.py"))
    assert views, "no view modules found"

    missing = []
    calls = 0
    for path in views:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "plotly_chart"):
                continue
            calls += 1
            if not any(kw.arg == "config" for kw in node.keywords):
                missing.append(f"{path.name}:{node.lineno}")

    assert calls >= len(views), "expected at least one chart per page"
    assert missing == [], f"st.plotly_chart without config= at {missing}"


def test_the_plot_config_reaches_the_rendered_chart():
    """The scan above proves the argument is written; this proves Streamlit
    forwards it to the browser, which is what actually enables the reset."""
    import json

    import dbshapes

    # Read from the database, not written in: a hardcoded partition that stops
    # appearing would be cleared by prune(), leaving the page gated with no
    # charts -- and this test would fail for a reason unrelated to the config.
    partition, benchmark = dbshapes.combination()

    at = _signed_in_app()
    at.run(timeout=30)
    at = at.switch_page("views/histograms.py")
    at.session_state["filter_partitions"] = [partition]
    at.session_state["filter_benchmarks"] = [benchmark]
    at.run(timeout=60)

    rendered = at.get("plotly_chart")
    assert rendered
    for chart in rendered:
        assert json.loads(chart.proto.config)["doubleClick"] == "reset+autosize"


def test_every_page_renders_its_filter_bar_as_equal_columns():
    """The widths used to be hand-tuned per widget, which left the bar ragged
    and made each page's bar a different shape from the next.

    st.columns(n) with no weights produces equal columns, and the proto
    records each column's weight -- so "all equal" is checkable rather than
    only visible. Every row of the bar, not only the first: the switches moved
    to a second row on 2026-08-08, and a row nobody asserts over is a row free
    to drift.
    """
    at = _signed_in_app()
    at.run(timeout=30)

    for path in PAGE_PATHS:
        page = _page(at, path)
        rows = _filter_rows(page)
        assert rows, f"{path} rendered no filter bar"
        for index, columns in enumerate(rows):
            weights = {column.proto.weight for column in columns}
            assert len(weights) == 1, (
                f"{path} filter row {index} has uneven columns: {weights}"
            )


def test_the_two_filter_rows_are_cut_to_the_same_width():
    """A switch is meant to line up under a filter box and be the same width
    as one. Two rows cut independently would put a toggle at whatever width
    its own row happened to divide into."""
    at = _signed_in_app()
    at.run(timeout=30)

    for path in PAGE_PATHS:
        page = _page(at, path)
        rows = _filter_rows(page)
        widths = {len(columns) for columns in rows}
        assert len(widths) == 1, f"{path} filter rows differ in width: {widths}"


def test_the_switches_sit_on_their_own_row_below_the_filters():
    """A toggle beside a selectbox reads as one more filter, which it is not:
    turning "Show zeros" off changes neither the selection nor the statistics.
    So the boxes, the dates and the buttons take the first row and the
    switches take the second.
    """
    at = _signed_in_app()
    at.run(timeout=30)

    for path in PAGE_PATHS:
        page = _page(at, path)
        rows = _filter_rows(page)
        assert 1 <= len(rows) <= 2, f"{path} rendered {len(rows)} filter rows"

        first = _widget_types(rows[0])
        assert first, f"{path} has an empty first filter row"
        assert not SWITCHES & set(first), (
            f"{path} left a switch on the filter row: {first}"
        )

        if len(rows) == 2:
            second = _widget_types(rows[1])
            assert second, f"{path} rendered an empty switch row"
            assert set(second) <= SWITCHES, (
                f"{path} put something other than a switch on the second row: "
                f"{second}"
            )


def test_a_page_that_declares_no_switches_renders_only_one_filter_row():
    """Interconnect is the case: every chart on it is a ranking of medians and
    deviations, which have always excluded zeros, so a "Show zeros" toggle
    would visibly do nothing and the page does not declare one. An empty
    second row would be a band of whitespace explaining itself to nobody.
    """
    at = _signed_in_app()
    at.run(timeout=30)

    page = _page(at, "views/interconnect.py")

    assert len(_filter_rows(page)) == 1

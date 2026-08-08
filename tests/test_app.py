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
from streamlit.testing.v1 import AppTest


def test_app_boots_to_histograms_by_default():
    at = AppTest.from_file("../app.py")
    at.run(timeout=30)

    assert not at.exception
    assert [t.value for t in at.title] == ["Histograms"]


def test_the_node_page_is_reachable_through_navigation():
    """Proves views/node.py's st.Page path is valid and the page itself
    boots -- the exact failure mode (a bad st.Page path) that no other test
    catches.
    """
    at = AppTest.from_file("../app.py")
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
    at = AppTest.from_file("../app.py")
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

    at = AppTest.from_file("../app.py")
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
    only visible. Checked on every page at once, because the bar is shared
    code and a per-page override would be exactly the regression.
    """
    at = AppTest.from_file("../app.py")
    at.run(timeout=30)

    for path in [
        "views/histograms.py",
        "views/node.py",
        "views/correlation.py",
        "views/timeline.py",
        "views/powercap.py",
        "views/interconnect.py",
    ]:
        page = at.switch_page(path)
        page.run(timeout=60)
        assert not page.exception, f"{path} raised on boot"

        # The filter bar is the first column container on the page; the chart
        # grids come later and are allowed their own proportions.
        bar = next(
            block for block in page.main.children.values()
            if any(
                getattr(child, "type", None) == "column"
                for child in getattr(block, "children", {}).values()
            )
        )
        weights = {
            child.proto.weight for child in bar.children.values()
            if getattr(child, "type", None) == "column"
        }
        assert len(weights) == 1, f"{path} filter bar has uneven columns: {weights}"

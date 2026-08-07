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
at.title -- and AppTest.switch_page, which re-resolves the given path against
st.navigation's page list and would raise if that path didn't match one of
the registered st.Page entries. Together they prove both pages are correctly
registered without inventing an assertion for the part that ScriptRunner
does not expose.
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

"""Unit tests for pairs.py, against constructed frames.

Pure functions with no database and no Streamlit, so the frames here are
written by hand -- unlike the AppTest suites, which read every fixture value
out of the real results.db.
"""
import pandas as pd

import pairs


def _frame(node_names, values=None):
    values = values if values is not None else list(range(len(node_names)))
    return pd.DataFrame({"node_name": node_names, "v": [float(v) for v in values]})


def test_a_pair_row_gains_its_two_endpoints():
    out = pairs.split(_frame(["a,b"]))
    assert list(out[pairs.NODE_A]) == ["a"]
    assert list(out[pairs.NODE_B]) == ["b"]
    assert list(out[pairs.LINK]) == [f"a{pairs.LINK_JOINER}b"]


def test_the_endpoints_are_sorted_so_a_link_has_no_direction():
    """A link measured as (b, a) is the same link as one measured as (a, b).
    results.db holds no reverse-direction duplicate today, so this merges
    nothing now -- it is what stops one bad link being ranked as two the day
    the collector records the other direction.
    """
    out = pairs.split(_frame(["b,a", "a,b"]))
    assert list(out[pairs.LINK]) == [f"a{pairs.LINK_JOINER}b"] * 2
    assert out[pairs.LINK].nunique() == 1


def test_surrounding_whitespace_does_not_split_one_node_into_two():
    out = pairs.split(_frame([" a , b "]))
    assert list(out[pairs.NODE_A]) == ["a"]
    assert list(out[pairs.NODE_B]) == ["b"]


def test_a_row_that_is_not_exactly_two_nodes_is_dropped():
    """One token is a single-node measurement and three is a shape with no
    specified meaning. Both are dropped rather than repaired, and the count
    difference is what the page captions."""
    given = _frame(["a,b", "solo", "x,y,z", None])
    out = pairs.split(given)
    assert len(out) == 1
    assert len(given) - len(out) == 3


def test_a_frame_with_no_pair_rows_keeps_the_pair_columns():
    """The page reads .empty and then the link column; a frame missing the
    column would raise KeyError instead of rendering the no-data message."""
    out = pairs.split(_frame(["solo"]))
    assert out.empty
    for name in (pairs.NODE_A, pairs.NODE_B, pairs.LINK):
        assert name in out.columns


def test_an_empty_frame_keeps_the_pair_columns():
    out = pairs.split(_frame([]))
    assert out.empty
    for name in (pairs.NODE_A, pairs.NODE_B, pairs.LINK):
        assert name in out.columns


def test_other_columns_survive_the_split():
    out = pairs.split(_frame(["a,b"], [7]))
    assert list(out["v"]) == [7.0]


def test_endpoints_counts_each_row_at_both_of_its_ends():
    """Rolling up by node_a alone would score each node on roughly half its
    links, and score whichever end was stored second on none of them."""
    out = pairs.endpoints(pairs.split(_frame(["a,b", "b,c"], [10, 20])), "v")
    assert len(out) == 4
    by_node = out.groupby("node")["v"].apply(list).to_dict()
    assert sorted(by_node["a"]) == [10.0]
    assert sorted(by_node["b"]) == [10.0, 20.0]
    assert sorted(by_node["c"]) == [20.0]


def test_endpoints_returns_only_the_node_and_value_columns():
    out = pairs.endpoints(pairs.split(_frame(["a,b"])), "v")
    assert list(out.columns) == ["node", "v"]

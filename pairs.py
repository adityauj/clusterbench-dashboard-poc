"""Node-pair rows: the ones that measured a link rather than a machine.

Pure functions: no Streamlit, no Plotly, no database, in the manner of
stats.py. The Interconnect page is the only caller today, but the split lives
here rather than in that page because the "is this row a pair" rule is a
property of the data, and a second page asking the same question must not get
a second answer.
"""
import pandas as pd

NODE_A = "node_a"
NODE_B = "node_b"
LINK = "link"

# What separates the two endpoints inside one node_name, and what joins them
# back together for display. The separator is the collector's; the arrow is
# ours, and is two-headed because a link has no direction (see split).
SEPARATOR = ","
LINK_JOINER = " ↔ "


def split(df, column="node_name"):
    """Every pair row in df, with node_a, node_b and link columns added.

    A row whose node_name is not exactly two separator-joined tokens is
    dropped, not repaired: one token is a single-node measurement that does
    not belong on a link chart, and three or more is a shape nobody has
    specified a meaning for. Verified 2026-08-07 that every pair row in
    results.db splits into exactly two -- this drops nothing today, and is
    what stops an unannounced third shape from being silently averaged into
    the rankings tomorrow. The caller compares lengths to report how many went.

    The endpoints are sorted before being joined into `link`, so a link
    measured as (a, b) and one measured as (b, a) land on the same bar. No
    reverse-direction duplicate exists in results.db as of 2026-08-07, so this
    merges nothing today either; it is here because a bandwidth measurement
    between two nodes is the same link whichever end initiated it, and a
    ranking that listed both directions separately would show one bad link
    twice and rank it as two.

    node_a and node_b are the sorted endpoints, not the stored order, for the
    same reason. Nothing downstream should treat either as a source or a
    destination.
    """
    if df.empty:
        empty = df.copy()
        for name in (NODE_A, NODE_B, LINK):
            empty[name] = pd.Series(dtype="object")
        return empty

    tokens = df[column].fillna("").astype(str).str.split(SEPARATOR)
    keep = tokens.str.len() == 2
    kept = df[keep]
    if kept.empty:
        return split(kept.head(0), column)

    ends = tokens[keep].apply(lambda t: sorted(part.strip() for part in t))
    node_a = ends.str[0]
    node_b = ends.str[1]
    return kept.assign(**{
        NODE_A: node_a,
        NODE_B: node_b,
        LINK: node_a + LINK_JOINER + node_b,
    })


def endpoints(pair_df, value_column):
    """One row per (node, value): each pair row counted at both of its ends.

    A node's link quality is measured by every link it takes part in, and the
    stored order of the two endpoints is arbitrary (see split), so rolling up
    by node_a alone would score each node on roughly half its links and score
    whichever end happened to be stored second on none of them.

    Returns a two-column frame -- "node" and value_column -- with twice as
    many rows as it was given. That doubling is the point, not an accident:
    it is what makes a groupby("node") median span both ends.
    """
    both = [
        pair_df[[end, value_column]].rename(columns={end: "node"})
        for end in (NODE_A, NODE_B)
    ]
    return pd.concat(both, ignore_index=True)


def matrix(pair_df, value_column):
    """One measured link per cell: (x_labels, y_labels, z, filled).

    x is node_a and y is node_b. Those are the *sorted* endpoints (see
    split), so every link lands in the half of the grid where the first name
    sorts before the second and the mirror cell is always empty -- a link is
    undirected, and drawing it twice would say there were two.

    The axes carry only the names that actually appear on their own side of a
    link, not every node in the partition: a node that never took the second
    position adds a row that cannot hold a cell. Measured 2026-08-18 on
    cpu/OSU, 290 links: 246 x-labels and 254 y-labels rather than 305 by 305.

    A cell is the median of that link's real readings, zeros excluded, for the
    reason stats._usable records. A link whose every reading on this metric is
    zero has no median and stays empty -- so a metric nothing reported reads
    as an empty grid rather than as a grid of zeros. temperature_c is exactly
    that on every pair row in every partition (2026-08-18).

    z is y-major, as Plotly's heatmap wants it, holding None wherever no link
    was measured. `filled` counts the cells that are not None, which is what
    lets the caller state how sparse the grid is rather than leaving the
    reader to infer it: this matrix is sparse by nature. OSU measures
    neighbouring pairs, so 290 links over a 246x254 grid is 0.46% filled and
    the cells sit near one diagonal -- grid area grows with the square of the
    node count while measured pairs grow linearly, so it gets emptier as the
    cluster grows, not fuller.
    """
    if pair_df.empty:
        return [], [], [], 0

    values = pd.to_numeric(pair_df[value_column], errors="coerce")
    real = pair_df[values.notna() & (values != 0)]
    if real.empty:
        return [], [], [], 0

    medians = real.groupby([NODE_A, NODE_B])[value_column].median()
    x_labels = sorted(medians.index.get_level_values(0).unique())
    y_labels = sorted(medians.index.get_level_values(1).unique())
    x_at = {name: i for i, name in enumerate(x_labels)}
    y_at = {name: i for i, name in enumerate(y_labels)}

    z = [[None] * len(x_labels) for _ in y_labels]
    for (node_a, node_b), value in medians.items():
        z[y_at[node_b]][x_at[node_a]] = float(value)
    return x_labels, y_labels, z, int(medians.size)

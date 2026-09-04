"""Page furniture shared by more than one view.

filters.py owns the bar at the top of every page and export.py the button
under it; this holds the pieces that hang off a chart. A module rather than a
helper pasted into two pages, for the reason metrics.py is one: two copies of
a thing that is supposed to look the same everywhere drift apart.
"""
import streamlit as st

# How tall the node list stands before it scrolls, in pixels. Roughly ten
# names fit, which is the point rather than a limitation: a histogram bar can
# pool several hundred nodes and the panel has to be bounded by something or
# it pushes the next chart off the screen. Streamlit gives a fixed-height
# container its own scrollbar, so the eleventh node is a scroll away rather
# than gone.
NODE_LIST_HEIGHT = 260


def node_list(names, heading):
    """The distinct nodes behind a selection, in a box that scrolls.

    Draws nothing at all when the selection is empty, which is the state every
    chart starts in: an empty bordered box under five charts reads as five
    things having failed to load.

    The count is in the heading because the list is scrolled and its length is
    the first thing a reader wants -- "412 nodes" is the answer to "is this
    spike the whole partition or three machines", and scrolling to the bottom
    to find out would be a poor way to learn it.
    """
    if not names:
        return
    noun = "node" if len(names) == 1 else "nodes"
    st.caption(f"{heading} · {len(names):,} {noun}")
    with st.container(height=NODE_LIST_HEIGHT, border=True):
        st.markdown("\n".join(f"- {name}" for name in names))


# Shown when the box holds ranges that no row in the selection falls into.
# The alternative -- drawing nothing, as for an empty box -- leaves a
# filled-in exclusion looking like it did something.
EXCLUSION_MISS_NOTE = "No rows matched the excluded job ids."


def exclusion_note(excluded):
    """What the job-id exclusion removed from this page, or nothing at all.

    Draws nothing when the box is empty, the way node_list draws nothing when
    there are no names.

    Its own caption line rather than part of each page's row count, which is
    shaped differently on all ten of them. Heatmap and Interconnect set the
    precedent: they report the rows they dropped in a caption of their own
    beneath the count.
    """
    if not excluded.requested:
        return
    if not excluded.rows:
        st.caption(EXCLUSION_MISS_NOTE)
        return
    jobs_noun = "job" if excluded.jobs == 1 else "jobs"
    rows_noun = "row" if excluded.rows == 1 else "rows"
    st.caption(
        f"{excluded.jobs:,} {jobs_noun}, {excluded.rows:,} {rows_noun} excluded"
    )

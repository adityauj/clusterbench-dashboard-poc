import logging
from dataclasses import dataclass

import duckdb
import streamlit as st

import db

PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
NODE_KEY = "filter_nodes"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"
GPU_MEDIAN_KEY = "filter_gpu_median"
NODE_SEARCH_KEY = "filter_node_search"

# How many node options are rendered at once. Not sized to today's largest
# partition -- it exists so the widget stays usable as the node count grows,
# which is why the caption reports the true total rather than hiding the
# truncation.
NODE_OPTION_LIMIT = 50

# Which session-state key each widget name owns. One mapping, used by
# readiness, selection and pruning alike, so the three cannot disagree.
KEYS = {
    "partition": PARTITION_KEY,
    "benchmark": BENCHMARK_KEY,
    "node": NODE_KEY,
}


@dataclass(frozen=True)
class Spec:
    """What one page wants from the filter bar.

    partition/node/benchmark are "single", "multi" or None (widget absent).
    `required` names the widgets that must hold a value before the page
    queries anything -- is_ready is derived from it rather than hand-written
    per page, which is what stops six pages drifting apart on when they start
    querying.

    The session-state keys are module constants shared by every page, so a
    Partition chosen on one page survives a switch to another, and one page
    can hand off to another simply by writing them (see seed()).
    """

    cap_mode: str = "no_cap"
    partition: str | None = None
    node: str | None = None
    benchmark: str | None = None
    dates: bool = False
    gpu_median_toggle: bool = False
    required: tuple = ()


def _as_list(value):
    """The stored value as a list, whatever shape it was stored in.

    Streamlit stores a multiselect's value as a list and a selectbox's as a
    scalar, and every page shares these keys. Switching pages therefore hands
    each function a value in the other page's shape, and converting by the
    declared cardinality is silently wrong in both directions: list("a100")
    splits a partition name into four characters, and wrapping a stored list
    for a single-select page nests a list where a scalar belongs. Normalising
    by the value's actual type is what makes a page switch safe.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def selected(key, cardinality):
    """The current selection for one widget, always as a list.

    Empty when the spec omits the widget: a value may still be sitting in
    session state from a page that did include it, and feeding that into a
    cascading lookup would filter by a dimension this page does not show.
    """
    if cardinality is None:
        return []
    return _as_list(st.session_state.get(key))


def prune(spec, options):
    """Drops session-state values that are no longer valid options.

    Cascading means an option list can shrink under a selection that is
    already stored -- pick a partition that never ran the benchmark you had
    chosen and that benchmark disappears from the list. Streamlit would keep
    the stale value and the page would query for rows that cannot exist, with
    nothing on screen to explain why. This has to run before the widget is
    constructed, because the widget takes its value from session state.

    A widget with no option list this run (a DB read failed, or the spec does
    not include it) is left alone: wiping a selection because the database was
    briefly unreachable would lose work the reader can still use.

    Pruning also converts between the two stored shapes: the same key is
    written as a list by a multi-select page and a scalar by a single-select
    page, so a selection carried over from the other kind of page has to
    arrive here in the shape this page expects before its widget is built.
    """
    for name, cardinality in (
        ("partition", spec.partition),
        ("benchmark", spec.benchmark),
        ("node", spec.node),
    ):
        if not cardinality or name not in options:
            continue
        key = KEYS[name]
        valid = options[name]
        kept = [v for v in _as_list(st.session_state.get(key)) if v in valid]
        if cardinality == "single":
            st.session_state[key] = kept[0] if kept else None
        else:
            st.session_state[key] = kept


def visible_nodes(all_nodes, search, selected=None):
    """The node options actually rendered, and how many matched in total.

    Streamlit's selectbox filters as you type, but it renders every option it
    is given; a partition with a thousand nodes makes that a thousand-item
    list. The search box narrows first and the cap bounds what is drawn.

    The current selection is always kept: Streamlit raises if a widget's
    stored value is absent from its options, so the cap must never be allowed
    to hide the selection itself. A value that is not a real node is left out
    -- prune() is what clears it.

    The selection goes through _as_list because a page that declares the Node
    widget "multi" stores a list where a "single" page stores a scalar.
    Comparing the raw stored value against the node names silently never
    matches for a list, and the widget then raises on its own value.

    The returned list is therefore at most NODE_OPTION_LIMIT options *plus*
    whatever the selection contributes: the cap bounds how much is drawn, and
    is never allowed to hide the selection.
    """
    term = (search or "").strip().lower()
    matches = [n for n in all_nodes if term in n.lower()] if term else list(all_nodes)
    shown = matches[:NODE_OPTION_LIMIT]
    kept = [v for v in _as_list(selected) if v in all_nodes and v not in shown]
    return kept + shown, len(matches)


def seed(partition=None, node=None, benchmark=None):
    """Pre-sets the filter widgets, for one page handing off to another.

    Every page reads the same session-state keys, so seeding is just writing
    them; the caller then calls st.switch_page. Values written here are
    scalars, for a single-select destination such as the Node page.

    A seeded value that does not exist on the destination is removed by
    prune() during render, so a stale hand-off degrades to an unset filter
    rather than to an empty chart with no explanation.
    """
    for key, value in (
        (PARTITION_KEY, partition),
        (NODE_KEY, node),
        (BENCHMARK_KEY, benchmark),
    ):
        if value is not None:
            st.session_state[key] = value


def is_ready(spec):
    """True once every widget named in spec.required holds a value."""
    return all(
        bool(st.session_state.get(KEYS[name])) for name in spec.required
    )


def get_selection(spec):
    """The current selection as a dict.

    A "single" widget gives a scalar or None; a "multi" widget gives a tuple,
    which is hashable and so can be passed straight to an st.cache_data
    -decorated query. A widget the spec omits reads None.
    """
    return {
        "partition": _value(PARTITION_KEY, spec.partition),
        "benchmark": _value(BENCHMARK_KEY, spec.benchmark),
        "node": _value(NODE_KEY, spec.node),
        "date_from": st.session_state.get(DATE_FROM_KEY) if spec.dates else None,
        "date_to": st.session_state.get(DATE_TO_KEY) if spec.dates else None,
        "gpu_median": bool(st.session_state.get(GPU_MEDIAN_KEY)),
    }


def _value(key, cardinality):
    if cardinality is None:
        return None
    values = _as_list(st.session_state.get(key))
    if cardinality == "single":
        return values[0] if values else None
    return tuple(values)


def _options(spec):
    """Reads the option list for each widget the spec asks for, cascading:
    benchmarks are narrowed by the chosen partitions, nodes by both.

    prune() is called at each level before that level's value is used to
    narrow the next, not once at the end. Arriving from a page that stored a
    list of partitions, a single-select page's raw stored value is still that
    whole list on the first render -- so a cascade reading it unpruned builds
    the Node list from the union of partitions this page is about to discard,
    and every rendered node can belong to the wrong one. Pruning as we descend
    means each level narrows from the value that will actually survive.
    """
    options = {}
    if spec.partition:
        options["partition"] = db.get_partitions(spec.cap_mode)
        prune(spec, options)
    partitions = tuple(selected(PARTITION_KEY, spec.partition))
    if spec.benchmark:
        options["benchmark"] = db.get_benchmarks(spec.cap_mode, partitions)
        prune(spec, options)
    benchmarks = tuple(selected(BENCHMARK_KEY, spec.benchmark))
    if spec.node:
        options["node"] = db.get_nodes(spec.cap_mode, partitions, benchmarks)
    if spec.gpu_median_toggle:
        # Whether there are per-GPU rows to collapse is a property of the data,
        # not of the benchmark's name: a naming convention like "GPU_*" would
        # be one more thing to keep in step as benchmarks are added.
        options["gpu_ids"] = db.get_gpu_ids(spec.cap_mode, partitions, benchmarks)
    return options


def render(spec):
    """Renders the filter bar this page's spec asks for.

    The option lookups run before the page's own try/except (they're needed to
    draw the widgets at all), so a DB read failure here is handled locally:
    show a friendly error and fall back to empty option lists rather than
    letting a raw traceback replace the whole page and leave the reader with
    no way to retry. The error renders inline above the bar -- there is no
    sidebar that could survive independently of the page body.
    """
    try:
        options = _options(spec)
    except duckdb.Error:
        logging.exception("Failed to read results.db for the filter widgets")
        options = {}
        read_failed = True
    else:
        read_failed = False

    if read_failed:
        st.error("Couldn't read results.db, retry in a moment.")

    prune(spec, options)

    # One horizontal row under the page tabs, in the order the reader scans:
    # what machine, what benchmark, what time span, then the action.
    # vertical_alignment="bottom" is what puts the button on the same baseline
    # as the inputs -- without it the button floats level with their labels.
    slots = _slots(spec, options)
    columns = st.columns([width for _, width in slots], vertical_alignment="bottom")
    for column, (name, _width) in zip(columns, slots):
        with column:
            _render_slot(name, spec, options)


def _slots(spec, options):
    """(name, relative width) for each widget this page shows, left to right.

    The search box sits immediately before the Node box it narrows. The GPU
    toggle appears only when the current selection actually has per-GPU rows.
    """
    slots = []
    if spec.partition:
        slots.append(("partition", 2))
    if spec.node:
        slots.append(("node_search", 1.4))
        slots.append(("node", 2))
    if spec.benchmark:
        slots.append(("benchmark", 2))
    if spec.dates:
        slots.append(("from", 1.4))
        slots.append(("to", 1.4))
    if spec.gpu_median_toggle and options.get("gpu_ids"):
        slots.append(("gpu_median", 1.6))
    slots.append(("refresh", 1))
    return slots


def _render_slot(name, spec, options):
    if name == "partition":
        _selection_widget(
            "Partition", PARTITION_KEY, spec.partition,
            options.get("partition", []),
        )
    elif name == "benchmark":
        _selection_widget(
            "Benchmark", BENCHMARK_KEY, spec.benchmark,
            options.get("benchmark", []),
        )
    elif name == "node_search":
        st.text_input("Node search", key=NODE_SEARCH_KEY, placeholder="substring")
    elif name == "node":
        all_nodes = options.get("node", [])
        shown, total = visible_nodes(
            all_nodes,
            st.session_state.get(NODE_SEARCH_KEY, ""),
            st.session_state.get(NODE_KEY),
        )
        _selection_widget("Node", NODE_KEY, spec.node, shown)
        # More matches than the cap means the list was truncated. More shown
        # than matched means the selection was reinserted over the search --
        # the case where the reader most needs telling, and the one a single
        # `total > len(shown)` guard silently skips, because a search matching
        # nothing leaves total at 0 while the reinserted selection makes the
        # rendered list 1.
        if total > NODE_OPTION_LIMIT:
            st.caption(f"showing {NODE_OPTION_LIMIT} of {total} — type to narrow")
        elif len(shown) > total:
            st.caption("showing the current selection, which the search excludes")
    elif name == "from":
        st.date_input("From", value=None, key=DATE_FROM_KEY)
    elif name == "to":
        st.date_input("To", value=None, key=DATE_TO_KEY)
    elif name == "gpu_median":
        st.toggle("Median across GPUs", key=GPU_MEDIAN_KEY)
    elif name == "refresh":
        if st.button("Refresh", key="filter_refresh"):
            st.cache_data.clear()


def _selection_widget(label, key, cardinality, options):
    if cardinality == "single":
        st.selectbox(
            label, options, index=None, key=key,
            placeholder=f"Choose {label.lower()}",
        )
    else:
        st.multiselect(label, options, key=key)

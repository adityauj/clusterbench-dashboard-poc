import logging
from dataclasses import dataclass
from datetime import datetime

import duckdb
import streamlit as st

import db
import health
import jobs
import source

PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
NODE_KEY = "filter_nodes"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"
TIME_FROM_KEY = "filter_time_from"
TIME_TO_KEY = "filter_time_to"
GPU_MEDIAN_KEY = "filter_gpu_median"
POWER_CAP_KEY = "filter_power_caps"
TOP_X_KEY = "filter_top_x"
SHOW_ZEROS_KEY = "filter_show_zeros"
COHORT_KEY = "filter_cohort"
EXCLUDE_JOBS_KEY = "filter_exclude_jobs"

# How many nodes or links a ranking chart shows. Ten fits on screen beside a
# timeline; the ceiling exists so a partition with a thousand nodes cannot be
# asked for a thousand bars. Neither number describes today's data -- the
# ranking is over whatever the selection holds.
TOP_X_DEFAULT = 10
TOP_X_MAX = 50

# Zeros are drawn unless the reader turns them off. This default preserves the
# behaviour every chart had before the toggle existed, and it is the safer
# way round: a spike at zero looks odd and invites the question, whereas a
# chart quietly missing a third of its rows looks complete.
SHOW_ZEROS_DEFAULT = True

# Shown under a time box whose date box is empty. A time of day names no
# instant without a day to sit in, so the value cannot be used -- and quietly
# discarding something the reader deliberately typed is how a dashboard
# teaches people to distrust it.
ORPHAN_TIME_NOTE = "Set a date for this time to apply."

# Shown instead of the charts when the window runs backwards. It says "From"
# and "To" rather than "From date": with time boxes in the bar the two dates
# can be equal and only the clock reversed, and naming the dates then
# describes a condition that holds.
DATE_ORDER_PROBLEM = "From must be on or before To."

# Which session-state key each widget name owns. One mapping, used by
# readiness, selection and pruning alike, so the three cannot disagree.
KEYS = {
    "partition": PARTITION_KEY,
    "benchmark": BENCHMARK_KEY,
    "node": NODE_KEY,
    "power_cap": POWER_CAP_KEY,
}


@dataclass(frozen=True)
class Spec:
    """What one page wants from the filter bar.

    partition/node/benchmark/power_cap are "single", "multi" or None (widget
    absent). `required` names the widgets that must hold a value before the
    page queries anything -- is_ready is derived from it rather than
    hand-written per page, which is what stops nine pages drifting apart on
    when they start querying.

    pairs_only restricts the Partition and Benchmark option lists to rows that
    measured a link between two nodes (db.PAIR_ROWS). It is how the
    Interconnect page finds its own subject matter instead of naming a
    benchmark: a second pair-reporting benchmark appears there on its own, and
    a partition that never ran one never appears at all.

    gpu_only restricts the same two option lists to rows that reported a GPU
    id (db.GPU_ROWS), the way pairs_only restricts them to link measurements.
    It is how the GPU page finds its own subject matter instead of naming the
    GPU benchmarks: a benchmark added later that reports per-GPU rows appears
    there on its own, and a CPU benchmark never does.

    top_x adds the "Top X" count the ranking pages need, zero_toggle the
    "Show zeros" switch, and cohort_toggle the Health page's choice of which
    window a node's peers are drawn from. All three are plain values with
    defaults, so unlike the other widgets none is ever absent from a selection
    and none belongs in `required`.

    exclude_jobs adds the job-id box under the bar. Every page declares it,
    the way every page declares dates -- a default of True would work and
    save ten lines, but every other widget in the bar is opted into
    explicitly, and one that appeared by magic would be one more thing to
    remember when a page is added.

    The session-state keys are module constants shared by every page, so a
    Partition chosen on one page survives a switch to another, and one page
    can hand off to another simply by writing them (see seed()).
    """

    cap_mode: str = "no_cap"
    partition: str | None = None
    node: str | None = None
    benchmark: str | None = None
    power_cap: str | None = None
    dates: bool = False
    gpu_median_toggle: bool = False
    top_x: bool = False
    pairs_only: bool = False
    gpu_only: bool = False
    zero_toggle: bool = False
    cohort_toggle: bool = False
    exclude_jobs: bool = False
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
        ("power_cap", spec.power_cap),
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


def node_note(options, benchmark_chosen):
    """What to say under the Node box, or None when the list speaks for itself.

    There is one case worth explaining: a benchmark that only ever measured
    links between two machines offers no single nodes at all (see
    db.SINGLE_NODE_ROWS), and an empty dropdown beside a chosen benchmark
    reads as a broken filter rather than as a benchmark that works differently.
    Gated on the benchmark being chosen because an empty list before then is
    just the cascade waiting for input.
    """
    if options or not benchmark_chosen:
        return None
    return (
        "No single nodes for this benchmark — it measures links between node "
        "pairs, which the Interconnect page ranks."
    )


def seed(partition=None, node=None, benchmark=None):
    """Pre-sets the filter widgets, for one page handing off to another.

    Every page reads the same session-state keys, so seeding is just writing
    them; the caller then calls st.switch_page. Values written here are
    scalars, for a single-select destination such as the Node page.

    A seeded value that does not exist on the destination is removed by
    prune() during render, so a stale hand-off degrades to an unset filter
    rather than to an empty chart with no explanation.

    A caller may only seed keys whose widgets it does not itself render.
    Streamlit raises StreamlitAPIException on any assignment to a
    session-state key after that key's widget has been instantiated, and
    render() instantiates them at the top of the page -- so a page seeding a
    filter it also shows would crash on the click that triggered the handoff.
    In practice this costs nothing: a filter the source page shows already
    holds the value the destination should inherit, precisely because the
    keys are shared. See views/timeline.py, which seeds the node and leaves
    the partition and benchmark it displays alone.
    """
    for key, value in (
        (PARTITION_KEY, partition),
        (NODE_KEY, node),
        (BENCHMARK_KEY, benchmark),
    ):
        if value is not None:
            st.session_state[key] = value


def clicked_category(event):
    """The category label behind a click on a horizontal bar, or None.

    Lives here beside seed() because the two are halves of one handoff: this
    reads which node was clicked, seed() writes it where the destination page
    looks. Keeping it out of the page body is also what makes it testable --
    a page module runs top to bottom inside a Streamlit script run, so a
    function defined in one cannot be imported and called directly.

    The bars are horizontal, so the category is on y and the value on x.
    Everything is guarded rather than indexed: an empty selection is the
    normal state on every rerun that was not a click, and st.plotly_chart
    returns None entirely when the chart is not in selection mode.
    """
    points = (event or {}).get("selection", {}).get("points", [])
    if not points:
        return None
    name = points[0].get("y")
    return name if isinstance(name, str) and name else None


def selected_categories(event, axis="x"):
    """Every distinct category behind a selection, sorted.

    The plural of clicked_category, and on the other axis by default: the
    Cluster page's bars are vertical, so a node name is on x -- and its charts
    are hundreds of bars wide, where dragging a box across a stretch of them
    is the only practical way to ask about more than one at a time. That drag
    arrives as one selection holding one point per bar.

    De-duplicated and sorted because what reads this lists node names: a node
    appears once however many of its bars the drag caught, and a list the
    reader has to scroll wants an order they can predict.
    """
    points = (event or {}).get("selection", {}).get("points", [])
    names = {point.get(axis) for point in points}
    return sorted(name for name in names if isinstance(name, str) and name)


def selected_bins(event):
    """[(bar index, group)] for a selection on a histogram, sorted.

    The index is Plotly's own point_index -- the bar's position, which is the
    bin's position, so nothing here has to match a click's x against a bin
    centre and there is no float equality on binned arithmetic to get wrong.

    `group` is the bar's customdata, which build_distribution sets to the name
    of the overlay the bar belongs to and leaves absent on a single-group
    chart. None therefore means "this chart has one distribution", not
    "unknown", and charts.bin_rows reads it that way.

    Guarded rather than indexed throughout, for the reason clicked_category
    is: an empty selection is the normal state on every rerun that was not a
    click, and st.plotly_chart returns None entirely when the chart is not in
    selection mode.
    """
    points = (event or {}).get("selection", {}).get("points", [])
    found = set()
    for point in points:
        index = point.get("point_index")
        if index is None:
            continue
        data = point.get("customdata")
        if isinstance(data, (list, tuple)):
            data = data[0] if data else None
        found.add((int(index), data if isinstance(data, str) else None))
    return sorted(found, key=lambda entry: (entry[0], entry[1] or ""))


def is_ready(spec):
    """True once every widget named in spec.required holds a value."""
    return all(
        bool(st.session_state.get(KEYS[name])) for name in spec.required
    )


def _bound(day, moment):
    """One date bound, with its time box folded in.

    Three outcomes, and the middle one is the point: a date whose time box is
    blank stays a `date`, so db._bound_epoch still widens it to the whole UTC
    day and every filter made before the time boxes existed returns the same
    rows. Only a date with a time typed beside it becomes a `datetime`.

    Takes the two values rather than reading session state, so the folding is
    testable without a script context.
    """
    if day is None:
        return None
    if moment is None:
        return day
    return datetime.combine(day, moment)


def get_selection(spec):
    """The current selection as a dict.

    A "single" widget gives a scalar or None; a "multi" widget gives a tuple,
    which is hashable and so can be passed straight to an st.cache_data
    -decorated query. A widget the spec omits reads None.

    "date_from" and "date_to" carry the time boxes folded in, so a bound is
    None, a `date`, or a `datetime` depending on how much of the pair the
    reader filled in. Folded here rather than passed on as two more values:
    the selection keeps exactly two date keys, which is what leaves
    db.get_rows's signature and all ten views' calls to it untouched.
    """
    # Parsed here rather than in the guard or in the pages: this is already
    # the function that turns widget state into values, and parsing once per
    # run is what stops the guard and the filter reading the same text and
    # disagreeing about what it says.
    exclude_ranges, exclude_error = (
        jobs.parse(st.session_state.get(EXCLUDE_JOBS_KEY, ""))
        if spec.exclude_jobs else ((), None)
    )
    return {
        "partition": _value(PARTITION_KEY, spec.partition),
        "benchmark": _value(BENCHMARK_KEY, spec.benchmark),
        "node": _value(NODE_KEY, spec.node),
        "power_cap": _value(POWER_CAP_KEY, spec.power_cap),
        "date_from": (
            _bound(
                st.session_state.get(DATE_FROM_KEY),
                st.session_state.get(TIME_FROM_KEY),
            ) if spec.dates else None
        ),
        "date_to": (
            _bound(
                st.session_state.get(DATE_TO_KEY),
                st.session_state.get(TIME_TO_KEY),
            ) if spec.dates else None
        ),
        "gpu_median": bool(st.session_state.get(GPU_MEDIAN_KEY)),
        # Falls back to the widget's own default rather than to None: a page
        # that declares top_x always gets a usable count, including on the
        # very first run before the number input has been drawn once.
        "top_x": (
            int(st.session_state.get(TOP_X_KEY) or TOP_X_DEFAULT)
            if spec.top_x else None
        ),
        # True for a page that never declared the toggle, so a page without
        # one keeps drawing zeros rather than inheriting whatever the last
        # page with a toggle left in the shared session state.
        "show_zeros": (
            bool(st.session_state.get(SHOW_ZEROS_KEY, SHOW_ZEROS_DEFAULT))
            if spec.zero_toggle else True
        ),
        # None for a page that never declared the radio, so the shared key
        # cannot leak a cohort mode into a page that has no cohort to choose.
        # A page that did declare it falls back to the widget's own default
        # rather than to None, exactly as top_x does, because get_selection
        # runs on the first script run too -- before the radio has rendered
        # once and written itself into session state.
        "cohort": (
            st.session_state.get(COHORT_KEY, health.POOLED)
            if spec.cohort_toggle else None
        ),
        # () for a page that declares no box, so the shared session key
        # cannot leak an exclusion into a page that never offered one.
        "exclude_jobs": exclude_ranges,
        "exclude_jobs_error": exclude_error,
    }


def selection_problem(selection):
    """The first reason this selection cannot be queried, or None.

    One function rather than a warning pasted into ten pages. Until the
    exclusion box existed there was one condition and ten identical copies of
    its message; a second condition would have meant ten more, and ten copies
    is how ten pages drift apart on which conditions they check at all.

    Only the first problem is returned, because only one message is drawn.
    The window is checked before the exclusion: it is the older filter and the
    one a reader is more likely to be holding wrong.

    Reads the parse error with .get so a caller whose selection predates the
    exclusion field is answered rather than raising.
    """
    if not db.is_valid_date_range(selection["date_from"], selection["date_to"]):
        return DATE_ORDER_PROBLEM
    return selection.get("exclude_jobs_error")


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
        options["partition"] = db.get_partitions(
            spec.cap_mode, spec.pairs_only, spec.gpu_only
        )
        prune(spec, options)
    partitions = tuple(selected(PARTITION_KEY, spec.partition))
    if spec.benchmark:
        options["benchmark"] = db.get_benchmarks(
            spec.cap_mode, partitions, spec.pairs_only, spec.gpu_only
        )
        prune(spec, options)
    benchmarks = tuple(selected(BENCHMARK_KEY, spec.benchmark))
    if spec.node:
        # singles_only always: the Node widget names a machine, and a
        # comma-joined name is a link. See db.get_nodes.
        options["node"] = db.get_nodes(
            spec.cap_mode, partitions, benchmarks, singles_only=True
        )
    if spec.power_cap:
        # Descends from partition and benchmark like every other level, and is
        # pruned here rather than only at the end for the same reason they are:
        # the sweep does not cover every partition, so arriving from a page
        # that chose one it does not cover must drop the stale cap.
        options["power_cap"] = db.get_power_caps(
            spec.cap_mode, partitions, benchmarks
        )
        prune(spec, options)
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

    # Two rows, because the widgets are two different kinds of thing. The
    # first holds everything that narrows the query -- the boxes and the dates
    # -- plus the button that acts on it; the second holds the switches that
    # only change how what was selected is drawn. Sharing one row made a
    # toggle look like one more filter, which it is not: turning "Show zeros"
    # off does not change the selection or the statistics.
    #
    # Both rows are cut into the same number of columns, so a switch lines up
    # under a filter box and is the same width as one. The alternative, giving
    # the second row only as many columns as it has widgets, spread two
    # toggles to opposite ends of the page.
    inputs = _input_slots(spec)
    controls = _control_slots(spec, options)
    width = max(len(inputs), len(controls))

    # vertical_alignment="bottom" is what puts the button on the same baseline
    # as the inputs -- without it the button floats level with their labels.
    for row in (inputs, controls):
        if not row:
            continue
        columns = st.columns(width, vertical_alignment="bottom")
        for column, name in zip(columns, row):
            with column:
                _render_slot(name, spec, options)

    # Its own full-width row rather than a slot in the bar, and no st.columns
    # around it -- equal columns would leave it about a tenth of the page
    # wide, too narrow to read a range string back and check it. Always
    # visible for the other half of the reason: an exclusion is a filter that
    # removes data, and one hidden behind a collapsed expander is one a
    # reader forgets they set.
    if spec.exclude_jobs:
        _render_slot("exclude_jobs", spec, options)


def _input_slots(spec):
    """The widgets that decide which rows the page queries, left to right, in
    the order the reader scans: what machine, what benchmark, what time span,
    how many to rank, then the action.

    Names only: every slot gets an equal share of the row. The widths used to
    be hand-tuned per widget -- a wider Node box, narrower dates -- which left
    the bar looking ragged and made each page's bar a different shape from the
    next. Equal columns keep one filter looking like another, and the Node box
    no longer needs extra room now that it has no search field beside it.

    Top X is here rather than on the control row despite narrowing only what
    is drawn: it is a box, and the row is split by what the widgets look like
    as much as by what they do. Refresh is here for the same reason -- it
    clears the query cache, so it belongs beside the things being queried.
    """
    slots = []
    if spec.partition:
        slots.append("partition")
    if spec.node:
        slots.append("node")
    if spec.benchmark:
        slots.append("benchmark")
    if spec.power_cap:
        slots.append("power_cap")
    if spec.dates:
        slots.append("from")
        slots.append("to")
    if spec.top_x:
        slots.append("top_x")
    slots.append("refresh")
    return slots


def _control_slots(spec, options):
    """The switches that change how the selection is drawn, left to right.

    Empty for a page that declares none -- Interconnect, whose every chart is
    a ranking of medians and deviations -- and render() then draws no second
    row at all rather than an empty one.

    The GPU toggle appears only when the current selection actually has
    per-GPU rows, so this row's contents are per-render, not per-page.
    """
    slots = []
    if spec.gpu_median_toggle and options.get("gpu_ids"):
        slots.append("gpu_median")
    if spec.zero_toggle:
        slots.append("show_zeros")
    if spec.cohort_toggle:
        slots.append("cohort")
    return slots


def _orphan_time_note(date_key, time_key):
    """Says so when a time box has no date beside it to sit in.

    The test is `is not None` rather than truthiness: time(0, 0) is truthy in
    Python 3, but writing the check the short way is how a later edit turns
    midnight into "no time given".
    """
    if (
        st.session_state.get(time_key) is not None
        and st.session_state.get(date_key) is None
    ):
        st.caption(ORPHAN_TIME_NOTE)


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
    elif name == "node":
        # Every node, with no separate search box: Streamlit's own selectbox
        # and multiselect filter as you type over the options they are given,
        # so a second text input was narrowing a list the widget could already
        # narrow itself. That box existed only to serve a render cap, and the
        # cap only existed to keep the list short for the box -- removing both
        # together is what makes every node reachable by typing.
        nodes = options.get("node", [])
        _selection_widget("Node", NODE_KEY, spec.node, nodes)
        note = node_note(nodes, bool(selected(BENCHMARK_KEY, spec.benchmark)))
        if note:
            st.caption(note)
    elif name == "power_cap":
        # Labelled in watts because the raw values are bare integers and a
        # dropdown reading "200, 300" beside a Partition box does not say what
        # of. The uncapped reference is deliberately not an option here: it is
        # the baseline the sweep is compared against, not a level of it.
        _selection_widget(
            "Power cap (W)", POWER_CAP_KEY, spec.power_cap,
            options.get("power_cap", []),
        )
    elif name == "top_x":
        st.number_input(
            "Top X", min_value=1, max_value=TOP_X_MAX,
            value=TOP_X_DEFAULT, step=1, key=TOP_X_KEY,
        )
    elif name == "from":
        # Stacked in one column rather than given a column each: the bar is
        # cut into equal columns and Powercap's row already holds seven, so
        # two more would leave every box too narrow to read a date back. The
        # labels say UTC because the bounds have always been UTC days (see
        # db._add_date_bounds) and nothing on screen admitted it -- a time box
        # without that word invites the reader to type their own wall clock.
        #
        # The time label is written out and then collapsed, so a screen reader
        # still hears it while the eye reads the pair as one control. step=60
        # gives minute resolution, which epoch_timestamp -- stored in seconds
        # -- can actually honour.
        st.date_input("From (UTC)", value=None, key=DATE_FROM_KEY)
        st.time_input(
            "From time (UTC)", value=None, step=60, key=TIME_FROM_KEY,
            label_visibility="collapsed",
        )
        _orphan_time_note(DATE_FROM_KEY, TIME_FROM_KEY)
    elif name == "to":
        st.date_input("To (UTC)", value=None, key=DATE_TO_KEY)
        st.time_input(
            "To time (UTC)", value=None, step=60, key=TIME_TO_KEY,
            label_visibility="collapsed",
        )
        _orphan_time_note(DATE_TO_KEY, TIME_TO_KEY)
    elif name == "gpu_median":
        st.toggle("Median across GPUs", key=GPU_MEDIAN_KEY)
    elif name == "show_zeros":
        # "Show zeros", not "Hide zeros": the label states what the switch
        # does when it is on, so an on toggle and a chart containing zeros
        # agree. The help text carries the half that does not change, because
        # a reader turning zeros off may reasonably expect the statistics to
        # move, and they do not.
        st.toggle(
            "Show zeros", key=SHOW_ZEROS_KEY, value=SHOW_ZEROS_DEFAULT,
            help=(
                "A zero means no reading was reported. Turning this off "
                "removes those rows from the charts. The statistics exclude "
                "them either way."
            ),
        )
    elif name == "cohort":
        # Horizontal so it occupies one filter-bar slot like every other
        # widget, rather than stacking two rows and leaving the bar ragged.
        # The help text names what each mode cannot see, because that is the
        # part a reader cannot infer from the label: neither mode is the
        # correct one, they answer different questions.
        st.radio(
            "Cohort", health.COHORT_MODES, horizontal=True, key=COHORT_KEY,
            help=(
                "Which peers a node is compared against. Pooled uses every "
                "run in the date range, so fleet-wide drift and daily "
                "temperature swings are inside the comparison. Bucketed "
                "compares a run only with runs from around the same time, "
                "which cancels both — but then a regression affecting every "
                "node at once leaves nobody standing out."
            ),
        )
    elif name == "exclude_jobs":
        st.text_input(
            "Exclude job IDs", key=EXCLUDE_JOBS_KEY,
            placeholder="2100-2200,2300,2400-2500",
            help=(
                "Job ids and inclusive ranges, comma separated. Those runs "
                "are dropped from every chart, the statistics and the "
                "exported file. Leave it empty to keep everything."
            ),
        )
    elif name == "refresh":
        if st.button("Refresh", key="filter_refresh"):
            # Re-fetch an S3 location (a local path is a no-op), then drop the
            # cached query results and rerun, so app.py's data-source check
            # shows the outcome -- including a failed refresh -- at the top.
            source.refresh(db.RESULTS_DB_PATH)
            st.cache_data.clear()
            st.rerun()


def _selection_widget(label, key, cardinality, options):
    if cardinality == "single":
        st.selectbox(
            label, options, index=None, key=key,
            placeholder=f"Choose {label.lower()}",
        )
    else:
        st.multiselect(label, options, key=key)

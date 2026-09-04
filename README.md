# clusterbench-dashboard-poc

A Streamlit dashboard for reading HPC benchmark regression data: pick a partition, a benchmark and a date range, and see how performance, power and thermals are distributed — with the median, the spread around it, and the density of each region of the distribution.

Proof of concept. Nine pages:

- **Health** — the nodes of one partition and benchmark ranked by how far they sit from their peers, one signed *z* per metric, so a row names the likely cause. The list to start from.
- **Histograms** — distributions across a whole selection, one or several `(partition, benchmark)` groups overlaid. Select a bar to list the nodes inside it.
- **Cluster** — every node of one partition as a bar: its median, whiskered to its own min and max, on an axis that scrolls sideways past 900 of them. One shared sort order across all five metrics.
- **Node** — one node's runs over time, with that node's distribution beside each timeline.
- **Correlation** — Pearson *r* between every pair of metrics as a heatmap, plus a scatter panel per pair with both axes rescaled to 0–1. The only page that reads `uptime_seconds`.
- **Timeline** — the nodes whose readings swing widest, ranked by fluctuation percentage, with their lines over time beside the ranking. Clicking a bar opens that node on the Node page.
- **Powercap** — a violin per cap level, over the rows whose cap level is unambiguous. The only page that reads the capped slice.
- **Interconnect** — the node pairs measured by a link benchmark, ranked by how far each link (and each node, across its links) sits from the selection median.
- **Heatmap** — the same pair rows as a matrix, first node across and second node down, one cell per measured link. Sparse by nature, and every panel says how sparse.

## Requirements

- Python 3.12 (developed against 3.12.3)
- A virtualenv at `~/.venv`, or override with `make VENV=/path/to/venv`
- `results.db` in the repo root — see [Data](#data)

```bash
make install    # installs the pinned dependencies into $(VENV)
```

Dependencies are pinned exactly in [requirements.txt](requirements.txt). One pin needs explaining rather than upgrading: `starlette==1.3.1`. Streamlit 1.61 requires starlette without an upper bound, but calls its gzip middleware in a way starlette 1.4.0 broke. Installing the latest starlette makes **every browser request** return HTTP 500 while a plain `curl` healthcheck still returns 200 — because the middleware only runs on requests that send `Accept-Encoding: gzip`, which `curl` omits by default. `make smoke` sends that header deliberately, so it catches this; a naive healthcheck does not.

## Running

```bash
make serve                 # http://localhost:8501
make serve PORT=8600       # somewhere else
```

The app is configured `headless = true` ([.streamlit/config.toml](.streamlit/config.toml)) because auto-opening a browser is unreliable under WSL and the first-run email prompt blocks startup. Open the printed Local URL yourself.

Light is the default theme regardless of your OS preference; Streamlit's own Settings dialog can still override it per user.

## Data

Two DuckDB/SQLite files live in the repo root and are **gitignored** — they are provided externally, never committed (`scheduler.db` alone is ~150 MB):

| File | Used? | Notes |
|---|---|---|
| `results.db` | **yes** | DuckDB. Single `results` table (89,117 rows as of 2026-08-07, and growing). The only thing the app reads. |
| `scheduler.db` | **no** | Present but deliberately unused. See below. |

Point the app at a different results database with `RESULTS_DB_PATH`:

```bash
RESULTS_DB_PATH=/path/to/other.db make serve
```

### Why `scheduler.db` is not used

It holds a real `cluster` column with proper names (Alex, Fritz, Helma), joinable to `results` on `job_id` with full row coverage. Cluster names were the only thing that join would have bought, and the cluster dimension was removed from the UI (see below), so the second database stays out of the query path entirely. **Do not reintroduce it** without revisiting that decision.

### Data quirks that shape the queries

These are not obvious from the schema and each one is load-bearing. Counts quoted below are dated evidence, not invariants: **the database grows over time and space**, so nothing in the code may depend on a row count, a node count, or a set of observed values. Cap levels, partitions, benchmarks, nodes and GPU ids are all read at query time, never listed in code.

- **There is no cluster column.** Cluster used to be derived from the leading letter of `node_name`, which surfaced in the UI as a bare `a`, `f` or `h` — confusing to read. The dimension was dropped rather than translated: within `results.db` each partition maps to exactly one cluster, so filtering by partition already pins it.
- **"Not power-capped" is recorded two different ways.** Rows written before roughly 2026-01-30 leave both cap columns NULL; rows written after set both to `0`. Both mean *no cap was applied* — verified: at `gpu_power_cap = 0` a run draws full power and scores like an uncapped one, while caps of 200–400 visibly throttle. So every page but Powercap filters on `(cpu_power_cap IS NULL AND gpu_power_cap IS NULL) OR (cpu_power_cap = 0 AND gpu_power_cap = 0)`, and Powercap filters on `(cpu_power_cap > 0 OR gpu_power_cap > 0)`. The two predicates partition the table exactly, deliberately: a row capped on one column alone would otherwise satisfy neither and vanish from every page. Both live in `db.py` and nowhere else — no page writes its own cap SQL.

  The earlier filter, `cpu_power_cap IS NULL` alone, silently hid every row from the newer era: the whole `cpu` partition, all of the OSU benchmark, and everything recorded after January 2026.
- **A `0.0` metric value means "no reading was reported"**, not a measured zero — the data stores it as `0.0` rather than NULL, and it is common. Whole partition/benchmark combinations read all-zero (`temperature_c` across the GPU partitions' CPU benchmarks, `total_power_mem_w` across every GPU partition). Current policy: **zeros stay in the chart and are excluded from every statistic**, with a caption on each affected chart saying so. This policy is provisional — see [Known gaps](#known-gaps).
- **`epoch_timestamp = 0`** on 2,208 rows is a timestamp-capture bug, not corruption — every other column is valid. Those rows are included when no date filter is set and excluded once either bound is picked. That needs an explicit `epoch_timestamp > 0` condition: a To-only filter has no lower bound, so `0 <= to` is trivially true and the rows would otherwise leak in.
- **The power-cap sweep and the timestamp bug overlap exactly.** Every capped row whose cap level is usable carries `epoch_timestamp = 0`; every row with a real timestamp is one of the ambiguous ones. Measured 2026-08-08: `(6 rows per run, epoch zero) = 2,208` and `(36 rows per run, timestamped) = 11,520`, with no row in either off-diagonal. Since a date bound excludes epoch-zero rows by design, **any date window empties the Powercap page** — so that page says so explicitly rather than showing a generic "No data". Neither predicate is wrong; the overlap is a property of this dataset and is not deducible from either fact alone.
- **Date bounds are UTC**, built with `tzinfo=timezone.utc`. A naive `datetime.timestamp()` is read as host local time, which made the row count for a given date depend on which machine ran the dashboard (2025-09-26 returns 442 rows read as Europe/Berlin vs. 654 as UTC).

## Reading the charts

Filters sit at the top of the page, and each page declares which of them it wants: Histograms takes Partition and Benchmark as multi-selects; Cluster and Heatmap take them one at a time; Node takes Partition, Node and Benchmark one at a time, plus a `Median across GPUs` toggle; Timeline, Interconnect and Health add a `Top X` count; Powercap adds a `Power cap (W)` multi-select; Health adds a `Cohort` radio choosing which window its peers are drawn from. Nothing queries until that page's required filters are all set.

**The bar is two rows, split by what a widget does.** The first holds everything that decides which rows are queried — the boxes, the dates, `Top X` — and the `Refresh` button that clears the query cache. The second holds only the switches that change how an already-made selection is drawn: `Median across GPUs`, `Show zeros`, `Cohort`. They shared one row until 2026-08-08, which made a toggle look like one more filter; it is not one, and turning `Show zeros` off changes neither the selection nor the statistics. Both rows are cut into the same number of columns, so a switch lines up under a filter box and is the same width as one — cutting the second row to its own widget count spread two toggles to opposite ends of the page. A page declaring no switches (Interconnect) draws no second row rather than an empty one.

**Each date bound carries a time box under it, and both are UTC.** The bounds were always UTC calendar days — `datetime.combine(date, time.min/max)` with `tzinfo` pinned, because a naive conversion made the row count for a given date depend on the timezone of whatever machine served the dashboard (2025-09-26 returned 442 rows read as `Europe/Berlin` and 654 read as UTC). Nothing on screen said so until the time boxes arrived; the labels now do. A blank time box means the whole day, exactly as before — `time.min` for `From`, `time.max` for `To` — so time is purely additive and every filter made before the boxes existed returns the same rows. A time typed with no date beside it names no instant and is not used; the bar says so under the box rather than discarding it silently. The boxes stack inside the columns the dates already occupy rather than taking two of their own, which is what keeps the bar the same width on the page that holds the most filters.

**`Exclude job IDs` takes ids and inclusive ranges** — `2100-2200,2300,2400-2500` — and drops those runs from every chart, every statistic and the exported file. It sits in a full-width row of its own beneath the bar: equal columns would leave it a tenth of the page wide, too narrow to read a range string back, and an exclusion hidden behind a collapsed expander is one a reader forgets they set. Whitespace and empty tokens are ignored; overlapping and adjacent ranges are merged, so the count of excluded jobs does not depend on where the commas went. Anything else — a range that counts down, an id below 1, a pasted en dash, a stray letter — blocks the query and is named back to the reader, and the charts do not redraw. That strictness is deliberate and it does cost something: a range pasted out of a chat window or a PDF arrives with `–` rather than `-` and will be refused. The alternative is worse, because a parser that skipped the token would draw unfiltered rows under a filled-in exclusion box, and a dashboard quietly showing more data than it was asked for is the one failure worth blocking for. What was removed is reported in its own caption — `37 jobs, 412 rows excluded` — and ranges that matched nothing say so rather than sitting there looking effective. The filter is applied to the frame the query returns rather than in SQL, which is what makes that count the difference between two frame lengths instead of a second query, and what keeps the query cache keyed on the filters that decide which rows exist.

**The Node box holds every node and filters as you type** — there is no separate search field. Streamlit's own selectbox and multiselect already narrow their options as you type, so the extra text input was filtering a list the widget could filter itself. It existed only to serve a 50-option render cap, and the cap existed only to keep the list short enough for the box; removing both together is what makes every node reachable. The largest list today is 991 options.

**The Node box never offers a comma-joined name.** A `node_name` like `a0531,a0532` is a measurement of the *link* between two machines, not a machine — and picking one would be a dead end, since `get_rows` matches the name exactly and would select only those link rows. A benchmark that measures nothing else therefore offers no nodes at all, and says so under the box rather than leaving an empty dropdown that reads as a broken filter. Those rows are the Interconnect page's subject.

**Every page that plots raw values has a `Show zeros` toggle**, defaulting to on. A zero means no reading was reported; turning the switch off drops those rows from the charts. The statistics exclude them either way, so the medians and percentages do not move — and the disclosure caption stays either way too, changing only from "shown in the chart" to "hidden from the chart". On Correlation the caption is per panel and counts the rows where *either* of that panel's two metrics read zero, the same pairwise rule *r* uses (`stats.pair_zero_note`). A chart quietly missing a third of its rows is more misleading than one showing a spike at zero, which is also why the default is on. Interconnect has no such toggle by design: every chart on it is a ranking of medians and deviations, which have always excluded zeros, so the switch would visibly do nothing.

Correlation, Timeline and Powercap are single-select on Partition and Benchmark. `benchmark_score` has no common scale across benchmarks — HPL's median is 3,811 and STREAM's is 305 — so a coefficient, a dispersion ranking or a cap sweep computed over two of them pooled would describe which benchmark ran rather than what was asked. Node, where it appears, is multi: narrowing to a few nodes refines one comparable population rather than pooling two.

Option lists cascade — choosing a partition narrows Benchmark to what that partition actually ran, and narrows the Node list to the nodes that ran it. Most `(partition, benchmark)` combinations do not exist, so an uncascaded list would offer dead ends. A selection that a narrowed list no longer contains is dropped before the widget is drawn.

**The filter bar is equal columns on every page, on both rows.** The widths were hand-tuned per widget until 2026-08-07 — a wider Node box, narrower dates — which left the bar ragged and gave each page's bar a different shape. `st.columns(n)` with no weights keeps one filter looking like another, and the Node box stopped needing extra room when its search field went away. A test asserts it on every page and every row at once, reading each column's weight off the proto.

**Every plot area carries a light border** (`charts.PLOT_BORDER_COLOR`), applied by the chart builders rather than by the pages, so a chart is framed by being a chart. It is drawn from the axis lines rather than as a rectangle shape — a shape would land in `layout.shapes` beside the median lines, which several assertions count. Empty "No data" panels are framed too: an unframed blank in a row of framed panels reads as a rendering failure rather than as a measurement never taken.

**Every chart resets on double-click** — original axis ranges, refitted to the container. That is the way back from any zoom or pan, and it is `charts.PLOT_CONFIG`, passed at every `st.plotly_chart` call because Streamlit takes the Plotly config per chart rather than globally. A test parses `views/*.py` and fails if any call omits it.

**Time plots start their value axis at zero.** Left to fit its data, the axis zooms into whatever narrow band a stable node occupies, and half a percent of drift fills the panel and reads as a collapse — so a wobble is only legible against the size of the number it is a wobble in. This applies to the Node page's timelines and the Timeline page's, where it matters most: those lines were *selected* for swinging widest. The time axis itself is untouched — a date has no zero worth showing, and 1970 is not a baseline. Histograms are unaffected; a count axis already starts at zero.

### Exporting

**Every page carries an `Export CSV` button**, sitting under the row count and above the charts, and every one of them writes the same shape of file: the rows behind what is on screen, with `results.db`'s own column names in `results.db`'s own order (`db.ROW_COLUMNS`, the fourteen columns the pages read — `sub_job_id` and the two energy columns are not queried by anything). Nothing is reformatted on the way out, so a NULL power cap writes as an empty field rather than as a `0` or a `0.0`, and a comma-joined `node_name` survives as one quoted field. Anything a page added for its own drawing is dropped: the Histograms `group` label, the Interconnect `node_a`/`node_b`/`link` split. The file is meant to load back against the table it came from.

Which rows a page exports is the frame its charts were built from, and the two boundaries are deliberate:

- **After the exclusions a page makes because the data cannot be read** — the Powercap runs whose cap level is ambiguous, the Interconnect rows that do not name exactly two nodes. Those are already off the screen and already reported in a warning, so a file carrying them back would be a second, contradictory answer. The count in the caption is the count in the file.
- **Before `Top X`, `Rank by` and `Show zeros`.** Those three narrow or reorder what is *drawn* from a selection already made; none of them is a filter. A Timeline export holds every node in the partition, not the ten the ranking shows — a file that shrank with a display control would be a trap for anyone recomputing a partition-wide figure from it. The button's help text says so, because "Top 10" beside an export button plainly invites the other reading.

Health is the one page whose export is not what it displays: the table's z scores, recent count and span are that page's arithmetic over peers and none of them is a column of `results.db`, so the button downloads the runs the table was computed from.

The filename is built from the selection rather than from a clock — `clusterbench-timeline-a100-HPL-2026-01-01T14-00_to_2026-01-31T18-30-excl2100-2200_2300.csv` — so re-exporting an unchanged view produces the same name and a reader can tell whether they already have it. The page name leads because cap mode is declared in a page's `Spec` rather than by a widget, so it is nowhere in the selection and only `powercap` in the name separates the capped slice from the uncapped one. A wide multi-select names its first three values and counts the rest (`-and37more`), and every value is sanitised, since partition and node names come out of the database. A bound carrying a time of day reads as `2026-01-01T14-00`, with a hyphen inside the clock because a colon is illegal in a Windows filename. The job-id exclusion comes last, as `excl2100-2200_2300`, and is bounded the same way a wide multi-select is.

Streamlit's `download_button` wants the bytes up front — there is no callback that produces them on click — so the CSV is encoded on every rerun of a page that has data. Measured 2026-08-08: the widest selection the dashboard can make, every partition crossed with every benchmark (69,251 rows), encodes in 0.23 s and weighs 5.9 MB, and the widest single `(partition, benchmark)` pair is a fifth of that. Caching it would mean hashing the frame on every rerun to discover whether it had changed, which is not obviously cheaper than re-encoding it.

### Node

One node, one benchmark, over time. Each metric gets a wide timeline and a narrow histogram side by side, sharing a median: the timeline's dashed horizontal line and the histogram's dashed vertical line mark the same number.

GPU benchmarks store one row per GPU, so a node reports several readings at a single timestamp and they genuinely differ — a single degrading GPU shows up as one line drifting from its siblings. The `Median across GPUs` toggle collapses them to one line plus a shaded min–max band, so the spread survives the collapse rather than being averaged away. It only appears when the selection actually has per-GPU rows. A dotted line tracks the rolling median over a 5-sample window; sampling is irregular, and slow drift is otherwise invisible against run-to-run noise.

The histogram's bin count is `ceil(sqrt(n))`, clamped to 5–50. A single node contributes on the order of ten runs, and ten values across fifty bins is a picket fence rather than a distribution. The panel captions its sample count and bin count so a five-bar chart explains itself.

### Histograms

A **group** is one `(partition, benchmark)` pair, derived from your selection — there is no "Color by" control.

- **One group** → a single histogram whose bars are coloured by their own count along viridis: bright where the distribution is dense, dark where it thins out. A dashed line marks the median, labelled with its value, and a `±N%` badge sits top left.
- **Several groups** → one histogram per group, overlaid, each a flat viridis sample, all sharing bin edges so the shapes are actually comparable. Every group gets a dashed median line in its own colour, and the medians move into a single top-left block (labels on the lines collide once distributions overlap).

The badge and the block share the same corner, so the readout does not jump when a second group is added. The Correlation page's scatter panels keep their `r` on the **right**: those are read as a grid, where a left-hand annotation would sit under the previous row's x-axis label.
- **More than six groups** → the charts still render with all their median lines, but the in-chart block is dropped (seven or more lines overflow the plot) and a caption asks you to narrow the filters. Viridis is a sequential palette; its samples stop being distinguishable long before 24 overlays.

The **fluctuation percentage** takes whichever of the minimum and maximum sits furthest from the median and expresses that gap as a percentage of the median — a single magnitude, not a direction.

A metric with no non-zero reading in the current selection has no median: no line is drawn and both readouts show `N/A`. A median line sitting far from the tallest bar is expected, not a bug — that bar is the spike at zero which the statistics ignore.

**Selecting a bar names the nodes inside it.** A bar pools every node whose reading landed in its bin, and "is this spike the whole partition or three machines" is the question a spike invites. Click one, or drag a box across several, and the distinct node names appear under the chart in a box that scrolls — a bin can hold several hundred of them, so the panel is bounded and the count sits in its heading rather than at the bottom of the list. Nothing is listed until something is selected: an always-on panel under all five charts would push the page off the screen to answer a question nobody asked.

The bar a click lands on and the rows the panel lists come from **one** binning (`charts.bin_edges`, read by both `charts.build_distribution` and `charts.bin_rows`), and the click is decoded from Plotly's `point_index` — the bar's own position, which is the bin's position, so nothing compares a click's *x* against a bin centre. With several groups overlaid one bar belongs to one group: each bar carries its group name as `customdata`, so the panel lists that overlay's nodes rather than every group's rows in the same value range.

### Cluster

Every node of one partition and benchmark, one bar each, five metrics down the page. The bar is the node's **median** and the whisker its own **min and max** — both, because a node that is merely slow and a node swinging between fast and stopped have the same median and are the same bar without the whisker, and telling those two apart is most of what a per-node view is for. Zeros are excluded from all three, as everywhere else.

**The axis scrolls sideways; the page does not get wider.** `multinode` had 991 nodes on 2026-08-18 and grows. Each node gets 16 px and the chart is drawn at its natural width inside a container that scrolls, rather than 991 bars being squeezed into a thousand pixels — which gives each node one pixel and collapses the axis labels into a grey smear.

That takes **two CSS rules and one arrangement that works**, which is worth writing down because the obvious routes do not. Plotly inside Streamlit measures its container and redraws to fit it, so a figure carrying `layout.width` is resized straight back down (Streamlit relayouts on every resize, and `config={"responsive": False}` does not stop it), and `st.plotly_chart(width=4880)` lands on an element whose own CSS caps it at 100% of the page. What works is forcing the *element* wide — `div[class*="st-key-cluster_chart_"] { width: Npx !important; flex: 0 0 auto }` — and letting Plotly follow it, inside a container with `overflow-x: auto`. Verified in a real browser on 2026-08-18: a 305-node selection renders 4,910 px wide in a 1,338 px box and scrolls to 3,572; 991 nodes render 15,886 px wide in about 20 seconds, and the page body itself never scrolls horizontally. The classes are the `st-key-` ones Streamlit derives from a container's or widget's `key`.

The **value axis scrolls away with the chart** — it is one SVG, and Plotly cannot pin an axis inside it. So the metric's name is printed *outside* the box, where it stays put, and `build_node_bars` deliberately sets no in-figure title; the exact numbers live in each bar's hover, which travels with the bar.

**One sort order, shared by all five charts.** `Sort by` takes a metric and reorders every chart on the page, not just that metric's own, because reading *down* a column is how you ask whether the slow node is also the hot one — five charts sorting themselves independently would put one node in five places. `Node name` is the reset, and the page opens on it, ascending. Nodes with no median on the sort metric keep their name order at the end: they cannot be placed among the sorted ones without inventing a value, and dropping them would make the axis depend on which metric you sorted by.

**Dragging a box across the bars lists their nodes**, in the same scrollable panel the Histograms page uses. A single bar is a single node here, so the panel earns its place on a drag — that is how you ask "which nodes are in this dip" on a chart hundreds of bars wide.

A node whose every reading on one metric is 0 has no median, so there is no bar to draw. With `Show zeros` on (the default) it is drawn flat at zero and counted in a caption; with it off it leaves the axis and the caption says so instead. Either way the count is on screen, because a chart quietly holding fewer nodes than the one above it is the kind of difference nothing explains.

### Correlation

A heatmap of Pearson *r* over six metrics — the usual five plus `uptime_seconds`, which no other page reads because it is a property of the node rather than a result of the benchmark. Below it, one scatter panel per unordered pair.

The panels sit **two to a row**. They were briefly laid out as a triangle with one row per x-axis metric, which grouped each row usefully but made the widest row five panels across — too narrow to see the cloud in. Panel size won; the pairs still come out in x-metric order, so the grouping survives in the reading order even though the rows no longer align to it. Each panel carries a dashed **least-squares fit** — the line *r* is the standardised slope of — computed over the same rows as *r* and drawn only across the range those rows span, so it never extrapolates through a region nothing measured.

Zeros split the two halves apart. A scatter **point** is a chart, so zeros plot; ***r*** is a statistic, so it is computed over the rows where **both** metrics are non-zero — pairwise, since dropping zeros per column would pair a real reading against a missing one. A metric that is constant across the selection has no variance and no defined correlation: its cell and its panel both read **No data**, and a caption at the top names the metrics that were never read. That is the common case, not the exotic one — `total_power_mem_w` was entirely zero on 17 of 22 `(partition, benchmark)` combinations on 2026-08-07.

Both scatter axes are rescaled to 0–1, which is what puts panels over watts, megahertz and seconds of uptime on one comparable scale. It does not move the coefficient: Pearson's *r* is invariant under linear rescaling. The fit is computed in the metrics' own units and only its two endpoints are mapped onto those axes — fitting the plotted coordinates instead would be subtly wrong, because `normalise` sends the smallest value to exactly `0.0` and `0` means "never read", so each column's minimum row would silently drop out. The heatmap is the one deliberate departure from viridis in this dashboard — *r* is diverging, and a sequential scale renders −1 and +1 as merely two different colours.

Each panel draws at most `charts.SCATTER_POINT_LIMIT` (2,000) points, taken at even spacing across the frame so every period of the selection is represented and two renders of an unchanged selection show the same points. Only the drawing is capped — *r* is computed over every usable row, so the coefficient does not move when the cap bites, which is what makes it safe for the panel not to mention the thinning at all.

**Both axes are pinned to exactly 0–1 and cannot be left.** `range` sets the opening view and `minallowed`/`maxallowed` bound where zooming and panning may go, so the box means the same thing on all fifteen panels and a drag cannot wander into the empty space outside normalised data. Zooming *within* the box still works, and double-click restores the full square. A fitted line may leave the box and be clipped at the boundary — it is a prediction at the ends of the usable x range, and that can fall outside the y range the whole column spans (7 of 51 panels on 2026-08-07, one reaching −0.30).

A panel shows its coefficient and nothing else. Both row counts it used to carry — the rows behind *r*, and the drawn-of-total when thinned — were removed: they are bookkeeping about the query rather than findings about the metrics, and they were the noisiest thing on a panel whose whole content is one number and a cloud. The axes carry the metric's name without restating the 0–1 scale, for the same reason; it repeated on thirty axis titles.

### Timeline

The nodes whose readings swing widest within one partition and benchmark, ranked by the same **fluctuation percentage** the histograms display. Scale-free, so it stays comparable across metrics, and it reuses one definition of spread rather than adding a second that only this page uses. Each metric gets the ranking beside a timeline of exactly those nodes' lines, against the whole selection's median — the baseline spans every node, including the ones not drawn, since it is what the drawn ones are unusual against.

**The fluctuation axis is fixed at 0–100% on every ranking**, so a bar's width means one thing across all five metrics rather than being relative to whichever node happened to be worst. It has to clip rather than fit: fluctuation is a percentage of the node's *own* median, and a near-zero median sends it to absurd heights — the worst node reached 1.3×10¹³% on `h100` Power Draw on 2026-08-07, and an axis fitted to that renders every other bar as a single pixel. Bars past the end are drawn to the edge, keep their true value on the label and in the hover, and are counted in a caption naming the widest, so the clip hides nothing.

A node needs three real readings to be ranked. Over one reading the fluctuation is exactly 0, which is not "stable" but "never measured twice", and it would sort to the calm end of a ranking of instability; over two it is half the range. Nodes below the threshold are counted in a caption rather than silently dropped or silently ranked — runs per node ranged from 1 to 2,430 on 2026-08-07, so this is a populated case.

Clicking a bar opens that node on the Node page. Only the node is handed over: Partition and Benchmark already hold the right values, and Streamlit forbids writing a session-state key whose widget has already been drawn this run.

### Powercap

One violin per cap level, per metric, grouped on the cap that was actually set. Cap levels come from the database, never a literal list, and the axis sorts them numerically so a widened sweep does not put 1000 W before 200 W. Zeros stay in the violins — a violin is a distribution chart — with the usual caption.

**There is no uncapped baseline.** The page briefly fetched the uncapped runs as a second query and drew them beside the sweep; that was removed on 2026-08-08. This page answers "what did each cap level do", and an uncapped violin on the same axis is a different question wearing the same shape.

**Rows whose cap level is ambiguous are dropped, and the count is reported.** This is the important thing about the page. A run of one GPU should hold one row per cap level; where it holds the cross product of every level with every measurement, the cap column cannot say which reading came from which cap. `stats.unfanned` detects that structurally — more rows in a run than distinct levels — and excludes those runs rather than guessing at the pairing. See [Known gaps](#known-gaps) for what it currently removes and why that matters.

### Interconnect

The rows whose `node_name` names two nodes. The page never mentions a benchmark by name: its Partition and Benchmark lists are restricted to rows matching `node_name LIKE '%,%'`, so it offers exactly what measured a link. Today that is OSU; a second link benchmark would appear on its own, and `preempt`, which never ran one, never appears.

**Two rankings, not a matrix.** There are two per metric: one bar per link, and one bar per node over the links it takes part in at either end. The endpoints are sorted before being joined, so a link measured as (a, b) and one measured as (b, a) land on the same bar. Splitting the pairs into axes instead gives a grid 0.51% filled on `cpu`/`OSU` (290 links over a 217 × 219 grid, 2026-08-18), and grid area grows with the square of the node count while measured pairs grow linearly — so the matrix gets emptier as the cluster grows, which is why the rankings and not the grid are this page. The grid is drawn on its own page (see [Heatmap](#heatmap)), added on request 2026-08-18; it does not replace these rankings and it states its own fill on every panel.

Both rank by **distance from the selection median**, not "worst first". The metric list has no shared polarity — a low `benchmark_score` is bad, a low `temperature_c` is not — so distance is the only metric-agnostic ordering, and it surfaces both an unusually slow link and an unusually fast one. Each bar carries the **signed** deviation, so direction is on screen even though the sort ignores it.

**How to read a bar.** Pick `cpu` and `OSU`. The caption under the filters names the reference: *selection median 12,345.6 — bars show each link's and node's distance from it*. A left-hand ranking bar reading `−4,102.3` means that link's own median sits 4,102 below the median of every link measured in the selection; the right-hand ranking says the same thing for one node across every link it appears in, either end. So a node near the top of the right-hand chart is unusual across *its links*, not necessarily unusual as a machine — that question is the Health page's. A link at the top of the left-hand chart with both its endpoints absent from the right-hand chart is a link problem; one whose endpoint also tops the node ranking is a node dragging every link it touches. Bars are sorted by magnitude, so the first bar is the furthest from normal in *either* direction, and the sign tells you which.

Two things routinely surprise readers here. **A metric with no bars at all was never read**: `temperature_c` and `total_power_mem_w` are 0 on every pair row in every partition (2026-08-18), and the panel says *No readings for … in this selection* rather than drawing an empty axis. And **`Top X` does not mean "the worst X"** — it means the X furthest from the median, which includes the unusually *fast* links.

### Heatmap

The same pair rows as [Interconnect](#interconnect), drawn as a matrix instead of a ranking: the **first** node of the sorted pair across the x axis, the **second** down the y axis, one cell per measured link, coloured by that link's median on the metric. Five panels, two to a row, small enough that a whole grid is on screen at once — the shape of it is the point. Hover a cell for both node names and the value.

Because the endpoints are sorted before being placed (`pairs.split`), every link lands in the half of the grid where the first name sorts before the second, and the mirror cell is always empty: a link is undirected, and drawing both cells would say there were two. The axes carry only the names that actually appear on their own side of a link, which is what keeps a 305-node partition to a 217 × 219 grid rather than 305 × 305.

**It is a sparse matrix, and every panel says how sparse** — `241 of 47,523 cells measured (0.51%) · 217 × 219 grid`. That emptiness is a property of the data, not a rendering fault: `OSU` measures the pairs somebody chose to run, which is a handful of the pairs that exist, and they are mostly neighbours (`h31-01 ↔ h31-02`, `h31-02 ↔ h31-03`, …) so the measured cells sit near one diagonal. Read the number before reading the picture.

Unmeasured cells are **gaps, not zeros**: they have no hover at all, so "no link was measured between these two" cannot be misread as "this link measured 0". A metric no link reported gives no grid and a caption saying so, for the same reason. Past 25 categories on an axis the tick labels are dropped rather than drawn at a pixel each, and a caption says the names are in the hover.

No `Top X` (a matrix is not a ranking) and no `Show zeros` (every cell is a median, and medians have always excluded the readings that were never taken, so the switch would visibly do nothing).

### Health

The one page whose output is a worklist rather than a chart: the nodes of one partition and benchmark ranked by how far they sit from their peers, with one signed **z** per metric beside each. Reading across a row is the point — a low score with a low frequency and a high temperature is thermal throttling, and a low score at normal frequency and temperature is not, which points at memory, interconnect or silicon instead. Every other page is a drill-down; this is the list to drill down from.

**Peer-relative, because absolute is meaningless here.** `benchmark_score` has no common scale across benchmarks and no fixed "good" value within one. A node is slow only next to the nodes beside it running the same thing. Normalising against that cohort also disposes of two confounds for free: fleet-wide drift over the 350 days of data and the daily temperature cycle both move a whole cohort together, so they cancel rather than needing to be modelled.

**Both the center and the scale are between-node quantities** over the peer node medians — the median, and 1.4826 × their MAD. The question is whether a node is unusual *among nodes*, so the yardstick is how far apart nodes sit. An earlier version scaled by *within*-node run-to-run noise instead, which is a different and much smaller quantity: `multinode`/`HPL` node `f0240` read 61.15 °C against 455 peers spanning 50.71–60.48 — the hottest, but inside the peer range — and scored **z = 118**. Against how far apart the 455 nodes sit it scores 5–6. That version also could not score most runs at all: 92% of `h100` nodes have exactly one run inside a 7-day bucket, so almost no peer had a run-to-run spread to contribute.

Every cohort statistic takes **one contribution per peer node, not per row**, and leaves the scored node out of both halves. Run counts inside a cohort are usually within a factor of two, but on `spr2tb` one node held 2,429 runs against a cohort median of 15 on 2026-08-08 — pooling rows would let it define the center the other fourteen are judged against. Leave-one-out matters on the MAD as much as the center: an outlier left in inflates the spread it is then measured against, which is how it hides.

**Two cohort windows, and neither is the right one.** *Pooled* compares against every run in the date range, so fleet drift and daily swings are inside the comparison. *Bucketed* compares a run only against runs from around the same time, which cancels both — but then a regression affecting every node at once leaves nobody standing out, which is Timeline's question, not this page's. Bucketed starts at 7 days and widens through 30 and 90 to the whole range until a window holds `MIN_PEERS` peers; the **Window** column reports the width each row actually got, so a partition too sparse for weekly cohorts says so rather than pretending.

**`Recent` and `Span` describe the rank-by metric only.** Five persistence counts per row would be noise. `Recent` is how many of a node's last ten runs crossed the threshold, counted on the metric the table is ranked by, and the threshold respects direction — a low score flags, a low temperature does not, and power flags either way since neither direction is a fault on its own. `Span` prints the dates those ten runs cover, because at some partitions' cadence a node's last ten runs stretch back nine months, and 9/10 means something very different over a week than over that.

**A partition with fewer than eight peers is not scored, and says so.** `singlenode` has three nodes and always reads "insufficient peers". Peer-relative health is not defined for a handful of machines, and printing a number computed from two neighbours would be worse than printing none. A cohort whose peers all read the same value reads "no spread" instead — a different sentence, kept distinct so a thin partition cannot be mistaken for a uniform one.

### GPU

Health's question one level in. Health asks whether a node is unusual next to its peers; this asks whether a **single GPU is unusual next to the other GPUs in its own chassis** — and, because that is easy to answer for the latest run and hard to answer over time, whether it always was. Only partitions and benchmarks that report a `gpu_id` appear here, read from the data (`db.GPU_ROWS`) rather than named, so a CPU benchmark never shows up and a GPU benchmark added later shows up on its own.

**A node is ranked by the fraction of its runs that were flagged**, not by the count. A run is flagged when its furthest GPU sits more than the threshold away from that run's reference. Ties break on the worst deviation seen, then on the node name so the order is reproducible. Only nodes with at least one flagged run are listed — the list is a worklist, and padding it to Top X with clean machines would make its length stop meaning anything. Ranking on a count instead would put a node flagged on 3 of 40 runs above one flagged on 2 of its 2, and run counts per node span an order of magnitude here (4 to 42 on 2026-09-04).

**The reference is per run, not per range.** It is the median across the GPUs that reported in that one job. Every GPU in the comparison therefore ran the same work at the same moment, so fleet drift, a warm afternoon and a benchmark version change are all inside the comparison and cancel. A median taken over the whole date range cannot separate "one GPU is offset from its siblings" from "the whole node dipped on one run" — under it a node-wide thermal event flags all eight GPUs and reads as eight bad GPUs. A run with fewer than two reporting GPUs is skipped rather than scored 0: over one reading, "furthest from the median" is trivially zero, which would rank a node with a single working GPU as the calmest in the partition.

**The trend column is the "did it stop?" half.** `2/5 early · 0/3 recent` is a node whose GPUs used to wander and no longer do; `0/5 early · 3/3 recent` is one that has just started. Recent is the node's last N runs by time, N from the **Recent runs** box, default 3 — not Health's ten, which exceeds the median run count per node here and would leave every cell reading `too few runs` on first open. Raw counts rather than percentages, because with 8–10 runs per node the halves are thin and `3/4 → 0/5` laundered into `75% → 0%` would overstate what four runs support. A node with N or fewer runs prints `too few runs` and is still ranked and still drawn: an empty early half is an absence of evidence, and `0/0 early` would read as evidence of absence.

**The reference and threshold boxes govern the ranking metric only.** One typed number cannot serve five columns whose units are a unitless score, watts, megahertz and degrees, so the other four keep their own per-run node median at 5%. Leave both at their defaults and every column, including the ranked one, uses the identical rule. A reference of zero or less is refused — there is no percentage of zero — and the page falls back to the median rather than dividing by it.

**One node per row, five metric columns**, so reading down a column is one metric across nodes and reading across a row is one node across metrics. Ten nodes to a page: Top X of 50 across five metrics is 250 Plotly figures, each with four to eight traces, and Streamlit re-renders every one on every interaction. The ranking still runs over the whole Top X, so page 3 is genuinely nodes 21–30 of it. Colours are keyed on the page-wide GPU list, so a colour means the same GPU in every cell — a node missing a GPU draws one fewer line and leaves the others alone.

**What is dropped.** Zeros, as everywhere: a 0 is "no reading was reported", and a GPU that read 0 is unmeasured rather than 100% below its siblings. And rows with `epoch_timestamp = 0`, the timestamp-capture bug — this page's x axis is time and its trend split needs a run order, so such a row cannot be placed on either. That drop is captioned when it happens; measured 2026-09-04, every zero-timestamp GPU row in `results.db` is in the capped slice and this page reads `no_cap`, so the caption does not currently render. The guard stays: which slice a collector bug lands in is a property of when it ran, not a rule.

**Known shape of the answers.** Some metrics discriminate here and some do not, and that is the data rather than the page. On 2026-09-04 at the 5% default, `a100`/`GPU_DGEMM` flagged 2 of 36 nodes on score and all 36 on temperature — GPUs at different positions in a chassis genuinely run at different temperatures, so temperature is close to a constant "yes" on the dense partitions. `total_power_mem_w` reads zero on every `a100` and `a40` row, so that column is an honest "No data" there, and on `h100` it is so variable between GPUs that it flags nearly every node. Score and frequency are the two that stay selective.


## Architecture

```
app.py                  entry point; st.navigation(position="top") router
config.py               RESULTS_DB_PATH, env-var overridable
db.py                   SQL; the cap and node-pair predicates, one short-lived
                        connection per query, st.cache_data(ttl=300)
filters.py              the two filter rows, built from a per-page Spec;
                        owns its st.session_state keys
export.py               the CSV button every page carries; shapes the file to
                        db.ROW_COLUMNS and names it from the selection
metrics.py              the (label, column) metric list every page shares; pure data
pairs.py                splits a comma-joined node_name into its two endpoints,
                        and lays the measured links out as a matrix; pure, and
                        the only place the pair rule is written
panels.py               the page furniture shared by more than one view: the
                        scrollable node list a selected bar hangs off
stats.py                median, range, fluctuation %, Pearson r and its fitted
                        line, the ranking helpers, the per-group median with
                        its extremes, the shared sort order, and the caption
                        disclosing missing readings; pure — no Streamlit,
                        Plotly or DB
health.py               peer-relative scoring: the GPU collapse, the cohort
                        center and scale, time bucketing, per-run z,
                        persistence and the assembled node table; pure, in the
                        manner of stats.py
charts.py               Plotly figures; numpy binning, viridis, median lines, annotations
views/
  health.py             nodes ranked against their peers, one z per metric
  histograms.py         distributions across a selection
  cluster.py            every node as a bar, median whiskered to min/max,
                        one shared sort order, x axis scrolls
  node.py               one node over time, timeline + histogram per metric
  correlation.py        metric-vs-metric heatmap and scatter panels
  timeline.py           top-X nodes by fluctuation, and their lines over time
  powercap.py           violins per cap level, ambiguous rows excluded
  interconnect.py       link and node rankings over node-pair rows
  heatmap.py            the same pair rows as a matrix, one cell per link
```

A page declares what it needs and `filters.py` owns the rest:

```python
SPEC = filters.Spec(
    cap_mode="no_cap", partition="single", node="single", benchmark="single",
    dates=True, gpu_median_toggle=True,
    required=("partition", "node", "benchmark"),
)
```

`is_ready` is derived from `required` rather than hand-written per page, which is what stops ten pages drifting apart on when they start querying. The session-state keys are shared across pages, so a Partition chosen on one survives a switch to another — and `filters.seed()` plus `st.switch_page` is all a hand-off needs.

Each file has one job, and the layering is one-directional: `views` → `charts`/`stats`/`db`/`filters`, with `stats.py` at the bottom depending on nothing but numpy.

Two deliberate constraints:

- **All zero filtering lives in `stats.py`** and nowhere else, so the provisional zero policy can change in one file without touching chart or query code. That includes the sentence disclosing it: `stats.zero_note(summary)` returns the caption or `None`, and each page renders it rather than holding its own copy of the wording.
- **`charts.py` bins with numpy rather than using `px.histogram`**, because Plotly Express gives a histogram trace one colour per group, not one colour per bar — and per-bar colour is the whole point of the density reading.

`db.py` connections are opened and closed per call rather than shared. A single cached connection is not safe for concurrent use: interleaved calls corrupt each other's in-flight result, and `fetchdf()` can return `None` for the losing thread of a race, which `st.cache_data` then caches under otherwise-correct arguments for the full TTL.

## Tests

```bash
make test        # 671 tests
make check       # byte-compile every source file
make all         # check, then test
make smoke       # boot the server and verify a browser-style (gzip) request
```

Three layers:

- **Pure unit tests** — `tests/test_stats.py`, `tests/test_charts.py`, `tests/test_timeline_chart.py`, `tests/test_pairs.py`, `tests/test_metrics.py`, `tests/test_filters.py`, `tests/test_config.py`, `tests/test_health.py`, `tests/test_export.py`. No database, no browser; charts are verified by inspecting the resulting Plotly figure, the filter spec by writing `st.session_state` directly, and the health statistics against hand-built frames. Three of those statistics exist twice — a readable singular form and a batched one the page actually calls, since the singular forms took 51.5 s on `multinode` where the batched take 3.6 s — and each batched form is pinned against its counterpart by a test, because they exist only for speed and must never disagree.
- **Query tests** — `tests/test_db.py`, against a temp-file fixture database, including a concurrency regression test and timezone-stability tests that run the same query under three `TZ` values. The fixture carries a row of every cap shape, including the only one where the two cap columns disagree — without it the `cpu_power_cap` half of the no-cap predicate could be deleted with the suite still green.
- **Page tests** — one per page (`tests/test_histograms_app.py`, `test_cluster_app.py`, `test_node_app.py`, `test_correlation_app.py`, `test_timeline_app.py`, `test_powercap_app.py`, `test_interconnect_app.py`, `test_heatmap_app.py`, `test_health_app.py`, `test_gpu_app.py`), plus `tests/test_export_app.py` (the export button, parametrised across all ten pages at once — ten pages each choosing their own frame is exactly what a per-page reading of the source cannot keep honest; the exported rows are caught by replacing `export.button` with a recorder, since `AppTest`'s `DownloadButton` exposes its label and help but not its `file_name` or its bytes), `tests/test_filters_error_handling.py` and `tests/test_app.py`, driving the real page script (or, for the last, `app.py`'s `st.navigation` router) through Streamlit's `ScriptRunner` (`AppTest`) with no browser involved. These run against the real `results.db`, so they assert structure — never a row count or a literal partition name, which the next round of benchmarking would invalidate. `tests/figures.py` decodes the base64 arrays Plotly 6 serialises numpy-backed traces into — a test that forgets will not error, it will quietly compare two dicts and pass. `tests/dbshapes.py` holds the shared fixture-finding, and draws the line these suites depend on: an empty option list is the cap-predicate regression and fails loudly, while "no selection of this shape exists" is a plausible dataset and may skip.

One trap worth knowing before writing another page test: `.select()` / `.set_value()` on a value that is not in a widget's options is a **silent no-op in `AppTest`, not an error**. A test can therefore pass or fail for a reason that never raises. Pin the selection (`assert at.selectbox(key=…).value == expected`) before asserting anything that depends on it.

The root [conftest.py](conftest.py) is empty on purpose: its presence is what puts the repo root on `sys.path` so tests can import the top-level modules. Don't delete it.

## Documentation

Design specs and implementation plans are tracked in the repo:

- `docs/superpowers/specs/` — what to build and why, including the decisions that were considered and rejected
- `docs/superpowers/plans/` — task-by-task implementation plans

Not every spec has a plan beside it. `2026-08-07-remaining-four-pages-design.md` covers Correlation, Timeline, Powercap and Interconnect and was implemented directly from the spec, so there is no matching plan file. It also settles two questions the 2026-08-06 spec left open: Timeline ranks by fluctuation percentage (of the three candidates that spec recorded), and Interconnect is two rankings rather than any kind of grid.

## Known gaps

- **The zero-reading policy is provisional.** Keeping zeros in the bars while excluding them from the statistics is the current behaviour, not a settled answer. A different treatment is planned; the policy is confined to `stats.py` so that change lands in one place.
- **A NULL in a metric column would crash the page.** `stats.py` filters NaN; `charts.py` does not, so `np.histogram_bin_edges` raises `ValueError: autodetected range of [nan, nan] is not finite`, and the view's `try/except` covers only the database read. Unreachable on the current data — all five metric columns are fully populated — and it belongs with the zero-policy decision above rather than ahead of it.
- **`numpy` is imported directly by `stats.py` and `charts.py` but is not pinned in `requirements.txt`**, arriving transitively via pandas/streamlit (2.5.1 in the development venv). Worth pinning.
- **Clicking the same Timeline bar twice in a row does nothing the second time.** Navigating away leaves the chart's selection in session state, so the page remembers which click it already acted on — otherwise returning to Timeline would bounce you straight back out. An unchanged Plotly selection does not rerun the script anyway; clicking a different bar works normally.
- **Correlation draws fifteen scatter panels at once**, and there is no control to narrow which pairs are shown. They were `Scattergl` until 2026-08-07: fifteen WebGL contexts on one page exceeds what browsers keep alive, and the panels past the limit rendered as Plotly's "context lost" sad face — annotation and hover intact, plot area dead. They are SVG with a 2,000-point cap now. If the panel count ever grows, the cap is the thing to lower.
- **84% of the power-cap sweep in `results.db` has an unusable cap label.** Measured 2026-08-08: of 13,728 capped rows, 11,520 sit in `(job_id, gpu_id)` groups of 36 — six cap levels crossed with six measurements — so every level carries every measurement. Grouped by cap, all six violins came out identical, which reads as the finding "capping changes nothing" when it is an artefact of however the table was assembled. The remaining 2,208 rows are clean: one row per level, and power tracks the cap (200 W → 199.7 W median, 700 W → up to 699.6 W).

  The Powercap page now excludes the ambiguous runs and says how many it dropped, so what it draws is trustworthy — for `h100`/`GPU_DGEMM` that leaves 552 of 3,432 rows, and the medians come out monotone across all four live metrics. **This is a data-production bug, not a dashboard bug**, and the fix belongs upstream. `stats.unfanned` is deliberately structural, so it stops excluding anything the moment the table is fixed.

  The dashboard-side alternative, not taken: within a fanned run the six real measurements and six cap levels are both present, so **rank-pairing** them (sort measurements by power, sort caps, pair 1:1) would recover all 11,520 rows. Rejected because it is circular for `total_power_w` — using power to assign the cap and then plotting power by cap guarantees a diagonal — though it would be legitimate for score, frequency and temperature. Worth revisiting only as an explicitly labelled "reconstructed" mode.

- **A page test file cannot be run on its own.** `views/health.py` shadows the root `health.py` that `filters.py` imports, because `AppTest.from_file` puts the page script's own directory on `sys.path`. Whichever module pulls `filters` in first therefore decides which `health` the whole session gets: run the full suite and `tests/test_app.py` gets there first through `app.py`, so the root one wins; run `pytest tests/test_node_app.py` alone and the page script gets there first, and every test in the file fails with `partially initialized module 'filters' has no attribute 'Spec'`. Confirmed 2026-08-08, and pre-existing rather than introduced by any one suite. `tests/test_export_app.py` imports the root modules at collection time to sidestep it; the real fix is to rename one of the two files.
- **Negative metric values are assumed impossible.** The fluctuation formula divides by the median, so a negative median would render a nonsensical `±-100.0%`. Confirmed as a non-case for this data; noted so it is not mistaken for an oversight.

## License

MIT — see [LICENSE](LICENSE).

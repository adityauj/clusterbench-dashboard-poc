"""The metric list every page shares.

Pure data: no Streamlit, no Plotly, no database, in the manner of stats.py.
This lived inside views/distributions.py while there was one page; nine pages
cannot each own their own copy without drifting apart on labels and order.
"""

METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]

# Empty string means "no unit to print", not "unit unknown": a benchmark score
# is in whatever unit that benchmark reports, so there is no single label.
UNITS = {
    "benchmark_score": "",
    "total_power_w": "W",
    "total_power_mem_w": "W",
    "avg_freq_mhz": "MHz",
    "temperature_c": "°C",
}

# Deliberately not in METRICS: uptime is a property of the node, not a result
# of the benchmark. Only the Correlation page asks for it, so it is exported
# separately for that page to append.
UPTIME = ("Uptime", "uptime_seconds")

# Deliberately absent from UNITS, which mirrors METRICS exactly (pinned by
# test_units_are_only_defined_for_known_columns). A page iterating
# METRICS + [UPTIME] through UNITS[column] would raise KeyError on the last
# entry -- no page does, and the day one needs to, adding the entry should be
# a conscious change that test makes visible rather than a silent default.

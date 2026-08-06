import metrics


def test_metrics_are_label_column_pairs_in_display_order():
    assert metrics.METRICS == [
        ("Benchmark Score", "benchmark_score"),
        ("Power Draw", "total_power_w"),
        ("Memory Power Draw", "total_power_mem_w"),
        ("Average Frequency", "avg_freq_mhz"),
        ("Temperature", "temperature_c"),
    ]


def test_every_metric_has_a_unit_entry():
    # A missing entry would silently produce an unlabelled axis on the pages
    # that build axis titles from UNITS.
    for _label, column in metrics.METRICS:
        assert column in metrics.UNITS


def test_units_are_only_defined_for_known_columns():
    known = {column for _label, column in metrics.METRICS}
    assert set(metrics.UNITS) == known


def test_benchmark_score_is_unitless():
    # Scores are in whatever unit the benchmark reports (GFLOP/s for HPL,
    # GB/s for STREAM), so there is no single unit to print.
    assert metrics.UNITS["benchmark_score"] == ""


def test_uptime_is_exported_separately_and_is_not_a_metric():
    # Uptime is a property of the node, not a result of the benchmark. Only
    # the Correlation page asks for it, so it is exported for that page to
    # append rather than being in the list every page renders.
    assert metrics.UPTIME == ("Uptime", "uptime_seconds")
    assert metrics.UPTIME not in metrics.METRICS

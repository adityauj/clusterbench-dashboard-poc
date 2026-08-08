"""Unit tests for health.py, the peer-relative health statistics.

No database and no Streamlit: every frame here is hand-built, so each test
pins one property of the statistic rather than one property of today's
results.db. The app-level tests live in tests/test_health_app.py.
"""
import numpy as np
import pandas as pd
import pytest

import health


def rows(records):
    """A raw-row frame in the shape db.get_rows returns.

    Only the columns health.py reads are present; every helper below names its
    metric explicitly, so a test never depends on a default column.
    """
    return pd.DataFrame.from_records(records)


def test_runs_collapses_per_gpu_rows_to_one_value_per_timestamp():
    frame = rows([
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "0",
         "benchmark_score": 10.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "1",
         "benchmark_score": 20.0},
        {"node_name": "n1", "epoch_timestamp": 200, "gpu_id": "0",
         "benchmark_score": 30.0},
    ])

    result = health.runs(frame, "benchmark_score")

    assert list(result.columns) == ["node_name", "epoch_timestamp", "value"]
    assert len(result) == 2
    assert result.loc[result["epoch_timestamp"] == 100, "value"].iloc[0] == 15.0
    assert result.loc[result["epoch_timestamp"] == 200, "value"].iloc[0] == 30.0


def test_runs_drops_zero_readings_before_collapsing():
    # A zero means the sensor reported nothing. Two of three GPUs silent must
    # leave the median of the one that reported, not a median dragged toward 0.
    frame = rows([
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "0",
         "temperature_c": 0.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "1",
         "temperature_c": 0.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "2",
         "temperature_c": 60.0},
    ])

    result = health.runs(frame, "temperature_c")

    assert len(result) == 1
    assert result["value"].iloc[0] == 60.0


def test_runs_emits_no_row_for_a_timestamp_that_read_all_zero():
    # Whole partition/benchmark combinations read 0 for a whole metric here,
    # so this is a populated case, not a defensive one.
    frame = rows([
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "0",
         "temperature_c": 0.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "1",
         "temperature_c": 0.0},
    ])

    assert health.runs(frame, "temperature_c").empty


def test_direction_covers_every_shared_metric_and_nothing_else():
    # metrics.METRICS is the one metric list; a metric added there without a
    # direction would silently never flag.
    import metrics
    assert set(health.DIRECTION) == {
        column for _, column in metrics.METRICS
    }

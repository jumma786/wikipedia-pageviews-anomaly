"""Tests for the anomaly detection logic.

These run without network access by using synthetic series, so CI is
fast and deterministic.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detect import add_anomaly_flags  # noqa: E402


def _series(views):
    dates = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(len(views))]
    return pd.DataFrame({"date": dates, "views": views})


def test_detects_injected_spike():
    rng = np.random.default_rng(0)
    views = rng.normal(1000, 50, 90).round().astype(int)
    views[70] = 6000
    out = add_anomaly_flags(_series(views))
    assert bool(out.loc[70, "is_anomaly"]) is True


def test_no_false_positive_on_flat_series():
    rng = np.random.default_rng(1)
    views = rng.normal(1000, 40, 90).round().astype(int)
    out = add_anomaly_flags(_series(views))
    # A clean noisy-but-stable series should flag nothing.
    assert out["is_anomaly"].sum() == 0


def test_no_lookahead_leakage():
    # Early rows lack enough history and must not be scored.
    views = list(range(1, 40))
    out = add_anomaly_flags(_series(views), min_periods=14)
    assert out.loc[:12, "mod_zscore"].isna().all()


def test_output_columns_present():
    out = add_anomaly_flags(_series([1000] * 40))
    for col in ["baseline_median", "mad", "mod_zscore", "is_anomaly"]:
        assert col in out.columns


def test_spike_on_flat_baseline_is_flagged():
    # A perfectly constant window has MAD == 0 and meanAD == 0. Without a
    # floor on the spread this divided by zero and the spike scored NaN,
    # so the most blatant anomalies were the ones that got missed.
    views = [1000] * 40 + [500_000] + [1000] * 10
    out = add_anomaly_flags(_series(views))
    assert bool(out.loc[40, "is_anomaly"]) is True
    assert np.isfinite(out.loc[40, "mod_zscore"])


def test_flat_baseline_tolerates_tiny_deviation():
    # The same floor must not turn one extra view into an anomaly.
    views = [1000] * 40 + [1001] + [1000] * 10
    out = add_anomaly_flags(_series(views))
    assert out["is_anomaly"].sum() == 0


def test_threshold_is_respected():
    rng = np.random.default_rng(2)
    views = rng.normal(1000, 50, 90).round().astype(int)
    views[70] = 3000
    strict = add_anomaly_flags(_series(views), threshold=100)
    assert strict["is_anomaly"].sum() == 0

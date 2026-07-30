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


def test_drops_are_ignored_by_default():
    # A collapse in attention is a real event but not the one this project
    # asks about, and on quiet series it fires on trivial dips.
    rng = np.random.default_rng(3)
    views = rng.normal(1000, 50, 90).round().astype(int)
    views[70] = 10
    out = add_anomaly_flags(_series(views))
    assert out["is_anomaly"].sum() == 0
    assert out.loc[70, "mod_zscore"] < -3.5  # scored, just not flagged


def test_direction_down_flags_only_drops():
    rng = np.random.default_rng(4)
    views = rng.normal(1000, 50, 90).round().astype(int)
    views[40] = 10
    views[70] = 6000
    out = add_anomaly_flags(_series(views), direction="down")
    assert bool(out.loc[40, "is_anomaly"]) is True
    assert bool(out.loc[70, "is_anomaly"]) is False


def test_direction_both_flags_either_side():
    rng = np.random.default_rng(5)
    views = rng.normal(1000, 50, 90).round().astype(int)
    views[40] = 10
    views[70] = 6000
    out = add_anomaly_flags(_series(views), direction="both")
    assert bool(out.loc[40, "is_anomaly"]) is True
    assert bool(out.loc[70, "is_anomaly"]) is True


def test_invalid_direction_rejected():
    with pytest.raises(ValueError, match="direction must be"):
        add_anomaly_flags(_series([1000] * 40), direction="sideways")


# --- weekly seasonality -----------------------------------------------


def _weekly(n_days=120, weekday=1000, weekend=500, start_monday=True):
    """A series with a hard weekday/weekend split and no other noise."""
    start = dt.date(2025, 1, 6) if start_monday else dt.date(2025, 1, 1)
    views, dates = [], []
    for i in range(n_days):
        day = start + dt.timedelta(days=i)
        dates.append(day)
        views.append(weekend if day.weekday() >= 5 else weekday)
    return pd.DataFrame({"date": dates, "views": views})


def test_weekday_factors_recover_the_weekly_shape():
    out = add_anomaly_flags(_weekly())
    out["weekday"] = pd.to_datetime(out["date"]).dt.weekday
    settled = out[out["dow_factor"].notna()].iloc[40:]

    weekday_factor = settled[settled["weekday"] < 5]["dow_factor"].median()
    weekend_factor = settled[settled["weekday"] >= 5]["dow_factor"].median()

    # Weekdays are the majority, so the all-days median sits at 1000.
    assert weekday_factor == pytest.approx(1.0, abs=0.05)
    assert weekend_factor == pytest.approx(0.5, abs=0.05)


def test_weekend_spike_is_invisible_without_adjustment():
    """The case that motivates this: a big Saturday still sits below the
    all-days median, so an unadjusted baseline scores it as *quiet*."""
    df = _weekly()
    saturday = df.index[pd.to_datetime(df["date"]).dt.weekday == 5][12]
    df.loc[saturday, "views"] = 900  # 1.8x a normal Saturday, below weekdays

    unadjusted = add_anomaly_flags(df, seasonal=False)
    adjusted = add_anomaly_flags(df, seasonal=True)

    assert unadjusted.loc[saturday, "mod_zscore"] < 0
    assert bool(unadjusted.loc[saturday, "is_anomaly"]) is False
    assert adjusted.loc[saturday, "mod_zscore"] > 0
    assert bool(adjusted.loc[saturday, "is_anomaly"]) is True


def test_adjustment_tightens_the_spread_on_a_cyclical_series():
    """The weekly cycle otherwise inflates the noise estimate, which
    desensitises the detector to genuine spikes."""
    df = _weekly()

    unadjusted = add_anomaly_flags(df, seasonal=False)
    adjusted = add_anomaly_flags(df, seasonal=True)

    assert adjusted["scale"].median() < unadjusted["scale"].median()


def test_expected_traffic_is_reported_per_weekday():
    out = add_anomaly_flags(_weekly()).dropna(subset=["baseline_median"])
    out["weekday"] = pd.to_datetime(out["date"]).dt.weekday

    weekend = out[out["weekday"] >= 5]["baseline_median"].median()
    weekday = out[out["weekday"] < 5]["baseline_median"].median()

    # Reported in raw views, so it reads as "expected traffic for a Sunday".
    assert weekend == pytest.approx(500, rel=0.1)
    assert weekday == pytest.approx(1000, rel=0.1)


def test_seasonal_off_leaves_every_factor_at_one():
    out = add_anomaly_flags(_weekly(), seasonal=False)

    assert (out["dow_factor"] == 1.0).all()


def test_factors_use_only_prior_days():
    # Nothing to learn from yet, so the earliest days must not be adjusted.
    out = add_anomaly_flags(_weekly())

    assert (out.loc[:13, "dow_factor"] == 1.0).all()


def test_flat_series_gets_no_spurious_adjustment():
    dates = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(60)]
    out = add_anomaly_flags(pd.DataFrame({"date": dates, "views": [800] * 60}))

    assert (out["dow_factor"] == 1.0).all()


def test_extreme_factors_are_bounded():
    """A near-zero weekday would otherwise divide the day into orbit."""
    dates = [dt.date(2025, 1, 6) + dt.timedelta(days=i) for i in range(120)]
    views = [1 if d.weekday() == 6 else 5000 for d in dates]
    out = add_anomaly_flags(pd.DataFrame({"date": dates, "views": views}))

    assert out["dow_factor"].min() >= 1 / 3
    assert out["dow_factor"].max() <= 3.0


def test_seasonal_requires_dates():
    with pytest.raises(ValueError, match="needs a 'date' column"):
        add_anomaly_flags(pd.DataFrame({"views": [1000] * 40}), seasonal=True)


def test_threshold_is_respected():
    rng = np.random.default_rng(2)
    views = rng.normal(1000, 50, 90).round().astype(int)
    views[70] = 3000
    strict = add_anomaly_flags(_series(views), threshold=100)
    assert strict["is_anomaly"].sum() == 0

"""Rolling z-score anomaly detection for pageview time series.

Deliberately simple and transparent: a rolling median/MAD baseline is
robust to the very spikes we're trying to flag, avoiding the leakage of
letting an outlier inflate its own baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A weekday factor beyond this range is almost certainly an artefact of a
# small sample rather than a real weekly rhythm, and dividing by it would
# distort the day far more than leaving it alone.
_FACTOR_BOUNDS = (1 / 3, 3.0)


def _weekday_factors(
    dates: pd.Series,
    views: pd.Series,
    window: int,
    min_obs: int = 3,
) -> np.ndarray:
    """Estimate each day's weekly seasonal factor from its own past.

    A factor of 1.2 means "this weekday normally runs 20% above a typical
    day for this article". Dividing by it puts every day on comparable
    footing, so a busy Monday stops looking like news and a quiet Sunday
    stops eating into the spread.

    Each factor is computed from the trailing window *strictly before*
    the day in question, for the same reason the baseline is — a day must
    never inform its own expectation. Days without `min_obs` prior
    examples of their weekday get 1.0, i.e. no adjustment.
    """
    weekdays = pd.to_datetime(pd.Series(dates)).dt.weekday.to_numpy()
    values = views.to_numpy(dtype=float)
    factors = np.ones(len(values))

    for i in range(len(values)):
        past = values[max(0, i - window) : i]
        past_weekdays = weekdays[max(0, i - window) : i]
        if len(past) < min_obs:
            continue

        overall = np.median(past)
        same_weekday = past[past_weekdays == weekdays[i]]
        if overall <= 0 or len(same_weekday) < min_obs:
            continue

        factor = np.median(same_weekday) / overall
        if np.isfinite(factor) and factor > 0:
            factors[i] = float(np.clip(factor, *_FACTOR_BOUNDS))

    return factors


def add_anomaly_flags(
    df: pd.DataFrame,
    window: int = 30,
    threshold: float = 3.5,
    min_periods: int = 14,
    min_scale: float = 1.0,
    direction: str = "up",
    seasonal: bool = True,
) -> pd.DataFrame:
    """Flag anomalous days using a robust rolling z-score (median/MAD).

    Parameters
    ----------
    df : DataFrame with ["date", "views"] (sorted by date).
    window : Trailing window length in days for the baseline.
    threshold : Modified z-score above which a day is flagged.
                3.5 is a common convention (Iglewicz & Hoaglin).
    min_periods : Minimum observations before scoring; earlier rows
                  get NaN scores and are not flagged.
    min_scale : Floor on the estimated spread, in views. Stops a flat
                baseline from producing an undefined (or absurd) score.
    direction : Which side to flag — "up" (surges, the default), "down"
                (collapses in attention), or "both".
    seasonal : Correct for the weekly cycle before scoring. Pageviews
               run on a strong weekday/weekend rhythm, and an unadjusted
               baseline both mistakes that rhythm for news and inflates
               the spread, which hides genuine spikes.

    Returns
    -------
    Copy of df with added columns:
      dow_factor, baseline_median, mad, scale, mod_zscore, is_anomaly.
    baseline_median and scale are reported in raw views, adjusted for the
    day's weekday, so "expected traffic for a Tuesday" reads directly.

    Notes
    -----
    The window is TRAILING (shifted by 1) so a day is scored only
    against days strictly before it — no look-ahead leakage.
    """
    if direction not in {"up", "down", "both"}:
        raise ValueError(
            f"direction must be 'up', 'down' or 'both', got {direction!r}"
        )
    if seasonal and "date" not in df.columns:
        raise ValueError("seasonal adjustment needs a 'date' column")

    out = df.copy().reset_index(drop=True)
    views = out["views"].astype(float)

    if seasonal:
        factor = pd.Series(
            _weekday_factors(out["date"], views, window), index=out.index
        )
    else:
        factor = pd.Series(1.0, index=out.index)

    # Score on the deseasonalised series, then express the results back in
    # raw views. The two are algebraically equivalent — dividing the day by
    # its factor is the same as multiplying its expectation by it — so this
    # buys interpretable output at no cost to the maths.
    adjusted = views / factor

    # Shift by 1 so the current day is excluded from its own baseline.
    trailing = adjusted.shift(1)

    roll = trailing.rolling(window, min_periods=min_periods)
    median = roll.median()
    mad = roll.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    meanad = roll.apply(lambda x: np.mean(np.abs(x - np.median(x))), raw=True)

    # MAD / 0.6745 and 1.2533 * meanAD are both estimates of the standard
    # deviation; Iglewicz & Hoaglin give meanAD as the fallback for windows
    # where MAD collapses to 0 (more than half the window sharing one value).
    # A dead-flat window zeroes both, so floor the result at min_scale rather
    # than dividing by zero — otherwise the largest, most obvious spikes score
    # NaN and are silently never flagged.
    scale = (mad / 0.6745).where(mad > 0, 1.2533 * meanad)

    baseline_raw = median * factor
    scale_raw = (scale * factor).clip(lower=min_scale)
    mod_z = (views - baseline_raw) / scale_raw

    out["dow_factor"] = factor
    out["baseline_median"] = baseline_raw
    out["mad"] = mad * factor
    out["scale"] = scale_raw
    out["mod_zscore"] = mod_z

    # Default to surges only: the question this project asks is about rising
    # attention, and on a quiet series a modest dip clears the threshold
    # without meaning much. "down"/"both" stay available for callers who
    # care about attention collapsing.
    if direction == "up":
        flagged = mod_z > threshold
    elif direction == "down":
        flagged = mod_z < -threshold
    else:
        flagged = mod_z.abs() > threshold
    out["is_anomaly"] = flagged.fillna(False).astype(bool)
    return out


if __name__ == "__main__":
    from fetch import fetch_pageviews

    data = fetch_pageviews("Aluminium", "20250101", "20250630")
    flagged = add_anomaly_flags(data)
    print(flagged[flagged["is_anomaly"]][["date", "views", "mod_zscore"]])

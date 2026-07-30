"""Rolling z-score anomaly detection for pageview time series.

Deliberately simple and transparent: a rolling median/MAD baseline is
robust to the very spikes we're trying to flag, avoiding the leakage of
letting an outlier inflate its own baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_anomaly_flags(
    df: pd.DataFrame,
    window: int = 30,
    threshold: float = 3.5,
    min_periods: int = 14,
    min_scale: float = 1.0,
    direction: str = "up",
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

    Returns
    -------
    Copy of df with added columns:
      baseline_median, mad, scale, mod_zscore, is_anomaly.

    Notes
    -----
    The window is TRAILING (shifted by 1) so a day is scored only
    against days strictly before it — no look-ahead leakage.
    """
    if direction not in {"up", "down", "both"}:
        raise ValueError(
            f"direction must be 'up', 'down' or 'both', got {direction!r}"
        )

    out = df.copy().reset_index(drop=True)
    views = out["views"].astype(float)

    # Shift by 1 so the current day is excluded from its own baseline.
    trailing = views.shift(1)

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
    scale = (mad / 0.6745).where(mad > 0, 1.2533 * meanad).clip(lower=min_scale)
    mod_z = (views - median) / scale

    out["baseline_median"] = median
    out["mad"] = mad
    out["scale"] = scale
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

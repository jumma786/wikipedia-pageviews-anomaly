"""Live contract tests against the Wikimedia Pageviews API.

Marked `live` and excluded from the default run (see pytest.ini), so the
normal suite stays offline and deterministic. CI runs these on a daily
schedule: the API is this project's only external dependency, and these
tests are the thing that notices when its response shape or availability
changes.

Run explicitly with:
    python -m pytest tests/ -q -m live
"""

import datetime as dt

import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fetch import fetch_pageviews  # noqa: E402

pytestmark = pytest.mark.live


def test_known_window_matches_documented_contract():
    """A fixed historical window: the data is settled and cannot change.

    So a failure here means the API changed, not that the world did.
    """
    df = fetch_pageviews("Aluminium", "20240101", "20240107")

    assert list(df.columns) == ["date", "article", "views"]
    assert len(df) == 7
    assert df["date"].is_monotonic_increasing
    assert df["date"].iloc[0] == dt.date(2024, 1, 1)
    assert df["date"].iloc[-1] == dt.date(2024, 1, 7)
    assert (df["article"] == "Aluminium").all()
    assert pd.api.types.is_integer_dtype(df["views"])
    assert (df["views"] > 0).all()


def test_recent_window_still_returns_data():
    """Guards against the endpoint going stale rather than breaking.

    Pageview data lags by a day or two, so the window ends three days back.
    """
    today = dt.date.today()
    end = today - dt.timedelta(days=3)
    start = end - dt.timedelta(days=7)

    df = fetch_pageviews(
        "Aluminium", start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
    )

    assert not df.empty
    assert df["date"].max() >= end - dt.timedelta(days=1)


def test_title_with_spaces_resolves():
    """Spaces must become underscores before percent-encoding.

    A 404 here means the URL-building in fetch_pageviews regressed.
    """
    df = fetch_pageviews("Machine learning", "20240101", "20240103")

    assert len(df) == 3
    assert (df["views"] > 0).all()


def test_unknown_article_raises():
    """The API answers 404 for a title that does not exist."""
    import requests

    with pytest.raises(requests.HTTPError):
        fetch_pageviews(
            "Nonexistent_article_qwertyuiop_12345", "20240101", "20240103"
        )

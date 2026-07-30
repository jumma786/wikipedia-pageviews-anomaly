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
from revisions import fetch_revisions, summarise_day  # noqa: E402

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


# --- MediaWiki Action API (revision history) --------------------------


def test_revisions_match_documented_contract():
    """A settled historical day: DeepSeek during its late-January surge.

    Past revisions are immutable, so a failure means the API changed.
    """
    day = dt.date(2025, 1, 31)
    revs = fetch_revisions("DeepSeek", day, day)

    assert list(revs.columns) == [
        "timestamp",
        "date",
        "user",
        "comment",
        "size",
    ]
    assert len(revs) > 10
    assert (revs["date"] == day).all()
    assert revs["timestamp"].is_monotonic_increasing
    assert revs["user"].nunique() > 1


def test_revisions_respect_the_requested_window():
    start, end = dt.date(2025, 1, 30), dt.date(2025, 1, 31)
    revs = fetch_revisions("DeepSeek", start, end)

    assert revs["date"].min() >= start
    assert revs["date"].max() <= end


def test_summaries_are_extracted_from_live_edits():
    day = dt.date(2025, 1, 31)
    summary = summarise_day(fetch_revisions("DeepSeek", day, day))

    assert summary["n_edits"] > 10
    assert summary["n_editors"] > 1
    assert summary["summaries"], "expected at least one edit summary"


def test_missing_page_returns_empty_not_error():
    """Unlike the pageview API, this one reports a missing page in-band."""
    day = dt.date(2025, 1, 31)
    revs = fetch_revisions("Nonexistent_article_qwertyuiop_12345", day, day)

    assert revs.empty

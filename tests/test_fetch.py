"""Offline tests for the Wikimedia Pageviews client.

The API is stubbed out, so these run on every push with no network. This
file exists because the endpoint path was wrong (`rest/v1` instead of
`rest_v1`) and nothing caught it: every fetch 404'd while the test suite
stayed green, because the suite only ever exercised detect.py.
"""

import datetime as dt

import pandas as pd
import pytest
import requests

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fetch  # noqa: E402
from fetch import fetch_pageviews  # noqa: E402


class _FakeResponse:
    """Stands in for requests.Response over the bits fetch.py touches."""

    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


@pytest.fixture
def captured(monkeypatch):
    """Capture the request fetch.py makes, and control what comes back."""
    calls = {}

    def fake_get(url, headers=None, timeout=None):
        calls["url"] = url
        calls["headers"] = headers
        calls["timeout"] = timeout
        return calls.get("response", _FakeResponse({"items": []}))

    monkeypatch.setattr(fetch.requests, "get", fake_get)
    return calls


def _items(*pairs):
    return {"items": [{"timestamp": ts + "00", "views": v} for ts, v in pairs]}


def test_endpoint_path_is_rest_v1(captured):
    """Regression test for the bug that made every request 404.

    `rest/v1` redirects to www.wikimedia.org and fails; the real path
    segment is `rest_v1`.
    """
    fetch_pageviews("Aluminium", "20240101", "20240107")

    assert "/api/rest_v1/" in captured["url"]
    assert "/api/rest/v1/" not in captured["url"]


def test_url_contains_all_query_parameters(captured):
    fetch_pageviews(
        "Aluminium",
        "20240101",
        "20240107",
        project="de.wikipedia.org",
        access="mobile-web",
        agent="all-agents",
        granularity="daily",
    )

    assert captured["url"].endswith(
        "de.wikipedia.org/mobile-web/all-agents/Aluminium/daily/"
        "20240101/20240107"
    )


def test_spaces_become_underscores(captured):
    fetch_pageviews("Machine learning", "20240101", "20240103")

    assert "/Machine_learning/" in captured["url"]
    assert "%20" not in captured["url"]


def test_slash_in_title_is_percent_encoded(captured):
    """A raw "/" would be read as a path separator and break the request."""
    fetch_pageviews("AC/DC", "20240101", "20240103")

    assert "AC%2FDC" in captured["url"]


def test_descriptive_user_agent_is_sent(captured):
    """Wikimedia's policy requires one; anonymous clients get throttled."""
    fetch_pageviews("Aluminium", "20240101", "20240103")

    assert "pageviews-anomaly" in captured["headers"]["User-Agent"]
    assert captured["timeout"] == 30


def test_parses_timestamps_and_returns_expected_shape(captured):
    captured["response"] = _FakeResponse(
        _items(("20240101", 100), ("20240102", 150))
    )

    df = fetch_pageviews("Aluminium", "20240101", "20240102")

    assert list(df.columns) == ["date", "article", "views"]
    assert df["date"].tolist() == [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]
    assert df["views"].tolist() == [100, 150]
    assert (df["article"] == "Aluminium").all()


def test_out_of_order_items_are_sorted(captured):
    captured["response"] = _FakeResponse(
        _items(("20240103", 3), ("20240101", 1), ("20240102", 2))
    )

    df = fetch_pageviews("Aluminium", "20240101", "20240103")

    assert df["date"].is_monotonic_increasing
    assert df["views"].tolist() == [1, 2, 3]
    assert df.index.tolist() == [0, 1, 2]


def test_empty_items_returns_empty_frame_not_an_error(captured):
    """The dashboard branches on df.empty, so this must not raise."""
    captured["response"] = _FakeResponse({"items": []})

    df = fetch_pageviews("Aluminium", "20240101", "20240103")

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_missing_items_key_returns_empty_frame(captured):
    captured["response"] = _FakeResponse({})

    assert fetch_pageviews("Aluminium", "20240101", "20240103").empty


def test_http_error_propagates(captured):
    """A bad title 404s; callers need to see that rather than an empty frame."""
    captured["response"] = _FakeResponse({}, status_code=404)

    with pytest.raises(requests.HTTPError):
        fetch_pageviews("Nonexistent", "20240101", "20240103")

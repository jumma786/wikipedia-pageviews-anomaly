"""Offline tests for the revision-history enrichment.

The MediaWiki API is stubbed, so these run on every push with no network.
"""

import datetime as dt

import pandas as pd
import pytest
import requests

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import revisions  # noqa: E402
from revisions import (  # noqa: E402
    _clean_comment,
    explain_anomalies,
    fetch_revisions,
    summarise_day,
)

DAY = dt.date(2025, 1, 31)


def _rev(ts, user="Alice", comment="edit", size=1000):
    return {
        "timestamp": f"2025-01-31T{ts}Z",
        "user": user,
        "comment": comment,
        "size": size,
    }


def _payload(*revs, cont=None):
    body = {"query": {"pages": [{"title": "DeepSeek", "revisions": list(revs)}]}}
    if cont:
        body["continue"] = {"rvcontinue": cont}
    return body


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


@pytest.fixture
def api(monkeypatch):
    """Serve queued payloads and record every request made."""
    state = {"queue": [_payload()], "calls": []}

    def fake_get(url, params=None, headers=None, timeout=None):
        state["calls"].append({"url": url, "params": dict(params or {})})
        queue = state["queue"]
        payload = queue.pop(0) if len(queue) > 1 else queue[0]
        return _FakeResponse(payload)

    monkeypatch.setattr(revisions.requests, "get", fake_get)
    return state


def test_queries_the_action_api_with_expected_bounds(api):
    fetch_revisions("DeepSeek", DAY, DAY)

    call = api["calls"][0]
    assert call["url"] == "https://en.wikipedia.org/w/api.php"
    assert call["params"]["action"] == "query"
    assert call["params"]["prop"] == "revisions"
    assert call["params"]["titles"] == "DeepSeek"
    # rvdir=newer means rvstart is the *earlier* bound.
    assert call["params"]["rvdir"] == "newer"
    assert call["params"]["rvstart"] == "2025-01-31T00:00:00Z"
    assert call["params"]["rvend"] == "2025-01-31T23:59:59Z"


def test_project_selects_the_matching_wiki(api):
    fetch_revisions("Aluminium", DAY, DAY, project="de.wikipedia.org")

    assert api["calls"][0]["url"] == "https://de.wikipedia.org/w/api.php"


def test_parses_revisions_oldest_first(api):
    api["queue"] = [
        _payload(
            _rev("12:00:00", user="Bob", size=2000),
            _rev("09:00:00", user="Alice", size=1000),
        )
    ]

    df = fetch_revisions("DeepSeek", DAY, DAY)

    assert list(df.columns) == ["timestamp", "date", "user", "comment", "size"]
    assert df["user"].tolist() == ["Alice", "Bob"]
    assert df["date"].tolist() == [DAY, DAY]
    assert df["timestamp"].is_monotonic_increasing


def test_missing_page_returns_empty_frame_with_columns(api):
    api["queue"] = [{"query": {"pages": [{"title": "Nope", "missing": True}]}}]

    df = fetch_revisions("Nope", DAY, DAY)

    assert df.empty
    assert list(df.columns) == ["timestamp", "date", "user", "comment", "size"]


def test_follows_continuation(api):
    api["queue"] = [
        _payload(_rev("09:00:00"), cont="20250131120000|1"),
        _payload(_rev("12:00:00")),
    ]

    df = fetch_revisions("DeepSeek", DAY, DAY)

    assert len(df) == 2
    assert len(api["calls"]) == 2
    assert api["calls"][1]["params"]["rvcontinue"] == "20250131120000|1"


def test_continuation_is_capped(api):
    # An endlessly continuing response must not loop forever.
    api["queue"] = [_payload(_rev("09:00:00"), cont="more")]

    fetch_revisions("DeepSeek", DAY, DAY, max_pages=3)

    assert len(api["calls"]) == 3


def test_hidden_fields_do_not_crash(api):
    api["queue"] = [
        _payload({"timestamp": "2025-01-31T09:00:00Z", "size": 10})
    ]

    df = fetch_revisions("DeepSeek", DAY, DAY)

    assert df.loc[0, "user"] == "(hidden)"
    assert df.loc[0, "comment"] == ""


def test_http_error_propagates(monkeypatch):
    monkeypatch.setattr(
        revisions.requests,
        "get",
        lambda *a, **k: _FakeResponse({}, status_code=404),
    )

    with pytest.raises(requests.HTTPError):
        fetch_revisions("DeepSeek", DAY, DAY)


# --- summarise_day ----------------------------------------------------


def _frame(rows):
    return pd.DataFrame(rows)


def test_summarise_empty_day():
    assert summarise_day(pd.DataFrame()) == {
        "n_edits": 0,
        "n_editors": 0,
        "summaries": [],
    }


def test_counts_edits_and_distinct_editors():
    out = summarise_day(
        _frame(
            [
                {"user": "Alice", "comment": "a", "size": 100},
                {"user": "Bob", "comment": "b", "size": 200},
                {"user": "Alice", "comment": "c", "size": 300},
            ]
        )
    )

    assert out["n_edits"] == 3
    assert out["n_editors"] == 2


def test_biggest_addition_ranks_first():
    out = summarise_day(
        _frame(
            [
                {"user": "A", "comment": "base", "size": 1000},
                {"user": "B", "comment": "tiny tweak", "size": 1010},
                {"user": "C", "comment": "major expansion", "size": 6000},
            ]
        ),
        top_n=1,
    )

    assert out["summaries"] == ["major expansion"]


def test_reverts_are_deprioritised():
    """A revert restoring a deletion looks like a huge addition."""
    out = summarise_day(
        _frame(
            [
                {"user": "A", "comment": "base", "size": 5000},
                {"user": "B", "comment": "blanked", "size": 100},
                {"user": "C", "comment": "Undid revision 123 by B", "size": 5000},
                {"user": "D", "comment": "added sourced detail", "size": 5200},
            ]
        ),
        top_n=2,
    )

    assert "added sourced detail" in out["summaries"]
    assert not any(s.startswith("Undid") for s in out["summaries"])


def test_falls_back_to_reverts_when_nothing_else():
    out = summarise_day(
        _frame(
            [
                {"user": "A", "comment": "Undid revision 1", "size": 100},
                {"user": "B", "comment": "Reverted vandalism", "size": 200},
            ]
        )
    )

    assert len(out["summaries"]) == 2


def test_duplicate_summaries_collapse():
    out = summarise_day(
        _frame(
            [
                {"user": "A", "comment": "same note", "size": 100},
                {"user": "B", "comment": "same note", "size": 200},
                {"user": "C", "comment": "different", "size": 300},
            ]
        )
    )

    assert out["summaries"].count("same note") == 1


def test_blank_summaries_are_skipped():
    out = summarise_day(
        _frame(
            [
                {"user": "A", "comment": "   ", "size": 100},
                {"user": "B", "comment": "real note", "size": 900},
            ]
        )
    )

    assert out["summaries"] == ["real note"]


# --- comment cleaning -------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("[[Special:Diff/123|123]] reverted", "123 reverted"),
        ("see [[Nvidia]]", "see Nvidia"),
        ("/* Background */ expanded", "Background: expanded"),
        ("/* Background */", "Background"),
        ("spread   over\nlines", "spread over lines"),
    ],
)
def test_clean_comment(raw, expected):
    assert _clean_comment(raw) == expected


# --- explain_anomalies ------------------------------------------------


def _flagged(rows):
    return pd.DataFrame(rows)


def test_no_anomalies_returns_empty_frame_with_columns(api):
    out = explain_anomalies(
        _flagged(
            [{"date": DAY, "views": 10, "mod_zscore": 0.1, "is_anomaly": False}]
        ),
        "DeepSeek",
    )

    assert out.empty
    assert list(out.columns) == [
        "date",
        "views",
        "mod_zscore",
        "n_edits",
        "n_editors",
        "summaries",
    ]
    assert api["calls"] == []


def test_strongest_anomaly_is_explained_first(api):
    out = explain_anomalies(
        _flagged(
            [
                {"date": DAY, "views": 10, "mod_zscore": 4.0, "is_anomaly": True},
                {
                    "date": dt.date(2025, 2, 1),
                    "views": 99,
                    "mod_zscore": 40.0,
                    "is_anomaly": True,
                },
            ]
        ),
        "DeepSeek",
    )

    assert out["date"].tolist() == [dt.date(2025, 2, 1), DAY]


def test_max_days_caps_api_calls(api):
    flagged = _flagged(
        [
            {
                "date": dt.date(2025, 1, 1) + dt.timedelta(days=i),
                "views": 100 + i,
                "mod_zscore": 10.0 + i,
                "is_anomaly": True,
            }
            for i in range(8)
        ]
    )

    out = explain_anomalies(flagged, "DeepSeek", max_days=3)

    assert len(out) == 3
    assert len(api["calls"]) == 3

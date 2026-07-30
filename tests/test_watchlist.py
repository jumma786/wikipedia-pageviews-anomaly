"""Offline tests for the watchlist digest.

Both APIs are stubbed at the watchlist module boundary, so these run on
every push with no network.
"""

import datetime as dt

import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import watchlist  # noqa: E402
from watchlist import (  # noqa: E402
    _plural,
    load_watchlist,
    main,
    render_digest,
    scan_watchlist,
)

END = dt.date(2025, 2, 1)


def _views(article, spike_on=None, spike=100_000, days=60, base=1000):
    """A flat series, optionally with one spike."""
    rows = []
    for i in range(days):
        day = END - dt.timedelta(days=days - 1 - i)
        views = spike if day == spike_on else base
        rows.append({"date": day, "article": article, "views": views})
    return pd.DataFrame(rows)


@pytest.fixture
def apis(monkeypatch):
    """Stub both network calls; record which articles were asked about."""
    state = {"series": {}, "fetched": [], "explained": [], "context": None}

    def fake_fetch(article, start, end, **kwargs):
        state["fetched"].append(article)
        return state["series"].get(article, _views(article))

    def fake_explain(flagged, article, **kwargs):
        state["explained"].append(article)
        if state["context"] is not None:
            return state["context"]
        return pd.DataFrame(
            [
                {
                    "date": flagged.iloc[0]["date"],
                    "views": flagged.iloc[0]["views"],
                    "mod_zscore": flagged.iloc[0]["mod_zscore"],
                    "n_edits": 12,
                    "n_editors": 5,
                    "summaries": ["expanded the background section"],
                }
            ]
        )

    monkeypatch.setattr(watchlist, "fetch_pageviews", fake_fetch)
    monkeypatch.setattr(watchlist, "explain_anomalies", fake_explain)
    return state


# --- load_watchlist ---------------------------------------------------


def test_load_watchlist_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "w.txt"
    path.write_text(
        "# a heading\n"
        "\n"
        "DeepSeek\n"
        "   Nvidia   \n"
        "Lithium  # inline note\n"
        "   \n",
        encoding="utf-8",
    )

    assert load_watchlist(path) == ["DeepSeek", "Nvidia", "Lithium"]


def test_load_watchlist_empty_file(tmp_path):
    path = tmp_path / "w.txt"
    path.write_text("# nothing here\n", encoding="utf-8")

    assert load_watchlist(path) == []


# --- scan_watchlist ---------------------------------------------------


def test_recent_spike_is_reported(apis):
    apis["series"]["DeepSeek"] = _views("DeepSeek", spike_on=END)

    result = scan_watchlist(["DeepSeek"], end=END, pause=0)

    assert [e["article"] for e in result["moved"]] == ["DeepSeek"]
    assert result["quiet"] == []
    entry = result["moved"][0]
    assert entry["date"] == END
    assert entry["views"] == 100_000
    assert entry["n_edits"] == 12


def test_flat_series_is_quiet(apis):
    result = scan_watchlist(["Aluminium"], end=END, pause=0)

    assert result["moved"] == []
    assert result["quiet"] == ["Aluminium"]


def test_old_spike_is_not_news(apis):
    # Outside recent_days: it belongs to the baseline, not the digest.
    apis["series"]["DeepSeek"] = _views(
        "DeepSeek", spike_on=END - dt.timedelta(days=10)
    )

    result = scan_watchlist(["DeepSeek"], end=END, recent_days=3, pause=0)

    assert result["quiet"] == ["DeepSeek"]


def test_materiality_floor_filters_trivial_moves(apis):
    """A tiny move on a very stable series still clears the z-threshold."""
    apis["series"]["Cobalt"] = _views("Cobalt", spike_on=END, spike=1200)

    loose = scan_watchlist(["Cobalt"], end=END, min_ratio=1.0, pause=0)
    strict = scan_watchlist(["Cobalt"], end=END, min_ratio=2.0, pause=0)

    assert [e["article"] for e in loose["moved"]] == ["Cobalt"]
    assert strict["moved"] == []
    assert strict["quiet"] == ["Cobalt"]


def test_empty_response_counts_as_quiet(apis):
    apis["series"]["Ghost"] = pd.DataFrame(columns=["date", "article", "views"])

    result = scan_watchlist(["Ghost"], end=END, pause=0)

    assert result["quiet"] == ["Ghost"]
    assert result["errors"] == []


def test_one_failure_does_not_sink_the_run(apis, monkeypatch):
    def fake_fetch(article, start, end, **kwargs):
        if article == "Broken":
            raise RuntimeError("404 Client Error")
        return _views(article, spike_on=END)

    monkeypatch.setattr(watchlist, "fetch_pageviews", fake_fetch)

    result = scan_watchlist(["Broken", "DeepSeek"], end=END, pause=0)

    assert [e["article"] for e in result["errors"]] == ["Broken"]
    assert "404" in result["errors"][0]["error"]
    assert [e["article"] for e in result["moved"]] == ["DeepSeek"]


def test_strongest_mover_sorts_first(apis):
    apis["series"]["Small"] = _views("Small", spike_on=END, spike=5_000)
    apis["series"]["Huge"] = _views("Huge", spike_on=END, spike=500_000)

    result = scan_watchlist(["Small", "Huge"], end=END, pause=0)

    assert [e["article"] for e in result["moved"]] == ["Huge", "Small"]


def test_explain_can_be_switched_off(apis):
    apis["series"]["DeepSeek"] = _views("DeepSeek", spike_on=END)

    result = scan_watchlist(["DeepSeek"], end=END, explain=False, pause=0)

    assert apis["explained"] == []
    assert result["moved"][0]["n_edits"] is None


def test_quiet_articles_cost_no_edit_lookup(apis):
    scan_watchlist(["Aluminium"], end=END, pause=0)

    assert apis["explained"] == []


# --- render_digest ----------------------------------------------------


def test_plural():
    assert _plural(1, "edit") == "1 edit"
    assert _plural(2, "edit") == "2 edits"
    assert _plural(0, "editor") == "0 editors"


def test_digest_reports_movers_with_context(apis):
    apis["series"]["DeepSeek"] = _views("DeepSeek", spike_on=END)

    text = render_digest(scan_watchlist(["DeepSeek"], end=END, pause=0))

    assert "# Attention digest — 2025-02-01" in text
    assert "**1 of 1** topics moved" in text
    assert "## DeepSeek" in text
    assert "100,000 views" in text
    assert "12 edits by 5 editors" in text
    assert "expanded the background section" in text


def test_digest_lists_quiet_and_errors(apis, monkeypatch):
    def fake_fetch(article, start, end, **kwargs):
        if article == "Broken":
            raise RuntimeError("boom")
        return _views(article)

    monkeypatch.setattr(watchlist, "fetch_pageviews", fake_fetch)

    text = render_digest(
        scan_watchlist(["Aluminium", "Broken"], end=END, pause=0)
    )

    assert "### Quiet (1)" in text
    assert "### Errors (1)" in text
    assert "boom" in text


def test_digest_notes_a_spike_with_no_edits(apis):
    apis["series"]["Cobalt"] = _views("Cobalt", spike_on=END)
    apis["context"] = pd.DataFrame(
        [
            {
                "date": END,
                "views": 100_000,
                "mod_zscore": 50.0,
                "n_edits": 0,
                "n_editors": 0,
                "summaries": [],
            }
        ]
    )

    text = render_digest(scan_watchlist(["Cobalt"], end=END, pause=0))

    assert "readers arrived, editors did not" in text


def test_empty_watchlist_renders_cleanly():
    text = render_digest(
        {
            "end": END,
            "recent_days": 3,
            "moved": [],
            "quiet": [],
            "errors": [],
        }
    )

    assert "Watchlist is empty." in text


def test_digest_always_carries_the_caveat(apis):
    text = render_digest(scan_watchlist(["Aluminium"], end=END, pause=0))

    assert "evidence, not proof" in text


# --- CLI --------------------------------------------------------------


def test_main_writes_markdown_file(apis, tmp_path, capsys):
    apis["series"]["DeepSeek"] = _views("DeepSeek", spike_on=END)
    listing = tmp_path / "w.txt"
    listing.write_text("DeepSeek\n", encoding="utf-8")
    out = tmp_path / "digest.md"

    code = main(
        ["--file", str(listing), "--out", str(out), "--end", END.isoformat()]
    )

    assert code == 0
    assert "## DeepSeek" in out.read_text(encoding="utf-8")
    assert "1 moved" in capsys.readouterr().out


def test_main_reports_failure_when_everything_errored(
    apis, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        watchlist,
        "fetch_pageviews",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")),
    )
    listing = tmp_path / "w.txt"
    listing.write_text("DeepSeek\n", encoding="utf-8")

    assert (
        main(
            [
                "--file",
                str(listing),
                "--out",
                str(tmp_path / "d.md"),
                "--end",
                END.isoformat(),
            ]
        )
        == 1
    )


def test_end_defaults_behind_the_publication_lag(apis):
    """The last day or two of pageview data may not exist yet."""
    result = scan_watchlist(["Aluminium"], pause=0)

    assert result["end"] == dt.date.today() - dt.timedelta(
        days=watchlist.PUBLICATION_LAG_DAYS
    )

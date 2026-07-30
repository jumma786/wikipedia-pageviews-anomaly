"""Fetch Wikipedia edit history to explain *why* a pageview spike happened.

The pageview API says a day was unusual; it never says what about. Edit
activity is the cheap answer: when attention surges, editors update the
article, and their edit summaries usually name the event outright.

Uses the MediaWiki Action API — same origin as the pageview data, also
free and keyless.
https://www.mediawiki.org/wiki/API:Revisions
"""

from __future__ import annotations

import datetime as dt
import re

import pandas as pd
import requests

from fetch import HEADERS

# Anonymous clients may request 500 revisions per call.
_PAGE_SIZE = "max"

# Reverts describe an argument between editors, not the event that drew
# the crowd — and one that restores a large deletion looks like a large
# addition, so size ranking alone floats them to the top.
_REVERT = re.compile(
    r"^(undid revision|reverted|rvv?\b|revert\b)", re.IGNORECASE
)

# [[Special:Diff/123|123]] -> 123, and [[Foo]] -> Foo.
_WIKILINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]")


def _clean_comment(comment: str) -> str:
    """Make an edit summary readable outside a wiki page."""
    text = _WIKILINK.sub(r"\1", comment)
    # /* Section name */ is MediaWiki's section marker; the name is
    # useful context, the delimiters are not.
    text = re.sub(r"/\*\s*(.*?)\s*\*/", r"\1:", text)
    return re.sub(r"\s+", " ", text).strip(" :")


def _api_url(project: str) -> str:
    return f"https://{project}/w/api.php"


def fetch_revisions(
    article: str,
    start: dt.date,
    end: dt.date,
    project: str = "en.wikipedia.org",
    max_pages: int = 5,
    timeout: int = 30,
) -> pd.DataFrame:
    """Return revisions to `article` between `start` and `end` inclusive.

    Parameters
    ----------
    article : Article title, e.g. "DeepSeek".
    start, end : Inclusive date bounds.
    max_pages : Cap on continuation requests, so one frantically edited
                article cannot issue unbounded calls. 5 pages = 2500 edits.

    Returns
    -------
    DataFrame with ["timestamp", "date", "user", "comment", "size"],
    oldest first. Empty (with those columns) if the page does not exist
    or was not edited in the window.
    """
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "revisions",
        "titles": article,
        "rvprop": "timestamp|user|comment|size",
        "rvlimit": _PAGE_SIZE,
        "rvdir": "newer",  # oldest first, so rvstart is the earlier bound
        "rvstart": f"{start.isoformat()}T00:00:00Z",
        "rvend": f"{end.isoformat()}T23:59:59Z",
    }

    rows: list[dict] = []
    for _ in range(max_pages):
        resp = requests.get(
            _api_url(project), params=params, headers=HEADERS, timeout=timeout
        )
        resp.raise_for_status()
        payload = resp.json()

        pages = payload.get("query", {}).get("pages", [])
        for page in pages:
            # A missing page reports {"missing": true} with no revisions.
            for rev in page.get("revisions", []):
                stamp = dt.datetime.strptime(
                    rev["timestamp"], "%Y-%m-%dT%H:%M:%SZ"
                )
                rows.append(
                    {
                        "timestamp": stamp,
                        "date": stamp.date(),
                        # Deleted/suppressed fields simply go absent.
                        "user": rev.get("user", "(hidden)"),
                        "comment": rev.get("comment", ""),
                        "size": rev.get("size"),
                    }
                )

        cont = payload.get("continue", {}).get("rvcontinue")
        if not cont:
            break
        params["rvcontinue"] = cont

    df = pd.DataFrame(rows, columns=["timestamp", "date", "user", "comment", "size"])
    if not df.empty:
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def summarise_day(revisions: pd.DataFrame, top_n: int = 3) -> dict:
    """Condense one day of revisions into the bits worth reading.

    Summaries are ranked by how many bytes the edit *added*, largest
    first. Ranking by absolute change instead fills the list with revert
    wars — a big edit, but one that describes an argument about the
    article rather than the event that caused the spike.
    """
    if revisions.empty:
        return {"n_edits": 0, "n_editors": 0, "summaries": []}

    ranked = revisions.copy()
    # First row's delta is unknowable without the preceding revision.
    ranked["delta"] = ranked["size"].diff().fillna(0)

    informative = ranked[ranked["comment"].str.strip().astype(bool)]
    content_edits = informative[
        ~informative["comment"].str.strip().str.match(_REVERT)
    ]
    # Fall back to reverts rather than reporting nothing: on a heavily
    # contested day they may be all there is.
    candidates = content_edits if not content_edits.empty else informative
    candidates = candidates.sort_values("delta", ascending=False)

    seen: list[str] = []
    for comment in candidates["comment"]:
        text = _clean_comment(comment)
        if text and text not in seen:
            seen.append(text)
        if len(seen) == top_n:
            break

    return {
        "n_edits": len(revisions),
        "n_editors": revisions["user"].nunique(),
        "summaries": seen,
    }


def explain_anomalies(
    flagged: pd.DataFrame,
    article: str,
    project: str = "en.wikipedia.org",
    max_days: int = 20,
    top_n: int = 3,
    timeout: int = 30,
) -> pd.DataFrame:
    """Attach edit-activity context to each flagged day.

    Costs one API call per flagged day, so `max_days` caps the work:
    the strongest anomalies are explained first.

    Returns
    -------
    DataFrame with ["date", "views", "mod_zscore", "n_edits",
    "n_editors", "summaries"], strongest anomaly first. Empty if nothing
    was flagged.
    """
    columns = ["date", "views", "mod_zscore", "n_edits", "n_editors", "summaries"]
    anomalies = flagged[flagged["is_anomaly"]]
    if anomalies.empty:
        return pd.DataFrame(columns=columns)

    anomalies = anomalies.reindex(
        anomalies["mod_zscore"].abs().sort_values(ascending=False).index
    ).head(max_days)

    rows = []
    for _, row in anomalies.iterrows():
        day = row["date"]
        revs = fetch_revisions(
            article, day, day, project=project, timeout=timeout
        )
        rows.append(
            {
                "date": day,
                "views": row["views"],
                "mod_zscore": row["mod_zscore"],
                **summarise_day(revs, top_n=top_n),
            }
        )

    return pd.DataFrame(rows, columns=columns)


if __name__ == "__main__":
    from fetch import fetch_pageviews
    from detect import add_anomaly_flags

    views = fetch_pageviews("DeepSeek", "20250101", "20250301")
    flags = add_anomaly_flags(views)
    for _, r in explain_anomalies(flags, "DeepSeek", max_days=3).iterrows():
        print(f"\n{r.date}  {int(r.views):,} views  z={r.mod_zscore:.1f}")
        print(f"  {r.n_edits} edits by {r.n_editors} editors")
        for s in r.summaries:
            print(f"    - {s[:100]}")

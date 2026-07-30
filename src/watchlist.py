"""Scan many topics at once and report only the ones that moved.

The dashboard answers "did this topic spike?" one article at a time.
This answers "which of my topics spiked?" unattended — the form the
signal is actually useful in, since nobody checks fifty pages by hand.

Run from the repo root:
    python src/watchlist.py --file watchlist.txt --out digest.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

from detect import add_anomaly_flags
from fetch import fetch_pageviews
from revisions import explain_anomalies

# The pageview API publishes with a day or two of lag, so "today" is not
# a reportable day; end the window safely behind the present.
PUBLICATION_LAG_DAYS = 2


def load_watchlist(path: str | Path) -> list[str]:
    """Read article titles, one per line. `#` comments and blanks ignored."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    titles = []
    for line in lines:
        title = line.split("#", 1)[0].strip()
        if title:
            titles.append(title)
    return titles


def scan_watchlist(
    articles: list[str],
    lookback_days: int = 120,
    recent_days: int = 3,
    end: dt.date | None = None,
    window: int = 30,
    threshold: float = 3.5,
    min_ratio: float = 2.0,
    seasonal: bool = True,
    explain: bool = True,
    top_n: int = 3,
    cluster_days: int = 1,
    pause: float = 0.1,
) -> dict:
    """Check each article for a recent anomaly.

    Parameters
    ----------
    lookback_days : History fetched per article, to build the baseline.
    recent_days : How far back still counts as news. Only anomalies in
                  this trailing slice are reported; older ones are
                  baseline history, not today's digest.
    end : Last day to consider. Defaults to today minus the publication
          lag, since the most recent days may not be published yet.
    min_ratio : Materiality floor — a day must also be this multiple of
                its baseline to be reported. Statistical significance
                alone is too loose here: on a very stable article a
                1.2x move clears z=3.5 while meaning nothing, and an
                unattended digest that cries wolf stops being read.
    explain : Look up edit history for the days that flagged.
    cluster_days : Peaks this many days apart or closer are treated as
                   one co-spike. Reported under "cospikes".
    pause : Courtesy delay between articles, in seconds.

    Returns
    -------
    {"end": date, "recent_days": int, "moved": [...], "quiet": [...],
     "errors": [...], "cospikes": [...]} — `moved` holds the strongest
    recent anomaly per article, ordered by score; `cospikes` groups the
    movers that surged together.
    """
    end = end or dt.date.today() - dt.timedelta(days=PUBLICATION_LAG_DAYS)
    start = end - dt.timedelta(days=lookback_days)
    cutoff = end - dt.timedelta(days=recent_days - 1)

    moved, quiet, errors = [], [], []

    for i, article in enumerate(articles):
        if i and pause:
            time.sleep(pause)
        try:
            views = fetch_pageviews(
                article, start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
            )
            if views.empty:
                quiet.append(article)
                continue

            flagged = add_anomaly_flags(
                views,
                window=window,
                threshold=threshold,
                seasonal=seasonal,
            )
            recent = flagged[flagged["is_anomaly"] & (flagged["date"] >= cutoff)]
            recent = recent[
                recent["views"] >= min_ratio * recent["baseline_median"]
            ]
            if recent.empty:
                quiet.append(article)
                continue

            peak = recent.loc[recent["mod_zscore"].idxmax()]
            entry = {
                "article": article,
                "date": peak["date"],
                "views": int(peak["views"]),
                "mod_zscore": float(peak["mod_zscore"]),
                "baseline": float(peak["baseline_median"]),
                "n_edits": None,
                "n_editors": None,
                "summaries": [],
            }

            if explain:
                # Explain only the peak day; the digest is a summary, and
                # each explained day costs another request.
                context = explain_anomalies(
                    flagged[flagged["date"] == peak["date"]],
                    article,
                    max_days=1,
                    top_n=top_n,
                )
                if not context.empty:
                    row = context.iloc[0]
                    entry["n_edits"] = int(row["n_edits"])
                    entry["n_editors"] = int(row["n_editors"])
                    entry["summaries"] = list(row["summaries"])

            moved.append(entry)

        except Exception as exc:  # noqa: BLE001
            # One bad title must not sink the whole run.
            errors.append({"article": article, "error": str(exc)})

    moved.sort(key=lambda e: e["mod_zscore"], reverse=True)
    return {
        "end": end,
        "recent_days": recent_days,
        "moved": moved,
        "quiet": quiet,
        "errors": errors,
        "cospikes": find_cospikes(moved, cluster_days=cluster_days),
    }


def find_cospikes(moved: list[dict], cluster_days: int = 1) -> list[dict]:
    """Group movers that surged on the same or adjacent days.

    A single topic spiking is a prompt to investigate; several unrelated
    topics spiking together is a lead. One event — an export ban, an
    outage, a market lurch — routinely lights up its whole neighbourhood
    of topics at once, and the shared date is the tell. This turns a flat
    list of movers into "these three moved together, and here is when".

    Clustering is single-linkage over the peak dates: sort the movers by
    day and start a fresh cluster whenever the gap to the previous day
    exceeds `cluster_days`. Chaining is a known failure mode of
    single-linkage, but the recent window is only a few days wide, so a
    cluster can never span more than that.

    Only genuine co-spikes are returned — clusters of two or more topics,
    largest first, then by peak score. Each is:
        {"start": date, "end": date, "articles": [entry, ...]}
    with `articles` ordered strongest-first and pointing at the same
    mover dicts `scan_watchlist` already built.
    """
    if len(moved) < 2:
        return []

    by_date = sorted(moved, key=lambda e: e["date"])
    groups: list[list[dict]] = [[by_date[0]]]
    for entry in by_date[1:]:
        if (entry["date"] - groups[-1][-1]["date"]).days <= cluster_days:
            groups[-1].append(entry)
        else:
            groups.append([entry])

    cospikes = []
    for group in groups:
        if len(group) < 2:
            continue
        members = sorted(group, key=lambda e: e["mod_zscore"], reverse=True)
        cospikes.append(
            {
                "start": min(e["date"] for e in group),
                "end": max(e["date"] for e in group),
                "articles": members,
            }
        )

    cospikes.sort(
        key=lambda c: (
            len(c["articles"]),
            max(e["mod_zscore"] for e in c["articles"]),
        ),
        reverse=True,
    )
    return cospikes


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _date_span(start: dt.date, end: dt.date) -> str:
    """One date, or a range when the cluster straddles more than a day."""
    if start == end:
        return start.isoformat()
    return f"{start.isoformat()}–{end.isoformat()}"


def render_digest(result: dict) -> str:
    """Format a scan as Markdown."""
    end = result["end"]
    moved, quiet, errors = result["moved"], result["quiet"], result["errors"]
    total = len(moved) + len(quiet) + len(errors)

    out = [f"# Attention digest — {end.isoformat()}", ""]

    if not total:
        out.append("Watchlist is empty.")
        return "\n".join(out) + "\n"

    out.append(
        f"**{len(moved)} of {total}** topics moved in the last "
        f"{result['recent_days']} days."
    )
    out.append("")

    cospikes = result.get("cospikes", [])
    if cospikes:
        out.append("## Co-spikes")
        out.append(
            "Topics that surged together — a shared date is often a "
            "shared cause. Detail for each is below."
        )
        out.append("")
        for cluster in cospikes:
            names = ", ".join(e["article"] for e in cluster["articles"])
            out.append(
                f"- **{_date_span(cluster['start'], cluster['end'])}** — "
                f"{names}"
            )
        out.append("")

    for entry in moved:
        ratio = entry["views"] / entry["baseline"] if entry["baseline"] else 0
        out.append(f"## {entry['article']}")
        out.append(
            f"**{entry['views']:,} views** on {entry['date'].isoformat()} — "
            f"{ratio:.1f}× the {entry['baseline']:,.0f}/day baseline "
            f"(z={entry['mod_zscore']:.1f})"
        )
        if entry["n_edits"]:
            out.append("")
            out.append(
                f"{_plural(entry['n_edits'], 'edit')} by "
                f"{_plural(entry['n_editors'], 'editor')}:"
            )
            for summary in entry["summaries"]:
                out.append(f"- {summary}")
        elif entry["n_edits"] == 0:
            out.append("")
            out.append("_No edits that day — readers arrived, editors did not._")
        out.append("")

    if quiet:
        out.append(f"### Quiet ({len(quiet)})")
        out.append(", ".join(quiet))
        out.append("")

    if errors:
        out.append(f"### Errors ({len(errors)})")
        for err in errors:
            out.append(f"- **{err['article']}** — {err['error']}")
        out.append("")

    out.append(
        "_Pageviews are noisy and include some automated traffic. Edit "
        "context is evidence, not proof. Investigate before acting._"
    )
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    # Edit summaries carry arbitrary Unicode (→, ★, non-Latin scripts).
    # A Windows console defaults to cp1252 and raises on any of it.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", default="watchlist.txt", help="Article list, one per line."
    )
    parser.add_argument("--out", help="Write Markdown here (default: stdout).")
    parser.add_argument("--lookback-days", type=int, default=120)
    parser.add_argument("--recent-days", type=int, default=3)
    parser.add_argument(
        "--end",
        type=dt.date.fromisoformat,
        help=(
            "Last day to consider, YYYY-MM-DD. Defaults to today minus the "
            f"{PUBLICATION_LAG_DAYS}-day publication lag. Useful for "
            "backfilling a digest for a past date."
        ),
    )
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=3.5)
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=2.0,
        help="Also require this multiple of baseline (default: 2.0).",
    )
    parser.add_argument(
        "--no-seasonal",
        action="store_true",
        help="Score against a flat baseline, ignoring the weekly cycle.",
    )
    parser.add_argument(
        "--no-explain",
        action="store_true",
        help="Skip edit-history lookups (faster, fewer requests).",
    )
    parser.add_argument(
        "--cluster-days",
        type=int,
        default=1,
        help="Group peaks this many days apart as one co-spike (default: 1).",
    )
    args = parser.parse_args(argv)

    articles = load_watchlist(args.file)
    result = scan_watchlist(
        articles,
        lookback_days=args.lookback_days,
        recent_days=args.recent_days,
        end=args.end,
        window=args.window,
        threshold=args.threshold,
        min_ratio=args.min_ratio,
        seasonal=not args.no_seasonal,
        explain=not args.no_explain,
        cluster_days=args.cluster_days,
    )
    digest = render_digest(result)

    if args.out:
        Path(args.out).write_text(digest, encoding="utf-8")
        print(f"Wrote {args.out} — {len(result['moved'])} moved, "
              f"{len(result['quiet'])} quiet, {len(result['errors'])} errors")
    else:
        print(digest)

    # Errors are worth surfacing in CI without failing the whole run,
    # so report them via the exit code only when everything failed.
    if result["errors"] and not result["moved"] and not result["quiet"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

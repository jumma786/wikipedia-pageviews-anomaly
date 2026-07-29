"""Fetch daily pageview counts from the Wikimedia Pageviews REST API.

No API key required. Docs:
https://wikimedia.org/api/rest_v1/
"""

from __future__ import annotations

import datetime as dt
from urllib.parse import quote

import pandas as pd
import requests

# The path segment is "rest_v1", not "rest/v1" — the latter redirects to
# www.wikimedia.org and 404s on every request.
BASE_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "{project}/{access}/{agent}/{article}/{granularity}/{start}/{end}"
)

# A descriptive User-Agent is required by the Wikimedia API policy.
HEADERS = {
    "User-Agent": (
        "pageviews-anomaly/0.1 "
        "(https://github.com/jumma786/wikipedia-pageviews-anomaly)"
    )
}


def fetch_pageviews(
    article: str,
    start: str,
    end: str,
    project: str = "en.wikipedia.org",
    access: str = "all-access",
    agent: str = "user",
    granularity: str = "daily",
    timeout: int = 30,
) -> pd.DataFrame:
    """Return a DataFrame of daily pageviews for a single article.

    Parameters
    ----------
    article : Article title, e.g. "Aluminium" (spaces are handled).
    start, end : Dates as "YYYYMMDD".
    project : Wikimedia project domain.
    access : all-access | desktop | mobile-app | mobile-web.
    agent : user | spider | automated | all-agents.
             Default "user" excludes known bot/spider traffic.

    Returns
    -------
    DataFrame with columns ["date", "article", "views"], sorted by date.

    Notes
    -----
    Pageviews are noisy and can be affected by automated traffic even
    with agent="user". Treat spikes as signals to investigate, not
    proof of a real-world event.
    """
    encoded = quote(article.replace(" ", "_"), safe="")
    url = BASE_URL.format(
        project=project,
        access=access,
        agent=agent,
        article=encoded,
        granularity=granularity,
        start=start,
        end=end,
    )
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    items = resp.json().get("items", [])

    rows = [
        {
            "date": dt.datetime.strptime(it["timestamp"][:8], "%Y%m%d").date(),
            "article": article,
            "views": it["views"],
        }
        for it in items
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    sample = fetch_pageviews("Aluminium", "20250101", "20250131")
    print(sample.head(10))
    print(f"\nRows: {len(sample)} | fetched: {dt.date.today()}")

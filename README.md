# Wikipedia Pageview Trend & Anomaly Detection

Detect unusual spikes in public attention to a topic using free, real
traffic data from the Wikimedia Pageviews API.

## Business question

Can we flag unusual surges in interest in a topic — a company, a
technology, a material, an event — automatically, across more topics
than a person could watch by hand? The same pattern transfers to demand
signals, PR/brand monitoring, and market attention analysis.

To be precise about what this buys you: pageviews are a **coincident**
indicator, not a leading one. People read about a thing because
something already happened. The value is **breadth and speed** — one
process watching hundreds of topics and surfacing the handful that moved
— not foresight.

## Why it matters

Pageviews are a public, freely available proxy for attention. A robust
flag on that signal is a cheap first filter for "something is happening
here worth a human look."

## Approach

- **Fetch** (`src/fetch.py`) — pulls daily pageviews per article from the
  Wikimedia REST API. No API key required.
- **Detect** (`src/detect.py`) — a robust rolling **median/MAD modified
  z-score**. The baseline window is *trailing* (shifted by one day) so a
  day is never scored against itself — no look-ahead leakage. Flags
  surges by default; pass `direction="down"` or `"both"` to catch
  collapses in attention too.
- **Explain** (`src/revisions.py`) — for each flagged day, pulls the
  article's edit history from the MediaWiki Action API. Attention brings
  editors, and their edit summaries usually name the event, so a bare
  date becomes something you can read. Summaries are ranked by bytes
  added, with reverts filtered out — they describe arguments between
  editors rather than the event that drew the crowd.
- **Dashboard** (`src/app.py`) — a Streamlit app to query any article,
  visualise the series, and list flagged days with that context inline.

## Example

`DeepSeek`, January–February 2025, default settings. The detector had no
prior knowledge that the topic mattered:

```
2025-01-31  131,327 views  z=85.4     (baseline ~6,300/day)
  62 edits by 32 editors
    - Security and privacy: additional context and citation
    - Background: expanded background re: use of Nvidia chips
    - Assessment and reactions: additional context and citation

2025-02-01   80,304 views  z=46.8
  60 edits by 23 editors
    - Comparison Between ChatGPT and DeepSeek
    - Development and release history: add a table for Major Versions
```

The z-score locates the day; the edit summaries say what the day was
about.

## Honest framing / limitations

- Pageviews are **noisy** and can include automated traffic even with
  `agent="user"`. A flag is a **signal to investigate, not proof** of a
  real-world event.
- Correlation with events is not causation. The edit-history context
  says what editors changed that day, which is **evidence, not proof** —
  edits follow attention as readily as they follow events, and a day can
  spike with no edits at all.
- The data changes daily. Always record the **access date** (the app and
  fetch module both surface it).
- Default threshold (modified z-score > 3.5) follows the Iglewicz &
  Hoaglin convention; tune per series.
- Low-traffic articles produce near-constant baselines where MAD is 0.
  The detector falls back to mean absolute deviation and floors the
  spread at `min_scale` (default 1 view) so those days are still
  scorable — raise it if a quiet article flags too eagerly.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run the tests (no network needed)
python -m pytest tests/ -q

# also exercise the real API (network required)
python -m pytest tests/ -q -m live

# launch the dashboard
streamlit run src/app.py
```

## Project structure

```
wikipedia-pageviews-anomaly/
├── src/
│   ├── fetch.py      # Wikimedia Pageviews API client
│   ├── detect.py     # robust rolling z-score anomaly detection
│   ├── revisions.py  # edit-history lookup: why a day spiked
│   └── app.py        # Streamlit dashboard
├── tests/
│   ├── test_detect.py     # detection logic, synthetic series
│   ├── test_fetch.py      # pageview client, network stubbed out
│   ├── test_revisions.py  # edit-history client, network stubbed out
│   └── test_live_api.py   # contract tests against both real APIs
├── .github/workflows/ci.yml
├── pytest.ini
├── requirements.txt
└── README.md
```

## Data source & attribution

Pageview counts from the
[Wikimedia Pageviews API](https://wikimedia.org/api/rest_v1/), licensed
under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Edit
history from the
[MediaWiki Action API](https://www.mediawiki.org/wiki/API:Revisions);
article text and edit summaries are
[CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/). Both are
free and need no API key.
The API policy requires a descriptive `User-Agent` identifying the
client; if you fork this, point the string in `src/fetch.py` at your own
project.

## CI

Two jobs, deliberately separated:

- **Offline tests** — the stubbed and synthetic suites, on Python 3.10
  and 3.12, for every push and pull request. No network, so a Wikimedia
  outage can never fail an unrelated commit.
- **Live API contract** — runs on a daily schedule (and on demand via
  *Run workflow*), checking that the real endpoint still answers in the
  shape the client expects. The API is this project's only external
  dependency; this is what notices when it changes.

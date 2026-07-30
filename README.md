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
- **Dashboard** (`src/app.py`) — a Streamlit app to query any article,
  visualise the series, and list flagged days.

## Honest framing / limitations

- Pageviews are **noisy** and can include automated traffic even with
  `agent="user"`. A flag is a **signal to investigate, not proof** of a
  real-world event.
- Correlation with events is not causation; the tool does not explain
  *why* a spike happened.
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
│   └── app.py        # Streamlit dashboard
├── tests/
│   ├── test_detect.py    # detection logic, synthetic series
│   ├── test_fetch.py     # API client, network stubbed out
│   └── test_live_api.py  # contract tests against the real API
├── .github/workflows/ci.yml
├── pytest.ini
├── requirements.txt
└── README.md
```

## Data source & attribution

Data from the [Wikimedia Pageviews API](https://wikimedia.org/api/rest_v1/),
licensed under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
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

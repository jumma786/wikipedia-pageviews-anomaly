# Wikipedia Pageview Anomaly Detection

[![CI](https://github.com/jumma786/wikipedia-pageviews-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/jumma786/wikipedia-pageviews-anomaly/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Detect unusual surges of public attention from free Wikipedia traffic
data — then find out what caused them.

When something happens, people look it up. Daily pageviews are a public,
global, keyless proxy for attention. This project watches that signal
across a list of topics, flags the days that break pattern, and reads the
article's edit history to say what the day was about.

```
# Attention digest — 2025-02-01

**1 of 12** topics moved in the last 3 days.

## DeepSeek
**241,590 views** on 2025-01-30 — 76.1× the 3,175/day baseline (z=172.6)

93 edits by 31 editors:
- Real cost and export restrictions: rewrite for grammar and clarity
- Development and release history: add a table for Major Versions
```

That output is generated unattended, on a schedule, at zero cost.

---

## Contents

- [What it does](#what-it-does)
- [Method](#method)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Architecture](#architecture)
- [Testing](#testing)
- [Continuous integration](#continuous-integration)
- [Limitations](#limitations)
- [Data sources and licence](#data-sources-and-licence)

---

## What it does

| Capability | Where |
|---|---|
| Pull daily pageviews for any article, any language wiki | `src/fetch.py` |
| Score each day against a robust, leakage-free baseline | `src/detect.py` |
| Explain a flagged day from the article's edit history | `src/revisions.py` |
| Scan a watchlist unattended and digest what moved | `src/watchlist.py` |
| Group topics that surged together into co-spikes | `src/watchlist.py` |
| Explore a single topic interactively | `src/app.py` |

No API keys. No paid services. No accounts.

---

## Method

The detection logic is deliberately simple and inspectable. Four
decisions carry most of the weight.

### 1. A robust baseline, because outliers corrupt ordinary statistics

The obvious approach — a standard z-score, `(today − mean) / std` —
fails on precisely the data that matters. A 40× spike drags the mean up
and inflates the standard deviation, so the spike contaminates the
yardstick used to measure it and scores far lower than it should. This
is *masking*: the outlier conceals itself.

This project scores against a **median/MAD modified z-score** instead:

```
                 views − median(baseline)
mod_z  =  ────────────────────────────────────
                    MAD / 0.6745
```

The median barely moves for one freak day, and the median absolute
deviation is similarly resistant. The `0.6745` rescales MAD into
standard-deviation-comparable units, so the default cut-off of 3.5
carries its conventional meaning (Iglewicz & Hoaglin).

Where MAD collapses to zero — common on low-traffic articles — the code
falls back to mean absolute deviation, then floors the spread at
`min_scale`. Without that fallback, a perfectly flat baseline makes every
score undefined, and the most blatant spikes are the ones silently
missed.

### 2. A trailing window, because a day must not inform its own baseline

The baseline window is shifted back by one day, so each day is scored
only against days strictly before it. Including the current day is a
quiet form of look-ahead leakage that flatters a detector in testing and
cannot be reproduced in production. Enforced by test, not by comment.

### 3. Day-of-week adjustment, because attention has a weekly rhythm

Pageviews run on a strong weekday/weekend cycle. Left uncorrected, that
cycle is mistaken for news *and* inflates the estimated spread, which
desensitises the detector to genuine events.

Each day gets a multiplicative weekday factor, estimated from the same
trailing window — a factor of `0.75` means "Saturdays normally run 25%
below a typical day for this article". Scoring happens on the
deseasonalised series; results are reported back in raw views, so
`baseline_median` reads as *expected traffic for this weekday*.

The effect is not cosmetic. A real Saturday on `Microsoft Excel`:

| | Expected | Score | Flagged |
|---|---|---|---|
| Unadjusted | 4,187 | **z = −0.68** | no |
| Adjusted | 3,008 | **z = +3.50** | — |

3,755 views on a Saturday sits *below* the all-days median, so an
unadjusted baseline reads a busy weekend as a quiet one. Across
weekday-cyclical articles the estimated noise floor roughly halves
(`Microsoft Excel` 763 → 379, `Python (programming language)` 571 → 237),
which is a direct doubling of sensitivity to real events.

### 4. Two independent gates, because significance alone is not enough

For unattended reporting, a day must clear **both**:

- **Significance** — the modified z-score threshold
- **Materiality** — a multiple of its own baseline (`--min-ratio`,
  default 2×)

On a very stable article the MAD is tiny, so a 1.2× nudge is
statistically extreme while meaning nothing. The first live watchlist run
proved the point: it reported `Cobalt` on a 1.2× move with zero edits
that day, and `Nvidia` on the strength of an edit reading *"Filled in 1
bare reference(s) with reFill 2"*. A report that cries wolf stops being
read.

### 5. Co-spikes, because corroboration beats a lone flag

One topic spiking is a prompt to investigate. Several unrelated topics
spiking on the same day is a lead — one event routinely lights up its
whole neighbourhood of topics at once, and the shared date is the tell.
A chip-export headline moves `Nvidia`, `DeepSeek`, and `Rare-earth
element` together; a lone `Cobalt` flag with no company is easy to
dismiss, but the same flag alongside two related surges the same day is a
story.

The digest groups movers whose peaks fall on the same or adjacent days
(`--cluster-days`, default 1) and surfaces those clusters at the top,
above the per-topic detail. Grouping is single-linkage over the peak
dates; the recent window is only a few days wide, so a cluster cannot run
away. A co-spike needs at least two topics — a group of one is just a
mover, already listed below.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest tests/ -q        # offline suite, no network
streamlit run src/app.py          # interactive dashboard
python src/watchlist.py           # scan watchlist.txt, print a digest
```

---

## Usage

### Watchlist digest

Edit `watchlist.txt` — one article title per line, `#` for comments —
then:

```bash
python src/watchlist.py --file watchlist.txt --out digest.md

# backfill a past date, with a stricter materiality gate
python src/watchlist.py --end 2025-02-01 --min-ratio 3

# faster, fewer requests
python src/watchlist.py --no-explain
```

| Flag | Default | Purpose |
|---|---|---|
| `--file` | `watchlist.txt` | Article list |
| `--out` | stdout | Write Markdown to a file |
| `--end` | today − 2 | Last day considered (pageviews publish with lag) |
| `--recent-days` | `3` | How far back still counts as news |
| `--lookback-days` | `120` | History fetched per article |
| `--window` | `30` | Baseline window |
| `--threshold` | `3.5` | Significance gate |
| `--min-ratio` | `2.0` | Materiality gate |
| `--no-seasonal` | off | Score against a flat baseline |
| `--no-explain` | off | Skip edit-history lookups |
| `--cluster-days` | `1` | Peaks this close count as one co-spike |

A failing title is recorded and skipped — one bad entry cannot sink the
run. The process exits non-zero only if every title failed.

### As a library

```python
from fetch import fetch_pageviews
from detect import add_anomaly_flags
from revisions import explain_anomalies

views = fetch_pageviews("DeepSeek", "20250101", "20250301")
flagged = add_anomaly_flags(views)              # surges, weekday-adjusted
context = explain_anomalies(flagged, "DeepSeek")
```

`add_anomaly_flags` returns your frame plus `dow_factor`,
`baseline_median`, `mad`, `scale`, `mod_zscore` and `is_anomaly`. Pass
`direction="down"` or `"both"` to catch collapses in attention,
`seasonal=False` to disable weekday adjustment.

---

## Architecture

```
wikipedia-pageviews-anomaly/
├── src/
│   ├── fetch.py           # Wikimedia Pageviews API client
│   ├── detect.py          # robust, leakage-free anomaly scoring
│   ├── revisions.py       # MediaWiki edit history: why a day spiked
│   ├── watchlist.py       # multi-topic scan + Markdown digest + CLI
│   └── app.py             # Streamlit dashboard
├── tests/
│   ├── test_detect.py     # scoring logic, synthetic series
│   ├── test_fetch.py      # pageview client, network stubbed
│   ├── test_revisions.py  # edit-history client, network stubbed
│   ├── test_watchlist.py  # scan and rendering, both APIs stubbed
│   └── test_live_api.py   # contract tests against both real APIs
├── .github/workflows/ci.yml
├── watchlist.txt
├── pytest.ini
└── requirements.txt
```

Each module is usable on its own; the dashboard and the digest are two
front-ends over the same three primitives.

---

## Testing

**92 tests**, split by whether they touch the network:

| Suite | Count | Network | Runs |
|---|---|---|---|
| Offline | 84 | stubbed | every push and pull request |
| Live contract | 8 | real APIs | nightly, and on demand |

```bash
python -m pytest tests/ -q          # offline (fast, deterministic)
python -m pytest tests/ -q -m live  # against the real APIs
```

The split is deliberate. Offline tests must never fail because a third
party had a bad night, so a Wikimedia outage cannot red-X an unrelated
commit. But an integration this project depends on will eventually change
shape, and the nightly contract tests are what notice — they earned their
place by catching, on their first run, that the pageview endpoint path
had been wrong all along while a fully green offline suite reported
health.

---

## Continuous integration

| Job | Trigger | What it does |
|---|---|---|
| **Offline tests** | push, pull request | Full suite on Python 3.10 and 3.12 |
| **Live API contract** | nightly, manual | Verifies both upstream APIs still answer as expected |
| **Attention digest** | nightly, manual | Scans the watchlist, publishes to the run summary |

The digest is written to the GitHub Actions run summary, so it is
readable from the run page with nothing to download and no commits added
to the repository. It is also retained as an artifact for 30 days.

---

## Limitations

Stated plainly, because a monitoring tool that oversells itself is worse
than none.

- **Pageviews are coincident, not leading.** People read about a thing
  after it happens. The value here is breadth and speed — one process
  watching hundreds of topics — not foresight.
- **A flag is a prompt to investigate, not a finding.** Pageviews are
  noisy and include some automated traffic even with `agent="user"`.
- **Edit context is evidence, not explanation.** Edits follow attention
  as readily as they follow events, and a day can spike with no edits at
  all.
- **Weekday adjustment assumes a stable weekly shape.** It does not model
  holidays, and it needs roughly three prior examples of a weekday before
  it will adjust at all.
- **Thresholds are conventions, not laws.** 3.5 and 2× are sensible
  defaults; tune them per series.
- **The data is revised.** Counts change slightly after publication, so
  record the access date — the app and the digest both surface it.

---

## Data sources and licence

Pageview counts from the
[Wikimedia Pageviews API](https://wikimedia.org/api/rest_v1/), licensed
[CC0](https://creativecommons.org/publicdomain/zero/1.0/). Edit history
from the [MediaWiki Action API](https://www.mediawiki.org/wiki/API:Revisions);
article text and edit summaries are
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Both APIs are free and keyless. Wikimedia's policy requires a descriptive
`User-Agent` identifying the client — if you fork this, point the string
in `src/fetch.py` at your own project.

This project is released under the [MIT License](LICENSE).

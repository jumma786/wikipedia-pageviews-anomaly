"""Streamlit dashboard for Wikipedia pageview anomaly detection.

Run locally:
    streamlit run src/app.py
"""

from __future__ import annotations

import datetime as dt

import requests
import streamlit as st

from fetch import fetch_pageviews
from detect import add_anomaly_flags
from revisions import explain_anomalies

st.set_page_config(page_title="Wikipedia Pageview Anomalies", layout="wide")

st.title("Wikipedia Pageview Trend & Anomaly Detection")
st.caption(
    "Data: Wikimedia Pageviews API. Pageviews are noisy and can include "
    "automated traffic even with agent='user'. Flagged spikes are signals "
    "to investigate, not proof of a real-world event."
)

with st.sidebar:
    st.header("Query")
    article = st.text_input("Article title", "Aluminium")
    today = dt.date.today()
    default_start = today - dt.timedelta(days=365)
    start = st.date_input("Start", default_start)
    end = st.date_input("End", today)
    window = st.slider("Baseline window (days)", 7, 90, 30)
    threshold = st.slider("Anomaly threshold (mod z-score)", 2.0, 8.0, 3.5, 0.5)
    seasonal = st.checkbox(
        "Adjust for day of week",
        value=True,
        help=(
            "Pageviews follow a weekly rhythm. Without this, a busy "
            "Monday looks like news and a genuine weekend event can "
            "score below average."
        ),
    )
    explain = st.checkbox(
        "Explain spikes from edit history",
        value=True,
        help=(
            "Looks up what editors changed on each flagged day. Costs one "
            "extra request per day explained."
        ),
    )
    max_explained = st.slider("Days to explain", 1, 20, 5, disabled=not explain)
    run = st.button("Fetch & analyse", type="primary")

if run:
    if start > end:
        st.error("Start date is after the end date — swap them and try again.")
        st.stop()
    try:
        with st.spinner("Fetching from Wikimedia..."):
            df = fetch_pageviews(
                article,
                start.strftime("%Y%m%d"),
                end.strftime("%Y%m%d"),
            )
        if df.empty:
            st.warning("No data returned. Check the article title spelling.")
        else:
            flagged = add_anomaly_flags(
                df, window=window, threshold=threshold, seasonal=seasonal
            )
            anomalies = flagged[flagged["is_anomaly"]]

            col1, col2, col3 = st.columns(3)
            col1.metric("Days observed", len(flagged))
            col2.metric("Anomalies flagged", int(anomalies.shape[0]))
            col3.metric("Peak views", f"{int(flagged['views'].max()):,}")

            chart_df = flagged.set_index("date")[["views"]]
            st.line_chart(chart_df)

            st.subheader("Flagged anomalies")
            if anomalies.empty:
                st.info("No anomalies at the current threshold.")
            else:
                st.dataframe(
                    anomalies[["date", "views", "mod_zscore"]]
                    .assign(mod_zscore=lambda d: d["mod_zscore"].round(2)),
                    use_container_width=True,
                )

                if explain:
                    st.subheader("What changed on those days")
                    st.caption(
                        "Edit activity on the article itself. Editors tend "
                        "to update a page when attention arrives, and their "
                        "summaries often name the event — but this is "
                        "context to read, not an explanation to trust."
                    )
                    with st.spinner("Reading edit history..."):
                        context = explain_anomalies(
                            flagged, article, max_days=max_explained
                        )
                    for _, row in context.iterrows():
                        header = (
                            f"{row['date']} — {int(row['views']):,} views "
                            f"(z={row['mod_zscore']:.1f}) · "
                            f"{row['n_edits']} edits by {row['n_editors']}"
                        )
                        with st.expander(header):
                            if row["summaries"]:
                                for summary in row["summaries"]:
                                    st.markdown(f"- {summary}")
                            else:
                                st.write(
                                    "No edits that day — the spike drew "
                                    "readers but not editors."
                                )
            st.caption(f"Data accessed: {dt.date.today().isoformat()}")
    except requests.HTTPError as exc:
        # The API answers 404 for an unknown title, so this — not the
        # df.empty branch below — is where a typo actually lands.
        if exc.response is not None and exc.response.status_code == 404:
            st.warning(
                f"Wikipedia has no article called “{article}”. Check the "
                "spelling and capitalisation — titles are case-sensitive "
                "after the first letter (e.g. “Machine learning”)."
            )
        else:
            st.error(f"Wikimedia returned an error: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not reach Wikimedia: {exc}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Request failed: {exc}")
else:
    st.info("Set your query in the sidebar and click 'Fetch & analyse'.")

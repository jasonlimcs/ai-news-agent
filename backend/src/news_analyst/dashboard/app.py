from __future__ import annotations

import os

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from news_analyst.pipelines.ingest import run_ingest
from news_analyst.pipelines.summarise import Digest, run_summarise
from news_analyst.store.vector_store import fetch_recent_by_topic

load_dotenv()

DEFAULT_TOPICS = ["AI regulation", "semiconductor supply chain", "climate policy"]

st.set_page_config(
    page_title="News Analyst Agent",
    page_icon="\U0001f4f0",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sentiment_colour(label: str) -> str:
    return {"POSITIVE": "#1D9E75", "NEGATIVE": "#D85A30", "NEUTRAL": "#888780"}.get(
        label, "#888780"
    )


def _build_sentiment_chart(articles: list[dict], topic: str) -> go.Figure:
    """Build a Plotly scatter chart of sentiment score over time for a topic."""
    dated = [
        (a["published_at"], float(a.get("sentiment_score", 0)))
        for a in articles
        if a.get("published_at") and float(a.get("sentiment_score", 0)) != 0
    ]
    dated.sort(key=lambda x: x[0])

    if not dated:
        return go.Figure()

    dates, scores = zip(*dated)
    colours = ["#1D9E75" if s > 0 else "#D85A30" for s in scores]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=scores,
            mode="markers+lines",
            marker=dict(color=colours, size=7),
            line=dict(color="#B4B2A9", width=1),
            hovertemplate="%{x|%b %d}<br>Score: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#D3D1C7", line_width=1)
    fig.update_layout(
        title=None,
        xaxis_title=None,
        yaxis_title="Sentiment score",
        yaxis=dict(range=[-1.1, 1.1], zeroline=False),
        margin=dict(l=0, r=0, t=8, b=0),
        height=220,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("\U0001f4f0 News Analyst")
    st.markdown("---")

    topics_raw = st.text_area(
        "Topics to monitor",
        value="\n".join(DEFAULT_TOPICS),
        height=120,
        help="One topic per line.",
    )
    topics = [t.strip() for t in topics_raw.splitlines() if t.strip()]

    run_now = st.button("\u25b6 Run pipeline now", use_container_width=True)

    st.markdown("---")
    st.caption("Powered by LangChain · Groq · Pinecone · HuggingFace")


# ---------------------------------------------------------------------------
# Pipeline trigger
# ---------------------------------------------------------------------------

if run_now:
    with st.spinner("Running ingest pipeline..."):
        ingest_summary = run_ingest(topics)

    ingest_lines = []
    for topic, counts in ingest_summary.items():
        ingest_lines.append(
            f"**{topic}** \u2014 {counts['stored']} stored, "
            f"{counts['duplicate']} duplicates skipped, "
            f"{counts['error']} errors"
        )
    st.success("Ingest complete.\n\n" + "\n\n".join(ingest_lines))

    with st.spinner("Generating digests and detecting sentiment shifts..."):
        digests: list[Digest] = run_summarise(topics)

    st.session_state["digests"] = digests
    st.session_state["topics"] = topics


# ---------------------------------------------------------------------------
# Main display
# ---------------------------------------------------------------------------

st.title("News Analyst Agent")
st.caption("Multi-source news monitoring with sentiment shift detection.")

digests: list[Digest] = st.session_state.get("digests", [])
active_topics: list[str] = st.session_state.get("topics", topics)

if not digests:
    st.info(
        "No digests loaded yet. Configure your topics in the sidebar and click "
        "**\u25b6 Run pipeline now** to fetch and analyse the latest news."
    )
    st.stop()

# --- Shift alerts ---
alerts = [d for d in digests if d.shift_detected]
if alerts:
    st.markdown("### \u26a0 Sentiment shift alerts")
    for d in alerts:
        direction = "more positive" if d.shift_delta > 0 else "more negative"
        st.error(
            f"**{d.topic}** \u2014 sentiment has shifted {direction} "
            f"(\u0394 {d.shift_delta:+.3f} vs. baseline)"
        )
    st.markdown("---")

# --- Metric summary row ---
cols = st.columns(len(digests))
for col, digest in zip(cols, digests):
    with col:
        colour = _sentiment_colour(digest.sentiment_label)
        st.markdown(
            f"<div style='border-left: 3px solid {colour}; padding-left: 10px;'>"
            f"<p style='margin:0; font-size:12px; color:#888;'>{digest.topic}</p>"
            f"<p style='margin:0; font-size:22px; font-weight:500;'>"
            f"{digest.sentiment_label}</p>"
            f"<p style='margin:0; font-size:13px; color:#888;'>"
            f"{digest.article_count} articles · {len(digest.sources)} sources</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("---")

# --- Per-topic digest cards ---
for digest in digests:
    with st.expander(f"\U0001f4cb {digest.topic}", expanded=True):
        left, right = st.columns([3, 2])

        with left:
            st.markdown("**Digest**")
            st.write(digest.summary)
            st.caption(f"Sources: {', '.join(digest.sources)}")
            st.caption(f"Generated: {digest.generated_at[:19].replace('T', ' ')} UTC")

        with right:
            st.markdown("**Sentiment over time**")
            articles = fetch_recent_by_topic(digest.topic, top_k=50)
            fig = _build_sentiment_chart(articles, digest.topic)
            if fig.data:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.caption("Not enough sentiment data to plot yet.")

            if digest.shift_detected:
                direction = "more positive" if digest.shift_delta > 0 else "more negative"
                st.warning(
                    f"Sentiment shift detected \u2014 {direction} "
                    f"(\u0394 {digest.shift_delta:+.3f})"
                )
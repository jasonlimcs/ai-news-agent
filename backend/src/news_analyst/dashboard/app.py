from __future__ import annotations

import os

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from datetime import date, datetime, timezone

from news_analyst.pipelines.ingest import run_ingest
from news_analyst.pipelines.summarise import Digest, run_summarise
from news_analyst.store.vector_store import fetch_recent_by_topic, fetch_articles_by_date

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

def _render_article_card(article: dict) -> None:
    sentiment_label = article.get("sentiment_label", "").upper()
    sentiment_score = article.get("sentiment_score", 0.0)
    
    # Colour and emoji for the sentiment badge
    if sentiment_label == "POSITIVE":
        badge = "\U0001f7e2 POSITIVE"
        colour = "#2d6a4f"
    elif sentiment_label == "NEGATIVE":
        badge = "\U0001f7e1 NEGATIVE"
        colour = "#9d0208"
    else:
        badge = "\U0001f7e5 NEUTRAL"
        colour = "#6c757d"
    
    title = article.get("title", "No title")
    summary_text = article.get("ai_summary") or article.get("description", "No description available.")
    url = article.get("url", "#")
    source = article.get("source", "Unknown source")
    published_at = article.get("published_at", "")
    
    # Format time
    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        time_str = dt.strftime("%I:%M %p")
    except (ValueError, AttributeError):
        time_str = ""
    
    st.markdown(f"""
    <div style="border-left: 4px solid {colour}; padding: 10px 16px; margin-bottom: 12px; background: #f8f9fa; border-radius: 4px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
            <span style="font-weight: 600; font-size: 18px;">{title}</span>
            <span style="font-size: 14px; color: {colour}; font-weight: 600;">{badge}</span>
        </div>
        <div style="font-size: 15px; color: #555; margin-bottom: 6px;">{summary_text}</div>
        <div style="font-size: 13px; color: #888;">
            {source} \u00b7 {time_str} \u00b7 <a href="{url}" target="_blank">Read full article \u2192</a>
        </div>
    </div>
    """, unsafe_allow_html=True)



# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Topics")
    raw = st.text_area("One topic per line", value="AI regulation\nclimate policy")
    topics = [t.strip() for t in raw.strip().splitlines() if t.strip()]
    
    if st.button("\U0001f504 Run pipeline now"):
        with st.spinner("Fetching and ingesting articles..."):
            run_ingest(topics)
        with st.spinner("Summarising..."):
            digests = run_summarise(topics)
            st.session_state["digests"] = digests
        st.success("Done!")


# ---------------------------------------------------------------------------
# Main display
# ---------------------------------------------------------------------------

st.title("News Analyst Agent")
st.caption("Multi-source news monitoring with sentiment shift detection.")

# --- Tabs ---
tab_browse, tab_digest = st.tabs(["Browse Articles", "Digest & Trends"])

# ---- TAB 1: Browse Articles ----
with tab_browse:
    selected_topic = st.selectbox("Select topic", topics)
    
    articles_by_date = fetch_articles_by_date(selected_topic, top_k=100)
    
    if not articles_by_date:
        st.info("No articles yet. Run the pipeline from the sidebar first.")
    else:
        for date_key, articles in articles_by_date.items():
            # Human-friendly date label
            try:
                d = date.fromisoformat(date_key)
                today = date.today()
                if d == today:
                    label = f"Today \u2014 {d.strftime('%d %b %Y')}"
                elif (today - d).days == 1:
                    label = f"Yesterday \u2014 {d.strftime('%d %b %Y')}"
                else:
                    label = d.strftime("%d %b %Y")
            except ValueError:
                label = date_key
            
            with st.expander(f"\U0001f4c5 {label}  ({len(articles)} articles)", expanded=(date_key == list(articles_by_date.keys())[0])):
                for article in articles:
                    _render_article_card(article)

# ---- TAB 2: Digest & Trends ----
with tab_digest:
    digests: list[Digest] = st.session_state.get("digests", [])

    if not digests:
        st.info(
            "No digests loaded yet. Configure your topics in the sidebar and click "
            "**\U0001f504 Run pipeline now** to fetch and analyse the latest news."
        )
    else:
        # --- Shift alerts ---
        alerts = [d for d in digests if d.shift_detected]
        if alerts:
            for d in alerts:
                direction = "more positive" if d.shift_delta > 0 else "more negative"
                st.warning(
                    f"**\u26a0 {d.topic}** \u2014 sentiment has shifted {direction} "
                    f"(\u0394 {d.shift_delta:+.3f} vs. baseline)"
                )
            st.markdown("---")

        # --- Topic metric cards ---
        cols = st.columns(len(digests))
        for col, digest in zip(cols, digests):
            with col:
                colour = _sentiment_colour(digest.sentiment_label)
                st.markdown(
                    f"<div style='border-left: 3px solid {colour}; padding-left: 12px;'>"
                    f"<p style='margin:0; font-size:13px; color:#888;'>{digest.topic}</p>"
                    f"<p style='margin:0; font-size:24px; font-weight:600;'>"
                    f"{digest.sentiment_label}</p>"
                    f"<p style='margin:0; font-size:14px; color:#888;'>"
                    f"{digest.article_count} articles \u00b7 {len(digest.sources)} sources</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # --- Per-topic digest panels ---
        for digest in digests:
            with st.expander(f"\U0001f4cb {digest.topic}", expanded=True):
                left, right = st.columns([3, 2])

                with left:
                    st.markdown("**Digest**")
                    st.write(digest.summary)
                    st.caption(f"Sources: {', '.join(digest.sources)}")
                    st.caption(
                        f"Generated: {digest.generated_at[:19].replace('T', ' ')} UTC"
                    )

                with right:
                    st.markdown("**Sentiment over time**")
                    articles = fetch_recent_by_topic(digest.topic, top_k=50)
                    fig = _build_sentiment_chart(articles, digest.topic)
                    if fig.data:
                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            config={"displayModeBar": False},
                        )
                    else:
                        st.caption("Not enough sentiment data to plot yet.")

                    if digest.shift_detected:
                        direction = "more positive" if digest.shift_delta > 0 else "more negative"
                        st.warning(
                            f"Sentiment shift detected \u2014 {direction} "
                            f"(\u0394 {digest.shift_delta:+.3f})"
                        )

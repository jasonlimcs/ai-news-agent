"""
News Perspective Engine -- Streamlit dashboard

Search-first interface with investigative analysis: users type a topic,
the app fetches articles, clusters them by story, extracts factual claims
with source attribution, and runs a Coverage Scout to investigate gaps.
"""

from __future__ import annotations

import os
import statistics
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from news_analyst.pipelines.ingest import run_ingest
from news_analyst.pipelines.summarise import (
    ClusterDigest,
    TopicDigest,
    run_summarise,
)
from news_analyst.store.vector_store import cluster_articles, fetch_recent_by_topic

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="News Perspective Engine",
    page_icon="\U0001f50d",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1000px; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SENTIMENT_COLOURS = {
    "POSITIVE": "#1D9E75",
    "NEGATIVE": "#D85A30",
    "NEUTRAL": "#888780",
}


def _sentiment_colour(label: str) -> str:
    return _SENTIMENT_COLOURS.get(label, "#888780")


def _sentiment_badge(label: str) -> str:
    icons = {"POSITIVE": "\U0001f7e2", "NEGATIVE": "\U0001f534", "NEUTRAL": "\u26aa"}
    return f"{icons.get(label, chr(0x26aa))} {label}"


def _build_sentiment_chart(articles: list[dict]) -> go.Figure:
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
# Cluster card rendering -- investigative layout
# ---------------------------------------------------------------------------

def _render_cluster_card(
    cluster: ClusterDigest,
    articles_in_cluster: list[dict],
) -> None:
    colour = _sentiment_colour(cluster.sentiment_label)
    badge = _sentiment_badge(cluster.sentiment_label)
    sources_str = ", ".join(cluster.sources)

    st.markdown(
        f"<div style='border-left: 4px solid {colour}; padding: 2px 0 0 14px; "
        f"margin-bottom: 4px;'>"
        f"<span style='font-size:13px; color:#888;'>"
        f"{cluster.article_count} articles \u00b7 {sources_str} \u00b7 {badge}"
        f"</span></div>",
        unsafe_allow_html=True,
    )

    # -- Key facts --
    if cluster.key_facts:
        st.markdown(f"**Key facts** \u2014 {cluster.key_facts}")

    # -- Claims matrix --
    if cluster.claims:
        st.markdown("**Claims matrix** \u2014 which sources report which facts")

        all_sources = cluster.sources
        exclusive_claims = [c for c in cluster.claims if len(c.sources) == 1]
        shared_claims = [c for c in cluster.claims if len(c.sources) > 1]

        for claim in shared_claims + exclusive_claims:
            is_exclusive = len(claim.sources) == 1
            contested_icon = " \u26a0\ufe0f" if claim.is_contested else ""

            if is_exclusive:
                bg = "#fff3cd"
                border = "#ffc107"
                label = f"EXCLUSIVE ({claim.sources[0]})"
            else:
                bg = "#f8f9fa"
                border = "#dee2e6"
                label = ", ".join(claim.sources)

            checks = ""
            for src in all_sources:
                if src in claim.sources:
                    checks += f"<span style='color:#1D9E75; margin-right:6px;' title='{src}'>\u2713</span>"
                else:
                    checks += f"<span style='color:#ccc; margin-right:6px;' title='{src}'>\u2717</span>"

            st.markdown(
                f"<div style='border-left: 3px solid {border}; padding: 6px 12px; "
                f"margin: 3px 0; background: {bg}; border-radius: 4px; "
                f"font-size: 14px;'>"
                f"<div>{claim.claim}{contested_icon}</div>"
                f"<div style='font-size: 12px; color: #888; margin-top: 2px;'>"
                f"{checks} {label}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # -- Contradictions --
    if cluster.contradictions:
        st.markdown("**Contradictions** \u2014 where sources directly disagree")
        for ct in cluster.contradictions:
            st.markdown(
                f"<div style='border-left: 3px solid #D85A30; padding: 6px 12px; "
                f"margin: 3px 0; background: #fdf0ed; border-radius: 4px; "
                f"font-size: 14px;'>"
                f"<strong>{ct.source_a}:</strong> {ct.claim_a}<br/>"
                f"<strong>{ct.source_b}:</strong> {ct.claim_b}<br/>"
                f"<span style='font-size: 13px; color: #888;'>{ct.explanation}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # -- Coverage Scout findings --
    if cluster.scout_findings:
        st.markdown("**Coverage Scout** \u2014 investigating under-reported claims")
        for sf in cluster.scout_findings:
            if sf.corroborated is True:
                icon = "\U0001f7e2"
                status = "Corroborated"
                border_c = "#1D9E75"
            elif sf.corroborated is False:
                icon = "\U0001f534"
                status = "Contradicted"
                border_c = "#D85A30"
            else:
                icon = "\u26aa"
                status = "No additional coverage found"
                border_c = "#888780"

            st.markdown(
                f"<div style='border-left: 3px solid {border_c}; padding: 6px 12px; "
                f"margin: 3px 0; background: #f0f4f8; border-radius: 4px; "
                f"font-size: 14px;'>"
                f"<div>{icon} <strong>{status}</strong> \u2014 {sf.gap_description}</div>"
                f"<div style='font-size: 13px; color: #555; margin-top: 2px;'>"
                f"{sf.summary}</div>"
                f"<div style='font-size: 12px; color: #888; margin-top: 2px;'>"
                f"Searched: \"{sf.search_query}\" \u00b7 {sf.articles_found} articles found"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    # -- Individual articles --
    if articles_in_cluster:
        with st.expander(f"View {len(articles_in_cluster)} individual articles"):
            for art in articles_in_cluster:
                _render_article_row(art)


def _render_article_row(article: dict) -> None:
    title = article.get("title", "No title")
    url = article.get("url", "#")
    source = article.get("source", "Unknown")
    published_at = article.get("published_at", "")
    summary_text = article.get("ai_summary") or article.get("description", "")
    sentiment_label = (article.get("sentiment_label") or "NEUTRAL").upper()

    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        time_str = dt.strftime("%b %d, %I:%M %p")
    except (ValueError, AttributeError):
        time_str = ""

    colour = _sentiment_colour(sentiment_label)

    st.markdown(
        f"<div style='border-left: 3px solid {colour}; padding: 8px 14px; "
        f"margin-bottom: 8px; background: #f8f9fa; border-radius: 4px;'>"
        f"<div style='font-weight:600; font-size:16px;'>{title}</div>"
        f"<div style='font-size:14px; color:#555; margin:4px 0;'>{summary_text}</div>"
        f"<div style='font-size:12px; color:#888;'>"
        f"{source} \u00b7 {time_str} \u00b7 "
        f"<a href='{url}' target='_blank'>Read full article \u2192</a>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

st.title("\U0001f50d News Perspective Engine")
st.caption(
    "Type a topic to get an investigative briefing: factual claims cross-referenced "
    "across sources, contradictions highlighted, and under-reported angles investigated."
)

query = st.text_input(
    "What topic are you interested in?",
    placeholder='e.g. "US-Iran negotiations", "AI regulation", "climate policy"',
)

if query:
    cache_key = f"digest_{query}"
    clusters_key = f"clusters_{query}"

    if cache_key not in st.session_state:
        progress = st.empty()

        progress.info("\U0001f4e1 Fetching articles from multiple sources\u2026")
        run_ingest([query])

        progress.info("\U0001f9e9 Clustering stories\u2026")
        all_articles = fetch_recent_by_topic(query, top_k=100)
        clusters_map = cluster_articles(all_articles)
        st.session_state[clusters_key] = clusters_map

        progress.info("\U0001f50e Extracting claims and investigating gaps\u2026")
        digests = run_summarise(
            [query], precomputed_clusters={query: clusters_map}
        )
        st.session_state[cache_key] = digests[0] if digests else None

        progress.empty()

    clusters_map: dict[str, list[dict]] = st.session_state.get(clusters_key, {})
    digest: TopicDigest | None = st.session_state.get(cache_key)

    if digest is None:
        st.warning("No articles found for this topic. Try a different query.")
    else:
        # ---- Topic-level metrics ----
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Articles", digest.article_count)
        col2.metric("Story clusters", len(digest.clusters))
        col3.metric("Sources", len(digest.sources))
        sentiment_colour = _sentiment_colour(digest.sentiment_label)
        col4.markdown(
            f"<div style='border-left: 3px solid {sentiment_colour}; padding-left: 10px;'>"
            f"<p style='margin:0; font-size:12px; color:#888;'>Overall sentiment</p>"
            f"<p style='margin:0; font-size:22px; font-weight:600;'>"
            f"{digest.sentiment_label}</p></div>",
            unsafe_allow_html=True,
        )

        if digest.shift_detected:
            direction = "more positive" if digest.shift_delta > 0 else "more negative"
            st.warning(
                f"**Sentiment shift detected** \u2014 coverage is trending {direction} "
                f"(\u0394 {digest.shift_delta:+.003f} vs. baseline)"
            )

        st.markdown("---")

        # ---- Tabs ----
        tab_investigation, tab_articles, tab_sentiment = st.tabs(
            ["Investigation", "All Articles", "Sentiment Trends"]
        )

        # -- Tab 1: Investigation (claims matrix per cluster) --
        with tab_investigation:
            if not digest.clusters:
                st.info("No story clusters to display.")

            for cluster in digest.clusters:
                with st.expander(
                    f"\U0001f4f0 {cluster.headline}  "
                    f"({cluster.article_count} articles, {len(cluster.sources)} sources)",
                    expanded=True,
                ):
                    articles_in_cluster = clusters_map.get(
                        cluster.cluster_id, []
                    )
                    _render_cluster_card(cluster, articles_in_cluster)

        # -- Tab 2: All articles flat --
        with tab_articles:
            all_articles = fetch_recent_by_topic(query, top_k=100)
            if not all_articles:
                st.info("No articles stored yet.")
            else:
                for art in all_articles:
                    _render_article_row(art)

        # -- Tab 3: Sentiment over time --
        with tab_sentiment:
            all_articles = fetch_recent_by_topic(query, top_k=100)
            fig = _build_sentiment_chart(all_articles)
            if fig.data:
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            else:
                st.caption("Not enough sentiment data to plot yet.")

            st.markdown("**Sentiment by source**")
            source_map: dict[str, list[float]] = {}
            for a in all_articles:
                s = float(a.get("sentiment_score", 0))
                if s != 0:
                    source_map.setdefault(a.get("source", "Unknown"), []).append(s)

            if source_map:
                cols = st.columns(min(len(source_map), 4))
                for idx, (src, scores) in enumerate(sorted(source_map.items())):
                    mean = statistics.mean(scores)
                    label = (
                        "POSITIVE" if mean > 0.1
                        else "NEGATIVE" if mean < -0.1
                        else "NEUTRAL"
                    )
                    colour = _sentiment_colour(label)
                    with cols[idx % len(cols)]:
                        st.markdown(
                            f"<div style='border-left:3px solid {colour}; "
                            f"padding-left:10px; margin-bottom:8px;'>"
                            f"<strong>{src}</strong><br/>"
                            f"<span style='color:{colour}; font-size:18px; "
                            f"font-weight:600;'>{mean:+.3f}</span> "
                            f"<span style='font-size:13px; color:#888;'>"
                            f"({len(scores)} articles)</span></div>",
                            unsafe_allow_html=True,
                        )
            else:
                st.caption("No per-source sentiment data available yet.")

else:
    st.markdown(
        "<div style='text-align:center; padding: 60px 0; color: #888;'>"
        "<p style='font-size: 48px; margin: 0;'>\U0001f50d</p>"
        "<p style='font-size: 18px;'>Enter a topic above to get started</p>"
        "<p style='font-size: 14px;'>The engine fetches articles from 20 reputable sources, "
        "extracts factual claims, cross-references them, and sends an AI investigator "
        "to search for what's missing from the coverage.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

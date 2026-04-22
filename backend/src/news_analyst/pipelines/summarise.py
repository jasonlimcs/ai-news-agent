"""
Summarisation pipeline  --  perspective-aware, cluster-level

For each topic:
1. Loads recent articles from Pinecone grouped by story cluster
2. Runs HuggingFace sentiment classification per article (cached)
3. Updates Pinecone metadata with sentiment results
4. Builds a structured perspective summary for each cluster via LangChain
5. Detects whether overall topic sentiment has shifted
6. Returns a TopicDigest containing ClusterDigest objects for the frontend
"""

from __future__ import annotations

import logging
import os
import statistics
from datetime import datetime, timezone
from typing import Literal

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from transformers import pipeline as hf_pipeline

from news_analyst.embeddings.embedder import embed_text
from news_analyst.store.vector_store import (
    cluster_articles,
    fetch_recent_by_topic,
    upsert_article,
)

logger = logging.getLogger(__name__)

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SHIFT_THRESHOLD = 0.15
BASELINE_MIN_ARTICLES = 5


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class SentimentResult(BaseModel):
    label: Literal["POSITIVE", "NEGATIVE"]
    score: float = Field(ge=0.0, le=1.0)


class SourcePerspective(BaseModel):
    """One source's angle on a story cluster."""
    source: str
    summary: str
    sentiment_label: str = ""
    sentiment_score: float = 0.0


class ClusterDigest(BaseModel):
    """Structured summary for a single story cluster."""
    cluster_id: str
    headline: str
    consensus: str
    perspectives: list[SourcePerspective]
    article_count: int
    sources: list[str]
    mean_sentiment_score: float = 0.0
    sentiment_label: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"] = "NEUTRAL"


class TopicDigest(BaseModel):
    """Top-level output for one topic, containing per-cluster digests."""
    topic: str
    clusters: list[ClusterDigest]
    article_count: int
    mean_sentiment_score: float
    sentiment_label: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]
    shift_detected: bool
    shift_delta: float
    sources: list[str]
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# Sentiment classifier
# ---------------------------------------------------------------------------

_sentiment_pipeline = None


def _get_sentiment_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = hf_pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL,
            truncation=True,
            max_length=512,
        )
        logger.info("Sentiment pipeline loaded: %s", SENTIMENT_MODEL)
    return _sentiment_pipeline


def classify_sentiment(text: str) -> SentimentResult:
    classifier = _get_sentiment_pipeline()
    result = classifier(text[:512])
    return SentimentResult(
        label=result[0]["label"],
        score=result[0]["score"],
    )


# ---------------------------------------------------------------------------
# LLM chains
# ---------------------------------------------------------------------------

def _get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
    )


def _build_cluster_summary_chain():
    """Chain that produces a structured JSON perspective summary per cluster."""
    llm = _get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert news analyst. You receive a set of articles "
                "from different sources that all cover the same story or event.\n\n"
                "Produce a JSON object with exactly these keys:\n"
                '  "headline": a neutral, factual headline for this story (one sentence),\n'
                '  "consensus": 2-3 sentences describing the facts ALL sources agree on,\n'
                '  "perspectives": an array of objects, one per source that offers a '
                "distinct angle. Each object has:\n"
                '      "source": the outlet name,\n'
                '      "summary": 1-2 sentences describing what this source uniquely '
                "emphasises, downplays, or adds that others do not.\n\n"
                "Rules:\n"
                "- Only include a perspective entry when a source genuinely differs "
                "from the consensus. If all sources say the same thing, return an "
                "empty perspectives array.\n"
                "- Do NOT invent information not present in the articles.\n"
                "- Return ONLY valid JSON, no markdown fences.",
            ),
            (
                "human",
                "Articles:\n{articles_text}\n\nProduce the JSON now.",
            ),
        ]
    )

    return prompt | llm | JsonOutputParser()


def _build_article_summary_chain():
    from langchain_core.output_parsers import StrOutputParser

    llm = _get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert news analyst. "
                "Given an article title and description, write a concise 2-3 sentence "
                "summary that captures the key facts. Be neutral and factual. "
                "Do not invent information not present in the input.",
            ),
            (
                "human",
                "Title: {title}\nDescription: {description}\n\nSummarise this article.",
            ),
        ]
    )

    return prompt | llm | StrOutputParser()


def _format_cluster_articles(articles: list[dict]) -> str:
    lines = []
    for i, a in enumerate(articles, 1):
        lines.append(
            f"{i}. [{a.get('source', 'Unknown')}] "
            f"{a.get('title', '')}: {a.get('description', '')}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sentiment helpers
# ---------------------------------------------------------------------------

def _ensure_sentiment(article: dict, article_chain) -> tuple[dict, float]:
    """Classify sentiment and generate AI summary if missing.

    Returns (possibly-updated article dict, signed_score).
    """
    needs_upsert = False
    updated = dict(article)

    if float(article.get("sentiment_score", 0)) != 0:
        signed_score = float(article["sentiment_score"])
    else:
        text = f"{article.get('title', '')}. {article.get('description', '')}"
        sentiment = classify_sentiment(text)
        signed_score = (
            sentiment.score if sentiment.label == "POSITIVE" else -sentiment.score
        )
        updated["sentiment_label"] = sentiment.label
        updated["sentiment_score"] = signed_score
        needs_upsert = True

    if not article.get("ai_summary"):
        try:
            ai_summary = article_chain.invoke({
                "title": article.get("title", ""),
                "description": article.get("description", ""),
            })
            updated["ai_summary"] = ai_summary
            needs_upsert = True
        except Exception:
            logger.warning(
                "Failed to generate AI summary for: %s",
                article.get("title", "")[:60],
                exc_info=True,
            )

    if needs_upsert:
        vector = embed_text(
            f"{article.get('title', '')}. {article.get('description', '')}"
        )
        upsert_article(
            article_id=article.get("article_id", ""),
            vector=vector,
            metadata=updated,
        )

    return updated, signed_score


def _detect_shift(
    current_scores: list[float],
    stored_articles: list[dict],
) -> tuple[bool, float]:
    """Compare current mean sentiment against historical baseline."""
    baseline_scores = [
        float(a["sentiment_score"])
        for a in stored_articles
        if float(a.get("sentiment_score", 0.0)) != 0.0
    ]

    if len(baseline_scores) < BASELINE_MIN_ARTICLES or not current_scores:
        logger.debug("Not enough data to detect shift")
        return False, 0.0

    baseline_mean = statistics.mean(baseline_scores)
    current_mean = statistics.mean(current_scores)
    delta = round(current_mean - baseline_mean, 4)

    shift_detected = abs(delta) >= SHIFT_THRESHOLD
    if shift_detected:
        direction = "positive" if delta > 0 else "negative"
        logger.info("Shift detected: %s by %.4f points", direction, abs(delta))

    return shift_detected, delta


def _score_to_label(score: float) -> Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]:
    if score > 0.1:
        return "POSITIVE"
    if score < -0.1:
        return "NEGATIVE"
    return "NEUTRAL"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_summarise(
    topics: list[str],
    precomputed_clusters: dict[str, dict[str, list[dict]]] | None = None,
) -> list[TopicDigest]:
    """Run the perspective-aware summarisation pipeline.

    Args:
        topics: List of topic strings to summarise.
        precomputed_clusters: Optional mapping of
            ``{topic: {cluster_id: [articles]}}``.  When provided the
            pipeline skips fetching / clustering for that topic and uses
            the given clusters directly.  This lets callers (e.g. the
            dashboard) share a single clustering pass.
    """
    cluster_chain = _build_cluster_summary_chain()
    article_chain = _build_article_summary_chain()
    digests: list[TopicDigest] = []

    for topic in topics:
        logger.info("--- Summarising topic: '%s' ---", topic)

        if precomputed_clusters and topic in precomputed_clusters:
            clusters = precomputed_clusters[topic]
        else:
            all_articles = fetch_recent_by_topic(topic, top_k=100)
            if not all_articles:
                logger.warning("No articles found for topic '%s'", topic)
                continue
            clusters = cluster_articles(all_articles)

        if not clusters:
            logger.warning("No articles found for topic '%s'", topic)
            continue

        all_scores: list[float] = []
        all_sources: set[str] = set()
        cluster_digests: list[ClusterDigest] = []

        for cluster_id, articles in clusters.items():
            cluster_scores: list[float] = []
            source_scores: dict[str, list[float]] = {}

            for article in articles:
                source = article.get("source", "Unknown")
                all_sources.add(source)

                updated, score = _ensure_sentiment(article, article_chain)
                cluster_scores.append(score)
                all_scores.append(score)
                source_scores.setdefault(source, []).append(score)

            # Build perspective summary via LLM
            articles_text = _format_cluster_articles(articles)
            try:
                parsed = cluster_chain.invoke({"articles_text": articles_text})
            except Exception:
                logger.warning(
                    "LLM cluster summary failed for cluster %s, using fallback",
                    cluster_id,
                    exc_info=True,
                )
                parsed = {
                    "headline": articles[0].get("title", "Unknown story"),
                    "consensus": articles[0].get("description", ""),
                    "perspectives": [],
                }

            # Merge per-source sentiment into perspectives
            perspectives: list[SourcePerspective] = []
            for p in parsed.get("perspectives", []):
                src = p.get("source", "")
                src_scores = source_scores.get(src, [])
                src_mean = statistics.mean(src_scores) if src_scores else 0.0
                perspectives.append(
                    SourcePerspective(
                        source=src,
                        summary=p.get("summary", ""),
                        sentiment_label=_score_to_label(src_mean),
                        sentiment_score=round(src_mean, 4),
                    )
                )

            cluster_mean = (
                round(statistics.mean(cluster_scores), 4) if cluster_scores else 0.0
            )

            cluster_digests.append(
                ClusterDigest(
                    cluster_id=cluster_id,
                    headline=parsed.get("headline", ""),
                    consensus=parsed.get("consensus", ""),
                    perspectives=perspectives,
                    article_count=len(articles),
                    sources=sorted({a.get("source", "Unknown") for a in articles}),
                    mean_sentiment_score=cluster_mean,
                    sentiment_label=_score_to_label(cluster_mean),
                )
            )

        if not all_scores:
            logger.warning("No sentiment scores for topic '%s'", topic)
            continue

        stored_articles = fetch_recent_by_topic(topic)
        shift_detected, shift_delta = _detect_shift(all_scores, stored_articles)

        topic_mean = round(statistics.mean(all_scores), 4)

        digests.append(
            TopicDigest(
                topic=topic,
                clusters=cluster_digests,
                article_count=sum(c.article_count for c in cluster_digests),
                mean_sentiment_score=topic_mean,
                sentiment_label=_score_to_label(topic_mean),
                shift_detected=shift_detected,
                shift_delta=shift_delta,
                sources=sorted(all_sources),
            )
        )

    return digests

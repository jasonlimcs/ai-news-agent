"""
Summarisation pipeline -- investigative, claim-level analysis

For each topic:
1. Loads recent articles from Pinecone and clusters them by story
2. Runs HuggingFace sentiment classification per article (cached)
3. Extracts factual claims per cluster, tracking which sources report each
4. Runs the Coverage Scout agent to investigate under-reported claims
5. Detects topic-level sentiment shift
6. Returns a TopicDigest with rich ClusterDigest objects for the frontend
"""

from __future__ import annotations

import logging
import os
import statistics
from datetime import datetime, timezone
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from transformers import pipeline as hf_pipeline

from news_analyst.agent.analyst import extract_claims, run_coverage_scout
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


class FactualClaim(BaseModel):
    """A single factual statement with source attribution."""
    claim: str
    sources: list[str]
    is_contested: bool = False


class ClaimContradiction(BaseModel):
    """Two sources making conflicting claims."""
    claim_a: str
    source_a: str
    claim_b: str
    source_b: str
    explanation: str


class ScoutFinding(BaseModel):
    """Result of the Coverage Scout investigating an under-reported claim."""
    gap_description: str
    search_query: str
    articles_found: int = 0
    corroborated: bool | None = None
    summary: str = ""


class ClusterDigest(BaseModel):
    """Structured investigative summary for a single story cluster."""
    cluster_id: str
    headline: str
    key_facts: str
    claims: list[FactualClaim] = []
    contradictions: list[ClaimContradiction] = []
    scout_findings: list[ScoutFinding] = []
    perspectives: list[SourcePerspective] = []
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
# LLM chains (article-level summary only; cluster analysis moved to analyst)
# ---------------------------------------------------------------------------

def _get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
    )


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
    """Run the investigative analysis pipeline.

    For each topic:
      - Fetches articles and clusters them by story
      - Classifies sentiment per article
      - Extracts factual claims per cluster (which sources report what)
      - Runs the Coverage Scout to investigate under-reported claims
      - Detects topic-level sentiment shift
    """
    article_chain = _build_article_summary_chain()
    digests: list[TopicDigest] = []

    for topic in topics:
        logger.info("--- Analysing topic: '%s' ---", topic)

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

            # --- Claim extraction ---
            logger.info("Extracting claims for cluster %s (%d articles)", cluster_id, len(articles))
            claim_result = extract_claims(articles)

            claims = [
                FactualClaim(
                    claim=c.get("claim", ""),
                    sources=c.get("sources", []),
                    is_contested=c.get("is_contested", False),
                )
                for c in claim_result.get("claims", [])
            ]

            contradictions = [
                ClaimContradiction(
                    claim_a=ct.get("claim_a", ""),
                    source_a=ct.get("source_a", ""),
                    claim_b=ct.get("claim_b", ""),
                    source_b=ct.get("source_b", ""),
                    explanation=ct.get("explanation", ""),
                )
                for ct in claim_result.get("contradictions", [])
            ]

            headline = claim_result.get("headline", "") or articles[0].get("title", "")
            key_facts = claim_result.get("key_facts", "")

            # --- Coverage Scout ---
            raw_claims = claim_result.get("claims", [])
            logger.info("Running coverage scout for cluster %s", cluster_id)
            scout_raw = run_coverage_scout(raw_claims)

            scout_findings = [
                ScoutFinding(
                    gap_description=sf.get("gap_description", ""),
                    search_query=sf.get("search_query", ""),
                    articles_found=sf.get("articles_found", 0),
                    corroborated=sf.get("corroborated"),
                    summary=sf.get("summary", ""),
                )
                for sf in scout_raw
            ]

            # Build per-source perspective from sentiment scores
            perspectives: list[SourcePerspective] = []
            for src, scores in sorted(source_scores.items()):
                src_mean = statistics.mean(scores) if scores else 0.0
                perspectives.append(
                    SourcePerspective(
                        source=src,
                        summary="",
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
                    headline=headline,
                    key_facts=key_facts,
                    claims=claims,
                    contradictions=contradictions,
                    scout_findings=scout_findings,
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

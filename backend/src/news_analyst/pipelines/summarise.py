"""
Summarisation pipeline

For each topic:
1. Loads recent articles from Pinecone
2. Runs HuggigFace sentiment classification on each article
3. Updates Pinecone metadata with sentiment results
4. Builds a multisource summary digest via LangChain chain
5. Detects whether sentiment has shifted
6. Returns a Digest object for the frontend

"""
 
from __future__ import annotations
 
import logging
import os
import statistics
from datetime import datetime, timezone
from typing import Literal
 
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from transformers import pipeline as hf_pipeline
 
from news_analyst.store.vector_store import fetch_recent_by_topic, upsert_article
from news_analyst.embeddings.embedder import embed_text
 
logger = logging.getLogger(__name__)
 
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SHIFT_THRESHOLD = 0.15
BASELINE_MIN_ARTICLES = 5

class SentimentResult(BaseModel):
    label: Literal["POSITIVE", "NEGATIVE"]
    score: float = Field(ge=0.0, le=1.0)

class Digest(BaseModel):
    """The final output for one topic"""
    topic: str
    summary: str
    article_count: int
    mean_sentiment_score: float
    sentiment_label: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]
    shift_detected: bool
    shift_delta: float
    sources: list[str]
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# Sentiment classifier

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


# Summarisation chain

def _build_summary_chain():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are an expert news analyst. "
                    "You are given a set of recent news article titles and descriptions on a specific topic. "
                    "Write a concise, neutral 3-5 sentence digest that: \n"
                    "- Synthesizes the key developments across all sources\n"
                    "- Notes where sources agree or present different angles\n"
                    "- Avoids opinion - report facts and perspectives only\n"
                    "Do not invent information not present in the articles."
                )
            ),
            (
                "human",
                (
                    "Topic: {topic}\n"
                    "Articles:\n{articles_text}\n\n"
                    "Write the digest now."
                )
            )
        ]
    )

    return prompt | llm | StrOutputParser()

def _build_article_summary_chain():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
    )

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


def _format_articles_for_prompt(articles: list[dict]) -> str:
    lines = []
    for i, a in enumerate(articles, 1):
        lines.append(
            f"{i}. [{a.get('source', 'Unknown')}] {a.get('title', '')}: {a.get('description', '')}"
        )
    return "\n".join(lines)


def _detect_shift(
    current_scores: list[float],
    stored_articles: list[dict],
) -> tuple(bool, float):
    """Compare today's mean sentiment against historical mean sentiment for a topic.

    Returns:
        (shift_detected, delta) where delta > 0 means positive,
        delta < 0 means negative

    """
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
        logger.info("Shift detected: %s by %.4f points for topic '%s'", direction, abs(delta), topic)
    
    return shift_detected, delta


def run_summarise(topics: list[str]) -> list[Digest]:
    """
    Runs a summarisation pipiline for one or more topics

    For each topic:
        - Fetches recent articles from Pinecone
        - Classifies sentiment of each article and updates Pinecone metadata
        - Generates a multisource summary digest
        - Detects whether sentiment has shifted
    
    """
    chain = _build_summary_chain()
    article_chain = _build_article_summary_chain()
    digests: list[Digest] = []

    for topic in topics:
        logger.info("--- Summarising topic: '%s' ---", topic)

        stored_articles = fetch_recent_by_topic(topic)
        if not stored_articles:
            logger.warning("No articles found for topic '%s'", topic)
            continue

        current_scores: list[float] = []
        sources: set[str] = set()
        
        for article in stored_articles:
            sources.add(article.get("source", "Unknown"))
            needs_upsert = False
            updated = dict(article)

            if float(article.get("sentiment_score", 0)) != 0:
                current_scores.append(float(article["sentiment_score"]))
            else:
                text = f"{article.get('title', '')}. {article.get('description', '')}"
                sentiment = classify_sentiment(text)
                signed_score = (
                    sentiment.score if sentiment.label == "POSITIVE" else -sentiment.score
                )
                current_scores.append(signed_score)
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
                    logger.debug("Generated AI summary for: %s", article.get("title", "")[:60])
                except Exception:
                    logger.warning("Failed to generate AI summary for: %s", article.get("title", "")[:60], exc_info=True)

            if needs_upsert:
                vector = embed_text(
                    f"{article.get('title', '')}. {article.get('description', '')}"
                )
                upsert_article(
                    article_id=article.get("article_id", ""),
                    vector=vector,
                    metadata=updated,
                )


        if not current_scores:
            logger.warning("No sentiment scores for topic '%s'", topic)
            continue

        articles_text = _format_articles_for_prompt(stored_articles)
        summary = chain.invoke({"topic": topic, "articles_text": articles_text})

        shift_detected, shift_delta = _detect_shift(current_scores, stored_articles)
        
        mean_score = round(statistics.mean(current_scores), 4)
        if mean_score > 0.1:
            agg_label = "POSITIVE"
        elif mean_score < -0.1:
            agg_label = "NEGATIVE"
        else:
            agg_label = "NEUTRAL"

        digest = Digest(
            topic=topic,
            summary=summary,
            article_count=len(stored_articles),
            mean_sentiment_score=mean_score,
            sentiment_label=agg_label,
            shift_detected=shift_detected,
            shift_delta=shift_delta,
            sources=sorted(sources),
        )
        digests.append(digest)

    return digests

"""
Pinecone vector store client.

"""


from __future__ import annotations
 
import logging
import os
from functools import lru_cache
from collections import defaultdict
from datetime import datetime, timezone
 
from pinecone import Pinecone, ServerlessSpec
from tenacity import retry, stop_after_attempt, wait_exponential
 
from news_analyst.embeddings.embedder import EMBEDDING_DIM

logger = logging.getLogger(__name__)
 
INDEX_NAME = "news-analyst"
DEDUP_THRESHOLD = 0.92

@lru_cache(maxsize=1)
def _get_index():
    """Initialize the Pinecone client and return the index."""
    api_key = os.environ["PINECONE_API_KEY"]
    pc = Pinecone(api_key=api_key)

    existing = [idx.name for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        logger.info("Creating Pinecone index: %s", INDEX_NAME)
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        logger.info("Pinecone index created: %s", INDEX_NAME)
    else:
        logger.info("Pinecone index already exists: %s", INDEX_NAME)

    return pc.Index(INDEX_NAME)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def is_duplicate(vector: list[float], topic: str) -> bool:
    """
    Check if an article embedding is too similar to one already stored.

    Queries Pinecone for the top-1 nearest neighbour filtered by topic.
    If the cosine similarity exceeds DEDUP_ThRESHOLD, the article is a duplicate.

    Args:
        vector: The article's embedding vector
        topic: The topic string used as a metadata filter

    Returns:
        True if near duplicate exists, False otherwise
    """
    index = _get_index()
    results = index.query(
        vector=vector,
        top_k=1,
        filter={"topic": {"$eq": topic}},
        include_metadata=False
    )
    matches=results.get("matches", [])
    if not matches:
        return False
    
    score: float = matches[0]["score"]
    logger.debug("Dedup similarity score: %.4f (threshold: %.2f)", score, DEDUP_THRESHOLD)
    return score > DEDUP_THRESHOLD

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def upsert_article(
    article_id: str,
    vector: list[float],
    metadata: dict
):
    """
    Upserts a single article embedding and its metadata to Pinecone.

    article_id: A unique identifier for the article (e.g. URL hash).
    vector:     The article's embedding vector.
    metadata:   A dict of scalar values (strings, ints, floats, bools).
                Must include at least: topic, title, url, published_at,
                sentiment_label, sentiment_score.
    """
    index = _get_index()
    index.upsert(vectors=[{"id": article_id, "values": vector, "metadata": metadata}])
    logger.debug("Upserted article: %s", article_id)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def fetch_recent_by_topic(topic: str, top_k:int = 50) -> list[dict]:
    """
    Retrieve the most recently stored articles for a given topic.

    Args:
        topic: The topic string to filter by
        top_k: Maximum number of results to return
    
    """
    index = _get_index()
    dummy_vector = [1e-7] * EMBEDDING_DIM
    results = index.query(
        vector=dummy_vector,
        top_k=top_k,
        filter={"topic": {"$eq": topic}},
        include_metadata=True
    )
    matches = results.get("matches", [])
    return [{"article_id": m["id"], **m["metadata"]} for m in matches]



def fetch_articles_by_date(topic: str, top_k: int = 100) -> dict[str, list[dict]]:
    """
    Returns articles for a topic grouped by date string (e.g. '2026-04-13').
    Sorted newest-first within each group.
    """
    articles = fetch_recent_by_topic(topic, top_k=top_k)
    
    grouped: dict[str, list[dict]] = defaultdict(list)
    for article in articles:
        published_at = article.get("published_at", "")
        try:
            date_key = datetime.fromisoformat(
                published_at.replace("Z", "+00:00")
            ).date().isoformat()
        except (ValueError, AttributeError):
            date_key = "Unknown date"
        grouped[date_key].append(article)

    for date_key in grouped:
        grouped[date_key].sort(key=lambda a: a.get("published_at", ""), reverse=True)
    
    return dict(sorted(grouped.items(), reverse=True))
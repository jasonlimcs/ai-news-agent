"""
Pinecone vector store client.

Stores article embeddings and supports story-level clustering:
articles about the same event are grouped by cluster_id rather
than being discarded as duplicates.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec
from tenacity import retry, stop_after_attempt, wait_exponential

from news_analyst.embeddings.embedder import EMBEDDING_DIM

logger = logging.getLogger(__name__)

INDEX_NAME = "news-analyst"
CLUSTER_THRESHOLD = float(os.environ.get("CLUSTER_THRESHOLD", "0.80"))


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
def find_cluster(vector: list[float], topic: str) -> str | None:
    """Return the cluster_id of the nearest stored article if it exceeds
    CLUSTER_THRESHOLD, otherwise return None (caller should create a new
    cluster)."""
    index = _get_index()
    results = index.query(
        vector=vector,
        top_k=1,
        filter={"topic": {"$eq": topic}},
        include_metadata=True,
    )
    matches = results.get("matches", [])
    if not matches:
        return None

    score: float = matches[0]["score"]
    cluster_id = matches[0].get("metadata", {}).get("cluster_id")
    logger.debug(
        "Cluster similarity score: %.4f (threshold: %.2f)", score, CLUSTER_THRESHOLD
    )
    if score >= CLUSTER_THRESHOLD and cluster_id:
        return cluster_id
    return None


def new_cluster_id() -> str:
    return uuid.uuid4().hex[:16]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def upsert_article(
    article_id: str,
    vector: list[float],
    metadata: dict,
):
    """Upsert a single article embedding and its metadata to Pinecone.

    metadata must include at least: topic, title, url, published_at,
    cluster_id, sentiment_label, sentiment_score.
    """
    index = _get_index()
    index.upsert(vectors=[{"id": article_id, "values": vector, "metadata": metadata}])
    logger.debug("Upserted article: %s (cluster %s)", article_id, metadata.get("cluster_id"))


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def fetch_recent_by_topic(topic: str, top_k: int = 50) -> list[dict]:
    """Retrieve the most recently stored articles for a given topic."""
    index = _get_index()
    dummy_vector = [1e-7] * EMBEDDING_DIM
    results = index.query(
        vector=dummy_vector,
        top_k=top_k,
        filter={"topic": {"$eq": topic}},
        include_metadata=True,
    )
    matches = results.get("matches", [])
    return [{"article_id": m["id"], **m["metadata"]} for m in matches]


def fetch_clusters_by_topic(topic: str, top_k: int = 100) -> dict[str, list[dict]]:
    """Return articles for a topic grouped by cluster_id.

    Each value list is sorted newest-first.  The outer dict is sorted so
    clusters with the most recent article come first.
    """
    articles = fetch_recent_by_topic(topic, top_k=top_k)

    clusters: dict[str, list[dict]] = defaultdict(list)
    for article in articles:
        cid = article.get("cluster_id", "unclustered")
        clusters[cid].append(article)

    for cid in clusters:
        clusters[cid].sort(
            key=lambda a: a.get("published_at", ""), reverse=True
        )

    def _newest(arts: list[dict]) -> str:
        return max((a.get("published_at", "") for a in arts), default="")

    return dict(
        sorted(clusters.items(), key=lambda kv: _newest(kv[1]), reverse=True)
    )


def fetch_articles_by_date(topic: str, top_k: int = 100) -> dict[str, list[dict]]:
    """Return articles for a topic grouped by date string (e.g. '2026-04-13').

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
        grouped[date_key].sort(
            key=lambda a: a.get("published_at", ""), reverse=True
        )

    return dict(sorted(grouped.items(), reverse=True))
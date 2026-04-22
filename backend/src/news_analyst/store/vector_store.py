"""
Pinecone vector store client.

Stores article embeddings.  Clustering is performed at query time via
``cluster_articles()`` using agglomerative clustering over the full set
of article embeddings -- this avoids the order-dependent drift of greedy
ingest-time clustering.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from pinecone import Pinecone, ServerlessSpec
from scipy.cluster.hierarchy import fcluster, linkage
from tenacity import retry, stop_after_attempt, wait_exponential

from news_analyst.embeddings.embedder import EMBEDDING_DIM

logger = logging.getLogger(__name__)

INDEX_NAME = "news-analyst"
CLUSTER_THRESHOLD = float(os.environ.get("CLUSTER_THRESHOLD", "0.88"))


# ---------------------------------------------------------------------------
# Pinecone helpers
# ---------------------------------------------------------------------------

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
def upsert_article(
    article_id: str,
    vector: list[float],
    metadata: dict,
):
    """Upsert a single article embedding and its metadata to Pinecone."""
    index = _get_index()
    index.upsert(vectors=[{"id": article_id, "values": vector, "metadata": metadata}])
    logger.debug("Upserted article: %s", article_id)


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


# ---------------------------------------------------------------------------
# Batch clustering
# ---------------------------------------------------------------------------

def cluster_articles(articles: list[dict]) -> dict[str, list[dict]]:
    """Group articles into story clusters using agglomerative clustering.

    Computes embeddings for every article, builds a cosine-distance
    linkage matrix, and cuts the dendrogram at ``1 - CLUSTER_THRESHOLD``
    so only articles with pairwise cosine similarity >= CLUSTER_THRESHOLD
    share a cluster.

    Returns a dict mapping generated cluster_id -> list of articles,
    sorted so the cluster with the newest article comes first.
    """
    from news_analyst.embeddings.embedder import embed_batch

    if not articles:
        return {}

    if len(articles) == 1:
        cid = uuid.uuid4().hex[:16]
        return {cid: articles}

    texts = [
        f"{a.get('title', '')}. {a.get('description', '')}" for a in articles
    ]
    vectors = np.array(embed_batch(texts))

    # Normalise so dot product == cosine similarity
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms

    # scipy needs a condensed distance matrix; cosine distance = 1 - similarity
    distance_threshold = 1.0 - CLUSTER_THRESHOLD

    Z = linkage(vectors, method="average", metric="cosine")
    labels = fcluster(Z, t=distance_threshold, criterion="distance")

    groups: dict[int, list[dict]] = defaultdict(list)
    for label, article in zip(labels, articles):
        groups[int(label)].append(article)

    # Assign stable UUIDs and sort newest-cluster-first
    result: dict[str, list[dict]] = {}
    for _, group in sorted(
        groups.items(),
        key=lambda kv: max(
            (a.get("published_at", "") for a in kv[1]), default=""
        ),
        reverse=True,
    ):
        group.sort(key=lambda a: a.get("published_at", ""), reverse=True)
        cid = uuid.uuid4().hex[:16]
        result[cid] = group

    logger.info(
        "Clustered %d articles into %d story clusters (threshold=%.2f)",
        len(articles),
        len(result),
        CLUSTER_THRESHOLD,
    )
    return result


# ---------------------------------------------------------------------------
# Convenience grouping helpers
# ---------------------------------------------------------------------------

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
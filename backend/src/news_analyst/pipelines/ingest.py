"""
Ingest pipeline

Full article ingestion flow for one or more topics:
    fetch -> embed -> cluster -> store

Every article is stored; semantically similar articles are assigned
the same cluster_id so they can later be presented as a single story
with multiple source perspectives.
"""

from __future__ import annotations

import argparse
import logging

from news_analyst.agent.fetcher import Article, fetch_articles
from news_analyst.embeddings.embedder import embed_text
from news_analyst.pipelines.summarise import run_summarise
from news_analyst.store.vector_store import find_cluster, new_cluster_id, upsert_article

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _ingest_article(article: Article) -> str:
    """Process a single article through embed -> cluster -> store.

    Returns:
        "new_cluster" -> article started a new story cluster
        "joined_cluster" -> article was added to an existing cluster
        "error" -> error occurred during processing
    """
    try:
        vector = embed_text(article.embeddable_text)

        cluster_id = find_cluster(vector, article.topic)
        if cluster_id:
            outcome = "joined_cluster"
            logger.info(
                "Joined cluster %s: %s", cluster_id, article.title[:60]
            )
        else:
            cluster_id = new_cluster_id()
            outcome = "new_cluster"
            logger.info(
                "New cluster %s: %s", cluster_id, article.title[:60]
            )

        upsert_article(
            article_id=article.article_id,
            vector=vector,
            metadata={
                "topic": article.topic,
                "title": article.title,
                "description": article.description,
                "url": article.url,
                "source": article.source,
                "published_at": article.published_at,
                "cluster_id": cluster_id,
                "sentiment_label": "",
                "sentiment_score": 0.0,
            },
        )
        return outcome

    except Exception as e:
        logger.error("Error processing article '%s': %s", article.title[:60], e)
        return "error"


def run_ingest(topics: list[str]) -> dict[str, dict[str, int]]:
    """Run the full ingest pipeline for a list of topics.

    Returns a dict mapping each topic to its result counts, e.g.
    {"AI regulation": {"new_cluster": 4, "joined_cluster": 8, "error": 0}}
    """
    summary: dict[str, dict[str, int]] = {}

    for topic in topics:
        logger.info("--- Ingesting topic: '%s' ---", topic)
        articles = fetch_articles(topic)

        counts = {"new_cluster": 0, "joined_cluster": 0, "error": 0}
        for article in articles:
            outcome = _ingest_article(article)
            counts[outcome] += 1

        summary[topic] = counts
        logger.info(
            "Topic '%s' complete - new clusters: %d, joined: %d, errors: %d",
            topic,
            counts["new_cluster"],
            counts["joined_cluster"],
            counts["error"],
        )

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run the news ingest pipeline.")
    parser.add_argument(
        "--topics",
        nargs="+",
        required=True,
        help='One or more topics to ingest, e.g. --topics "AI regulation" "climate policy"',
    )
    args = parser.parse_args()

    summary = run_ingest(args.topics)

    print("\nIngest summary:")
    for topic, counts in summary.items():
        print(
            f"  {topic}: "
            f"{counts['new_cluster']} new clusters, "
            f"{counts['joined_cluster']} joined existing clusters, "
            f"{counts['error']} errors"
        )

    print("\nRunning sentiment classification and digest generation...")
    digests = run_summarise(args.topics)
    for d in digests:
        print(f"  {d.topic}: {len(d.clusters)} story clusters")


if __name__ == "__main__":
    main()
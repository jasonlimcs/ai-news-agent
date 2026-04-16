"""
Runs the full ingest and summarisation pipeline on a configurable interval
"""
from __future__ import annotations
 
import logging
import os
import signal
import sys
 
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from dotenv import load_dotenv
 
from news_analyst.pipelines.ingest import run_ingest
from news_analyst.pipelines.summarise import run_summarise

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_TOPICS = ["Iran", "Artificial Intelligence"]

INTERVAL_HOURS = int(os.environ.get("PIPELINE_INTERVAL_HOURS", 4))

def _parse_topics() -> list[str]:
    raw_topics = os.environ.get("TOPICS", "")
    if raw_topics:
        return [t.strip() for t in raw_topics.split(",")]

    return DEFAULT_TOPICS

def run_pipeline() -> None:
    topics = _parse_topics()
    logger.info("Running pipeline for topics: %s", ", ".join(topics))

    try:
        ingest_summary = run_ingest(topics)
        for topic, counts in ingest_summary.items():
            logger.info(
                "Ingest - %s: %d new clusters, %d joined, %d errors",
                topic,
                counts["new_cluster"],
                counts["joined_cluster"],
                counts["error"],
            )

        digests = run_summarise(topics)
        for digest in digests:
            logger.info(
                "Digest - %s | %d story clusters, sentiment: %s (%.3f)",
                digest.topic,
                len(digest.clusters),
                digest.sentiment_label,
                digest.mean_sentiment_score,
            )
    except Exception as e:
        logger.exception("Error running pipeline: %s", e)

    logger.info("Pipeline completed successfully")

def main() -> None:
    scheduler = BlockingScheduler(timezone="UTC")

    scheduler.add_job(
        func=run_pipeline,
        trigger=IntervalTrigger(hours=INTERVAL_HOURS),
        id="news_pipeline",
        name="News Ingest + Summarisation Pipeline",
        replace_existing=True,
        max_instances=1,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        func=run_pipeline,
        id="news_pipeline_startup",
        name="Startup Run",
        replace_existing=True,
    )

    def _shutdown(signum, frame) -> None:
        logger.info("Shutting down scheduler...")
        scheduler.shutdown(wait=False)
        sys.exit(0)


    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(
        "Scheduler started. Pipeline will run every %d hours. Topics: %s", INTERVAL_HOURS, _parse_topics()
    )
    scheduler.start()

if __name__ == "__main__":
    main()
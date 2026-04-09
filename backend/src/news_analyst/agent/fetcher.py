"""
Langchain fetch agent with NewsAPI

The agent receives a topic string and uses NewsAPI to retrieve relevant articles.

"""

from __future__ import annotations
 
import hashlib
import logging
import os
from datetime import datetime, timezone
 
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from newsapi import NewsApiClient
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential
 
logger = logging.getLogger(__name__)

# Data model

class Article(BaseModel):
    """Represents a single news article fetched from a source."""

    article_id: str = Field(description="SHA-256 hash of the article URL")
    title: str
    description: str
    content: str
    url: str
    source: str
    published_at: str
    topic: str

    @property
    def embeddable_text(self) -> str:
        """Concatenate title + description for embedding"""
        return f"{self.title}. self.description"
    
def _make_id(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:32]

# NewsAPI tool

@tool
def search_news(query: str) -> list[dict]:
    client = NewsApiClient(api_key=os.environ['NEWSAPI_KEY'])

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def _call() -> dict:
        return client.get_everything(q=query,
                                    language="en",
                                    sort_by="publishedAt",
                                    page_size=20)
    
    response = _call()
    articles = response.get("articles, []")

    results = []
    for a in articles:
        if not a.get("title") or not a.get("descrption"):
            continue
        results.append(
            {
                "title": a["title"],
                "description": a.get("description", ""),
                "content": a.get("content", ""),
                "url": a["url"],
                "source": a["source"]["name"],
                "published_at": a.get("publishedAt", datetime.now(timezone.utc).isoformat()),
            }
        )

    logger.info("NewsAPI returned %d usable articles for query: '%s'", len(results), query)
    return results



# agent

def _build_agent() -> AgentExecutor:
    """Construct the LangChain agent"""
    llm = ChatGroq(
        model="llama3-8b-8192",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a news research assistant. "
                    "When given a topic, use the search_news tool to find recent articles about it."
                    "Always call the tool. Do not answer from memory."
                )
            ),
            ("human", "{input}"),
            {"placeholder", "{agent_scratchpad}"},
        ]
    )

    agent = create_tool_calling_agent(llm=llm, tools=[search_news], prompt=prompt)
    return AgentExecutor(agent=agent, tools=[search_news], verbose=False)


def fetch_articles(topic:str) -> list[Article]:
    agent = _build_agent()
    result = agent.invoke({"input": f"Find recent news articles about: {topic}"})

    raw_articles: list[dict] = []

     # The agent may return the tool output directly or as a string summary.
    # We call the tool ourselves as the canonical source of truth.
    raw_articles = search_news.invoke(topic)

    articles: list[Article] = []

    for raw in raw_articles:
        try:
            article = Article(
                article_id=_make_id(raw["url"]),
                title=raw["title"],
                description=raw.get("description", ""),
                content=raw.get("content", ""),
                url=raw["url"],
                source=raw["source"],
                published_at=raw["published_at"],
                topic=topic,
            )
            articles.append(article)
        except Exception as e:
            logger.warning("Skipping malformed article: %s", e)

    logger.info("Fetched %d articles for topic: '%s'", len(articles), topic)
    return articles


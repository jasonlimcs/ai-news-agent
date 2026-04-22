"""
Investigative analyst agents.

Two components:
  1. Claim Extractor  -- LLM chain that reads articles in a story cluster
     and produces a structured breakdown of factual claims, tracking which
     sources report each claim and flagging contradictions.
  2. Coverage Scout   -- tool-using agent that takes the extracted claims,
     identifies under-reported angles (claims sourced from only one outlet),
     and autonomously searches for additional coverage.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from news_analyst.agent.fetcher import search_news

logger = logging.getLogger(__name__)


def _get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
    )


# ---------------------------------------------------------------------------
# Claim Extraction (LLM chain, no tools)
# ---------------------------------------------------------------------------

def _format_articles(articles: list[dict]) -> str:
    lines = []
    for i, a in enumerate(articles, 1):
        lines.append(
            f"{i}. [{a.get('source', 'Unknown')}] "
            f"{a.get('title', '')}: {a.get('description', '')}"
        )
    return "\n".join(lines)


_CLAIM_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an investigative news analyst. You receive a set of "
            "articles from different sources covering the same story.\n\n"
            "Your job is to extract every distinct factual claim and track "
            "which sources report each one.\n\n"
            "Produce a JSON object with exactly these keys:\n\n"
            '  "key_facts": 2-3 sentences summarising the facts that ALL '
            "sources agree on.\n\n"
            '  "claims": an array of objects, each with:\n'
            '      "claim": a single factual statement (one sentence),\n'
            '      "sources": array of outlet names that report this claim,\n'
            '      "is_contested": true if any source disputes or '
            "contradicts this claim, false otherwise.\n\n"
            '  "contradictions": an array of objects (may be empty), each with:\n'
            '      "claim_a": what one source says,\n'
            '      "source_a": the outlet name,\n'
            '      "claim_b": what another source says that contradicts it,\n'
            '      "source_b": the outlet name,\n'
            '      "explanation": one sentence explaining the disagreement.\n\n'
            "Rules:\n"
            "- Extract 5-15 claims per cluster. Focus on substantive facts, "
            "not meta-commentary.\n"
            "- A claim should be a single, verifiable statement.\n"
            "- If only one source reports a claim, still include it -- these "
            "are the most interesting findings.\n"
            "- Do NOT invent information not present in the articles.\n"
            "- Return ONLY valid JSON, no markdown fences.",
        ),
        (
            "human",
            "Articles:\n{articles_text}\n\nExtract claims now.",
        ),
    ]
)


def extract_claims(articles: list[dict]) -> dict[str, Any]:
    """Extract factual claims from a set of articles covering the same story.

    Returns a dict with keys: key_facts, claims, contradictions.
    """
    llm = _get_llm()
    chain = _CLAIM_EXTRACTION_PROMPT | llm | JsonOutputParser()

    articles_text = _format_articles(articles)

    try:
        result = chain.invoke({"articles_text": articles_text})
    except Exception:
        logger.warning("Claim extraction failed, using fallback", exc_info=True)
        result = {
            "key_facts": articles[0].get("description", "") if articles else "",
            "claims": [],
            "contradictions": [],
        }

    result.setdefault("key_facts", "")
    result.setdefault("claims", [])
    result.setdefault("contradictions", [])
    return result


# ---------------------------------------------------------------------------
# Coverage Scout (tool-using agent)
# ---------------------------------------------------------------------------

def _build_scout_agent() -> AgentExecutor:
    llm = _get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an investigative journalist. You have been given a "
                "set of factual claims about a news story. Some claims are "
                "reported by only a single source -- these are the most "
                "interesting gaps in coverage.\n\n"
                "Your job:\n"
                "1. Identify the 1-3 most newsworthy claims that are reported "
                "by only one source.\n"
                "2. For each, use the search_news tool to search for "
                "additional reporting.\n"
                "3. After searching, report your findings.\n\n"
                "When you are done searching, respond with ONLY a JSON array "
                "(no markdown fences) where each element has:\n"
                '  "gap_description": what was under-reported (one sentence),\n'
                '  "search_query": the query you used,\n'
                '  "articles_found": number of relevant articles found,\n'
                '  "corroborated": true if other sources confirm the claim, '
                "false if they contradict it, null if no additional coverage "
                "was found,\n"
                '  "summary": 1-2 sentences describing what you found.\n\n'
                "If there are no single-source claims worth investigating, "
                "return an empty array: []",
            ),
            (
                "human",
                "Here are the claims extracted from a story cluster. "
                "Claims marked with [EXCLUSIVE] are reported by only one source "
                "and are candidates for further investigation.\n\n"
                "{claims_text}\n\n"
                "Investigate the most interesting gaps now.",
            ),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    agent = create_tool_calling_agent(llm=llm, tools=[search_news], prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=[search_news],
        verbose=True,
        return_intermediate_steps=True,
        max_iterations=5,
    )


def _format_claims_for_scout(claims: list[dict]) -> str:
    lines = []
    for c in claims:
        sources = c.get("sources", [])
        tag = " [EXCLUSIVE]" if len(sources) == 1 else ""
        sources_str = ", ".join(sources)
        lines.append(f"- {c.get('claim', '')}{tag}  (Sources: {sources_str})")
    return "\n".join(lines) if lines else "(no claims extracted)"


def run_coverage_scout(claims: list[dict]) -> list[dict]:
    """Run the Coverage Scout agent to investigate under-reported claims.

    Returns a list of scout finding dicts.
    """
    exclusive_claims = [c for c in claims if len(c.get("sources", [])) == 1]

    if not exclusive_claims:
        logger.info("No single-source claims to investigate")
        return []

    claims_text = _format_claims_for_scout(claims)
    agent = _build_scout_agent()

    try:
        result = agent.invoke({"claims_text": claims_text})
        output = result.get("output", "[]")

        if isinstance(output, list):
            findings = output
        else:
            import json
            cleaned = output.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            findings = json.loads(cleaned)

        if not isinstance(findings, list):
            findings = []

    except Exception:
        logger.warning("Coverage scout failed", exc_info=True)
        findings = []

    for f in findings:
        f.setdefault("gap_description", "")
        f.setdefault("search_query", "")
        f.setdefault("articles_found", 0)
        f.setdefault("corroborated", None)
        f.setdefault("summary", "")

    logger.info("Coverage scout returned %d findings", len(findings))
    return findings

"""
Embedding module using HuggingFace sentence-transformers.
 
Wraps the sentence-transformers library with a clean interface,
singleton model loading, and retry logic for robustness.
"""

from __future__ import annotations
 
import logging
from functools import lru_cache
 
from tenacity import retry, stop_after_attempt, wait_exponential
from sentence_transformers import SentenceTransformer
 
logger = logging.getLogger(__name__)
 
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384 

@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Load and cache the embedding model"""
    logger.info("Loading embedding model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    logger.info("Embedding model loaded. Output dim: %d", EMBEDDING_DIM)
    return model

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def embed_text(text: str) -> list[float]:
    """
    Embed a single string and return a flat list of floats.
 
    Args:
        text: The input string to embed.
 
    Returns:
        A list of floats of length EMBEDDING_DIM (384).
 
    Raises:
        RuntimeError: If embedding fails after 3 retries.
    """
    if not text or not text.strip():
        raise ValueError("Cannot embed empty or whitespace-only text.")
 
    model = _load_model()
    vector = model.encode(text, convert_to_numpy=True)
    return vector.tolist()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of strings in a single batched forward pass.
 
    Args:
        texts: A non-empty list of strings to embed.
 
    Returns:
        A list of embedding vectors, one per input string,
        each of length EMBEDDING_DIM (384).
 
    Raises:
        ValueError: If texts is empty or contains blank strings.
        RuntimeError: If embedding fails after 3 retries.
    """
    if not texts:
        raise ValueError("texts must be a non-empty list.")
 
    cleaned = [t.strip() for t in texts]
    if any(t == "" for t in cleaned):
        raise ValueError("texts must not contain empty or whitespace-only strings.")
 
    model = _load_model()
    vectors = model.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
    return [v.tolist() for v in vectors]
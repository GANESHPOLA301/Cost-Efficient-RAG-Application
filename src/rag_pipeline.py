"""
src/rag_pipeline.py — Retrieval-Augmented Generation pipeline.

Design decisions:
  - System prompt demands inline citations in [Doc: source, Chunk: id] format
    for every factual claim, making hallucinated citations detectable via regex.
  - Similarity threshold fallback is checked BEFORE the LLM call to save tokens.
  - Post-hoc citation validator ensures every cited chunk_id actually exists in
    the retrieved set — catches prompt-injected or hallucinated references.
  - Token usage and estimated cost are returned on every call for observability.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

from openai import OpenAI

from src.config import Settings, get_settings
from src.ingestion import EmbeddingModel
from src.logger import logger
from src.vector_store import VectorStoreManager

# ── Constants ─────────────────────────────────────────────────────────────────

FALLBACK_RESPONSE: str = (
    "I do not have sufficient information in the provided context to answer this question."
)

SYSTEM_PROMPT_TEMPLATE: str = """You are a precise, grounded question-answering assistant.

RULES (strictly enforced):
1. Answer ONLY using information from the CONTEXT CHUNKS provided below.
2. Every factual claim MUST be followed immediately by an inline citation in the exact format:
   [Doc: <source_path>, Chunk: <chunk_id>]
3. If a claim cannot be supported by a specific chunk, do NOT include it.
4. Do NOT fabricate citations. Only cite chunk_ids that appear in the context below.
5. If the context does not contain sufficient information to answer, respond with exactly:
   "I do not have sufficient information in the provided context to answer this question."
6. Be concise and factual. Do not speculate or add background knowledge.

CONTEXT CHUNKS:
{context_block}
"""

# Regex to extract [Doc: ..., Chunk: ...] citations from generated text
CITATION_PATTERN: re.Pattern = re.compile(
    r"\[Doc:\s*([^\],]+),\s*Chunk:\s*([^\]]+)\]"
)


# ── Citation Validation ────────────────────────────────────────────────────────

def validate_citations(
    answer: str,
    retrieved_chunk_ids: set[str],
) -> tuple[bool, list[str]]:
    """Check that every cited chunk_id in the answer was actually retrieved.

    Args:
        answer: The LLM-generated answer text.
        retrieved_chunk_ids: Set of chunk_ids from the retrieval step.

    Returns:
        Tuple of (is_valid, list_of_hallucinated_chunk_ids).
        is_valid is True if no hallucinated citations found.
    """
    cited_ids = [match.group(2).strip() for match in CITATION_PATTERN.finditer(answer)]
    hallucinated = [cid for cid in cited_ids if cid not in retrieved_chunk_ids]
    return len(hallucinated) == 0, hallucinated


def extract_citations(answer: str) -> list[dict[str, str]]:
    """Parse inline citations from the generated answer.

    Args:
        answer: LLM-generated answer text.

    Returns:
        List of dicts with 'source_path' and 'chunk_id' keys.
    """
    return [
        {"source_path": m.group(1).strip(), "chunk_id": m.group(2).strip()}
        for m in CITATION_PATTERN.finditer(answer)
    ]


# ── Context Block Builder ─────────────────────────────────────────────────────

def build_context_block(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into the context string injected into the prompt.

    Args:
        chunks: List of chunk dicts from VectorStoreManager.search().

    Returns:
        Formatted multi-chunk context string with identifiers.
    """
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{i}] source={chunk['source_path']} | chunk_id={chunk['chunk_id']}\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(lines)


# ── RAG Pipeline ──────────────────────────────────────────────────────────────

class RAGPipeline:
    """End-to-end RAG pipeline: embed query → retrieve → generate → validate.

    Usage::

        pipeline = RAGPipeline()
        result = pipeline.query("What is the capital of France?", top_k=5)
    """

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        """Initialise the pipeline with injectable dependencies.

        Args:
            vector_store: VectorStoreManager; created if not provided.
            embedding_model: EmbeddingModel; created if not provided.
            settings: Application settings; defaults to global singleton.
        """
        self._settings = settings or get_settings()
        self._store = vector_store or VectorStoreManager(self._settings)
        self._embedder = embedding_model or EmbeddingModel(self._settings.embedding_model)
        self._llm = OpenAI(
            api_key=self._settings.openai_api_key,
            base_url=self._settings.openai_base_url,
        )

    def query(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[str] = None,
        similarity_threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        """Execute a full RAG query: retrieve relevant chunks, then generate an answer.

        Args:
            query_text: Natural language question from the user.
            top_k: Number of chunks to retrieve; defaults to settings.top_k.
            metadata_filter: SQL-like WHERE filter on chunk metadata.
            similarity_threshold: Override the cosine similarity cutoff.

        Returns:
            Dict containing:
              - answer (str): Generated answer or fallback string.
              - citations (list[dict]): Parsed [Doc, Chunk] citations.
              - chunks_used (list[dict]): Retrieved chunks with scores.
              - retrieval_latency_ms (float): Time to embed + search.
              - generation_latency_ms (float): Time for LLM call.
              - total_latency_ms (float): End-to-end latency.
              - prompt_tokens (int): Tokens in the prompt.
              - completion_tokens (int): Tokens in the completion.
              - estimated_cost_usd (float): Estimated USD cost.
              - citation_valid (bool): Whether all citations are grounded.
              - hallucinated_citations (list[str]): Any fabricated chunk_ids.
        """
        top_k = top_k or self._settings.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self._settings.similarity_threshold
        )

        total_start = time.perf_counter()

        # ── Step 1: Embed query ────────────────────────────────────────────
        retrieval_start = time.perf_counter()
        query_vector = self._embedder.encode([query_text])[0]

        # ── Step 2: Retrieve top-k chunks ─────────────────────────────────
        raw_chunks = self._store.search(
            query_vector=query_vector,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        # ── Step 3: Similarity threshold fallback ─────────────────────────
        # LanceDB returns _distance as cosine DISTANCE (lower = more similar)
        # We convert: similarity = 1 - distance
        def distance_to_similarity(d: float) -> float:
            return max(0.0, 1.0 - d)

        qualified_chunks = [
            c for c in raw_chunks
            if distance_to_similarity(c.get("_distance", 1.0)) >= threshold
        ]

        if not qualified_chunks:
            logger.info(
                f"No chunks met similarity threshold {threshold:.2f} "
                f"(retrieved {len(raw_chunks)} candidates). Returning fallback."
            )
            total_ms = (time.perf_counter() - total_start) * 1000
            return {
                "answer": FALLBACK_RESPONSE,
                "citations": [],
                "chunks_used": [],
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "generation_latency_ms": 0.0,
                "total_latency_ms": round(total_ms, 2),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "estimated_cost_usd": 0.0,
                "citation_valid": True,
                "hallucinated_citations": [],
            }

        # ── Step 4: Build prompt ───────────────────────────────────────────
        context_block = build_context_block(qualified_chunks)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context_block=context_block)

        # ── Step 5: Generate answer ────────────────────────────────────────
        generation_start = time.perf_counter()
        response = self._llm.chat.completions.create(
            model=self._settings.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query_text},
            ],
            temperature=0.0,   # Deterministic output for grounded QA
            max_tokens=1024,
        )
        generation_ms = (time.perf_counter() - generation_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000

        answer = response.choices[0].message.content or FALLBACK_RESPONSE
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        cost = self._settings.estimated_cost_usd(prompt_tokens, completion_tokens)

        # ── Step 6: Validate citations ─────────────────────────────────────
        retrieved_ids = {c["chunk_id"] for c in qualified_chunks}
        citation_valid, hallucinated = validate_citations(answer, retrieved_ids)
        citations = extract_citations(answer)

        if not citation_valid:
            logger.warning(
                f"Hallucinated citations detected: {hallucinated}. "
                "Appending disclaimer to answer."
            )
            answer += (
                "\n\n⚠️ Warning: Some citations in this response could not be "
                "verified against the retrieved context. Please review carefully."
            )

        logger.info(
            f"RAG query complete | retrieval={retrieval_ms:.0f}ms | "
            f"generation={generation_ms:.0f}ms | "
            f"chunks={len(qualified_chunks)} | "
            f"tokens={prompt_tokens}+{completion_tokens} | "
            f"cost=${cost:.6f}"
        )

        # ── Step 7: Annotate chunks with similarity scores ────────────────
        chunks_used = []
        for chunk in qualified_chunks:
            chunk_out = {k: v for k, v in chunk.items() if k != "vector"}
            chunk_out["similarity"] = round(
                distance_to_similarity(chunk.get("_distance", 1.0)), 4
            )
            chunks_used.append(chunk_out)

        return {
            "answer": answer,
            "citations": citations,
            "chunks_used": chunks_used,
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "generation_latency_ms": round(generation_ms, 2),
            "total_latency_ms": round(total_ms, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": cost,
            "citation_valid": citation_valid,
            "hallucinated_citations": hallucinated,
        }

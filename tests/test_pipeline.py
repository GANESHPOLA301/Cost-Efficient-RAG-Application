"""
tests/test_pipeline.py — Tests for the RAG pipeline.

Covers:
  - Fallback trigger: queries with no qualifying chunks return the exact fallback string
  - Citation extraction: regex parser correctly identifies [Doc, Chunk] citations
  - Citation validation: hallucinated chunk_ids are detected
  - Pipeline integration: end-to-end query with mocked LLM and vector store
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key")
os.environ.setdefault("LANCEDB_URI", ":memory:")

from src.rag_pipeline import (
    FALLBACK_RESPONSE,
    RAGPipeline,
    build_context_block,
    extract_citations,
    validate_citations,
)


# ── Citation Validation Tests ─────────────────────────────────────────────────

class TestCitationValidation:
    """Test the post-hoc citation validator."""

    def test_no_citations_is_valid(self) -> None:
        """An answer with no citations at all is considered valid."""
        answer = "The sky is blue."
        valid, hallucinated = validate_citations(answer, {"chunk_001", "chunk_002"})
        assert valid is True
        assert hallucinated == []

    def test_cited_chunk_in_retrieved_set_is_valid(self) -> None:
        """Citing a chunk_id that was actually retrieved should pass validation."""
        answer = "LanceDB is embedded [Doc: /docs/paper.pdf, Chunk: abc123]."
        valid, hallucinated = validate_citations(answer, {"abc123", "def456"})
        assert valid is True
        assert hallucinated == []

    def test_hallucinated_chunk_detected(self) -> None:
        """A citation referencing a chunk_id NOT in the retrieved set is hallucinated."""
        answer = "Something [Doc: /docs/paper.pdf, Chunk: fake_chunk_999]."
        valid, hallucinated = validate_citations(answer, {"chunk_001", "chunk_002"})
        assert valid is False
        assert "fake_chunk_999" in hallucinated

    def test_mixed_valid_and_hallucinated(self) -> None:
        """Detect only the hallucinated citations in a mixed answer."""
        answer = (
            "Claim one [Doc: /a.pdf, Chunk: real_chunk]. "
            "Claim two [Doc: /b.pdf, Chunk: ghost_chunk]."
        )
        valid, hallucinated = validate_citations(answer, {"real_chunk"})
        assert valid is False
        assert "ghost_chunk" in hallucinated
        assert "real_chunk" not in hallucinated

    def test_multiple_citations_all_valid(self) -> None:
        """Multiple valid citations should all pass."""
        answer = (
            "A [Doc: /a.pdf, Chunk: c1]. "
            "B [Doc: /b.pdf, Chunk: c2]. "
            "C [Doc: /c.pdf, Chunk: c3]."
        )
        valid, hallucinated = validate_citations(answer, {"c1", "c2", "c3"})
        assert valid is True
        assert hallucinated == []


class TestExtractCitations:
    """Test citation extraction from generated text."""

    def test_single_citation_extracted(self) -> None:
        """Parse a single citation from the answer text."""
        answer = "Paris is the capital [Doc: /geo/france.md, Chunk: chunk_42]."
        citations = extract_citations(answer)
        assert len(citations) == 1
        assert citations[0]["chunk_id"] == "chunk_42"
        assert citations[0]["source_path"] == "/geo/france.md"

    def test_multiple_citations_extracted(self) -> None:
        """All citations should be extracted in order."""
        answer = (
            "A [Doc: /a.txt, Chunk: c1] and B [Doc: /b.txt, Chunk: c2]."
        )
        citations = extract_citations(answer)
        assert len(citations) == 2
        assert citations[0]["chunk_id"] == "c1"
        assert citations[1]["chunk_id"] == "c2"

    def test_no_citations_returns_empty_list(self) -> None:
        """Text without citations returns an empty list, not an error."""
        citations = extract_citations("No citations here.")
        assert citations == []


# ── Context Block Tests ───────────────────────────────────────────────────────

class TestBuildContextBlock:
    """Test the context block formatter."""

    def test_context_block_includes_chunk_text(self) -> None:
        """The context block must contain the actual chunk text."""
        chunks = [
            {
                "source_path": "/docs/test.pdf",
                "chunk_id": "abc123",
                "text": "LanceDB is a disk-backed vector store.",
            }
        ]
        block = build_context_block(chunks)
        assert "LanceDB is a disk-backed vector store." in block
        assert "abc123" in block
        assert "/docs/test.pdf" in block

    def test_multiple_chunks_are_separated(self) -> None:
        """Multiple chunks should be separated by the delimiter."""
        chunks = [
            {"source_path": "/a.pdf", "chunk_id": "c1", "text": "Text A."},
            {"source_path": "/b.pdf", "chunk_id": "c2", "text": "Text B."},
        ]
        block = build_context_block(chunks)
        assert "Text A." in block
        assert "Text B." in block
        assert "---" in block  # Separator is present


# ── Fallback Trigger Tests ────────────────────────────────────────────────────

class TestFallbackTrigger:
    """Verify that the pipeline returns the exact fallback string when appropriate."""

    def _make_pipeline_with_no_results(self) -> RAGPipeline:
        """Create a pipeline whose vector store returns empty results."""
        mock_store = MagicMock()
        mock_store.search.return_value = []  # No results at all

        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = [[0.0] * 384]

        from src.config import Settings
        settings = Settings(
            openai_api_key="sk-test",
            lancedb_uri="/tmp/test",
            similarity_threshold=0.3,
        )

        with patch("src.rag_pipeline.OpenAI"):
            pipeline = RAGPipeline(
                vector_store=mock_store,
                embedding_model=mock_embedder,
                settings=settings,
            )
        return pipeline

    def _make_pipeline_with_low_score_results(self) -> RAGPipeline:
        """Create a pipeline whose results all fall below the similarity threshold."""
        mock_store = MagicMock()
        # _distance of 0.9 → similarity of 0.1, below threshold 0.3
        mock_store.search.return_value = [
            {
                "chunk_id": "c1",
                "source_path": "/docs/test.txt",
                "text": "Some text",
                "_distance": 0.9,  # cosine distance near 1 = very dissimilar
            }
        ]
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = [[0.0] * 384]

        from src.config import Settings
        settings = Settings(
            openai_api_key="sk-test",
            lancedb_uri="/tmp/test",
            similarity_threshold=0.3,
        )

        with patch("src.rag_pipeline.OpenAI"):
            pipeline = RAGPipeline(
                vector_store=mock_store,
                embedding_model=mock_embedder,
                settings=settings,
            )
        return pipeline

    def test_fallback_on_empty_retrieval(self) -> None:
        """When no chunks are retrieved, return the exact fallback string."""
        pipeline = self._make_pipeline_with_no_results()
        result = pipeline.query("What is the capital of Mars?")
        assert result["answer"] == FALLBACK_RESPONSE
        assert result["citations"] == []
        assert result["chunks_used"] == []
        assert result["prompt_tokens"] == 0
        assert result["generation_latency_ms"] == 0.0

    def test_fallback_on_low_similarity(self) -> None:
        """When all chunks score below the threshold, return the fallback string."""
        pipeline = self._make_pipeline_with_low_score_results()
        result = pipeline.query("What is the capital of Mars?")
        assert result["answer"] == FALLBACK_RESPONSE
        assert result["chunks_used"] == []

    def test_fallback_string_is_exact(self) -> None:
        """The fallback string must match the spec exactly (no truncation, no modification)."""
        assert FALLBACK_RESPONSE == (
            "I do not have sufficient information in the provided context to answer this question."
        )

    def test_no_llm_call_on_fallback(self) -> None:
        """The LLM must NOT be called when the fallback path is taken (saves tokens)."""
        pipeline = self._make_pipeline_with_no_results()
        pipeline._llm = MagicMock()  # Replace LLM client with a spy

        pipeline.query("Irrelevant question with no context")

        # Verify the LLM was never called
        pipeline._llm.chat.completions.create.assert_not_called()


# ── End-to-End Pipeline Integration Test ─────────────────────────────────────

class TestRAGPipelineIntegration:
    """Integration test with mocked external dependencies."""

    def test_successful_query_returns_expected_fields(self) -> None:
        """A query that finds qualifying chunks should return a complete response dict."""
        # Mock the vector store to return one high-similarity chunk
        mock_store = MagicMock()
        mock_store.search.return_value = [
            {
                "chunk_id": "chunk_abc",
                "source_path": "/docs/rag.pdf",
                "text": "RAG combines retrieval with generation.",
                "file_type": "pdf",
                "doc_id": "rag",
                "tags": [],
                "_distance": 0.1,  # similarity = 0.9, well above threshold
            }
        ]

        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = [[0.1] * 384]

        # Mock the OpenAI response
        mock_response = MagicMock()
        mock_response.choices[0].message.content = (
            "RAG is a technique [Doc: /docs/rag.pdf, Chunk: chunk_abc]."
        )
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 20

        from src.config import Settings
        settings = Settings(
            openai_api_key="sk-test",
            lancedb_uri="/tmp/test",
            similarity_threshold=0.3,
        )

        mock_llm = MagicMock()
        mock_llm.chat.completions.create.return_value = mock_response

        with patch("src.rag_pipeline.OpenAI", return_value=mock_llm):
            pipeline = RAGPipeline(
                vector_store=mock_store,
                embedding_model=mock_embedder,
                settings=settings,
            )

        result = pipeline.query("What is RAG?", top_k=5)

        # Verify all required response keys are present
        required_keys = {
            "answer", "citations", "chunks_used", "retrieval_latency_ms",
            "generation_latency_ms", "total_latency_ms", "prompt_tokens",
            "completion_tokens", "estimated_cost_usd", "citation_valid",
            "hallucinated_citations",
        }
        assert required_keys.issubset(result.keys())

        # Verify the answer and citation are correct
        assert "chunk_abc" in result["answer"] or any(
            c["chunk_id"] == "chunk_abc" for c in result["citations"]
        )
        assert result["citation_valid"] is True
        assert result["prompt_tokens"] == 100
        assert result["completion_tokens"] == 20
        assert result["estimated_cost_usd"] > 0

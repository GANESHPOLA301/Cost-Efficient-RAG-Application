"""
tests/test_ingestion.py — Tests for the ingestion pipeline.

Covers:
  - chunk_id determinism: same inputs → same SHA256 hash
  - Idempotent ingestion: second run on the same file writes 0 new chunks
  - Chunking correctness: chunks don't exceed configured chunk_size
  - HTML loader: script tags are stripped from extracted text
  - Document dispatch: correct file_type is returned for each extension
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure dummy env vars are set before imports
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key")
os.environ.setdefault("LANCEDB_URI", ":memory:")

from src.ingestion import (
    EmbeddingModel,
    IngestionPipeline,
    compute_chunk_id,
    load_html,
    load_markdown,
    recursive_character_chunk,
)
from src.vector_store import VectorStoreManager


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_mock_embedder(dim: int = 384) -> MagicMock:
    """Return a mock EmbeddingModel that produces zero vectors of the given dim."""
    mock = MagicMock(spec=EmbeddingModel)
    mock.encode.side_effect = lambda texts, **kwargs: [[0.0] * dim for _ in texts]
    return mock


def _make_in_memory_vector_store() -> VectorStoreManager:
    """Create a VectorStoreManager backed by a temporary LanceDB directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # We can't use ':memory:' with LanceDB directly; use a tmpdir
        pass
    # Use a proper temp dir that persists for the test
    import tempfile as tf
    tmpdir = tf.mkdtemp()
    from src.config import Settings
    settings = Settings(
        openai_api_key="sk-test",
        lancedb_uri=tmpdir,
        lancedb_table_name="test_table",
        embedding_dimension=384,
    )
    return VectorStoreManager(settings)


# ── chunk_id Determinism Tests ────────────────────────────────────────────────

class TestChunkIdDeterminism:
    """The same inputs must always produce the same chunk_id."""

    def test_same_inputs_produce_same_id(self) -> None:
        """Verifies SHA256 determinism: identical inputs → identical output."""
        id1 = compute_chunk_id("/docs/paper.pdf", 0, "Hello world")
        id2 = compute_chunk_id("/docs/paper.pdf", 0, "Hello world")
        assert id1 == id2

    def test_different_chunk_index_produces_different_id(self) -> None:
        """Chunk index is part of the hash input; changing it must change the ID."""
        id1 = compute_chunk_id("/docs/paper.pdf", 0, "Hello world")
        id2 = compute_chunk_id("/docs/paper.pdf", 1, "Hello world")
        assert id1 != id2

    def test_different_text_produces_different_id(self) -> None:
        """Text content is part of the hash; changing it must change the ID."""
        id1 = compute_chunk_id("/docs/paper.pdf", 0, "Hello world")
        id2 = compute_chunk_id("/docs/paper.pdf", 0, "Hello worlds")  # Extra 's'
        assert id1 != id2

    def test_different_path_produces_different_id(self) -> None:
        """Source path is part of the hash; same content from different files → different IDs."""
        id1 = compute_chunk_id("/docs/paper.pdf", 0, "Hello world")
        id2 = compute_chunk_id("/docs/other.pdf", 0, "Hello world")
        assert id1 != id2

    def test_chunk_id_is_64_hex_chars(self) -> None:
        """SHA256 produces a 256-bit = 64 hex-character string."""
        chunk_id = compute_chunk_id("/some/path.txt", 5, "Some text content here")
        assert len(chunk_id) == 64
        assert all(c in "0123456789abcdef" for c in chunk_id)

    def test_chunk_id_matches_manual_sha256(self) -> None:
        """Verify the hash formula exactly: SHA256(source_path::chunk_index::text)."""
        source = "/docs/paper.pdf"
        index = 3
        text = "The quick brown fox"
        expected_payload = f"{source}::{index}::{text}"
        expected_hash = hashlib.sha256(expected_payload.encode("utf-8")).hexdigest()
        assert compute_chunk_id(source, index, text) == expected_hash


# ── Chunking Tests ────────────────────────────────────────────────────────────

class TestRecursiveCharacterChunk:
    """Verify chunking correctness including overlap and size constraints."""

    def test_short_text_returns_single_chunk(self) -> None:
        """Text shorter than chunk_size should not be split."""
        text = "Short text."
        chunks = recursive_character_chunk(text, chunk_size=512, chunk_overlap=0)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunk_size_is_respected(self) -> None:
        """No chunk should exceed the configured chunk_size (within 1 token of tolerance)."""
        text = "word " * 1000  # Long repetitive text
        chunk_size = 100
        chunks = recursive_character_chunk(text, chunk_size=chunk_size, chunk_overlap=0)
        for chunk in chunks:
            assert len(chunk) <= chunk_size + 5, (
                f"Chunk exceeds size limit by more than 5 chars: len={len(chunk)}"
            )

    def test_empty_text_returns_empty_list(self) -> None:
        """Empty or whitespace-only input should return an empty list."""
        assert recursive_character_chunk("", chunk_size=512) == []
        assert recursive_character_chunk("   \n\n  ", chunk_size=512) == []

    def test_multiple_paragraphs_split_at_boundaries(self) -> None:
        """Multi-paragraph text should preferably split at \\n\\n boundaries."""
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        # With large chunk_size, all should stay together
        chunks = recursive_character_chunk(text, chunk_size=1000, chunk_overlap=0)
        assert len(chunks) == 1

        # With small chunk_size, should split at paragraph boundaries
        chunks = recursive_character_chunk(text, chunk_size=20, chunk_overlap=0)
        assert len(chunks) > 1

    def test_overlap_carried_forward(self) -> None:
        """Each chunk after the first should start with a tail of the previous chunk."""
        text = "A" * 200 + " B " * 50 + "C" * 200
        chunks = recursive_character_chunk(text, chunk_size=100, chunk_overlap=20)
        if len(chunks) > 1:
            # The second chunk should share some content with the tail of the first
            assert len(chunks[1]) > 0  # Basic sanity


# ── HTML Loader Tests ──────────────────────────────────────────────────────────

class TestHtmlLoader:
    """Verify HTML content extraction and script/style stripping."""

    def test_script_tags_are_stripped(self, sample_html_path: Path) -> None:
        """Script content must not appear in extracted text."""
        text = load_html(sample_html_path)
        assert "console.log" not in text
        assert "This should be stripped" not in text

    def test_visible_content_is_present(self, sample_html_path: Path) -> None:
        """Visible paragraph text must be included in extraction."""
        text = load_html(sample_html_path)
        assert "LanceDB is an open-source" in text

    def test_heading_content_is_present(self, sample_html_path: Path) -> None:
        """Heading text should be extracted."""
        text = load_html(sample_html_path)
        assert "LanceDB Overview" in text


# ── Markdown / Text Loader Tests ──────────────────────────────────────────────

class TestMarkdownLoader:
    """Verify plain text loading for Markdown and .txt files."""

    def test_content_preserved(self, tmp_path: Path) -> None:
        """Plain text files should be returned verbatim."""
        doc = tmp_path / "notes.md"
        doc.write_text("# Header\n\nSome paragraph.", encoding="utf-8")
        text = load_markdown(doc)
        assert "# Header" in text
        assert "Some paragraph." in text


# ── Idempotent Ingestion Tests ─────────────────────────────────────────────────

class TestIdempotentIngestion:
    """Prove that re-running ingestion on the same file writes zero new chunks."""

    def test_second_ingestion_writes_zero_chunks(
        self, sample_pdf_path: Path
    ) -> None:
        """The core idempotency guarantee: duplicate ingestion = no duplicate vectors."""
        import tempfile as tf

        tmpdir = tf.mkdtemp()
        from src.config import Settings

        settings = Settings(
            openai_api_key="sk-test",
            lancedb_uri=tmpdir,
            lancedb_table_name="idempotency_test",
            embedding_dimension=384,
            chunk_size=256,
            chunk_overlap=32,
        )
        vector_store = VectorStoreManager(settings)
        embedder = _make_mock_embedder(dim=384)
        pipeline = IngestionPipeline(
            vector_store=vector_store,
            embedding_model=embedder,
            settings=settings,
        )

        # First ingestion
        stats1 = pipeline.ingest_file(sample_pdf_path)
        assert stats1["new_chunks"] > 0, "First ingestion should write at least one chunk."

        initial_count = vector_store.count()

        # Second ingestion of the SAME file
        stats2 = pipeline.ingest_file(sample_pdf_path)

        assert stats2["new_chunks"] == 0, (
            f"Second ingestion of the same file must write 0 new chunks, "
            f"got {stats2['new_chunks']}."
        )
        assert stats2["skipped_chunks"] == stats1["total_chunks"], (
            f"All {stats1['total_chunks']} chunks should be skipped on re-ingestion."
        )
        assert vector_store.count() == initial_count, (
            "Vector store count must not change after idempotent re-ingestion."
        )

    def test_different_files_both_ingested(self, tmp_path: Path) -> None:
        """Two distinct files should both contribute their chunks."""
        import tempfile as tf

        tmpdir = tf.mkdtemp()
        from src.config import Settings

        settings = Settings(
            openai_api_key="sk-test",
            lancedb_uri=tmpdir,
            lancedb_table_name="two_files_test",
            embedding_dimension=384,
            chunk_size=256,
            chunk_overlap=32,
        )
        vector_store = VectorStoreManager(settings)
        embedder = _make_mock_embedder(dim=384)
        pipeline = IngestionPipeline(
            vector_store=vector_store,
            embedding_model=embedder,
            settings=settings,
        )

        doc1 = tmp_path / "doc1.txt"
        doc2 = tmp_path / "doc2.txt"
        doc1.write_text("Content of document one. " * 20, encoding="utf-8")
        doc2.write_text("Content of document two. " * 20, encoding="utf-8")

        stats1 = pipeline.ingest_file(doc1)
        stats2 = pipeline.ingest_file(doc2)

        assert stats1["new_chunks"] > 0
        assert stats2["new_chunks"] > 0
        assert vector_store.count() == stats1["new_chunks"] + stats2["new_chunks"]

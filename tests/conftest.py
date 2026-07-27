"""
tests/conftest.py — Shared pytest fixtures for the RAG test suite.

Fixtures are scoped to minimise expensive initialisation (embedding model
loads once per session rather than per test function).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest

# Set dummy env vars before any src imports so pydantic-settings doesn't fail
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-for-unit-tests")
os.environ.setdefault("LANCEDB_URI", ":memory:")   # In-memory for tests


@pytest.fixture(scope="session")
def sample_text() -> str:
    """Multi-paragraph sample text for chunking and ingestion tests."""
    return (
        "Retrieval-Augmented Generation (RAG) is a technique that combines a retrieval "
        "system with a generative language model. The retrieval component fetches relevant "
        "documents from a corpus, and the generator conditions its output on those documents.\n\n"
        "LanceDB is an embedded vector database that stores data on disk in the Lance columnar "
        "format. It supports ANN search, metadata filtering, and cosine/L2/dot-product metrics "
        "without requiring a persistent server process.\n\n"
        "The ingestion pipeline uses SHA256-based chunk identifiers to ensure idempotency. "
        "Re-running the pipeline on the same document produces zero duplicate vectors because "
        "existing chunk IDs are filtered out before any embedding or write operation.\n\n"
        "Cost efficiency is achieved by eliminating idle compute cost: because LanceDB runs "
        "in-process, there is no server to keep alive. Storage is billed only for actual bytes "
        "written to disk or object storage, typically costing orders of magnitude less than "
        "managed vector database services at equivalent scale."
    )


@pytest.fixture(scope="session")
def sample_pdf_path(tmp_path_factory: pytest.TempPathFactory, sample_text: str) -> Path:
    """Create a minimal plain-text file that acts as our test document."""
    tmp_dir = tmp_path_factory.mktemp("docs")
    doc_path = tmp_dir / "test_document.txt"
    doc_path.write_text(sample_text, encoding="utf-8")
    return doc_path


@pytest.fixture(scope="session")
def sample_html_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a minimal HTML file for loader tests."""
    tmp_dir = tmp_path_factory.mktemp("html_docs")
    html_path = tmp_dir / "test_page.html"
    html_path.write_text(
        """<!DOCTYPE html>
<html>
<head><title>Test Page</title></head>
<body>
  <h1>LanceDB Overview</h1>
  <p>LanceDB is an open-source, embedded vector database.</p>
  <p>It uses the Lance columnar format for efficient storage.</p>
  <script>console.log('This should be stripped');</script>
</body>
</html>""",
        encoding="utf-8",
    )
    return html_path

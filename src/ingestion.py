"""
src/ingestion.py — Document loading, chunking, embedding, and idempotent ingestion.

Design decisions:
  - Loaders are file-type-specific callables returning plain text, keeping each
    concern independent and easily testable in isolation.
  - Recursive character chunking is implemented from scratch (no LangChain) to
    keep the dependency tree lean and the algorithm fully auditable.
  - chunk_id = SHA256(source_path + chunk_index + text) ensures determinism:
    the same file always produces the same IDs regardless of insertion order.
  - Embedding is batched to amortise model forward-pass overhead.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from src.config import Settings, get_settings
from src.logger import logger
from src.vector_store import VectorStoreManager

# ── Optional heavy imports guarded by try/except ───────────────────────────────
try:
    from pypdf import PdfReader  # PDF loader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore

try:
    from bs4 import BeautifulSoup  # HTML loader
except ImportError:  # pragma: no cover
    BeautifulSoup = None  # type: ignore

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


# ── Text Extraction ────────────────────────────────────────────────────────────

def load_pdf(path: Path) -> str:
    """Extract plain text from a PDF file using pypdf.

    Args:
        path: Filesystem path to the PDF.

    Returns:
        Concatenated page text with newline separators.

    Raises:
        ImportError: If pypdf is not installed.
        FileNotFoundError: If the file does not exist.
    """
    if PdfReader is None:
        raise ImportError("pypdf is required for PDF ingestion. Run: pip install pypdf")
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text.strip())
    return "\n\n".join(filter(None, pages))


def load_html(path: Path) -> str:
    """Extract visible text from an HTML file using BeautifulSoup.

    Strips script/style tags and normalises whitespace to avoid embedding
    boilerplate HTML tokens that add noise to the vector space.

    Args:
        path: Filesystem path to the HTML file.

    Returns:
        Cleaned visible text content.
    """
    if BeautifulSoup is None:
        raise ImportError(
            "beautifulsoup4 is required for HTML ingestion. Run: pip install beautifulsoup4 lxml"
        )
    raw_html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "lxml")

    # Remove non-content elements
    for tag in soup(["script", "style", "head", "nav", "footer", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    # Collapse excessive whitespace while preserving paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_markdown(path: Path) -> str:
    """Load Markdown or plain text files as raw text.

    Rationale: Markdown syntax is lightweight; embedding raw markdown is
    acceptable since sentence-transformers are robust to light markup.

    Args:
        path: Filesystem path to the Markdown or text file.

    Returns:
        Raw file content as a string.
    """
    return path.read_text(encoding="utf-8", errors="replace").strip()


def load_document(path: Path) -> tuple[str, str]:
    """Dispatch to the correct loader based on file extension.

    Args:
        path: Filesystem path to the document.

    Returns:
        Tuple of (extracted_text, file_type) where file_type is one of
        'pdf', 'html', 'md', 'txt'.

    Raises:
        ValueError: If the file extension is not supported.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path), "pdf"
    elif suffix in {".html", ".htm"}:
        return load_html(path), "html"
    elif suffix == ".md":
        return load_markdown(path), "md"
    elif suffix == ".txt":
        return load_markdown(path), "txt"
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            "Supported: .pdf, .html, .htm, .md, .txt"
        )


# ── Chunking ───────────────────────────────────────────────────────────────────

def recursive_character_chunk(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[str]:
    """Split text into overlapping chunks using recursive character splitting.

    Algorithm:
      1. Try to split on double-newline (paragraph boundary).
      2. Fall back to single-newline (line boundary).
      3. Fall back to sentence-end ". " pattern.
      4. Fall back to hard character split.

    This hierarchy preserves semantic coherence at each level before
    resorting to brute-force splitting.

    Args:
        text: Input text to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Number of characters to overlap between chunks.

    Returns:
        List of text chunks, each at most chunk_size characters.
    """
    if not text.strip():
        return []

    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, separators: list[str]) -> list[str]:
        """Recursively split on progressively finer boundaries."""
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        sep = separators[0] if separators else ""
        remaining_seps = separators[1:]

        if sep:
            splits = text.split(sep)
        else:
            # Hard character split as last resort
            splits = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

        chunks: list[str] = []
        current = ""

        for split in splits:
            candidate = (current + sep + split).strip() if current else split.strip()
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(split) > chunk_size and remaining_seps:
                    # Recurse into oversized splits
                    chunks.extend(_split(split, remaining_seps))
                    current = ""
                else:
                    current = split.strip()

        if current:
            chunks.append(current)
        return chunks

    raw_chunks = _split(text, separators)

    # Apply overlap: each chunk starts chunk_overlap characters before the
    # end of the previous chunk to preserve cross-boundary context.
    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped: list[str] = [raw_chunks[0]]
    for i in range(1, len(raw_chunks)):
        prev_tail = overlapped[-1][-chunk_overlap:]
        new_chunk = (prev_tail + " " + raw_chunks[i]).strip()
        # Trim if overlap pushes us over chunk_size
        if len(new_chunk) > chunk_size:
            new_chunk = new_chunk[:chunk_size]
        overlapped.append(new_chunk)

    return overlapped


# ── Chunk ID ───────────────────────────────────────────────────────────────────

def compute_chunk_id(source_path: str, chunk_index: int, text: str) -> str:
    """Compute a deterministic SHA256 chunk identifier.

    Rationale: A content-addressed ID is idempotency-safe — the same file
    at the same path always produces the same IDs, so duplicate detection
    in the vector store is O(1) per chunk via set membership.

    Args:
        source_path: Absolute or relative path to the source file.
        chunk_index: Zero-based index of the chunk within the document.
        text: The chunk text content.

    Returns:
        64-character lowercase hex SHA256 digest.
    """
    payload = f"{source_path}::{chunk_index}::{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ── Embedding Model ────────────────────────────────────────────────────────────

class EmbeddingModel:
    """Lazy-loaded sentence-transformers embedding model.

    Rationale: Wrapping in a class allows the model to be loaded once and
    reused across ingestion batches, and makes it trivially mockable in tests.
    """

    def __init__(self, model_name: str) -> None:
        """Initialise the embedding model.

        Args:
            model_name: HuggingFace model ID (e.g. 'sentence-transformers/all-MiniLM-L6-v2').
        """
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required. Run: pip install sentence-transformers"
            )
        logger.info(f"Loading embedding model '{model_name}'...")
        t0 = time.perf_counter()
        self._model = SentenceTransformer(model_name)
        elapsed = time.perf_counter() - t0
        logger.info(f"Embedding model loaded in {elapsed:.2f}s.")

    def encode(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Encode a list of text strings into dense float32 vectors.

        Args:
            texts: Input strings to embed.
            batch_size: Encoding batch size; tune based on available RAM.

        Returns:
            List of embedding vectors (one per input text).
        """
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,  # Unit norm for cosine similarity
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]


# ── Ingestion Pipeline ─────────────────────────────────────────────────────────

class IngestionPipeline:
    """End-to-end pipeline: load → chunk → embed → idempotent upsert.

    Usage::

        pipeline = IngestionPipeline()
        stats = pipeline.ingest_file(Path("docs/paper.pdf"), tags=["research"])
    """

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        """Initialise with injectable dependencies for testability.

        Args:
            vector_store: VectorStoreManager instance; created if not provided.
            embedding_model: EmbeddingModel instance; created if not provided.
            settings: Application settings; defaults to global singleton.
        """
        self._settings = settings or get_settings()
        self._store = vector_store or VectorStoreManager(self._settings)
        self._embedder = embedding_model or EmbeddingModel(self._settings.embedding_model)

    def ingest_file(
        self,
        file_path: Path,
        tags: Optional[list[str]] = None,
        doc_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Ingest a single document file into the vector store.

        Args:
            file_path: Path to the document to ingest.
            tags: Optional list of metadata tags attached to every chunk.
            doc_id: Override document ID; defaults to the file stem.

        Returns:
            Dict with ingestion stats: total_chunks, new_chunks, skipped_chunks,
            file_type, elapsed_ms.
        """
        file_path = Path(file_path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        tags = tags or []
        doc_id = doc_id or file_path.stem
        source_path_str = str(file_path)

        logger.info(f"Starting ingestion for '{file_path.name}' (doc_id={doc_id})")
        t0 = time.perf_counter()

        # 1. Extract text
        text, file_type = load_document(file_path)
        if not text.strip():
            logger.warning(f"No text extracted from '{file_path.name}'. Skipping.")
            return {
                "total_chunks": 0,
                "new_chunks": 0,
                "skipped_chunks": 0,
                "file_type": file_type,
                "elapsed_ms": 0.0,
            }

        # 2. Chunk
        chunks = recursive_character_chunk(
            text,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        logger.debug(f"Produced {len(chunks)} chunks from '{file_path.name}'.")

        # 3. Compute chunk IDs and filter duplicates early
        chunk_ids = [
            compute_chunk_id(source_path_str, idx, chunk)
            for idx, chunk in enumerate(chunks)
        ]
        existing_ids = self._store.get_existing_chunk_ids()
        new_indices = [i for i, cid in enumerate(chunk_ids) if cid not in existing_ids]
        skipped = len(chunks) - len(new_indices)

        if not new_indices:
            logger.info(
                f"All {len(chunks)} chunks already present for '{file_path.name}'. "
                "Nothing to ingest."
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return {
                "total_chunks": len(chunks),
                "new_chunks": 0,
                "skipped_chunks": skipped,
                "file_type": file_type,
                "elapsed_ms": round(elapsed_ms, 2),
            }

        # 4. Embed only the new chunks (saves compute on re-ingestion)
        new_texts = [chunks[i] for i in new_indices]
        logger.info(f"Embedding {len(new_texts)} new chunks...")
        vectors = self._embedder.encode(new_texts)

        # 5. Build records and upsert
        records = [
            {
                "chunk_id": chunk_ids[i],
                "doc_id": doc_id,
                "source_path": source_path_str,
                "file_type": file_type,
                "chunk_index": i,
                "text": chunks[i],
                "tags": tags,
                "vector": vectors[j],
            }
            for j, i in enumerate(new_indices)
        ]
        written = self._store.upsert_chunks(records)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Ingestion complete for '{file_path.name}': "
            f"total={len(chunks)}, new={written}, skipped={skipped}, "
            f"elapsed={elapsed_ms:.0f}ms"
        )
        return {
            "total_chunks": len(chunks),
            "new_chunks": written,
            "skipped_chunks": skipped,
            "file_type": file_type,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def ingest_directory(
        self,
        directory: Path,
        tags: Optional[list[str]] = None,
        recursive: bool = True,
    ) -> list[dict[str, Any]]:
        """Ingest all supported documents in a directory.

        Args:
            directory: Root directory to scan.
            tags: Tags to attach to every chunk from this batch.
            recursive: If True, descend into subdirectories.

        Returns:
            List of per-file ingestion stat dicts.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        supported_extensions = {".pdf", ".html", ".htm", ".md", ".txt"}
        pattern = "**/*" if recursive else "*"
        files = [
            p for p in directory.glob(pattern)
            if p.is_file() and p.suffix.lower() in supported_extensions
        ]

        logger.info(
            f"Found {len(files)} supported file(s) in '{directory}'. "
            "Starting batch ingestion..."
        )

        results = []
        for file_path in tqdm(files, desc="Ingesting documents"):
            try:
                stats = self.ingest_file(file_path, tags=tags)
                stats["file"] = str(file_path)
                results.append(stats)
            except Exception as exc:
                logger.error(f"Failed to ingest '{file_path}': {exc}")
                results.append({"file": str(file_path), "error": str(exc)})

        return results

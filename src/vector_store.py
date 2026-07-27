"""
src/vector_store.py — LanceDB-backed vector store manager.

Rationale for LanceDB:
  - Disk-backed (Lance columnar format), zero idle compute cost vs managed DBs.
  - Native support for cosine/L2/dot-product ANN search without a server process.
  - Supports metadata `.where()` predicates via SQL-like syntax out of the box.
  - Schema-first via PyArrow, giving strong type guarantees on stored data.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import lancedb
import pyarrow as pa
from lancedb.table import Table

from src.config import Settings, get_settings
from src.logger import logger


# ── Schema Definition ──────────────────────────────────────────────────────────

def _build_schema(embedding_dim: int) -> pa.Schema:
    """Build the PyArrow schema for the document chunk table.

    Args:
        embedding_dim: Dimensionality of the embedding vectors.

    Returns:
        PyArrow schema with all mandatory metadata fields.
    """
    return pa.schema(
        [
            pa.field("chunk_id", pa.string()),           # SHA256 deterministic ID
            pa.field("doc_id", pa.string()),              # Source document identifier
            pa.field("source_path", pa.string()),         # Original file path
            pa.field("file_type", pa.string()),           # pdf | html | md | txt
            pa.field("chunk_index", pa.int32()),          # Position within document
            pa.field("text", pa.string()),                # Raw chunk text
            pa.field("tags", pa.list_(pa.string())),      # User-supplied metadata tags
            pa.field(
                "vector",
                pa.list_(pa.float32(), embedding_dim),    # Fixed-size embedding
            ),
        ]
    )


# ── VectorStoreManager ────────────────────────────────────────────────────────

class VectorStoreManager:
    """Manages all interactions with the LanceDB-backed vector store.

    Provides idempotent upsert, top-k similarity search, and metadata-filtered
    search, wrapping the LanceDB API with structured logging and error handling.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        """Initialise the manager and open/create the LanceDB table.

        Args:
            settings: Application settings; defaults to the global singleton.
        """
        self._settings = settings or get_settings()
        self._db: lancedb.DBConnection = lancedb.connect(self._settings.lancedb_uri)
        self._table: Table = self._get_or_create_table()
        logger.info(
            "VectorStoreManager initialised",
            extra={
                "uri": self._settings.lancedb_uri,
                "table": self._settings.lancedb_table_name,
            },
        )

    # ── Internal helpers ───────────────────────────────────────────────────

    def _get_or_create_table(self) -> Table:
        """Open existing table or create it with the canonical schema.

        Rationale: Separating creation from querying lets us manage schema
        evolution explicitly rather than relying on implicit inference.
        """
        table_name = self._settings.lancedb_table_name
        existing_tables = self._db.table_names()

        if table_name in existing_tables:
            logger.debug(f"Opening existing LanceDB table '{table_name}'.")
            return self._db.open_table(table_name)

        schema = _build_schema(self._settings.embedding_dimension)
        logger.info(f"Creating new LanceDB table '{table_name}' with schema.")
        return self._db.create_table(table_name, schema=schema)

    # ── Public API ─────────────────────────────────────────────────────────

    def get_existing_chunk_ids(self) -> set[str]:
        """Return the set of chunk_ids already persisted in the vector store.

        Rationale: Used by the ingestion pipeline to filter duplicates before
        upsert, making ingestion idempotent at zero additional write cost.

        Returns:
            Set of chunk_id strings currently in the table.
        """
        try:
            result = self._table.search().select(["chunk_id"]).to_list()
            return {row["chunk_id"] for row in result}
        except Exception:
            # Table may be empty; return empty set rather than crashing
            return set()

    def upsert_chunks(self, records: list[dict[str, Any]]) -> int:
        """Insert new chunk records into the vector store, skipping duplicates.

        Args:
            records: List of dicts conforming to the table schema.
                     Must include 'chunk_id', 'vector', 'text', and metadata fields.

        Returns:
            Number of records actually written (0 if all were duplicates).
        """
        if not records:
            return 0

        existing_ids = self.get_existing_chunk_ids()
        new_records = [r for r in records if r["chunk_id"] not in existing_ids]

        if not new_records:
            logger.info(
                f"All {len(records)} chunk(s) already present — skipping upsert."
            )
            return 0

        self._table.add(new_records)
        logger.info(
            f"Upserted {len(new_records)} new chunk(s) "
            f"({len(records) - len(new_records)} duplicates skipped)."
        )
        return len(new_records)

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        metadata_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Perform ANN search and return the top-k most similar chunks.

        Args:
            query_vector: Dense embedding of the query string.
            top_k: Number of results to return.
            metadata_filter: Optional SQL-like WHERE predicate, e.g.
                             "file_type = 'pdf' AND tags LIKE '%finance%'".

        Returns:
            List of result dicts, each containing all schema fields plus '_distance'.
        """
        t0 = time.perf_counter()

        query_builder = (
            self._table.search(query_vector, vector_column_name="vector")
            .limit(top_k)
            .metric("cosine")   # Cosine similarity is standard for text embeddings
        )

        if metadata_filter:
            query_builder = query_builder.where(metadata_filter, prefilter=True)

        results = query_builder.to_list()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        logger.debug(
            f"Vector search completed: top_k={top_k}, "
            f"filter={metadata_filter!r}, results={len(results)}, "
            f"latency={elapsed_ms:.2f}ms"
        )
        return results

    def count(self) -> int:
        """Return the total number of chunks stored in the table.

        Returns:
            Row count of the vector store table.
        """
        return self._table.count_rows()

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all chunks associated with a given document ID.

        Args:
            doc_id: The document identifier whose chunks should be removed.
        """
        self._table.delete(f"doc_id = '{doc_id}'")
        logger.info(f"Deleted all chunks for doc_id='{doc_id}'.")

    def get_table(self) -> Table:
        """Expose the raw LanceDB Table for advanced use cases.

        Returns:
            The underlying lancedb.Table object.
        """
        return self._table

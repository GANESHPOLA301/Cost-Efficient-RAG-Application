"""
src/api.py — FastAPI application exposing the RAG system over HTTP.

Design decisions:
  - Startup events initialise shared pipeline/ingestion objects once;
    they are stored in app.state to avoid re-loading the embedding model
    on every request (model load can take 5–15 seconds).
  - File uploads are streamed to a temp path before ingestion to support
    large files without buffering everything in RAM.
  - All per-request observability data (latency, tokens, cost) is logged
    as structured fields and returned in the response body.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import get_settings
from src.ingestion import EmbeddingModel, IngestionPipeline
from src.logger import configure_logging, logger
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStoreManager

# ── Application Bootstrap ─────────────────────────────────────────────────────

settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(
    title="Cost-Efficient RAG API",
    description=(
        "Retrieval-Augmented Generation system backed by LanceDB (embedded, "
        "disk-backed vector store) — zero idle compute cost, production-ready."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins in development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    """Initialise shared heavy objects once at startup.

    Rationale: EmbeddingModel and VectorStoreManager are expensive to create;
    sharing them via app.state avoids per-request reinitialisation.
    """
    logger.info("Initialising shared pipeline components...")
    vector_store = VectorStoreManager(settings)
    embedding_model = EmbeddingModel(settings.embedding_model)

    app.state.vector_store = vector_store
    app.state.embedding_model = embedding_model
    app.state.ingestion_pipeline = IngestionPipeline(
        vector_store=vector_store,
        embedding_model=embedding_model,
        settings=settings,
    )
    app.state.rag_pipeline = RAGPipeline(
        vector_store=vector_store,
        embedding_model=embedding_model,
        settings=settings,
    )
    logger.info("Application startup complete. Ready to serve requests.")


# ── Request / Response Models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for POST /query."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="The natural language question to answer.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of chunks to retrieve.",
    )
    metadata_filter: Optional[str] = Field(
        default=None,
        description=(
            "Optional SQL-like WHERE predicate for metadata filtering, "
            "e.g. \"file_type = 'pdf'\" or \"tags LIKE '%finance%'\"."
        ),
    )
    similarity_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override the cosine similarity cutoff for this request.",
    )


class CitationModel(BaseModel):
    """A single inline citation parsed from the generated answer."""

    source_path: str
    chunk_id: str


class QueryResponse(BaseModel):
    """Response body for POST /query."""

    answer: str
    citations: list[CitationModel]
    chunks_used: list[dict[str, Any]]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    citation_valid: bool
    hallucinated_citations: list[str]


class IngestResponse(BaseModel):
    """Response body for POST /ingest."""

    filename: str
    total_chunks: int
    new_chunks: int
    skipped_chunks: int
    file_type: str
    elapsed_ms: float


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    vector_count: int
    model: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Utility"])
async def health_check(request: Request) -> HealthResponse:
    """Health check endpoint returning vector store stats.

    Returns:
        Status string, total vector count, and active model name.
    """
    vs: VectorStoreManager = request.app.state.vector_store
    return HealthResponse(
        status="ok",
        vector_count=vs.count(),
        model=settings.embedding_model,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(
    request: Request,
    file: UploadFile = File(..., description="Document to ingest (PDF, HTML, MD, TXT)."),
    tags: str = Form(
        default="",
        description="Comma-separated metadata tags to attach to all chunks.",
    ),
    doc_id: Optional[str] = Form(
        default=None,
        description="Optional document ID override; defaults to filename stem.",
    ),
) -> IngestResponse:
    """Ingest a document file into the vector store.

    Accepts multipart/form-data with the document file and optional metadata.
    Ingestion is idempotent: re-uploading the same file produces no duplicates.

    Args:
        file: The uploaded document file.
        tags: Comma-separated tag string (e.g. "finance,quarterly,2024").
        doc_id: Optional override for the document identifier.

    Returns:
        Ingestion statistics including chunk counts and elapsed time.
    """
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]

    # Stream upload to a temp file to avoid RAM buffering of large files
    suffix = Path(file.filename or "upload").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        pipeline: IngestionPipeline = request.app.state.ingestion_pipeline
        stats = pipeline.ingest_file(
            file_path=tmp_path,
            tags=tag_list,
            doc_id=doc_id or Path(file.filename or "upload").stem,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Ingestion failed for '{file.filename}': {exc}")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)  # Always clean up temp file

    return IngestResponse(
        filename=file.filename or "unknown",
        total_chunks=stats["total_chunks"],
        new_chunks=stats["new_chunks"],
        skipped_chunks=stats["skipped_chunks"],
        file_type=stats["file_type"],
        elapsed_ms=stats["elapsed_ms"],
    )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_endpoint(request: Request, body: QueryRequest) -> QueryResponse:
    """Answer a natural language question using RAG.

    Retrieves the most relevant context chunks from the vector store and
    generates a grounded, cited answer via the configured LLM.

    Args:
        body: QueryRequest with the question and optional parameters.

    Returns:
        QueryResponse with the answer, citations, latency, and token usage.
    """
    logger.info(
        f"Query received: top_k={body.top_k}, "
        f"filter={body.metadata_filter!r}, "
        f"query={body.query[:80]!r}"
    )

    rag: RAGPipeline = request.app.state.rag_pipeline
    try:
        result = rag.query(
            query_text=body.query,
            top_k=body.top_k,
            metadata_filter=body.metadata_filter,
            similarity_threshold=body.similarity_threshold,
        )
    except Exception as exc:
        logger.error(f"RAG query failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Query error: {exc}")

    logger.info(
        f"Query served | "
        f"retrieval={result['retrieval_latency_ms']:.0f}ms | "
        f"generation={result['generation_latency_ms']:.0f}ms | "
        f"cost=${result['estimated_cost_usd']:.6f}"
    )

    return QueryResponse(
        answer=result["answer"],
        citations=[CitationModel(**c) for c in result["citations"]],
        chunks_used=result["chunks_used"],
        retrieval_latency_ms=result["retrieval_latency_ms"],
        generation_latency_ms=result["generation_latency_ms"],
        total_latency_ms=result["total_latency_ms"],
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
        estimated_cost_usd=result["estimated_cost_usd"],
        citation_valid=result["citation_valid"],
        hallucinated_citations=result["hallucinated_citations"],
    )


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,  # Disable reload in production to avoid memory leaks
        log_level=settings.log_level.lower(),
    )

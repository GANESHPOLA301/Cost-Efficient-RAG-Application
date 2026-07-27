"""
eval/cost_analysis.py — Storage cost model for the embedded LanceDB vector store.

This module computes the actual disk footprint of vector data at three scales
and compares it against estimated managed vector database costs.

All assumptions are stated as named constants with inline comments so the
model is fully transparent and auditable.

Output: results/cost_benchmark_table.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logger import logger


# ==============================================================================
# ASSUMPTIONS (all editable)
# ==============================================================================

# --- Vector Configuration ---
EMBEDDING_DIM: int = 384              # all-MiniLM-L6-v2 output dimensionality
BYTES_PER_FLOAT: int = 4              # float32 = 4 bytes per component
VECTOR_BYTES: int = EMBEDDING_DIM * BYTES_PER_FLOAT  # = 1536 bytes per vector

# --- Metadata Overhead (per chunk) ---
# Estimated per-chunk overhead: chunk_id (64 B) + doc_id (64 B) + source_path (128 B)
# + file_type (8 B) + chunk_index (4 B) + text (avg 512 chars ≈ 512 B) + tags (avg 32 B)
# + LanceDB column headers / row markers ≈ 100 B
METADATA_BYTES_PER_CHUNK: int = 912   # Conservative estimate in bytes

# --- Storage Pricing (USD per GB per month) ---
# AWS S3 Standard: $0.023/GB/month (us-east-1, 2024)
# Assumption: LanceDB files stored on S3/GCS-backed EBS or local disk
STORAGE_COST_PER_GB_PER_MONTH: float = 0.023

# --- Query Volume Assumption (for managed DB comparison) ---
QUERIES_PER_MONTH: int = 100_000      # Typical SME workload

# --- LanceDB Columnar Compression Ratio ---
# LanceDB uses Lance format with zstd compression; typical ratio ~1.5x for float32 vectors
LANCEDB_COMPRESSION_RATIO: float = 1.5  # Effective storage is / ratio

# --- Scale Points ---
SCALE_POINTS: list[int] = [100_000, 1_000_000, 10_000_000]

# ==============================================================================
# Managed Vector DB Baseline Pricing Tiers (as of 2024)
# Sources: Pinecone (pinecone.io/pricing), Weaviate Cloud (weaviate.io/pricing),
#          Qdrant Cloud (qdrant.tech/pricing) — all approximations.
# Assumption: Minimum reserved pod/cluster to handle specified query volume.
# ==============================================================================

MANAGED_DB_TIERS: list[dict[str, Any]] = [
    {
        "provider": "Pinecone Starter",
        "max_vectors": 100_000,
        "monthly_usd": 0.0,     # Free tier (but 1 index, shared infra, no SLA)
        "note": "Free but shared; limited to 100K vectors, 1 index, no SLA",
    },
    {
        "provider": "Pinecone Standard (s1 pod)",
        "max_vectors": 1_000_000,
        "monthly_usd": 70.0,    # ~$0.096/hr × 730hrs for s1.x1 pod
        "note": "Dedicated s1.x1 pod; ~1M 768-dim vectors, SLA 99.9%",
    },
    {
        "provider": "Pinecone Standard (p2 pod)",
        "max_vectors": 5_000_000,
        "monthly_usd": 280.0,   # ~$0.384/hr × 730hrs for p2.x1 pod
        "note": "Dedicated p2.x1 pod; 5M+ vectors, low-latency SSD",
    },
    {
        "provider": "Weaviate Cloud (Standard)",
        "max_vectors": 1_000_000,
        "monthly_usd": 25.0,    # Sandboxes are free; Standard starts at ~$25/mo
        "note": "Managed Weaviate; 1M vectors at Standard tier with basic SLA",
    },
    {
        "provider": "Weaviate Cloud (Business)",
        "max_vectors": 10_000_000,
        "monthly_usd": 350.0,   # Enterprise-tier estimate
        "note": "Business Critical tier; 10M+ vectors, private cluster",
    },
    {
        "provider": "Qdrant Cloud (Free)",
        "max_vectors": 1_000_000,
        "monthly_usd": 0.0,     # 1 free cluster with 1GB RAM
        "note": "Free tier; 1 cluster, 1GB RAM, ~1M 384-dim vectors",
    },
    {
        "provider": "Qdrant Cloud (Starter)",
        "max_vectors": 5_000_000,
        "monthly_usd": 25.0,    # 2GB RAM cluster
        "note": "Starter cluster; 2GB RAM, suitable for ~2–5M vectors",
    },
]


# ==============================================================================
# Computation Functions
# ==============================================================================

def compute_lancedb_storage(num_vectors: int) -> dict[str, Any]:
    """Compute LanceDB disk footprint and monthly cost for a given vector count.

    Args:
        num_vectors: Number of vectors to store.

    Returns:
        Dict with raw_vector_gb, metadata_gb, total_raw_gb, compressed_gb,
        monthly_storage_usd, and all component byte counts.
    """
    raw_vector_bytes = num_vectors * VECTOR_BYTES
    raw_metadata_bytes = num_vectors * METADATA_BYTES_PER_CHUNK
    total_raw_bytes = raw_vector_bytes + raw_metadata_bytes

    # Apply LanceDB compression
    compressed_bytes = total_raw_bytes / LANCEDB_COMPRESSION_RATIO

    def to_gb(b: int | float) -> float:
        return round(b / (1024 ** 3), 4)

    compressed_gb = to_gb(compressed_bytes)
    monthly_cost = round(compressed_gb * STORAGE_COST_PER_GB_PER_MONTH, 4)

    return {
        "num_vectors": num_vectors,
        "raw_vector_bytes": raw_vector_bytes,
        "raw_metadata_bytes": raw_metadata_bytes,
        "total_raw_bytes": total_raw_bytes,
        "raw_vector_gb": to_gb(raw_vector_bytes),
        "raw_metadata_gb": to_gb(raw_metadata_bytes),
        "total_raw_gb": to_gb(total_raw_bytes),
        "compressed_gb": compressed_gb,
        "monthly_storage_usd": monthly_cost,
        "compression_ratio": LANCEDB_COMPRESSION_RATIO,
        "storage_cost_per_gb": STORAGE_COST_PER_GB_PER_MONTH,
    }


def find_comparable_managed_cost(num_vectors: int) -> dict[str, Any]:
    """Find the cheapest managed DB tier that can handle the given vector count.

    Args:
        num_vectors: Required vector capacity.

    Returns:
        Dict with provider name, monthly cost, and notes.
    """
    eligible = [
        t for t in MANAGED_DB_TIERS
        if t["max_vectors"] >= num_vectors
    ]
    if not eligible:
        return {
            "provider": "No standard tier supports this scale",
            "monthly_usd": float("inf"),
            "note": "Would require custom enterprise contract",
        }
    # Pick the cheapest eligible tier (excluding $0 tiers that have severe restrictions)
    paid_eligible = [t for t in eligible if t["monthly_usd"] > 0]
    if not paid_eligible:
        return min(eligible, key=lambda t: t["monthly_usd"])
    return min(paid_eligible, key=lambda t: t["monthly_usd"])


def compute_savings_pct(lancedb_cost: float, managed_cost: float) -> str:
    """Compute percentage savings of LanceDB vs managed DB.

    Args:
        lancedb_cost: Monthly USD for LanceDB storage.
        managed_cost: Monthly USD for comparable managed DB.

    Returns:
        Formatted percentage string, e.g. '99.94%'.
    """
    if managed_cost == 0:
        return "N/A (both free)"
    if math.isinf(managed_cost):
        return ">99.99%"
    savings = ((managed_cost - lancedb_cost) / managed_cost) * 100
    return f"{savings:.2f}%"


def generate_markdown_table(scale_results: list[dict[str, Any]]) -> str:
    """Generate the markdown cost comparison table.

    Args:
        scale_results: List of per-scale result dicts.

    Returns:
        Formatted markdown string.
    """
    lines = [
        "# LanceDB vs Managed Vector DB — Cost Comparison",
        "",
        "> Generated by `eval/cost_analysis.py`",
        "",
        "## Assumptions",
        "",
        f"| Parameter | Value |",
        f"|-----------|-------|",
        f"| Embedding dimension | {EMBEDDING_DIM} (all-MiniLM-L6-v2) |",
        f"| Bytes per vector (float32) | {VECTOR_BYTES:,} bytes |",
        f"| Metadata overhead per chunk | {METADATA_BYTES_PER_CHUNK:,} bytes |",
        f"| LanceDB compression ratio | {LANCEDB_COMPRESSION_RATIO}× (zstd) |",
        f"| Storage price (S3 Standard) | ${STORAGE_COST_PER_GB_PER_MONTH}/GB/month |",
        f"| Query volume (for context) | {QUERIES_PER_MONTH:,} queries/month |",
        "",
        "## Storage Cost Model",
        "",
        "| Scale | Raw Vectors | Metadata | Total Raw | Compressed | LanceDB $/mo |",
        "|-------|-------------|----------|-----------|------------|--------------|",
    ]

    for r in scale_results:
        ldb = r["lancedb"]
        lines.append(
            f"| {ldb['num_vectors']:>10,} | "
            f"{ldb['raw_vector_gb']:.3f} GB | "
            f"{ldb['raw_metadata_gb']:.3f} GB | "
            f"{ldb['total_raw_gb']:.3f} GB | "
            f"{ldb['compressed_gb']:.3f} GB | "
            f"**${ldb['monthly_storage_usd']:.4f}** |"
        )

    lines += [
        "",
        "## Cost Comparison vs Managed Vector Databases",
        "",
        "| Scale | LanceDB $/mo | Managed DB | Managed $/mo | Savings | Notes |",
        "|-------|--------------|------------|--------------|---------|-------|",
    ]

    for r in scale_results:
        ldb = r["lancedb"]
        mgd = r["managed_comparable"]
        savings = compute_savings_pct(ldb["monthly_storage_usd"], mgd["monthly_usd"])
        lines.append(
            f"| {ldb['num_vectors']:>10,} | "
            f"${ldb['monthly_storage_usd']:.4f} | "
            f"{mgd['provider']} | "
            f"${mgd['monthly_usd']:,.2f} | "
            f"**{savings}** | "
            f"{mgd.get('note', '')[:60]} |"
        )

    lines += [
        "",
        "## Key Takeaways",
        "",
        "1. **Zero idle compute cost**: LanceDB runs in-process — no server to keep alive.",
        "2. **Storage-only billing**: You pay only for disk/object-store bytes written.",
        "3. **Linear scaling**: Cost grows linearly with vector count, not with query volume.",
        "4. **Trade-off**: LanceDB lacks built-in replication, multi-tenancy, and managed backups.",
        "   For production at >10M vectors with strict SLAs, a managed DB may be justified.",
        "",
        "## Managed DB Tier Reference",
        "",
        "| Provider | Max Vectors | Monthly USD | Notes |",
        "|----------|-------------|-------------|-------|",
    ]

    for tier in MANAGED_DB_TIERS:
        lines.append(
            f"| {tier['provider']} | "
            f"{tier['max_vectors']:,} | "
            f"${tier['monthly_usd']:.2f} | "
            f"{tier['note']} |"
        )

    lines.append("")
    lines.append(
        "> *All managed DB prices are estimates based on public pricing pages as of 2024. "
        "Actual costs depend on query volume, replication factor, and negotiated contracts.*"
    )

    return "\n".join(lines)


def run_cost_analysis() -> dict[str, Any]:
    """Run the full cost analysis and persist results.

    Returns:
        Dict containing scale_results and the markdown table string.
    """
    scale_results = []
    for num_vectors in SCALE_POINTS:
        lancedb_storage = compute_lancedb_storage(num_vectors)
        managed_comparable = find_comparable_managed_cost(num_vectors)
        scale_results.append({
            "lancedb": lancedb_storage,
            "managed_comparable": managed_comparable,
        })
        logger.info(
            f"Scale {num_vectors:,}: "
            f"LanceDB=${lancedb_storage['monthly_storage_usd']:.4f}/mo, "
            f"Managed={managed_comparable['provider']} "
            f"${managed_comparable['monthly_usd']:.2f}/mo, "
            f"savings={compute_savings_pct(lancedb_storage['monthly_storage_usd'], managed_comparable['monthly_usd'])}"
        )

    markdown_table = generate_markdown_table(scale_results)

    # Persist markdown
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)
    md_path = output_dir / "cost_benchmark_table.md"
    md_path.write_text(markdown_table, encoding="utf-8")
    logger.info(f"Cost benchmark table written to {md_path}")

    # Persist JSON
    json_path = output_dir / "eval_results.json"
    try:
        with open(json_path) as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}
    existing["cost_analysis"] = {
        "scale_results": scale_results,
        "assumptions": {
            "embedding_dim": EMBEDDING_DIM,
            "bytes_per_float": BYTES_PER_FLOAT,
            "vector_bytes": VECTOR_BYTES,
            "metadata_bytes_per_chunk": METADATA_BYTES_PER_CHUNK,
            "storage_cost_per_gb_per_month": STORAGE_COST_PER_GB_PER_MONTH,
            "lancedb_compression_ratio": LANCEDB_COMPRESSION_RATIO,
        },
    }
    with open(json_path, "w") as f:
        json.dump(existing, f, indent=2, default=str)
    logger.info(f"Cost analysis JSON written to {json_path}")

    return {"scale_results": scale_results, "markdown": markdown_table}


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_cost_analysis()
    print("\n" + results["markdown"])

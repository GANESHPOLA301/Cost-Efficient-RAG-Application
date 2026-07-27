"""
eval/evaluate_retrieval.py — Retrieval quality evaluation harness.

All metrics are implemented from scratch so the mathematics are fully
auditable and there is no black-box library dependency.

Metrics implemented:
  - Recall@k      : fraction of relevant chunks appearing in top-k results
  - Hit Rate      : 1 if any relevant chunk appears in top-k, else 0 (average = Hit Rate@k)
  - MRR           : Mean Reciprocal Rank — 1/rank of first relevant chunk
  - nDCG@k        : Normalised Discounted Cumulative Gain
  - Context Precision : precision of the context (fraction of top-k that are relevant)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

# Add project root to path so we can import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logger import logger


# ── Individual Metric Functions ───────────────────────────────────────────────

def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Recall@k: fraction of relevant items found in top-k results.

    Formula: |retrieved[:k] ∩ relevant| / |relevant|

    Args:
        retrieved_ids: Ordered list of retrieved chunk_ids (most relevant first).
        relevant_ids: Ground-truth set of relevant chunk_ids.
        k: Cutoff rank.

    Returns:
        Recall@k in [0.0, 1.0]. Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0
    top_k_ids = set(retrieved_ids[:k])
    return len(top_k_ids & relevant_ids) / len(relevant_ids)


def hit_rate_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Hit Rate@k: 1.0 if any relevant chunk is in top-k, else 0.0.

    This is a binary variant of Recall@k that treats retrieval as a success
    if at least one relevant document is found, regardless of how many.

    Args:
        retrieved_ids: Ordered list of retrieved chunk_ids.
        relevant_ids: Ground-truth set of relevant chunk_ids.
        k: Cutoff rank.

    Returns:
        1.0 if there is at least one hit, 0.0 otherwise.
    """
    if not relevant_ids:
        return 0.0
    top_k_set = set(retrieved_ids[:k])
    return 1.0 if top_k_set & relevant_ids else 0.0


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Compute Reciprocal Rank for a single query.

    Formula: 1 / rank_of_first_relevant_item (1-indexed), or 0.0 if none found.

    Args:
        retrieved_ids: Ordered list of retrieved chunk_ids (rank 1 = index 0).
        relevant_ids: Ground-truth set of relevant chunk_ids.

    Returns:
        Reciprocal rank in (0.0, 1.0].
    """
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def dcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain @k with binary relevance labels.

    Formula: Σ_{i=1}^{k}  rel_i / log2(i + 1)
    where rel_i = 1 if retrieved_ids[i-1] ∈ relevant_ids else 0.

    Args:
        retrieved_ids: Ordered list of retrieved chunk_ids.
        relevant_ids: Ground-truth set of relevant chunk_ids.
        k: Cutoff rank.

    Returns:
        DCG@k value (≥ 0.0).
    """
    dcg = 0.0
    for i, chunk_id in enumerate(retrieved_ids[:k], start=1):
        rel = 1.0 if chunk_id in relevant_ids else 0.0
        dcg += rel / math.log2(i + 1)
    return dcg


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Normalised DCG@k with binary relevance labels.

    Formula: DCG@k / IDCG@k
    where IDCG@k is the ideal DCG (all relevant items ranked first).

    Args:
        retrieved_ids: Ordered list of retrieved chunk_ids.
        relevant_ids: Ground-truth set of relevant chunk_ids.
        k: Cutoff rank.

    Returns:
        nDCG@k in [0.0, 1.0]. Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0

    actual_dcg = dcg_at_k(retrieved_ids, relevant_ids, k)

    # Ideal DCG: place all relevant docs at the top ranks
    ideal_retrieved = list(relevant_ids) + ["__non_relevant__"] * (k - len(relevant_ids))
    ideal_dcg = dcg_at_k(ideal_retrieved, relevant_ids, k)

    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def context_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Context Precision@k: fraction of top-k chunks that are relevant.

    This measures the signal-to-noise ratio of the retrieved context window.
    A high Context Precision means fewer irrelevant chunks are fed to the LLM,
    reducing prompt tokens and improving answer quality.

    Formula: |retrieved[:k] ∩ relevant| / k

    Args:
        retrieved_ids: Ordered list of retrieved chunk_ids.
        relevant_ids: Ground-truth set of relevant chunk_ids.
        k: Cutoff rank.

    Returns:
        Context Precision@k in [0.0, 1.0].
    """
    if k == 0:
        return 0.0
    top_k_relevant = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return top_k_relevant / k


# ── Aggregate Evaluator ───────────────────────────────────────────────────────

def evaluate_retrieval(
    eval_dataset_path: Path,
    retrieved_results: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """Run all retrieval metrics over a set of queries and aggregate the scores.

    Args:
        eval_dataset_path: Path to data/eval_dataset.json.
        retrieved_results: List of dicts, each containing:
            - 'id': Question ID matching the eval dataset.
            - 'retrieved_chunk_ids': Ordered list of retrieved chunk_ids.
        k: Cutoff rank for all @k metrics.

    Returns:
        Dict with per-question scores and macro-averaged summary statistics.
    """
    with open(eval_dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Index eval questions by ID
    questions: dict[str, dict] = {q["id"]: q for q in dataset["questions"]}

    # Index retrieved results by question ID
    retrieved_by_id: dict[str, list[str]] = {
        r["id"]: r["retrieved_chunk_ids"] for r in retrieved_results
    }

    per_question_scores: list[dict[str, Any]] = []
    aggregate: dict[str, list[float]] = {
        "recall_at_k": [],
        "hit_rate_at_k": [],
        "mrr": [],
        "ndcg_at_k": [],
        "context_precision_at_k": [],
    }

    for qid, question in questions.items():
        relevant_ids: set[str] = set(question.get("relevant_chunk_ids", []))
        retrieved_ids: list[str] = retrieved_by_id.get(qid, [])

        scores = {
            "id": qid,
            "question": question["question"][:80],
            "relevant_count": len(relevant_ids),
            "retrieved_count": len(retrieved_ids),
            "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
            "hit_rate_at_k": hit_rate_at_k(retrieved_ids, relevant_ids, k),
            "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
            "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant_ids, k),
            "context_precision_at_k": context_precision_at_k(retrieved_ids, relevant_ids, k),
        }
        per_question_scores.append(scores)

        for metric in aggregate:
            aggregate[metric].append(scores[metric])

    # Macro-average across all questions
    summary: dict[str, float] = {
        metric: round(sum(vals) / len(vals), 4) if vals else 0.0
        for metric, vals in aggregate.items()
    }

    logger.info(
        f"Retrieval evaluation complete (k={k}) | "
        + " | ".join(f"{m}={v:.4f}" for m, v in summary.items())
    )

    return {
        "k": k,
        "num_questions": len(questions),
        "per_question": per_question_scores,
        "summary": summary,
    }


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Usage:
        python eval/evaluate_retrieval.py

    This script runs a demo evaluation using synthetic retrieval results
    that match the eval dataset structure. In production, replace
    `simulated_results` with actual retrieval output from the RAG pipeline.
    """
    eval_path = Path(__file__).parent.parent / "data" / "eval_dataset.json"

    with open(eval_path) as f:
        ds = json.load(f)

    # Simulate retrieval: for each question, "retrieve" the correct chunks
    # plus one irrelevant chunk to test metric correctness
    simulated_results = []
    for q in ds["questions"]:
        relevant = q.get("relevant_chunk_ids", [])
        # Simulate top-5: correct chunks first, then padding
        retrieved = relevant + [f"irrelevant_chunk_{i}" for i in range(5 - len(relevant))]
        simulated_results.append({
            "id": q["id"],
            "retrieved_chunk_ids": retrieved[:5],
        })

    results = evaluate_retrieval(eval_path, simulated_results, k=5)

    print("\n=== Retrieval Evaluation Summary (k=5) ===")
    for metric, value in results["summary"].items():
        print(f"  {metric:<30}: {value:.4f}")

    # Persist to results/
    output_path = Path(__file__).parent.parent / "results" / "eval_results.json"
    output_path.parent.mkdir(exist_ok=True)

    try:
        with open(output_path) as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}

    existing["retrieval_eval"] = results
    with open(output_path, "w") as f:
        json.dump(existing, f, indent=2, default=str)

    print(f"\nResults persisted to: {output_path}")

"""
tests/test_metrics.py — Unit tests for retrieval evaluation metrics.

Every test verifies the metric against a hand-computed expected value so
the math can be reviewed without running the full RAG pipeline.

Metric formulae (binary relevance):
  Recall@k    = |retrieved[:k] ∩ relevant| / |relevant|
  Hit Rate@k  = 1 if |retrieved[:k] ∩ relevant| > 0 else 0
  RR          = 1 / rank_of_first_relevant  (or 0 if none)
  DCG@k       = Σ_{i=1}^{k} rel_i / log2(i+1)
  nDCG@k      = DCG@k / IDCG@k
  CP@k        = |retrieved[:k] ∩ relevant| / k
"""

from __future__ import annotations

import math

import pytest

from eval.evaluate_retrieval import (
    context_precision_at_k,
    dcg_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


# ── Recall@k Tests ────────────────────────────────────────────────────────────

class TestRecallAtK:
    """Hand-computed Recall@k tests."""

    def test_perfect_recall(self) -> None:
        """All relevant docs retrieved → Recall@k = 1.0."""
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = {"a", "b", "c"}
        # |{a,b,c} ∩ {a,b,c}| / |{a,b,c}| = 3/3 = 1.0
        assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)

    def test_partial_recall(self) -> None:
        """Two of three relevant docs retrieved → Recall@k = 2/3."""
        retrieved = ["a", "x", "b", "y", "z"]
        relevant = {"a", "b", "c"}
        # |{a,b} ∩ {a,b,c}| / |{a,b,c}| = 2/3 ≈ 0.6667
        assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 3, abs=1e-6)

    def test_zero_recall(self) -> None:
        """No relevant docs in retrieved set → Recall@k = 0.0."""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.0)

    def test_cutoff_excludes_later_relevant(self) -> None:
        """Relevant doc at position k+1 must NOT contribute to Recall@k."""
        retrieved = ["x", "y", "a"]   # 'a' is at index 2 (rank 3)
        relevant = {"a"}
        # k=2: retrieved[:2] = ["x","y"] — 'a' is excluded
        assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.0)
        # k=3: retrieved[:3] = ["x","y","a"] — 'a' is included
        assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)

    def test_empty_relevant_returns_zero(self) -> None:
        """With no relevant documents defined, recall is 0 (not division by zero)."""
        assert recall_at_k(["a", "b"], set(), k=5) == pytest.approx(0.0)


# ── Hit Rate@k Tests ──────────────────────────────────────────────────────────

class TestHitRateAtK:
    """Hand-computed Hit Rate@k tests."""

    def test_hit_when_relevant_at_rank_1(self) -> None:
        """Relevant doc at rank 1 → Hit = 1.0."""
        assert hit_rate_at_k(["a", "b", "c"], {"a"}, k=5) == 1.0

    def test_hit_when_relevant_at_rank_k(self) -> None:
        """Relevant doc exactly at rank k → Hit = 1.0."""
        assert hit_rate_at_k(["x", "y", "a"], {"a"}, k=3) == 1.0

    def test_no_hit_when_relevant_beyond_k(self) -> None:
        """Relevant doc at rank k+1 → Hit = 0.0."""
        assert hit_rate_at_k(["x", "y", "z", "a"], {"a"}, k=3) == 0.0

    def test_no_hit_on_empty_retrieval(self) -> None:
        """Empty retrieved list → Hit = 0.0."""
        assert hit_rate_at_k([], {"a"}, k=5) == 0.0


# ── MRR Tests ─────────────────────────────────────────────────────────────────

class TestReciprocalRank:
    """Hand-computed MRR tests."""

    def test_relevant_at_rank_1(self) -> None:
        """First item is relevant → RR = 1/1 = 1.0."""
        assert reciprocal_rank(["a", "b", "c"], {"a"}) == pytest.approx(1.0)

    def test_relevant_at_rank_2(self) -> None:
        """Relevant at rank 2 → RR = 1/2 = 0.5."""
        assert reciprocal_rank(["x", "a", "b"], {"a"}) == pytest.approx(0.5)

    def test_relevant_at_rank_5(self) -> None:
        """Relevant at rank 5 → RR = 1/5 = 0.2."""
        retrieved = ["x1", "x2", "x3", "x4", "a"]
        assert reciprocal_rank(retrieved, {"a"}) == pytest.approx(0.2)

    def test_no_relevant_returns_zero(self) -> None:
        """No relevant item → RR = 0.0."""
        assert reciprocal_rank(["x", "y", "z"], {"a"}) == pytest.approx(0.0)

    def test_takes_first_relevant_rank(self) -> None:
        """When multiple relevant items, use the FIRST one's rank."""
        # 'a' is at rank 2, 'b' is at rank 4
        retrieved = ["x", "a", "y", "b"]
        # RR = 1/2 = 0.5 (not 1/4)
        assert reciprocal_rank(retrieved, {"a", "b"}) == pytest.approx(0.5)


# ── DCG@k Tests ───────────────────────────────────────────────────────────────

class TestDCGAtK:
    """Hand-computed DCG@k tests with binary relevance."""

    def test_single_relevant_at_rank_1(self) -> None:
        """DCG@1 with relevant at rank 1 = 1.0/log2(2) = 1.0."""
        # rel_1 = 1, log2(1+1) = 1, DCG = 1/1 = 1.0
        result = dcg_at_k(["a"], {"a"}, k=1)
        assert result == pytest.approx(1.0)

    def test_single_relevant_at_rank_2(self) -> None:
        """DCG@2 with relevant at rank 2 = 1.0/log2(3) ≈ 0.6309."""
        # rel_1 = 0, rel_2 = 1 → DCG = 0 + 1/log2(3) ≈ 0.6309
        result = dcg_at_k(["x", "a"], {"a"}, k=2)
        assert result == pytest.approx(1.0 / math.log2(3), abs=1e-6)

    def test_two_relevant_docs(self) -> None:
        """DCG@2 with both relevant: rel_1/log2(2) + rel_2/log2(3) = 1 + 0.6309 = 1.6309."""
        result = dcg_at_k(["a", "b"], {"a", "b"}, k=2)
        expected = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        assert result == pytest.approx(expected, abs=1e-6)

    def test_irrelevant_does_not_contribute(self) -> None:
        """Irrelevant documents add 0 to DCG."""
        result = dcg_at_k(["x", "y", "z"], {"a"}, k=3)
        assert result == pytest.approx(0.0)


# ── nDCG@k Tests ──────────────────────────────────────────────────────────────

class TestNDCGAtK:
    """Hand-computed nDCG@k tests."""

    def test_perfect_ranking(self) -> None:
        """Relevant docs at top ranks → nDCG = 1.0."""
        # retrieved = [a, b, c], relevant = {a, b, c}
        # DCG = 1/log2(2) + 1/log2(3) + 1/log2(4)
        # IDCG = same (ideal = same ranking)
        # nDCG = DCG/IDCG = 1.0
        result = ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3)
        assert result == pytest.approx(1.0, abs=1e-6)

    def test_worst_ranking(self) -> None:
        """All relevant docs after cutoff k → nDCG@k = 0.0."""
        result = ndcg_at_k(["x", "y", "z"], {"a", "b"}, k=3)
        assert result == pytest.approx(0.0)

    def test_partial_ranking(self) -> None:
        """Relevant doc at rank 2 instead of rank 1 → nDCG < 1.0."""
        # retrieved = [x, a], relevant = {a}
        # DCG@2 = 0 + 1/log2(3) ≈ 0.6309
        # IDCG@2 = 1/log2(2) = 1.0 (ideal: 'a' at rank 1)
        # nDCG = 0.6309 / 1.0 = 0.6309
        result = ndcg_at_k(["x", "a"], {"a"}, k=2)
        expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
        assert result == pytest.approx(expected, abs=1e-6)

    def test_empty_relevant_returns_zero(self) -> None:
        """No relevant documents → nDCG = 0.0 (not NaN)."""
        result = ndcg_at_k(["a", "b"], set(), k=5)
        assert result == pytest.approx(0.0)


# ── Context Precision@k Tests ─────────────────────────────────────────────────

class TestContextPrecisionAtK:
    """Hand-computed Context Precision@k tests."""

    def test_all_relevant(self) -> None:
        """All top-k chunks relevant → CP@k = 1.0."""
        result = context_precision_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3)
        assert result == pytest.approx(1.0)

    def test_none_relevant(self) -> None:
        """No chunks relevant → CP@k = 0.0."""
        result = context_precision_at_k(["x", "y", "z"], {"a", "b"}, k=3)
        assert result == pytest.approx(0.0)

    def test_half_relevant(self) -> None:
        """2 out of 4 chunks relevant → CP@4 = 0.5."""
        result = context_precision_at_k(["a", "x", "b", "y"], {"a", "b"}, k=4)
        assert result == pytest.approx(0.5)

    def test_cutoff_determines_denominator(self) -> None:
        """The denominator is k, not the total retrieved count."""
        # retrieved[:3] has 1 relevant out of 3
        result = context_precision_at_k(["a", "x", "y", "b", "z"], {"a", "b"}, k=3)
        assert result == pytest.approx(1 / 3, abs=1e-6)

    def test_k_zero_returns_zero(self) -> None:
        """k=0 should not cause division by zero."""
        result = context_precision_at_k(["a", "b"], {"a"}, k=0)
        assert result == pytest.approx(0.0)


# ── Aggregate evaluate_retrieval Tests ───────────────────────────────────────

class TestEvaluateRetrievalAggregation:
    """Test the aggregate evaluation function using a minimal dataset."""

    def test_aggregate_with_perfect_retrieval(self, tmp_path) -> None:
        """With perfect retrieval, all metrics should be 1.0."""
        from eval.evaluate_retrieval import evaluate_retrieval

        # Create a minimal eval dataset
        dataset = {
            "questions": [
                {
                    "id": "q1",
                    "question": "Test question 1?",
                    "ground_truth_answer": "Answer 1",
                    "relevant_chunk_ids": ["c1", "c2"],
                },
                {
                    "id": "q2",
                    "question": "Test question 2?",
                    "ground_truth_answer": "Answer 2",
                    "relevant_chunk_ids": ["c3"],
                },
            ]
        }
        dataset_path = tmp_path / "eval_dataset.json"
        import json
        dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

        retrieved = [
            {"id": "q1", "retrieved_chunk_ids": ["c1", "c2", "x", "y", "z"]},
            {"id": "q2", "retrieved_chunk_ids": ["c3", "a", "b", "d", "e"]},
        ]

        results = evaluate_retrieval(dataset_path, retrieved, k=5)
        summary = results["summary"]

        assert summary["recall_at_k"] == pytest.approx(1.0)
        assert summary["hit_rate_at_k"] == pytest.approx(1.0)
        assert summary["mrr"] == pytest.approx(1.0)
        assert summary["ndcg_at_k"] == pytest.approx(1.0)

    def test_aggregate_with_zero_retrieval(self, tmp_path) -> None:
        """With no matching retrievals, all metrics should be 0.0."""
        from eval.evaluate_retrieval import evaluate_retrieval
        import json

        dataset = {
            "questions": [
                {
                    "id": "q1",
                    "question": "Test?",
                    "ground_truth_answer": "A",
                    "relevant_chunk_ids": ["c1"],
                }
            ]
        }
        dataset_path = tmp_path / "eval_dataset.json"
        dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

        retrieved = [{"id": "q1", "retrieved_chunk_ids": ["x", "y", "z"]}]
        results = evaluate_retrieval(dataset_path, retrieved, k=5)
        summary = results["summary"]

        assert summary["recall_at_k"] == pytest.approx(0.0)
        assert summary["hit_rate_at_k"] == pytest.approx(0.0)
        assert summary["mrr"] == pytest.approx(0.0)
        assert summary["ndcg_at_k"] == pytest.approx(0.0)

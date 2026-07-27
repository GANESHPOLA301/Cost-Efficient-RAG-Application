"""
eval/evaluate_answer.py — LLM-as-a-judge answer quality evaluation.

Design decisions:
  - Two scoring dimensions: Faithfulness (grounded in context?) and
    Answer Relevance (addresses the question?), rated 1–5 with rationale.
  - Pydantic v2 model for the judge's structured output ensures type safety
    and makes the scoring schema self-documenting.
  - temperature=0 for the judge call maximises scoring consistency.
  - Raw results (including rationale strings) are persisted for auditability.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_settings
from src.logger import logger


# ── Pydantic Models ───────────────────────────────────────────────────────────

class FaithfulnessScore(BaseModel):
    """Score for the Faithfulness / Groundedness dimension."""

    score: int = Field(
        ...,
        ge=1,
        le=5,
        description=(
            "1=completely ungrounded, 5=every claim directly supported by context."
        ),
    )
    rationale: str = Field(
        ...,
        min_length=10,
        description="One-paragraph justification for the score.",
    )

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score(cls, v: Any) -> int:
        """Coerce string scores to int for robustness against LLM output variation."""
        return int(v)


class RelevanceScore(BaseModel):
    """Score for the Answer Relevance dimension."""

    score: int = Field(
        ...,
        ge=1,
        le=5,
        description="1=completely off-topic, 5=fully addresses all aspects of the question.",
    )
    rationale: str = Field(
        ...,
        min_length=10,
        description="One-paragraph justification for the score.",
    )

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score(cls, v: Any) -> int:
        return int(v)


class JudgeEvaluation(BaseModel):
    """Full structured output from the LLM judge for a single QA pair."""

    question_id: str
    faithfulness: FaithfulnessScore
    answer_relevance: RelevanceScore
    overall_score: float = Field(
        ...,
        ge=1.0,
        le=5.0,
        description="Simple average of faithfulness and relevance scores.",
    )
    judge_model: str
    eval_latency_ms: float


# ── Judge Prompt ──────────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for Retrieval-Augmented Generation (RAG) systems.
Your task is to evaluate the quality of a generated answer on two dimensions.

Respond ONLY with a valid JSON object in exactly this schema:
{
  "faithfulness": {
    "score": <integer 1-5>,
    "rationale": "<string>"
  },
  "answer_relevance": {
    "score": <integer 1-5>,
    "rationale": "<string>"
  }
}

SCORING RUBRIC:

Faithfulness (Groundedness) — Does the answer contain ONLY claims supported by the provided context?
  5: Every factual claim is directly supported by the context. No unsupported statements.
  4: Nearly all claims supported; one minor unsupported statement present.
  3: Most claims supported but there are notable gaps or inferences beyond the context.
  2: Several claims are unsupported or speculative.
  1: Answer is largely or completely fabricated / hallucinated.

Answer Relevance — Does the answer directly address the question asked?
  5: Fully addresses all aspects of the question, concisely and accurately.
  4: Addresses the main question; misses one minor sub-aspect.
  3: Partially addresses the question; core answer present but incomplete.
  2: Tangentially related; does not directly answer what was asked.
  1: Completely off-topic or refuses to answer without justification."""


JUDGE_USER_TEMPLATE = """QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

GROUND TRUTH ANSWER (for reference only — do NOT penalise stylistic differences):
{ground_truth}

Evaluate the GENERATED ANSWER against the RETRIEVED CONTEXT on the two dimensions above.
Return your evaluation as a JSON object."""


# ── Judge Evaluator ───────────────────────────────────────────────────────────

class AnswerEvaluator:
    """LLM-as-a-judge evaluator for RAG answer quality.

    Scores each answer on Faithfulness and Answer Relevance using a
    structured prompt and parses the response into a typed Pydantic model.
    """

    def __init__(self) -> None:
        """Initialise the evaluator with the configured OpenAI-compatible client."""
        self._settings = get_settings()
        self._client = OpenAI(
            api_key=self._settings.openai_api_key,
            base_url=self._settings.openai_base_url,
        )

    def evaluate_single(
        self,
        question_id: str,
        question: str,
        generated_answer: str,
        retrieved_context: str,
        ground_truth_answer: str,
    ) -> JudgeEvaluation:
        """Evaluate a single QA pair using the LLM judge.

        Args:
            question_id: Identifier for the question (e.g., 'q01').
            question: The original natural language question.
            generated_answer: The answer produced by the RAG pipeline.
            retrieved_context: The context chunks passed to the RAG LLM.
            ground_truth_answer: Reference answer from the eval dataset.

        Returns:
            JudgeEvaluation with scores, rationales, and metadata.

        Raises:
            ValueError: If the LLM returns malformed JSON.
        """
        user_message = JUDGE_USER_TEMPLATE.format(
            question=question,
            context=retrieved_context[:3000],  # Truncate context to fit judge's context window
            answer=generated_answer,
            ground_truth=ground_truth_answer,
        )

        t0 = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self._settings.openai_model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},  # Enforce JSON output
            max_tokens=512,
        )
        eval_ms = (time.perf_counter() - t0) * 1000

        raw_json = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Judge returned invalid JSON for question {question_id}: {raw_json}"
            ) from exc

        faithfulness = FaithfulnessScore(**parsed.get("faithfulness", {}))
        relevance = RelevanceScore(**parsed.get("answer_relevance", {}))
        overall = round((faithfulness.score + relevance.score) / 2, 2)

        evaluation = JudgeEvaluation(
            question_id=question_id,
            faithfulness=faithfulness,
            answer_relevance=relevance,
            overall_score=overall,
            judge_model=self._settings.openai_model,
            eval_latency_ms=round(eval_ms, 2),
        )

        logger.info(
            f"Judged {question_id}: faithfulness={faithfulness.score}, "
            f"relevance={relevance.score}, overall={overall}"
        )
        return evaluation

    def evaluate_dataset(
        self,
        eval_dataset_path: Path,
        rag_answers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Evaluate all QA pairs in the dataset.

        Args:
            eval_dataset_path: Path to data/eval_dataset.json.
            rag_answers: List of dicts, each with:
                - 'id': Question ID.
                - 'generated_answer': Answer from the RAG pipeline.
                - 'retrieved_context': Concatenated chunk texts used in generation.

        Returns:
            Dict with per-question evaluations and aggregate statistics.
        """
        with open(eval_dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        questions_by_id = {q["id"]: q for q in dataset["questions"]}
        answers_by_id = {a["id"]: a for a in rag_answers}

        evaluations: list[dict[str, Any]] = []
        faithfulness_scores: list[float] = []
        relevance_scores: list[float] = []

        for qid, question in questions_by_id.items():
            answer_data = answers_by_id.get(qid)
            if not answer_data:
                logger.warning(f"No RAG answer found for question {qid}. Skipping.")
                continue

            try:
                evaluation = self.evaluate_single(
                    question_id=qid,
                    question=question["question"],
                    generated_answer=answer_data["generated_answer"],
                    retrieved_context=answer_data.get("retrieved_context", ""),
                    ground_truth_answer=question["ground_truth_answer"],
                )
                evaluations.append(evaluation.model_dump())
                faithfulness_scores.append(evaluation.faithfulness.score)
                relevance_scores.append(evaluation.answer_relevance.score)
            except Exception as exc:
                logger.error(f"Failed to evaluate {qid}: {exc}")
                evaluations.append({
                    "question_id": qid,
                    "error": str(exc),
                })

        # Aggregate statistics
        summary = {
            "num_evaluated": len(faithfulness_scores),
            "avg_faithfulness": round(
                sum(faithfulness_scores) / len(faithfulness_scores), 3
            ) if faithfulness_scores else 0.0,
            "avg_answer_relevance": round(
                sum(relevance_scores) / len(relevance_scores), 3
            ) if relevance_scores else 0.0,
            "avg_overall": round(
                (sum(faithfulness_scores) + sum(relevance_scores))
                / (2 * len(faithfulness_scores)),
                3,
            ) if faithfulness_scores else 0.0,
        }

        logger.info(
            f"Answer evaluation complete | "
            f"avg_faithfulness={summary['avg_faithfulness']} | "
            f"avg_relevance={summary['avg_answer_relevance']} | "
            f"avg_overall={summary['avg_overall']}"
        )

        return {
            "per_question": evaluations,
            "summary": summary,
        }


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Usage:
        python eval/evaluate_answer.py

    Requires OPENAI_API_KEY to be set in .env or environment.
    Loads the eval dataset and runs the LLM judge on simulated answers.
    """
    eval_path = Path(__file__).parent.parent / "data" / "eval_dataset.json"
    output_path = Path(__file__).parent.parent / "results" / "eval_results.json"
    output_path.parent.mkdir(exist_ok=True)

    with open(eval_path) as f:
        ds = json.load(f)

    # Simulate RAG answers (replace with real pipeline output in production)
    simulated_answers = [
        {
            "id": q["id"],
            "generated_answer": q["ground_truth_answer"],  # Simulate perfect answer
            "retrieved_context": f"[Simulated context for question {q['id']}]",
        }
        for q in ds["questions"]
    ]

    evaluator = AnswerEvaluator()
    results = evaluator.evaluate_dataset(eval_path, simulated_answers)

    print("\n=== Answer Evaluation Summary ===")
    for k, v in results["summary"].items():
        print(f"  {k:<30}: {v}")

    # Merge with existing results
    try:
        with open(output_path) as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}

    existing["answer_eval"] = results
    with open(output_path, "w") as f:
        json.dump(existing, f, indent=2, default=str)

    print(f"\nResults persisted to: {output_path}")

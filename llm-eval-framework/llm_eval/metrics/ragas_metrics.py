"""
RAGAS-based metrics for RAG pipeline evaluation.
Wraps ragas library with logging, error handling, and batch support.
"""

from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger(__name__)


class RAGASMetrics:
    """
    Faithfulness, answer relevancy, and context precision
    for RAG pipeline evaluation.

    Wraps the ragas library with:
    - Proper error handling (returns 0.0 on failure, never crashes the eval run)
    - Batch processing for efficiency
    - Per-example logging for debugging low scores

    Usage
    -----
    >>> metrics = RAGASMetrics()
    >>> score = metrics.faithfulness(
    ...     question="What is the capital of France?",
    ...     answer="Paris is the capital of France.",
    ...     contexts=["France is a country in Western Europe. Its capital is Paris."],
    ... )
    """

    def faithfulness(self, question: str, answer: str, contexts: list[str]) -> float:
        """
        Measure whether every claim in the answer is grounded in the contexts.
        Score of 1.0 = fully grounded. 0.0 = fully hallucinated.
        """
        try:
            from ragas.metrics import faithfulness
            from ragas import evaluate
            from datasets import Dataset

            data = Dataset.from_dict({
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
            })
            result = evaluate(data, metrics=[faithfulness])
            score = float(result["faithfulness"])
            if score < 0.5:
                logger.warning(f"Low faithfulness ({score:.3f}). Answer may be hallucinating.")
            return score
        except Exception as e:
            logger.error(f"Faithfulness metric failed: {e}")
            return 0.0

    def answer_relevancy(self, question: str, answer: str) -> float:
        """
        Measure how well the answer addresses the question.
        Does not require context — purely question-answer alignment.
        """
        try:
            from ragas.metrics import answer_relevancy
            from ragas import evaluate
            from datasets import Dataset

            data = Dataset.from_dict({
                "question": [question],
                "answer": [answer],
                "contexts": [[""]],  # required by ragas schema
            })
            result = evaluate(data, metrics=[answer_relevancy])
            return float(result["answer_relevancy"])
        except Exception as e:
            logger.error(f"Answer relevancy metric failed: {e}")
            return 0.0

    def context_precision(
        self, question: str, contexts: list[str], ground_truth: str
    ) -> float:
        """
        Measure what fraction of retrieved context chunks are relevant.
        High precision = retrieval is focused. Low = noisy retrieval.
        """
        try:
            from ragas.metrics import context_precision
            from ragas import evaluate
            from datasets import Dataset

            data = Dataset.from_dict({
                "question": [question],
                "contexts": [contexts],
                "ground_truth": [ground_truth],
                "answer": [""],
            })
            result = evaluate(data, metrics=[context_precision])
            return float(result["context_precision"])
        except Exception as e:
            logger.error(f"Context precision metric failed: {e}")
            return 0.0

    def evaluate_batch(
        self,
        examples: list[dict[str, Any]],
    ) -> list[dict[str, float]]:
        """
        Evaluate a full batch in one pass for efficiency.
        Each example: {"question": str, "answer": str, "contexts": list[str], "ground_truth": str}
        """
        try:
            from ragas.metrics import faithfulness, answer_relevancy, context_precision
            from ragas import evaluate
            from datasets import Dataset

            data = Dataset.from_dict({
                "question":     [e["question"] for e in examples],
                "answer":       [e["answer"] for e in examples],
                "contexts":     [e["contexts"] for e in examples],
                "ground_truth": [e.get("ground_truth", "") for e in examples],
            })
            result = evaluate(
                data,
                metrics=[faithfulness, answer_relevancy, context_precision],
            )
            df = result.to_pandas()
            return df[["faithfulness", "answer_relevancy", "context_precision"]].to_dict("records")
        except Exception as e:
            logger.error(f"Batch RAGAS evaluation failed: {e}")
            return [{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0}] * len(examples)

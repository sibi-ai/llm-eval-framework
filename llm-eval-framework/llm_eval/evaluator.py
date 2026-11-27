"""
Core evaluator — orchestrates golden test sets, graders, and CI/CD gate.
"""

from __future__ import annotations
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .graders import LLMJudge, ProgrammaticGrader
from .metrics import RAGASMetrics, AgentMetrics
from .reporting import EvalReport

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    task_type: str                          # "rag", "agent", "extraction", "summarisation", "nl2sql"
    model_name: str
    prompt_version: str
    judge_model: str = "gpt-4o"
    kappa_threshold: float = 0.70           # min judge-human agreement to accept grader
    regression_threshold: float = 0.02     # max allowed drop in primary metric
    output_dir: Path = Path("eval_results")


@dataclass
class TestExample:
    id: str
    input: dict[str, Any]
    expected_output: str
    acceptance_criteria: list[str]
    failure_category: str                   # "retrieval", "reasoning", "hallucination", "instruction", "context_loss", "tool_misuse"
    difficulty: str                         # "easy", "medium", "hard"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    example_id: str
    task_type: str
    passed: bool
    score: float
    failure_category: str | None
    failure_reason: str | None
    grader_scores: dict[str, float]
    latency_ms: float


class Evaluator:
    """
    Production evaluation orchestrator.

    Runs golden test sets through graders, computes metrics, checks
    for regression vs a baseline, and writes a structured report.

    Example
    -------
    >>> config = EvalConfig(task_type="rag", model_name="gpt-4o", prompt_version="v3.1")
    >>> evaluator = Evaluator(config)
    >>> report = evaluator.run(test_set_path="data/rag_golden.jsonl", model_fn=my_model)
    >>> report.assert_no_regression(baseline_path="baselines/rag_v3.0.json")
    """

    TASK_GRADERS = {
        "rag":           ["ragas_faithfulness", "ragas_relevancy", "ragas_context_precision", "llm_judge"],
        "agent":         ["tool_call_accuracy", "task_completion", "loop_termination", "llm_judge"],
        "extraction":    ["field_accuracy", "format_compliance", "programmatic"],
        "summarisation": ["rouge_l", "bertscore", "factual_consistency", "llm_judge"],
        "nl2sql":        ["execution_accuracy", "semantic_equivalence", "programmatic"],
    }

    def __init__(self, config: EvalConfig):
        self.config = config
        self.judge = LLMJudge(model=config.judge_model)
        self.prog_grader = ProgrammaticGrader()
        self.ragas = RAGASMetrics()
        self.agent_metrics = AgentMetrics()
        config.output_dir.mkdir(parents=True, exist_ok=True)

    def load_test_set(self, path: str | Path) -> list[TestExample]:
        examples = []
        with open(path) as f:
            for line in f:
                raw = json.loads(line)
                examples.append(TestExample(**raw))
        logger.info(f"Loaded {len(examples)} examples from {path}")
        return examples

    def run(self, test_set_path: str | Path, model_fn: callable) -> EvalReport:
        """Run full evaluation suite and return a structured report."""
        examples = self.load_test_set(test_set_path)
        results: list[EvalResult] = []

        for ex in examples:
            result = self._evaluate_single(ex, model_fn)
            results.append(result)

        report = EvalReport(
            config=self.config,
            results=results,
            task_type=self.config.task_type,
        )
        report.save(self.config.output_dir / f"{self.config.task_type}_{self.config.prompt_version}.json")
        return report

    def _evaluate_single(self, example: TestExample, model_fn: callable) -> EvalResult:
        import time
        t0 = time.perf_counter()

        try:
            output = model_fn(example.input)
        except Exception as e:
            logger.error(f"Model call failed for {example.id}: {e}")
            return EvalResult(
                example_id=example.id,
                task_type=self.config.task_type,
                passed=False,
                score=0.0,
                failure_category="model_error",
                failure_reason=str(e),
                grader_scores={},
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        latency_ms = (time.perf_counter() - t0) * 1000
        grader_scores = self._run_graders(example, output)
        score = sum(grader_scores.values()) / len(grader_scores) if grader_scores else 0.0
        passed = score >= 0.7 and all(
            c in str(output) for c in example.acceptance_criteria if c.startswith("contains:")
        )

        failure_category = None
        failure_reason = None
        if not passed:
            failure_category, failure_reason = self._classify_failure(example, output, grader_scores)

        return EvalResult(
            example_id=example.id,
            task_type=self.config.task_type,
            passed=passed,
            score=score,
            failure_category=failure_category,
            failure_reason=failure_reason,
            grader_scores=grader_scores,
            latency_ms=latency_ms,
        )

    def _run_graders(self, example: TestExample, output: Any) -> dict[str, float]:
        scores: dict[str, float] = {}
        active = self.TASK_GRADERS.get(self.config.task_type, ["llm_judge"])

        if "ragas_faithfulness" in active:
            scores["ragas_faithfulness"] = self.ragas.faithfulness(
                question=example.input.get("question", ""),
                answer=str(output),
                contexts=example.input.get("contexts", []),
            )
        if "ragas_relevancy" in active:
            scores["ragas_relevancy"] = self.ragas.answer_relevancy(
                question=example.input.get("question", ""),
                answer=str(output),
            )
        if "task_completion" in active:
            scores["task_completion"] = self.agent_metrics.task_completion(
                trajectory=output.get("trajectory", []) if isinstance(output, dict) else [],
                expected_outcome=example.expected_output,
            )
        if "tool_call_accuracy" in active:
            scores["tool_call_accuracy"] = self.agent_metrics.tool_call_accuracy(
                trajectory=output.get("trajectory", []) if isinstance(output, dict) else [],
            )
        if "llm_judge" in active:
            scores["llm_judge"] = self.judge.score(
                task_type=self.config.task_type,
                input_data=example.input,
                output=str(output),
                expected=example.expected_output,
                criteria=example.acceptance_criteria,
            )

        return scores

    def _classify_failure(
        self, example: TestExample, output: Any, scores: dict[str, float]
    ) -> tuple[str, str]:
        """Classify failure type from grader scores and output content."""
        if scores.get("ragas_faithfulness", 1.0) < 0.5:
            return "hallucination", "Output contains claims not grounded in retrieved context"
        if scores.get("ragas_relevancy", 1.0) < 0.5:
            return "retrieval_failure", "Retrieved context did not cover the question"
        if scores.get("tool_call_accuracy", 1.0) < 0.5:
            return "tool_misuse", "Agent called wrong tool or passed incorrect parameters"
        if scores.get("task_completion", 1.0) < 0.5:
            return "reasoning_error", "Agent reached wrong conclusion despite correct tool calls"
        if scores.get("llm_judge", 1.0) < 0.5:
            return "instruction_drift", "Output missed intent of the instruction"
        return "unknown", "Score below threshold — investigate manually"

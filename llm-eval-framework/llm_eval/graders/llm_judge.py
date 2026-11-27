"""
LLM-as-judge grader with multi-dimension rubric scoring.

Calibrated against expert human annotation — Cohen's kappa measured
per task type. Graders below threshold are flagged for redesign.
"""

from __future__ import annotations
import json
import logging
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

RUBRICS: dict[str, str] = {
    "rag": """
You are evaluating a RAG system's answer. Score on these dimensions (0.0–1.0 each):
1. Faithfulness: Is every claim grounded in the provided context?
2. Completeness: Does the answer cover all aspects of the question?
3. Conciseness: Is the answer free of unnecessary content?
4. Format compliance: Does it match the required format?

Return JSON: {"faithfulness": 0.0-1.0, "completeness": 0.0-1.0, "conciseness": 0.0-1.0, "format": 0.0-1.0, "overall": 0.0-1.0, "failure_reason": "string or null"}
""",
    "agent": """
You are evaluating a multi-step AI agent's response. Score on:
1. Task completion: Did the agent achieve the stated goal?
2. Reasoning quality: Were intermediate steps logical and necessary?
3. Tool usage: Were tools used correctly and efficiently?
4. Output quality: Is the final answer correct and well-formed?

Return JSON: {"task_completion": 0.0-1.0, "reasoning": 0.0-1.0, "tool_usage": 0.0-1.0, "output_quality": 0.0-1.0, "overall": 0.0-1.0, "failure_reason": "string or null"}
""",
    "summarisation": """
You are evaluating a summarisation output. Score on:
1. Factual consistency: Are all claims present in the source?
2. Coverage: Are the key points included?
3. Conciseness: Is it appropriately brief?
4. Coherence: Is it well-structured and readable?

Return JSON: {"factual_consistency": 0.0-1.0, "coverage": 0.0-1.0, "conciseness": 0.0-1.0, "coherence": 0.0-1.0, "overall": 0.0-1.0, "failure_reason": "string or null"}
""",
    "default": """
Evaluate the model output against the expected output and acceptance criteria.
Score overall quality from 0.0 to 1.0.

Return JSON: {"overall": 0.0-1.0, "failure_reason": "string or null"}
""",
}


class LLMJudge:
    """
    Rubric-based LLM-as-judge grader.

    Calibration
    -----------
    After collecting scores, compare against human annotation with:
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(human_labels, judge_labels, weights="quadratic")
    If kappa < threshold (default 0.70), redesign the rubric — do not
    simply retrain on more examples.

    Usage
    -----
    >>> judge = LLMJudge(model="gpt-4o")
    >>> score = judge.score(
    ...     task_type="rag",
    ...     input_data={"question": "...", "contexts": [...]},
    ...     output="The answer is...",
    ...     expected="The correct answer is...",
    ...     criteria=["contains:key term"],
    ... )
    """

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.client = OpenAI()

    def score(
        self,
        task_type: str,
        input_data: dict[str, Any],
        output: str,
        expected: str,
        criteria: list[str],
    ) -> float:
        rubric = RUBRICS.get(task_type, RUBRICS["default"])
        prompt = self._build_prompt(rubric, input_data, output, expected, criteria)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "You are a strict, calibrated evaluator. Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
            )
            result = json.loads(response.choices[0].message.content)
            overall = float(result.get("overall", 0.0))

            if result.get("failure_reason"):
                logger.debug(f"Judge failure reason: {result['failure_reason']}")

            return overall

        except Exception as e:
            logger.error(f"LLM judge failed: {e}")
            return 0.0

    def score_batch(self, examples: list[dict[str, Any]]) -> list[float]:
        """Score multiple examples. Used for calibration studies."""
        return [self.score(**ex) for ex in examples]

    def calibrate(
        self,
        judge_scores: list[float],
        human_scores: list[float],
        threshold: float = 0.70,
    ) -> dict[str, Any]:
        """
        Measure judge-human agreement via Cohen's kappa.
        Returns kappa, agreement rate, and pass/fail vs threshold.
        """
        from sklearn.metrics import cohen_kappa_score
        import numpy as np

        judge_labels = [1 if s >= 0.7 else 0 for s in judge_scores]
        human_labels = [1 if s >= 0.7 else 0 for s in human_scores]

        kappa = cohen_kappa_score(human_labels, judge_labels, weights="quadratic")
        agreement_rate = np.mean(np.array(judge_labels) == np.array(human_labels))

        result = {
            "kappa": round(kappa, 4),
            "agreement_rate": round(float(agreement_rate), 4),
            "n_examples": len(judge_scores),
            "passed_threshold": kappa >= threshold,
            "threshold": threshold,
        }

        if not result["passed_threshold"]:
            logger.warning(
                f"Judge kappa {kappa:.3f} < threshold {threshold}. "
                "Redesign rubric before using this grader in production."
            )

        return result

    @staticmethod
    def _build_prompt(
        rubric: str,
        input_data: dict[str, Any],
        output: str,
        expected: str,
        criteria: list[str],
    ) -> str:
        return f"""
{rubric}

--- INPUT ---
{json.dumps(input_data, indent=2)}

--- MODEL OUTPUT ---
{output}

--- EXPECTED OUTPUT ---
{expected}

--- ACCEPTANCE CRITERIA ---
{chr(10).join(f"- {c}" for c in criteria)}
"""

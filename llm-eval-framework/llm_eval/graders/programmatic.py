"""
Programmatic graders — deterministic checks that don't need an LLM call.
Used for extraction accuracy, format compliance, SQL execution, and tool call validation.
"""

from __future__ import annotations
import json
import re
import logging
from typing import Any

logger = logging.getLogger(__name__)


class ProgrammaticGrader:
    """
    Deterministic graders for tasks with verifiable ground truth.

    These are fast, cheap, and reproducible — run them before the
    LLM judge to filter obvious failures without spending API calls.
    """

    # ── Extraction ────────────────────────────────────────────────────────

    def field_accuracy(self, extracted: dict, expected: dict, strict: bool = False) -> float:
        """
        Score field-level extraction accuracy.
        strict=True: exact match only. strict=False: case-insensitive strip match.
        """
        if not expected:
            return 1.0

        correct = 0
        for key, exp_val in expected.items():
            got_val = extracted.get(key)
            if got_val is None:
                continue
            if strict:
                correct += int(str(got_val) == str(exp_val))
            else:
                correct += int(str(got_val).strip().lower() == str(exp_val).strip().lower())

        return correct / len(expected)

    def format_compliance(self, output: Any, schema: dict) -> float:
        """Check whether output matches a JSON schema. Returns 0.0 or 1.0."""
        try:
            import jsonschema
            jsonschema.validate(instance=output, schema=schema)
            return 1.0
        except Exception as e:
            logger.debug(f"Format compliance failed: {e}")
            return 0.0

    # ── NL-to-SQL ────────────────────────────────────────────────────────

    def sql_execution_accuracy(
        self,
        generated_sql: str,
        expected_sql: str,
        db_connection: Any,
    ) -> float:
        """
        Execute both SQL queries and compare result sets.
        Returns 1.0 if result sets are identical, 0.0 otherwise.
        """
        try:
            gen_result = self._execute_sql(generated_sql, db_connection)
            exp_result = self._execute_sql(expected_sql, db_connection)
            return 1.0 if self._result_sets_equal(gen_result, exp_result) else 0.0
        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            return 0.0

    @staticmethod
    def _execute_sql(sql: str, conn: Any) -> list[dict]:
        cursor = conn.cursor()
        cursor.execute(sql)
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, row)) for row in cursor.fetchall()]

    @staticmethod
    def _result_sets_equal(a: list[dict], b: list[dict]) -> bool:
        def normalise(rows):
            return sorted([json.dumps(r, sort_keys=True, default=str) for r in rows])
        return normalise(a) == normalise(b)

    # ── Tool call validation ──────────────────────────────────────────────

    def tool_call_accuracy(
        self,
        actual_calls: list[dict],
        expected_calls: list[dict],
    ) -> float:
        """
        Check tool name and parameter correctness across a trajectory.

        Each expected call: {"tool": "name", "params": {"key": "value"}}
        """
        if not expected_calls:
            return 1.0

        correct = 0
        for exp in expected_calls:
            matched = False
            for act in actual_calls:
                if act.get("tool") != exp.get("tool"):
                    continue
                param_score = self.field_accuracy(
                    extracted=act.get("params", {}),
                    expected=exp.get("params", {}),
                    strict=False,
                )
                if param_score >= 0.8:
                    matched = True
                    break
            correct += int(matched)

        return correct / len(expected_calls)

    def silent_failure_detection(self, tool_outputs: list[dict]) -> list[str]:
        """
        Detect tool calls that returned without error but produced a wrong result.
        Returns list of tool call IDs flagged as silent failures.
        """
        flagged = []
        for call in tool_outputs:
            output = call.get("output", {})
            # Empty result when non-empty was expected
            if call.get("expected_non_empty") and not output:
                flagged.append(call["id"])
                continue
            # Error hidden inside a success response
            if isinstance(output, dict) and "error" in str(output).lower() and call.get("status") == "success":
                flagged.append(call["id"])
        return flagged

    # ── Text similarity ───────────────────────────────────────────────────

    def rouge_l(self, hypothesis: str, reference: str) -> float:
        """Compute ROUGE-L F1 score."""
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            scores = scorer.score(reference, hypothesis)
            return scores["rougeL"].fmeasure
        except ImportError:
            logger.warning("rouge_score not installed — returning 0.0")
            return 0.0

    def bertscore_f1(self, hypothesis: str, reference: str, lang: str = "en") -> float:
        """Compute BERTScore F1 (requires bert_score package)."""
        try:
            from bert_score import score as bs
            P, R, F = bs([hypothesis], [reference], lang=lang, verbose=False)
            return float(F[0])
        except ImportError:
            logger.warning("bert_score not installed — returning 0.0")
            return 0.0

    # ── Contamination check ───────────────────────────────────────────────

    def contamination_check(
        self,
        test_examples: list[str],
        training_data: list[str],
        similarity_threshold: float = 0.85,
    ) -> list[int]:
        """
        Flag test examples that appear near-identically in training data.
        Returns indices of contaminated examples.
        """
        from difflib import SequenceMatcher
        flagged = []
        for i, test_ex in enumerate(test_examples):
            for train_ex in training_data:
                ratio = SequenceMatcher(None, test_ex, train_ex).ratio()
                if ratio >= similarity_threshold:
                    flagged.append(i)
                    logger.warning(f"Contamination detected at index {i} (similarity={ratio:.3f})")
                    break
        return flagged

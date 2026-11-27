"""
Structured eval report — saves results, computes summary stats,
and checks for regression vs a baseline.
"""

from __future__ import annotations
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..evaluator import EvalConfig, EvalResult

logger = logging.getLogger(__name__)


@dataclass
class MetricSummary:
    task_type: str
    prompt_version: str
    model_name: str
    n_examples: int
    pass_rate: float
    avg_score: float
    failure_distribution: dict[str, int]
    grader_averages: dict[str, float]
    difficulty_breakdown: dict[str, float]


class EvalReport:
    """
    Wraps a list of EvalResult objects with:
    - Summary statistics (pass rate, avg score, failure distribution)
    - Difficulty breakdown (easy / medium / hard)
    - Regression check vs a saved baseline
    - JSON serialisation for CI/CD consumption

    Usage
    -----
    >>> report = evaluator.run(test_set, model_fn)
    >>> report.print_summary()
    >>> report.assert_no_regression("baselines/rag_v3.0.json")  # raises if regressed
    """

    def __init__(self, config: "EvalConfig", results: list["EvalResult"], task_type: str):
        self.config = config
        self.results = results
        self.task_type = task_type

    # ── Summary ──────────────────────────────────────────────────────────

    def summary(self) -> MetricSummary:
        n = len(self.results)
        if n == 0:
            raise ValueError("No results to summarise")

        pass_rate = sum(r.passed for r in self.results) / n
        avg_score = sum(r.score for r in self.results) / n

        failures = [r.failure_category for r in self.results if r.failure_category]
        failure_dist = dict(Counter(failures))

        # Average per grader across all examples
        all_grader_keys: set[str] = set()
        for r in self.results:
            all_grader_keys.update(r.grader_scores.keys())

        grader_avgs: dict[str, float] = {}
        for key in all_grader_keys:
            vals = [r.grader_scores[key] for r in self.results if key in r.grader_scores]
            grader_avgs[key] = sum(vals) / len(vals) if vals else 0.0

        return MetricSummary(
            task_type=self.task_type,
            prompt_version=self.config.prompt_version,
            model_name=self.config.model_name,
            n_examples=n,
            pass_rate=round(pass_rate, 4),
            avg_score=round(avg_score, 4),
            failure_distribution=failure_dist,
            grader_averages={k: round(v, 4) for k, v in grader_avgs.items()},
            difficulty_breakdown=self._difficulty_breakdown(),
        )

    def _difficulty_breakdown(self) -> dict[str, float]:
        """Pass rate by difficulty tier."""
        tiers: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
        for r in self.results:
            # difficulty stored in metadata during test set load
            diff = getattr(r, "difficulty", "medium")
            if diff in tiers:
                tiers[diff].append(float(r.passed))
        return {
            tier: round(sum(vals) / len(vals), 4) if vals else 0.0
            for tier, vals in tiers.items()
        }

    # ── Regression gate ───────────────────────────────────────────────────

    def assert_no_regression(
        self,
        baseline_path: str | Path,
        metric: str = "pass_rate",
        tolerance: float | None = None,
    ) -> None:
        """
        Raise AssertionError if primary metric regressed vs baseline.
        Tolerance defaults to config.regression_threshold.
        """
        tol = tolerance if tolerance is not None else self.config.regression_threshold
        baseline = self._load_baseline(baseline_path)
        current = asdict(self.summary())

        baseline_val = baseline.get(metric, 0.0)
        current_val = current.get(metric, 0.0)
        drop = baseline_val - current_val

        if drop > tol:
            raise AssertionError(
                f"REGRESSION DETECTED on {metric}: "
                f"baseline={baseline_val:.4f}, current={current_val:.4f}, "
                f"drop={drop:.4f} > tolerance={tol:.4f}\n"
                f"Failure distribution: {current['failure_distribution']}"
            )
        logger.info(
            f"No regression on {metric}: baseline={baseline_val:.4f}, "
            f"current={current_val:.4f} (drop={drop:.4f} ≤ {tol:.4f})"
        )

    @staticmethod
    def _load_baseline(path: str | Path) -> dict[str, Any]:
        with open(path) as f:
            return json.load(f)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": asdict(self.summary()),
            "results": [asdict(r) for r in self.results],
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info(f"Eval report saved → {path}")

    def print_summary(self) -> None:
        s = self.summary()
        print(f"\n{'='*60}")
        print(f"  Eval Report — {s.task_type} | {s.model_name} | {s.prompt_version}")
        print(f"{'='*60}")
        print(f"  Examples:   {s.n_examples}")
        print(f"  Pass rate:  {s.pass_rate:.1%}")
        print(f"  Avg score:  {s.avg_score:.4f}")
        print(f"\n  Grader averages:")
        for k, v in s.grader_averages.items():
            print(f"    {k:<30} {v:.4f}")
        print(f"\n  Failure distribution:")
        for cat, count in sorted(s.failure_distribution.items(), key=lambda x: -x[1]):
            print(f"    {cat:<30} {count}")
        print(f"{'='*60}\n")

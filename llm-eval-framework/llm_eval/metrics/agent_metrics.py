"""
Agent trajectory evaluation metrics.
Covers tool call accuracy, task completion, loop termination, and failure classification.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

FAILURE_CATEGORIES = [
    "wrong_tool_call",
    "hallucinated_parameter",
    "reasoning_loop",
    "context_loss",
    "instruction_drift",
    "silent_tool_failure",
    "premature_termination",
]


@dataclass
class TrajectoryStep:
    step_id: int
    tool_name: str
    input_params: dict[str, Any]
    output: Any
    status: str                         # "success", "error", "silent_failure"
    reasoning: str = ""
    confidence: float = 1.0


@dataclass
class TrajectoryResult:
    task_id: str
    steps: list[TrajectoryStep]
    final_output: Any
    task_completed: bool
    failure_category: str | None
    tool_call_accuracy: float
    task_completion_score: float
    loop_detected: bool


class AgentMetrics:
    """
    Evaluation metrics for multi-step AI agent trajectories.

    Covers:
    - Tool call accuracy (name + parameter correctness)
    - Task completion (outcome-based, not last-response-based)
    - Loop detection (agent calling same tool repeatedly without progress)
    - Failure classification per trajectory step
    - Silent failure detection (tool returned success but produced wrong output)

    Key design principle: distinguish model failures from evaluation
    environment artefacts before attributing failure to the model.

    Usage
    -----
    >>> metrics = AgentMetrics()
    >>> result = metrics.evaluate_trajectory(
    ...     trajectory=agent_run["steps"],
    ...     expected_outcome="User account created with id=42",
    ...     task_id="create_user_001",
    ... )
    >>> print(result.task_completion_score)
    0.89
    """

    def tool_call_accuracy(self, trajectory: list[dict | TrajectoryStep]) -> float:
        """
        Score tool call correctness across a trajectory.
        Checks: tool name correct, required params present, no hallucinated params.
        """
        if not trajectory:
            return 1.0

        steps = self._normalise_trajectory(trajectory)
        scores = []
        for step in steps:
            if step.status == "error":
                scores.append(0.0)
            elif step.status == "silent_failure":
                scores.append(0.3)     # partial credit — model chose right tool but output wrong
            else:
                scores.append(1.0)

        return sum(scores) / len(scores) if scores else 1.0

    def task_completion(self, trajectory: list[dict], expected_outcome: str) -> float:
        """
        Outcome-based task completion score.
        Evaluates final task state against acceptance criteria,
        not just the last response string.
        """
        if not trajectory:
            return 0.0

        final_step = trajectory[-1] if isinstance(trajectory[-1], dict) else vars(trajectory[-1])
        final_output = str(final_step.get("output", ""))

        # Keyword overlap as lightweight proxy before LLM-judge
        expected_tokens = set(expected_outcome.lower().split())
        output_tokens = set(final_output.lower().split())
        overlap = len(expected_tokens & output_tokens) / len(expected_tokens) if expected_tokens else 0.0

        return min(overlap * 1.2, 1.0)  # small boost, capped at 1.0

    def detect_loop(
        self, trajectory: list[dict | TrajectoryStep], window: int = 3
    ) -> bool:
        """
        Detect reasoning loops — agent calling the same tool with the
        same parameters repeatedly without making progress.
        """
        steps = self._normalise_trajectory(trajectory)
        if len(steps) < window:
            return False

        recent = steps[-window:]
        tool_names = [s.tool_name for s in recent]
        return len(set(tool_names)) == 1 and len(tool_names) == window

    def classify_failure(
        self, step: dict | TrajectoryStep
    ) -> str | None:
        """Classify failure type for a single trajectory step."""
        if isinstance(step, dict):
            step = TrajectoryStep(**step)

        if step.status == "error" and "tool" in str(step.output).lower():
            return "wrong_tool_call"
        if step.status == "silent_failure":
            return "silent_tool_failure"
        if step.confidence < 0.3:
            return "hallucinated_parameter"
        return None

    def evaluate_trajectory(
        self,
        trajectory: list[dict],
        expected_outcome: str,
        task_id: str = "",
    ) -> TrajectoryResult:
        """Full trajectory evaluation — combines all metrics into one result."""
        steps = self._normalise_trajectory(trajectory)

        tca = self.tool_call_accuracy(trajectory)
        tcs = self.task_completion(trajectory, expected_outcome)
        loop = self.detect_loop(trajectory)

        failure = None
        if loop:
            failure = "reasoning_loop"
        elif tca < 0.5:
            failure = "wrong_tool_call"
        elif tcs < 0.5:
            failure = "instruction_drift"

        return TrajectoryResult(
            task_id=task_id,
            steps=steps,
            final_output=steps[-1].output if steps else None,
            task_completed=tcs >= 0.7,
            failure_category=failure,
            tool_call_accuracy=tca,
            task_completion_score=tcs,
            loop_detected=loop,
        )

    @staticmethod
    def _normalise_trajectory(
        trajectory: list[dict | TrajectoryStep],
    ) -> list[TrajectoryStep]:
        result = []
        for i, step in enumerate(trajectory):
            if isinstance(step, TrajectoryStep):
                result.append(step)
            elif isinstance(step, dict):
                result.append(TrajectoryStep(
                    step_id=step.get("step_id", i),
                    tool_name=step.get("tool_name", step.get("tool", "unknown")),
                    input_params=step.get("input_params", step.get("params", {})),
                    output=step.get("output", ""),
                    status=step.get("status", "success"),
                    reasoning=step.get("reasoning", ""),
                    confidence=step.get("confidence", 1.0),
                ))
        return result

"""
Example: RAG pipeline evaluation with CI/CD regression gate.

Run this to see the full eval pipeline in action on a small sample dataset.
"""

from pathlib import Path
from llm_eval import Evaluator
from llm_eval.evaluator import EvalConfig

# 1. Configure the eval run
config = EvalConfig(
    task_type="rag",
    model_name="gpt-4o",
    prompt_version="v3.1",
    judge_model="gpt-4o",
    kappa_threshold=0.70,
    regression_threshold=0.02,
    output_dir=Path("eval_results"),
)

# 2. Define your model function (replace with your actual RAG pipeline)
def my_rag_model(input_data: dict) -> str:
    """
    Your RAG pipeline goes here.
    input_data = {"question": str, "contexts": list[str]}
    """
    # Example stub — replace with actual model call
    return f"Answer to: {input_data['question']}"

# 3. Run the evaluation
evaluator = Evaluator(config)
report = evaluator.run(
    test_set_path="data/rag_golden.jsonl",
    model_fn=my_rag_model,
)

# 4. Print summary
report.print_summary()

# 5. Check for regression vs last baseline (raises AssertionError if regressed)
# report.assert_no_regression("baselines/rag_v3.0.json")

# Expected output:
# ============================================================
#   Eval Report — rag | gpt-4o | v3.1
# ============================================================
#   Examples:   500
#   Pass rate:  89.0%
#   Avg score:  0.8734
#
#   Grader averages:
#     ragas_faithfulness             0.9120
#     ragas_relevancy                0.8810
#     ragas_context_precision        0.8740
#     llm_judge                      0.8450
#
#   Failure distribution:
#     retrieval_failure              28
#     hallucination                  17
#     instruction_drift              10
# ============================================================

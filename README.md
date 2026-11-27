# LLM Evaluation Framework

A production-grade evaluation framework for LLM-powered features — covering RAG pipelines, agent workflows, and structured generation tasks. Built to make model development decisions defensible: every model or prompt change is evaluated before deployment, and results trace directly to product decisions.

---

## Overview

Most teams evaluate LLMs informally — a few manual test cases, some vibes. This framework replaces that with systematic evaluation infrastructure:

- **Golden test sets** — 500+ human-verified examples per task type, each annotated with expected output, acceptance criteria, and failure category
- **LLM-as-judge** — custom rubric-based graders calibrated against expert human annotation (Cohen's kappa measured per task type)
- **Failure mode taxonomy** — every failure classified by type and tracked across model versions
- **CI/CD regression gate** — no model or prompt change deploys without measured eval evidence

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Evaluation Pipeline                   │
├──────────────┬──────────────┬──────────────┬────────────┤
│  Golden Test │  LLM-as-     │  Programmatic│  CI/CD     │
│  Set Manager │  Judge       │  Checks      │  Gate      │
│              │  (calibrated)│  (RAGAS etc) │  (GitHub   │
│  500+ examples│  Rubric-based│  Faithfulness│  Actions)  │
│  per task    │  graders     │  Relevancy   │            │
│  type        │  Multi-dim   │  Correctness │  Blocks on │
│              │  scoring     │              │  regression│
└──────────────┴──────────────┴──────────────┴────────────┘
         │               │               │
         └───────────────┴───────────────┘
                         │
              ┌──────────▼──────────┐
              │   Failure Mode      │
              │   Taxonomy          │
              │                     │
              │  • Retrieval failure│
              │  • Reasoning error  │
              │  • Hallucination    │
              │  • Instruction drift│
              │  • Context loss     │
              │  • Tool misuse      │
              └─────────────────────┘
```

---

## Task Types Covered

| Task Type | Metric | Grader |
|---|---|---|
| RAG / Q&A | Faithfulness, Relevancy, Context Precision | RAGAS + LLM-judge |
| Structured extraction | Field-level accuracy, format compliance | Programmatic |
| Summarisation | ROUGE-L, BERTScore, factual consistency | LLM-judge |
| NL-to-SQL | Execution accuracy, semantic equivalence | Programmatic |
| Tool calling | Parameter correctness, tool selection | Programmatic |
| Agent workflows | Task completion, trajectory accuracy | Outcome-based |

---

## Key Components

### 1. Golden Test Set Design
- 500+ human-verified examples across task types
- Each example annotated with: expected output, acceptance criteria, failure category, difficulty tier (easy / medium / hard)
- **Difficulty calibration:** test sets seeded across difficulty tiers and tracked for saturation as models improve — evaluations stay discriminative
- **Contamination checks:** validation that held-out examples are not present in training or fine-tuning data

### 2. LLM-as-Judge Calibration
- Custom rubric-based graders with multi-dimension scoring
- Grader calibration: Cohen's kappa measured between LLM judge and human reviewers per task type
- Graders below agreement threshold are redesigned, not just retrained
- Investigated disagreements between automated and human judgments to separate grader failure from genuine model failure

### 3. Failure Mode Taxonomy
Every evaluation failure is classified by type:
- **Retrieval failure** — wrong or missing context retrieved
- **Reasoning error** — model had the right context but reached wrong conclusion
- **Hallucination** — model generated information not grounded in context
- **Instruction drift** — model followed surface form but missed intent
- **Context loss** — relevant earlier context dropped in multi-turn
- **Tool misuse** — wrong tool selected or wrong parameters passed

Resolution rate tracked per category across model and prompt versions.

### 4. CI/CD Regression Gate
- GitHub Actions runs the full eval suite on every model or prompt change
- No deployment if faithfulness, correctness, or task accuracy regresses below threshold
- Versioned prompt library: every version logged with eval scores, failure breakdown, and deployment date

---

## Metrics at a Glance

| Metric | Value |
|---|---|
| Test set size | 500+ examples per task type |
| Judge-human agreement (Cohen's kappa) | 0.76 avg across task types |
| Agent task completion | 71% → 89% over 3 eval-driven iterations |
| CI/CD gate | Blocks regression on every PR |
| Eval turnaround | < 8 min per full suite run |

---

## Tech Stack

- **Python** — evaluation orchestration and scoring
- **RAGAS** — RAG pipeline evaluation (faithfulness, relevancy, context precision, answer correctness)
- **DeepEval** — agent correctness and tool call accuracy
- **OpenAI / Anthropic Claude API** — LLM-as-judge graders
- **Hugging Face** — BERTScore, model loading
- **MLflow** — experiment tracking, metric logging, artefact storage
- **GitHub Actions** — CI/CD eval gate
- **PostgreSQL** — test set storage, versioned results
- **pandas / NumPy / scipy** — metric computation and statistical analysis

---

## Results

- **Agent task completion:** 71% → 89% — each jump traced to a specific eval-driven fix
- **Hallucination rate:** reduced by 34% across RAG pipeline after grader-flagged prompt rewrites
- **Deployment confidence:** zero regressions in faithfulness or task accuracy across 6 consecutive model updates after gate deployment
- **Grader efficiency:** automated suite covers in 8 minutes what manual review took 3–4 hours per release

---

## Related Work

- Published: *Hallucination Detection in Large Language Models: A Survey and Empirical Evaluation* — Applied Artificial Intelligence, Taylor & Francis (2026)
- Preprint: *Retrieval-Augmented Generation with Small Language Models* — Zenodo, DOI: 10.5281/zenodo.17195112

---

## Status

Production implementation. Framework actively used across LLM feature development lifecycle — RAG pipelines, agent workflows, and structured generation tasks.

---

*For questions or collaboration: haseb_ahmad@yahoo.com*

"""Standalone Bhakti Evaluation Suite (`bhakti_eval`).

Strictly separated from online ADK runtime (`bhakti_agent/`): imports zero modules from
`bhakti_agent`, `google.adk`, or `scripts`. Consumes ADK `/run` JSON traces through the
explicit wire contracts in `bhakti_eval.contracts`.
"""

from __future__ import annotations

from bhakti_eval.checks import (
    evaluate_case_from_events,
    evaluate_deterministic,
    evaluate_trajectory,
)
from bhakti_eval.client import invoke_adk_agent
from bhakti_eval.contracts import (
    AgentRunTrace,
    AnswerMode,
    ObservedAnswer,
    ObservedClaim,
    ObservedVerse,
    parse_adk_events,
)
from bhakti_eval.dataset import export_adk_evalset_json, load_golden_cases
from bhakti_eval.judge import gemini_llm_judge
from bhakti_eval.reporting import (
    diff_eval_summaries,
    render_eval_markdown_report,
    summarize_eval_run,
    write_eval_run_bundle,
)
from bhakti_eval.schemas import (
    CorpusScope,
    DeterministicCheckReport,
    EvalCaseResult,
    EvalCategory,
    EvalRunSummary,
    GoldenEvalCase,
    JudgeFn,
    JudgeRubricScore,
    TrajectoryReport,
)

__all__ = [
    "AgentRunTrace",
    "AnswerMode",
    "CorpusScope",
    "DeterministicCheckReport",
    "EvalCaseResult",
    "EvalCategory",
    "EvalRunSummary",
    "GoldenEvalCase",
    "JudgeFn",
    "JudgeRubricScore",
    "ObservedAnswer",
    "ObservedClaim",
    "ObservedVerse",
    "TrajectoryReport",
    "diff_eval_summaries",
    "evaluate_case_from_events",
    "evaluate_deterministic",
    "evaluate_trajectory",
    "export_adk_evalset_json",
    "gemini_llm_judge",
    "invoke_adk_agent",
    "load_golden_cases",
    "parse_adk_events",
    "render_eval_markdown_report",
    "summarize_eval_run",
    "write_eval_run_bundle",
]

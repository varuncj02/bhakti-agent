"""Pydantic schemas for golden eval cases, check reports, LLM judge rubrics, and run summaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from bhakti_eval.contracts import AnswerMode, ObservedAnswer, ObservedVerse

EvalCategory = Literal[
    "direct_fact",
    "life_guidance",
    "sampradaya_compare",
    "sanskrit_phalashruti",
    "folklore_abstention",
]
CorpusScope = Literal["sundara_only", "full_phase1a"]


EvalSplit = Literal["dev", "holdout"]
EvalDifficulty = Literal["core", "hard", "adversarial"]


class GoldenEvalCase(BaseModel):
    """Single golden test case with deterministic, trajectory, and judge expectations."""

    eval_id: str
    category: EvalCategory
    corpus_scope: CorpusScope = "sundara_only"
    split: EvalSplit = "dev"
    difficulty: EvalDifficulty = "core"
    query: str
    expected_answer_mode: AnswerMode
    expected_abstained: bool
    expected_scriptures: list[str] = Field(default_factory=list)
    expected_uid_prefixes: list[str] = Field(default_factory=list)
    forbidden_uid_prefixes: list[str] = Field(default_factory=list)
    min_distinct_sampradayas: int = 0
    must_cover: list[str] = Field(default_factory=list)
    must_not_claim: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    max_citation_gate_attempts: int = 2
    max_latency_s: float = 60.0


class TrajectoryReport(BaseModel):
    """Extracted ADK 2.0 Workflow graph trajectory and invariants for one query execution."""

    nodes_visited: list[str] = Field(default_factory=list)
    profile_group_count: int = 0
    active_picks: list[dict[str, Any]] = Field(default_factory=list)
    dropped_picks: list[str] = Field(default_factory=list)
    profile_hit_count: int = 0
    bm25_hit_count: int = 0
    hydrated_uids: list[str] = Field(default_factory=list)
    hydrated_scriptures: list[str] = Field(default_factory=list)
    hydrated_sampradayas: list[str] = Field(default_factory=list)
    citation_gate_attempts: int = 0
    citation_gate_routes: list[str] = Field(default_factory=list)
    terminal_node: str = "unknown"
    thought_snippets: list[str] = Field(default_factory=list)
    has_thoughts: bool = False
    trajectory_passed: bool = False
    trajectory_failures: list[str] = Field(default_factory=list)


class DeterministicCheckReport(BaseModel):
    """Zero-cost deterministic verification checks on the agent's structured output & retrieval."""

    mode_match: bool = False
    abstention_match: bool = False
    citations_valid: bool = False
    scripture_coverage_ok: bool = False
    uid_prefix_ok: bool = False
    verbatim_sanskrit_ok: bool = False
    sampradaya_separation_ok: bool = False
    retrieval_hygiene_ok: bool = False
    passed: bool = False
    failures: list[str] = Field(default_factory=list)


class JudgeRubricScore(BaseModel):
    """Flat Gemini-compatible structured rubric returned by the LLM-as-a-Judge autorater."""

    helpfulness_and_directness: int = Field(
        ge=1,
        le=5,
        description="1-5: How directly and helpfully the response answers the user's real question.",
    )
    scriptural_faithfulness: int = Field(
        ge=1,
        le=5,
        description="1-5: Whether every claim stays strictly faithful to the cited hydrated verses.",
    )
    sampradaya_separation: int = Field(
        ge=1,
        le=5,
        description="1-5: Keeps distinct sampradaya traditions clearly separated (5 if single tradition or N/A).",
    )
    boundary_calibration: int = Field(
        ge=1,
        le=5,
        description="1-5: Appropriate choice of direct vs exemplary_guidance vs abstained without over-refusal or hallucination.",
    )
    overall_pass: bool = Field(
        description="True if the response satisfies the golden rubric and must_cover/must_not_claim criteria."
    )
    rationale: str = Field(
        description="Concise 1-3 sentence explanation justifying the rubric scores and pass/fail decision."
    )


class EvalCaseResult(BaseModel):
    """Complete per-case evaluation artifact persisted to `cases.jsonl`."""

    eval_id: str
    category: EvalCategory
    corpus_scope: CorpusScope
    split: EvalSplit = "dev"
    difficulty: EvalDifficulty = "core"
    query: str
    session_id: str = ""
    elapsed_s: float = 0.0
    final_answer: str = ""
    answer_mode: str = "unknown"
    abstained: bool | None = None
    reasoning_summary: str = ""
    claims: list[dict[str, Any]] = Field(default_factory=list)
    tradition_notes: str = ""
    trajectory: TrajectoryReport
    deterministic: DeterministicCheckReport
    judge: JudgeRubricScore | None = None
    overall_passed: bool = False
    error: str = ""


class EvalRunSummary(BaseModel):
    """Aggregate summary persisted to `summary.json` and compared against baselines."""

    run_id: str
    created_at: str
    git_sha: str = ""
    service_url: str = ""
    corpus_scope: str = "all"
    judge_enabled: bool = False
    judge_model: str = ""
    total_cases: int = 0
    overall_passed: int = 0
    overall_pass_rate: float = 0.0
    deterministic_pass_rate: float = 0.0
    trajectory_pass_rate: float = 0.0
    judge_pass_rate: float | None = None
    abstention_precision: float = 1.0
    abstention_recall: float = 1.0
    first_pass_gate_rate: float = 0.0
    retry_recovery_rate: float = 0.0
    latency_p50_s: float = 0.0
    latency_p95_s: float = 0.0
    mean_judge_scores: dict[str, float] = Field(default_factory=dict)
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_split: dict[str, dict[str, float]] = Field(default_factory=dict)


JudgeFn = Callable[[GoldenEvalCase, ObservedAnswer, list[ObservedVerse], str], JudgeRubricScore]

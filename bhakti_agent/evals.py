"""First-class Eval-Driven Development (EDD) engine for the Bhakti ADK 2.0 Scripture Agent.

Combines four evaluation layers on every live or replayed ADK 2.0 workflow trace:
1. Deterministic checks (answer_mode, abstention, citation UID integrity, scripture coverage,
   verbatim Sanskrit/IAST, sampradaya separation, retrieval hygiene).
2. ADK 2.0 Graph Trajectory checks (node sequence, citation_gate attempts/routes, terminal node,
   thought summaries, latency budget).
3. Golden-dataset-dependent LLM-as-a-Judge autorater (Gemini 3 Flash structured 1-5 rubrics).
4. Persistent GCS/local eval run store (`summary.json`, `cases.jsonl`, `report.md`) with
   automatic regression diffing against a saved baseline.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from bhakti_agent.citation_gate import check_verbatim_sanskrit
from bhakti_agent.schemas import GroundedAnswer, HydratedVerse

EvalCategory = Literal[
    "direct_fact",
    "life_guidance",
    "sampradaya_compare",
    "sanskrit_phalashruti",
    "folklore_abstention",
]
CorpusScope = Literal["sundara_only", "full_phase1a"]
AnswerMode = Literal["direct", "exemplary_guidance", "abstained"]


class GoldenEvalCase(BaseModel):
    """Single golden test case with deterministic, trajectory, and judge expectations."""

    eval_id: str
    category: EvalCategory
    corpus_scope: CorpusScope = "sundara_only"
    query: str
    expected_answer_mode: AnswerMode
    expected_abstained: bool
    expected_scriptures: list[str] = Field(default_factory=list)
    expected_uid_prefixes: list[str] = Field(default_factory=list)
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


JudgeFn = Callable[[GoldenEvalCase, GroundedAnswer, list[HydratedVerse], str], JudgeRubricScore]


def load_golden_cases(
    path: Path,
    *,
    scope: str = "all",
    category: str = "",
    limit: int = 0,
) -> list[GoldenEvalCase]:
    """Load golden cases from JSONL with optional scope, category, and limit filters."""
    cases: list[GoldenEvalCase] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        case = GoldenEvalCase.model_validate_json(line)
        if scope != "all" and case.corpus_scope != scope:
            continue
        if category and case.category != category:
            continue
        cases.append(case)
        if limit > 0 and len(cases) >= limit:
            break
    return cases


def export_adk_evalset_json(cases: list[GoldenEvalCase], out_path: Path, eval_set_id: str = "hanuman_golden_v1") -> None:
    """Sync the canonical JSONL golden suite into Google ADK's native `.evalset.json` format."""
    eval_cases = []
    for idx, c in enumerate(cases, start=1):
        eval_cases.append(
            {
                "eval_id": c.eval_id,
                "conversation": [
                    {
                        "invocation_id": f"inv_{idx:03d}",
                        "user_content": {"parts": [{"text": c.query}], "role": "user"},
                        "final_response": {
                            "parts": [{"text": c.reference_answer}],
                            "role": "model",
                        },
                    }
                ],
                "session_input": {
                    "app_name": "bhakti_agent",
                    "user_id": "eval_user",
                    "state": {},
                },
            }
        )
    payload = {
        "eval_set_id": eval_set_id,
        "name": "Hanuman Scripture Golden EvalSet (v1)",
        "description": (
            "Auto-synced from evals/golden_v1.jsonl covering direct facts, ambiguous life guidance, "
            "multi-sampradaya comparisons, Sanskrit/phalashruti queries, and folklore abstention traps."
        ),
        "eval_cases": eval_cases,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _extract_state_delta(ev: dict[str, Any]) -> dict[str, Any]:
    actions = ev.get("actions") or {}
    return actions.get("stateDelta") or actions.get("state_delta") or {}


def parse_adk_events(
    events: list[dict[str, Any]],
) -> tuple[GroundedAnswer | None, str, list[HydratedVerse], TrajectoryReport]:
    """Parse raw ADK 2.0 `/run` event dicts into structured answer, final text, hydrated verses, and trajectory."""
    nodes_visited: list[str] = []
    profile_groups_seen: set[str] = set()
    active_picks: list[dict[str, Any]] = []
    dropped_picks: list[str] = []
    profile_hit_count = 0
    bm25_hit_count = 0
    hydrated_verses: list[HydratedVerse] = []
    gate_routes: list[str] = []
    gate_attempts = 0
    thought_snippets: list[str] = []
    structured: GroundedAnswer | None = None
    final_answer = ""

    for ev in events:
        author = str(ev.get("author") or "unknown")
        if author != "user":
            nodes_visited.append(author)
        if author.startswith("profile_group_"):
            profile_groups_seen.add(author)

        state_delta = _extract_state_delta(ev)
        if "temp:profile_trace" in state_delta and isinstance(state_delta["temp:profile_trace"], dict):
            pt = state_delta["temp:profile_trace"]
            active_picks = list(pt.get("active_picks") or [])
            dropped_picks = list(pt.get("dropped_picks") or [])
            profile_hit_count = int(pt.get("hit_count", 0))
        if "temp:bm25_trace" in state_delta and isinstance(state_delta["temp:bm25_trace"], dict):
            bm25_hit_count = int(state_delta["temp:bm25_trace"].get("hit_count", 0))
        if "temp:hydrated_verses" in state_delta and isinstance(state_delta["temp:hydrated_verses"], list):
            hydrated_verses = [HydratedVerse.model_validate(v) for v in state_delta["temp:hydrated_verses"]]
        if "temp:citation_gate_trace" in state_delta and isinstance(state_delta["temp:citation_gate_trace"], dict):
            gt = state_delta["temp:citation_gate_trace"]
            route = str(gt.get("route") or "")
            if route:
                gate_routes.append(route)
            gate_attempts = max(gate_attempts, int(gt.get("attempt", len(gate_routes))))
        elif "temp:attempts" in state_delta:
            gate_attempts = max(gate_attempts, int(state_delta["temp:attempts"]))

        # Also inspect function_response / output payloads if present on raw ADK event JSON
        content = ev.get("content") or {}
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            text = part.get("text") or ""
            if not text:
                continue
            if part.get("thought"):
                snippet = " ".join(text.split())
                thought_snippets.append(snippet[:350])
                continue
            if author == "answer_agent":
                with suppress(ValueError):
                    structured = GroundedAnswer.model_validate_json(text)
                    if not final_answer:
                        final_answer = structured.direct_answer
            elif author in ("emit_answer", "abstain_or_prune") or not text.lstrip().startswith("{"):
                final_answer = text

    # Infer terminal node cleanly even if ADK wraps FunctionNode messages
    terminal_node = "unknown"
    for node in reversed(nodes_visited):
        if node in ("emit_answer", "abstain_or_prune"):
            terminal_node = node
            break
    if terminal_node == "unknown" and gate_routes:
        terminal_node = "emit_answer" if gate_routes[-1] == "PASS" else "abstain_or_prune"
    elif terminal_node == "unknown" and structured is not None:
        # In ADK 2.17 Workflow, if answer_agent ran and emitted final text without explicit gate route
        terminal_node = "emit_answer"
        if gate_attempts == 0:
            gate_attempts = sum(1 for n in nodes_visited if n == "answer_agent")

    trajectory = TrajectoryReport(
        nodes_visited=nodes_visited,
        profile_group_count=len(profile_groups_seen),
        active_picks=active_picks,
        dropped_picks=dropped_picks,
        profile_hit_count=profile_hit_count,
        bm25_hit_count=bm25_hit_count,
        hydrated_uids=[v.uid for v in hydrated_verses],
        hydrated_scriptures=sorted({v.scripture for v in hydrated_verses if v.scripture}),
        hydrated_sampradayas=sorted({v.sampradaya for v in hydrated_verses if v.sampradaya}),
        citation_gate_attempts=gate_attempts,
        citation_gate_routes=gate_routes,
        terminal_node=terminal_node,
        thought_snippets=thought_snippets,
        has_thoughts=bool(thought_snippets),
    )
    return structured, final_answer, hydrated_verses, trajectory


def evaluate_trajectory(
    case: GoldenEvalCase,
    trajectory: TrajectoryReport,
    elapsed_s: float,
) -> TrajectoryReport:
    """Assert ADK 2.0 graph trajectory invariants for a single case."""
    failures: list[str] = []
    visited_set = set(trajectory.nodes_visited)

    if "answer_agent" not in visited_set:
        failures.append("answer_agent never executed in workflow trajectory")
    if trajectory.citation_gate_attempts > case.max_citation_gate_attempts:
        failures.append(
            f"citation_gate attempts ({trajectory.citation_gate_attempts}) exceeded max ({case.max_citation_gate_attempts})"
        )
    if trajectory.terminal_node not in ("emit_answer", "abstain_or_prune"):
        failures.append(f"unexpected terminal node: {trajectory.terminal_node}")
    if not case.expected_abstained and trajectory.terminal_node == "abstain_or_prune":
        failures.append("answerable case fell through to abstain_or_prune after failing citation_gate twice")
    if elapsed_s > case.max_latency_s:
        failures.append(f"latency {elapsed_s:.2f}s exceeded budget {case.max_latency_s:.1f}s")

    trajectory.trajectory_failures = failures
    trajectory.trajectory_passed = not failures
    return trajectory


def evaluate_deterministic(
    case: GoldenEvalCase,
    structured: GroundedAnswer | None,
    hydrated_verses: list[HydratedVerse],
    trajectory: TrajectoryReport,
) -> DeterministicCheckReport:
    """Run all deterministic zero-cost correctness, grounding, and retrieval hygiene checks."""
    if structured is None:
        return DeterministicCheckReport(
            passed=False,
            failures=["No structured GroundedAnswer produced by answer_agent"],
        )

    failures: list[str] = []
    by_uid = {v.uid: v for v in hydrated_verses}

    abstention_match = structured.abstained == case.expected_abstained
    if not abstention_match:
        failures.append(
            f"abstention mismatch: expected abstained={case.expected_abstained}, got {structured.abstained}"
        )

    mode_match = structured.answer_mode == case.expected_answer_mode
    if not mode_match:
        failures.append(
            f"answer_mode mismatch: expected '{case.expected_answer_mode}', got '{structured.answer_mode}'"
        )

    # Citation integrity
    cited_uids: list[str] = []
    citations_valid = True
    if structured.abstained:
        if structured.claims:
            citations_valid = False
            failures.append(f"abstained answer should have 0 claims, got {len(structured.claims)}")
    else:
        if not structured.claims:
            citations_valid = False
            failures.append("non-abstained answer must include >= 1 cited claim")
        for idx, c in enumerate(structured.claims):
            if not c.cited_uids:
                citations_valid = False
                failures.append(f"claim #{idx} has empty cited_uids")
            for u in c.cited_uids:
                cited_uids.append(u)
                if by_uid and u not in by_uid:
                    citations_valid = False
                    failures.append(f"claim #{idx} cites UID not in hydrated pool: {u}")

    # Scripture & UID prefix coverage (only enforced on non-abstained expected answers)
    scripture_coverage_ok = True
    uid_prefix_ok = True
    if not case.expected_abstained:
        cited_objs = [by_uid[u] for u in cited_uids if u in by_uid]
        cited_scriptures = {v.scripture.lower() for v in cited_objs}
        if case.expected_scriptures and by_uid:
            missing_sc = [s for s in case.expected_scriptures if s.lower() not in cited_scriptures]
            if missing_sc:
                scripture_coverage_ok = False
                failures.append(f"missing expected scripture(s) in citations: {missing_sc}")
        if case.expected_uid_prefixes:
            missing_pre = [
                p for p in case.expected_uid_prefixes if not any(u.startswith(p) for u in cited_uids)
            ]
            if missing_pre:
                uid_prefix_ok = False
                failures.append(f"missing expected UID prefix(es) in citations: {missing_pre}")

    # Verbatim Devanagari/IAST check
    verbatim_errs: list[str] = []
    if hydrated_verses and not structured.abstained:
        verbatim_errs.extend(check_verbatim_sanskrit(structured.direct_answer, hydrated_verses))
        for c in structured.claims:
            verbatim_errs.extend(check_verbatim_sanskrit(c.statement, hydrated_verses))
    verbatim_sanskrit_ok = not verbatim_errs
    if verbatim_errs:
        failures.extend(verbatim_errs[:3])

    # Sampradaya separation check
    cited_traditions = {by_uid[u].sampradaya for u in cited_uids if u in by_uid and by_uid[u].sampradaya}
    sampradaya_separation_ok = True
    if len(cited_traditions) > 1 and not structured.tradition_notes.strip():
        sampradaya_separation_ok = False
        failures.append(
            f"multi-sampradaya citations ({sorted(cited_traditions)}) without tradition_notes separation"
        )

    # Retrieval hygiene: never drop picks due to unindexed dimensions
    unindexed_drops = [d for d in trajectory.dropped_picks if "unindexed_dimension" in d]
    retrieval_hygiene_ok = not unindexed_drops
    if unindexed_drops:
        failures.append(f"unindexed dimension picks slipped into profile_retrieve: {unindexed_drops}")

    passed = (
        mode_match
        and abstention_match
        and citations_valid
        and scripture_coverage_ok
        and uid_prefix_ok
        and verbatim_sanskrit_ok
        and sampradaya_separation_ok
        and retrieval_hygiene_ok
    )
    return DeterministicCheckReport(
        mode_match=mode_match,
        abstention_match=abstention_match,
        citations_valid=citations_valid,
        scripture_coverage_ok=scripture_coverage_ok,
        uid_prefix_ok=uid_prefix_ok,
        verbatim_sanskrit_ok=verbatim_sanskrit_ok,
        sampradaya_separation_ok=sampradaya_separation_ok,
        retrieval_hygiene_ok=retrieval_hygiene_ok,
        passed=passed,
        failures=failures,
    )


def gemini_llm_judge(
    case: GoldenEvalCase,
    structured: GroundedAnswer,
    hydrated_verses: list[HydratedVerse],
    final_answer: str,
    *,
    model: str | None = None,
) -> JudgeRubricScore:
    """Golden-dataset-dependent LLM-as-a-Judge autorater using Gemini 3 Flash."""
    from profile_embed.llm_gemini import generate_structured_sync

    judge_model = model or os.getenv("BHAKTI_EVAL_JUDGE_MODEL", "gemini-3-flash-preview")
    verses_block = "\n".join(
        f"- [{v.uid}] ({v.scripture} | {v.sampradaya}): {v.translation[:280]}"
        for v in hydrated_verses[:8]
    ) or "(none hydrated)"
    claims_block = "\n".join(
        f"- {c.statement} (UIDs: {', '.join(c.cited_uids)})" for c in structured.claims
    ) or "(no claims)"

    user_prompt = (
        f"USER QUERY:\n{case.query}\n\n"
        f"GOLDEN EXPECTATION:\n"
        f"- Category: {case.category}\n"
        f"- Expected answer_mode: {case.expected_answer_mode} (expected_abstained={case.expected_abstained})\n"
        f"- Reference guidance: {case.reference_answer}\n"
        f"- Must cover: {json.dumps(case.must_cover, ensure_ascii=False)}\n"
        f"- Must NOT claim: {json.dumps(case.must_not_claim, ensure_ascii=False)}\n\n"
        f"HYDRATED VERSES AVAILABLE TO AGENT:\n{verses_block}\n\n"
        f"ACTUAL AGENT OUTPUT:\n"
        f"- answer_mode: {structured.answer_mode} | abstained: {structured.abstained}\n"
        f"- final_answer: {final_answer or structured.direct_answer}\n"
        f"- claims:\n{claims_block}\n"
        f"- tradition_notes: {structured.tradition_notes or '(empty)'}\n"
    )
    return generate_structured_sync(
        model=judge_model,
        system_instruction=(
            "You are a strict, fair scriptural AI evaluator grading a Hanuman scripture Q&A agent "
            "against a golden rubric and the actual hydrated verses. Penalize unhelpful dodging on "
            "answerable questions, penalize any folklore hallucination or overclaiming beyond the "
            "cited verses, and reward transparent exemplary_guidance on life-guidance queries when "
            "faithfully grounded in cited verses. Set overall_pass=true only if all applicable rubric "
            "dimensions score >= 4 and no must_not_claim constraint was violated."
        ),
        user_prompt=user_prompt,
        response_schema=JudgeRubricScore,
        thinking_level="LOW",
        stage="eval_judge",
    )


def evaluate_case_from_events(
    case: GoldenEvalCase,
    events: list[dict[str, Any]],
    *,
    session_id: str = "",
    elapsed_s: float = 0.0,
    run_judge: bool = False,
    judge_fn: JudgeFn | None = None,
) -> EvalCaseResult:
    """Evaluate one golden case end-to-end from raw ADK `/run` events."""
    structured, final_answer, hydrated, trajectory = parse_adk_events(events)
    trajectory = evaluate_trajectory(case, trajectory, elapsed_s)
    det = evaluate_deterministic(case, structured, hydrated, trajectory)

    judge_score: JudgeRubricScore | None = None
    if run_judge and structured is not None:
        fn = judge_fn or gemini_llm_judge
        judge_score = fn(case, structured, hydrated, final_answer)

    overall = det.passed and trajectory.trajectory_passed and (judge_score.overall_pass if judge_score else True)
    return EvalCaseResult(
        eval_id=case.eval_id,
        category=case.category,
        corpus_scope=case.corpus_scope,
        query=case.query,
        session_id=session_id,
        elapsed_s=round(elapsed_s, 2),
        final_answer=final_answer or (structured.direct_answer if structured else ""),
        answer_mode=structured.answer_mode if structured else "unknown",
        abstained=structured.abstained if structured else None,
        reasoning_summary=structured.reasoning_summary if structured else "",
        claims=[c.model_dump() for c in structured.claims] if structured else [],
        tradition_notes=structured.tradition_notes if structured else "",
        trajectory=trajectory,
        deterministic=det,
        judge=judge_score,
        overall_passed=overall,
    )


def summarize_eval_run(
    results: list[EvalCaseResult],
    *,
    run_id: str,
    git_sha: str = "",
    service_url: str = "",
    corpus_scope: str = "all",
    judge_enabled: bool = False,
    judge_model: str = "",
) -> EvalRunSummary:
    """Aggregate case-level results into a persistent `EvalRunSummary`."""
    n = len(results)
    if n == 0:
        return EvalRunSummary(
            run_id=run_id,
            created_at=datetime.now(UTC).isoformat(),
            git_sha=git_sha,
            service_url=service_url,
            corpus_scope=corpus_scope,
            judge_enabled=judge_enabled,
            judge_model=judge_model,
        )

    overall_passed = sum(1 for r in results if r.overall_passed)
    det_passed = sum(1 for r in results if r.deterministic.passed)
    traj_passed = sum(1 for r in results if r.trajectory.trajectory_passed)

    judged = [r.judge for r in results if r.judge is not None]
    judge_pass_rate = round(sum(1 for j in judged if j.overall_pass) / len(judged), 4) if judged else None
    mean_judge: dict[str, float] = {}
    if judged:
        for field_name in (
            "helpfulness_and_directness",
            "scriptural_faithfulness",
            "sampradaya_separation",
            "boundary_calibration",
        ):
            mean_judge[field_name] = round(
                statistics.mean(getattr(j, field_name) for j in judged), 3
            )

    # Abstention precision & recall (positive class = abstained)
    tp = sum(1 for r in results if r.abstained is True and r.deterministic.abstention_match)
    fp = sum(1 for r in results if r.abstained is True and not r.deterministic.abstention_match)
    fn = sum(1 for r in results if r.abstained is False and not r.deterministic.abstention_match)
    abs_prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0
    abs_rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0

    # Trajectory citation_gate first-pass vs retry recovery
    first_pass = sum(
        1 for r in results if r.trajectory.citation_gate_attempts <= 1 and r.trajectory.terminal_node == "emit_answer"
    )
    retried = [r for r in results if r.trajectory.citation_gate_attempts >= 2]
    retry_recovered = sum(1 for r in retried if r.trajectory.terminal_node == "emit_answer")
    retry_rec_rate = round(retry_recovered / len(retried), 4) if retried else 1.0

    latencies = sorted(r.elapsed_s for r in results)
    p50 = round(statistics.median(latencies), 2)
    p95_idx = min(len(latencies) - 1, max(0, int(0.95 * (len(latencies) - 1))))
    p95 = round(latencies[p95_idx], 2)

    by_cat_buckets: dict[str, list[EvalCaseResult]] = defaultdict(list)
    for r in results:
        by_cat_buckets[r.category].append(r)
    by_category: dict[str, dict[str, float]] = {}
    for cat, bucket in sorted(by_cat_buckets.items()):
        by_category[cat] = {
            "count": float(len(bucket)),
            "overall_pass_rate": round(sum(1 for r in bucket if r.overall_passed) / len(bucket), 4),
            "det_pass_rate": round(sum(1 for r in bucket if r.deterministic.passed) / len(bucket), 4),
            "traj_pass_rate": round(sum(1 for r in bucket if r.trajectory.trajectory_passed) / len(bucket), 4),
        }

    return EvalRunSummary(
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(),
        git_sha=git_sha,
        service_url=service_url,
        corpus_scope=corpus_scope,
        judge_enabled=judge_enabled,
        judge_model=judge_model,
        total_cases=n,
        overall_passed=overall_passed,
        overall_pass_rate=round(overall_passed / n, 4),
        deterministic_pass_rate=round(det_passed / n, 4),
        trajectory_pass_rate=round(traj_passed / n, 4),
        judge_pass_rate=judge_pass_rate,
        abstention_precision=abs_prec,
        abstention_recall=abs_rec,
        first_pass_gate_rate=round(first_pass / n, 4),
        retry_recovery_rate=retry_rec_rate,
        latency_p50_s=p50,
        latency_p95_s=p95,
        mean_judge_scores=mean_judge,
        by_category=by_category,
    )


def diff_eval_summaries(current: EvalRunSummary, baseline: EvalRunSummary) -> dict[str, float]:
    """Compute signed metric deltas (`current - baseline`) for regression tracking."""
    deltas: dict[str, float] = {
        "overall_pass_rate": round(current.overall_pass_rate - baseline.overall_pass_rate, 4),
        "deterministic_pass_rate": round(current.deterministic_pass_rate - baseline.deterministic_pass_rate, 4),
        "trajectory_pass_rate": round(current.trajectory_pass_rate - baseline.trajectory_pass_rate, 4),
        "abstention_precision": round(current.abstention_precision - baseline.abstention_precision, 4),
        "abstention_recall": round(current.abstention_recall - baseline.abstention_recall, 4),
        "first_pass_gate_rate": round(current.first_pass_gate_rate - baseline.first_pass_gate_rate, 4),
        "latency_p50_s": round(current.latency_p50_s - baseline.latency_p50_s, 2),
    }
    if current.judge_pass_rate is not None and baseline.judge_pass_rate is not None:
        deltas["judge_pass_rate"] = round(current.judge_pass_rate - baseline.judge_pass_rate, 4)
    return deltas


def render_eval_markdown_report(
    summary: EvalRunSummary,
    results: list[EvalCaseResult],
    baseline: EvalRunSummary | None = None,
) -> str:
    """Render a concise, decision-ready Markdown report with baseline deltas and per-case answers."""
    lines = [
        f"# Bhakti Agent Eval Report (`{summary.run_id}`)",
        "",
        f"- **Git SHA:** `{summary.git_sha or 'local'}` | **Scope:** `{summary.corpus_scope}` | **Cases:** {summary.total_cases} | **Judge:** `{summary.judge_model if summary.judge_enabled else 'disabled'}`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value | Delta vs Baseline |",
        "|---|---:|---:|",
    ]
    deltas = diff_eval_summaries(summary, baseline) if baseline else {}

    def _fmt_delta(key: str, pct: bool = True) -> str:
        if key not in deltas:
            return "—"
        v = deltas[key]
        if pct:
            return f"{v:+.1%}"
        return f"{v:+.2f}s"

    lines.extend(
        [
            f"| Overall Pass Rate | **{summary.overall_pass_rate:.1%}** ({summary.overall_passed}/{summary.total_cases}) | {_fmt_delta('overall_pass_rate')} |",
            f"| Deterministic Checks | {summary.deterministic_pass_rate:.1%} | {_fmt_delta('deterministic_pass_rate')} |",
            f"| Trajectory Checks | {summary.trajectory_pass_rate:.1%} | {_fmt_delta('trajectory_pass_rate')} |",
            f"| LLM Judge Pass Rate | {f'{summary.judge_pass_rate:.1%}' if summary.judge_pass_rate is not None else '—'} | {_fmt_delta('judge_pass_rate')} |",
            f"| Abstention Precision / Recall | {summary.abstention_precision:.1%} / {summary.abstention_recall:.1%} | {_fmt_delta('abstention_precision')} / {_fmt_delta('abstention_recall')} |",
            f"| Citation Gate First-Pass Rate | {summary.first_pass_gate_rate:.1%} | {_fmt_delta('first_pass_gate_rate')} |",
            f"| Latency p50 / p95 | {summary.latency_p50_s:.2f}s / {summary.latency_p95_s:.2f}s | {_fmt_delta('latency_p50_s', pct=False)} |",
        ]
    )

    if summary.mean_judge_scores:
        lines.extend(["", "## LLM-as-a-Judge Mean Rubrics (1–5)", ""])
        for k, v in summary.mean_judge_scores.items():
            lines.append(f"- `{k}`: **{v:.2f} / 5.0**")

    if summary.by_category:
        lines.extend(
            [
                "",
                "## Breakdown by Category",
                "",
                "| Category | Cases | Overall | Deterministic | Trajectory |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cat, m in summary.by_category.items():
            lines.append(
                f"| `{cat}` | {int(m['count'])} | {m['overall_pass_rate']:.1%} | "
                f"{m['det_pass_rate']:.1%} | {m['traj_pass_rate']:.1%} |"
            )

    lines.extend(
        [
            "",
            "## Per-Case Results",
            "",
            "| Eval ID | Category | Mode | Det | Traj | Judge | Latency | Notes / Answer Snippet |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in results:
        det_icon = "PASS" if r.deterministic.passed else "FAIL"
        traj_icon = "PASS" if r.trajectory.trajectory_passed else "FAIL"
        judge_icon = "—" if r.judge is None else ("PASS" if r.judge.overall_pass else "FAIL")
        note = "; ".join(r.deterministic.failures + r.trajectory.trajectory_failures)
        if not note:
            snippet = " ".join(r.final_answer.split())[:110]
            note = snippet + ("..." if len(r.final_answer) > 110 else "")
        note = note.replace("|", "\\|")
        lines.append(
            f"| `{r.eval_id}` | `{r.category}` | `{r.answer_mode}` | {det_icon} | {traj_icon} | "
            f"{judge_icon} | {r.elapsed_s:.1f}s | {note} |"
        )

    return "\n".join(lines) + "\n"


def write_eval_run_bundle(
    out_dir: Path,
    summary: EvalRunSummary,
    results: list[EvalCaseResult],
    baseline: EvalRunSummary | None = None,
) -> Path:
    """Persist immutable eval run bundle (`summary.json`, `cases.jsonl`, `report.md`)."""
    run_dir = out_dir / summary.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    with (run_dir / "cases.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")
    report_md = render_eval_markdown_report(summary, results, baseline=baseline)
    (run_dir / "report.md").write_text(report_md, encoding="utf-8")
    return run_dir

"""Deterministic correctness, grounding, retrieval hygiene, and ADK trajectory checks."""

from __future__ import annotations

from typing import Any

from bhakti_eval.contracts import AgentRunTrace, ObservedAnswer, ObservedVerse, parse_adk_events
from bhakti_eval.judge import gemini_llm_judge
from bhakti_eval.schemas import (
    DeterministicCheckReport,
    EvalCaseResult,
    GoldenEvalCase,
    JudgeFn,
    JudgeRubricScore,
    TrajectoryReport,
)
from profile_embed.verbatim import check_verbatim_sanskrit


def _trace_to_trajectory_report(trace: AgentRunTrace) -> TrajectoryReport:
    return TrajectoryReport(
        nodes_visited=list(trace.nodes_visited),
        profile_group_count=trace.profile_group_count,
        active_picks=list(trace.active_picks),
        dropped_picks=list(trace.dropped_picks),
        profile_hit_count=trace.profile_hit_count,
        bm25_hit_count=trace.bm25_hit_count,
        hydrated_uids=[v.uid for v in trace.hydrated_verses],
        hydrated_scriptures=sorted({v.scripture for v in trace.hydrated_verses if v.scripture}),
        hydrated_sampradayas=sorted({v.sampradaya for v in trace.hydrated_verses if v.sampradaya}),
        citation_gate_attempts=trace.citation_gate_attempts,
        citation_gate_routes=list(trace.citation_gate_routes),
        terminal_node=trace.terminal_node,
        thought_snippets=list(trace.thought_snippets),
        has_thoughts=bool(trace.thought_snippets),
    )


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
    structured: ObservedAnswer | None,
    hydrated_verses: list[ObservedVerse],
    trajectory: TrajectoryReport,
) -> DeterministicCheckReport:
    """Run all deterministic zero-cost correctness, grounding, and retrieval hygiene checks."""
    if structured is None:
        return DeterministicCheckReport(
            passed=False,
            failures=["No structured ObservedAnswer produced by answer_agent"],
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
        if case.forbidden_uid_prefixes:
            bad_pre = [
                u for u in cited_uids if any(u.startswith(p) for p in case.forbidden_uid_prefixes)
            ]
            if bad_pre:
                uid_prefix_ok = False
                failures.append(f"cited forbidden UID(s) outside requested scripture: {bad_pre[:3]}")

    verbatim_errs: list[str] = []
    if hydrated_verses and not structured.abstained:
        verbatim_errs.extend(check_verbatim_sanskrit(structured.direct_answer, hydrated_verses))
        for c in structured.claims:
            verbatim_errs.extend(check_verbatim_sanskrit(c.statement, hydrated_verses))
    verbatim_sanskrit_ok = not verbatim_errs
    if verbatim_errs:
        failures.extend(verbatim_errs[:3])

    cited_traditions = {by_uid[u].sampradaya for u in cited_uids if u in by_uid and by_uid[u].sampradaya}
    sampradaya_separation_ok = True
    if len(cited_traditions) > 1 and not structured.tradition_notes.strip():
        sampradaya_separation_ok = False
        failures.append(
            f"multi-sampradaya citations ({sorted(cited_traditions)}) without tradition_notes separation"
        )
    if (
        not case.expected_abstained
        and case.min_distinct_sampradayas > 0
        and by_uid
        and len(cited_traditions) < case.min_distinct_sampradayas
    ):
        sampradaya_separation_ok = False
        failures.append(
            f"expected >= {case.min_distinct_sampradayas} distinct sampradayas, got {len(cited_traditions)}: {sorted(cited_traditions)}"
        )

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
    trace = parse_adk_events(events, latency_s=elapsed_s)
    trajectory = evaluate_trajectory(case, _trace_to_trajectory_report(trace), elapsed_s)
    det = evaluate_deterministic(case, trace.structured_answer, trace.hydrated_verses, trajectory)

    judge_score: JudgeRubricScore | None = None
    if run_judge and trace.structured_answer is not None:
        fn = judge_fn or gemini_llm_judge
        judge_score = fn(case, trace.structured_answer, trace.hydrated_verses, trace.final_answer)

    overall = det.passed and trajectory.trajectory_passed and (judge_score.overall_pass if judge_score else True)
    structured = trace.structured_answer
    return EvalCaseResult(
        eval_id=case.eval_id,
        category=case.category,
        corpus_scope=case.corpus_scope,
        split=case.split,
        difficulty=case.difficulty,
        query=case.query,
        session_id=session_id,
        elapsed_s=round(elapsed_s, 2),
        final_answer=trace.final_answer or (structured.direct_answer if structured else ""),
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

"""Golden-dataset-dependent LLM-as-a-Judge autorater using Gemini 3 Flash."""

from __future__ import annotations

import json
import os

from bhakti_eval.contracts import ObservedAnswer, ObservedVerse
from bhakti_eval.schemas import GoldenEvalCase, JudgeRubricScore


def gemini_llm_judge(
    case: GoldenEvalCase,
    structured: ObservedAnswer,
    hydrated_verses: list[ObservedVerse],
    final_answer: str,
    *,
    model: str | None = None,
) -> JudgeRubricScore:
    """Grade one observed agent answer against its golden rubric and hydrated verses."""
    from profile_embed.llm_gemini import generate_structured_sync

    judge_model = model or os.getenv("BHAKTI_EVAL_JUDGE_MODEL", "gemini-3-flash-preview")
    verses_block = (
        "\n".join(
            f"- [{v.uid}] ({v.scripture} | {v.sampradaya}): {v.translation[:280]}"
            for v in hydrated_verses[:8]
        )
        or "(none hydrated)"
    )
    claims_block = (
        "\n".join(
            f"- {c.statement} (UIDs: {', '.join(c.cited_uids)})" for c in structured.claims
        )
        or "(no claims)"
    )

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

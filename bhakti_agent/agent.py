"""Google ADK 2.0 Graph Workflow for the Bhakti Scripture QA Agent.

Exported symbols `root_agent` and `app` run natively with:
- `adk deploy cloud_run --with_ui bhakti_agent/` (serverless Cloud Run, scale-to-zero)
- `adk eval bhakti_agent evals/hanuman_golden.evalset.json`
- `adk run bhakti_agent` / `adk web`
"""

from __future__ import annotations

import os
from typing import Any

from google.adk import Agent, Context, Event, Workflow
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App
from google.adk.workflow import DEFAULT_ROUTE, JoinNode
from google.genai import types

from bhakti_agent.citation_gate import prune_or_abstain, verify_grounded_answer_detailed
from bhakti_agent.retrieval_nodes import (
    bm25_retrieve,
    fuse_and_hydrate,
    get_active_bank,
    get_indexed_questions,
    profile_retrieve,
)
from bhakti_agent.schemas import GroundedAnswer, HydratedContext, HydratedVerse
from profile_embed.models import QuestionSpec
from profile_embed.prompts import build_target_profile_system_instruction
from profile_embed.schemas import build_target_profile_schema

ANSWER_SYSTEM_INSTRUCTION = """\
You are a rigorous Hanuman scripture scholar answering strictly from the provided hydrated verses.
Rules:
1. Every factual or scriptural claim MUST cite exact `uid` values present in the provided `verses` list.
2. Hard Abstention (`abstained=true`, `answer_mode="abstained"`): NEVER invent verses, UIDs, or folklore stories not supported by the provided verses. If the user asks about a factual claim or popular story not supported by `verses` (for example, non-scriptural folklore), or if none of the retrieved verses relate meaningfully to the question, set `abstained=true`, `answer_mode="abstained"`, and clearly explain that the indexed Phase 1a scriptures do not support the claim.
3. Grounded Exemplary & Devotional Guidance (`abstained=false`, `answer_mode="exemplary_guidance"`): When the user asks an open-ended life-guidance, emotional, or devotional question (such as handling stress, trouble, fear, grief, doubt, or adversity), do NOT reflexively abstain just because the retrieved verses are narrative rather than a textbook rulebook. If the retrieved verses show relevant scriptural examples, prayers, inner resolve, ethical counsel, or devotion under hardship, synthesize grounded guidance strictly from those cited verses:
   - Be transparent about scope (e.g., note what the indexed verses model through Hanuman's or Sītā's actions, prayers, or counsel rather than inventing new general rules).
   - Ensure every individual claim in `claims[*]` is strictly entailed by its cited verse(s).
4. Direct Textual Answers (`abstained=false`, `answer_mode="direct"`): Use when the verses explicitly answer a factual, narrative, linguistic, or doctrinal question.
5. Keep readings from different traditions (`sampradaya`) explicitly separate in `tradition_notes` rather than blending them.
6. Any Devanagari or non-common Sanskrit IAST quoted in `direct_answer` or `claims[*].statement` MUST be copied verbatim from the provided verses.
7. Always fill `reasoning_summary` with 1-3 concise sentences explaining why you chose `answer_mode` and how the cited verses address the question.
8. If `retry_feedback` is non-empty, fix every listed verification error precisely.
"""


def capture_query(ctx: Context, node_input: str) -> Event:
    """Deterministic entry node saving user question in temp state and forwarding it."""
    q = str(node_input).strip()
    return Event(output=q, state={"temp:user_query": q, "temp:attempts": 0})


def _pack_questions(questions: list[QuestionSpec], max_per_call: int = 20) -> list[list[QuestionSpec]]:
    batches: list[list[QuestionSpec]] = []
    current: list[QuestionSpec] = []
    for q in questions:
        if len(current) >= max_per_call:
            batches.append(current)
            current = []
        current.append(q)
    if current:
        batches.append(current)
    return batches


def _thinking_level_from_env(env_var: str, default: types.ThinkingLevel) -> types.ThinkingLevel:
    raw = os.getenv(env_var, "").strip().upper()
    if raw and hasattr(types.ThinkingLevel, raw):
        return getattr(types.ThinkingLevel, raw)
    return default


def _build_profile_agents() -> list[Agent]:
    """Build parallel single-turn ADK Agents covering only indexed dimensions (<=20 per call)."""
    bank = get_active_bank()
    indexed_questions = get_indexed_questions(bank)
    groups = _pack_questions(indexed_questions, max_per_call=20)
    profile_model = os.getenv("BHAKTI_PROFILE_MODEL", "gemini-3-flash-preview")
    include_thoughts = os.getenv("BHAKTI_INCLUDE_THOUGHTS", "true").lower() in ("1", "true", "yes")
    profile_thinking = _thinking_level_from_env("BHAKTI_PROFILE_THINKING_LEVEL", types.ThinkingLevel.LOW)

    agents: list[Agent] = []
    for idx, grp in enumerate(groups, start=1):
        schema = build_target_profile_schema(grp, model_name=f"TargetProfileSlice{idx}")
        static_inst = build_target_profile_system_instruction(grp)
        agents.append(
            Agent(
                name=f"profile_group_{idx}",
                model=profile_model,
                mode="single_turn",
                static_instruction=static_inst,
                instruction="Return the conservative target verse profile for the user question.",
                output_schema=schema,
                generate_content_config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(
                        thinking_level=profile_thinking,
                        include_thoughts=include_thoughts,
                    ),
                ),
            )
        )
    return agents


def citation_gate(ctx: Context, node_input: GroundedAnswer | dict[str, Any]) -> Event:
    """Deterministic ADK 2.0 router enforcing UID, verbatim Sanskrit, sampradaya, and NLI checks."""
    draft = (
        node_input
        if isinstance(node_input, GroundedAnswer)
        else GroundedAnswer.model_validate(node_input)
    )
    attempts = int(ctx.state.get("temp:attempts", 0)) + 1
    raw_verses = ctx.state.get("temp:hydrated_verses", [])
    hydrated = [HydratedVerse.model_validate(v) for v in raw_verses]

    run_nli = os.getenv("BHAKTI_ENABLE_NLI_GATE", "true").lower() in ("1", "true", "yes")
    errors, claim_verdicts = verify_grounded_answer_detailed(draft, hydrated, run_nli=run_nli)
    if not errors:
        gate_trace = {
            "attempt": attempts,
            "route": "PASS",
            "answer_mode": draft.answer_mode,
            "abstained": draft.abstained,
            "nli_enabled": run_nli,
            "claim_verdicts": claim_verdicts,
            "errors": [],
        }
        return Event(
            route="PASS",
            output=draft,
            state={"temp:attempts": attempts, "temp:citation_gate_trace": gate_trace},
        )

    if attempts < 2:
        gate_trace = {
            "attempt": attempts,
            "route": "RETRY",
            "answer_mode": draft.answer_mode,
            "abstained": draft.abstained,
            "nli_enabled": run_nli,
            "claim_verdicts": claim_verdicts,
            "errors": errors,
        }
        retry_payload = HydratedContext(
            query=str(ctx.state.get("temp:user_query", "")),
            verses=hydrated,
            distinct_sampradayas=sorted({v.sampradaya for v in hydrated if v.sampradaya}),
            retrieval_summary=str(ctx.state.get("temp:retrieval_summary", "")),
            retry_feedback=errors,
        )
        return Event(
            route="RETRY",
            output=retry_payload,
            state={"temp:attempts": attempts, "temp:citation_gate_trace": gate_trace},
        )

    gate_trace = {
        "attempt": attempts,
        "route": "ABSTAIN",
        "answer_mode": draft.answer_mode,
        "abstained": draft.abstained,
        "nli_enabled": run_nli,
        "claim_verdicts": claim_verdicts,
        "errors": errors,
    }
    return Event(
        route="ABSTAIN",
        output=draft,
        state={"temp:attempts": attempts, "temp:citation_gate_trace": gate_trace},
    )


def _format_user_response(ans: GroundedAnswer) -> str:
    if ans.abstained:
        return ans.direct_answer
    lines = [ans.direct_answer, ""]
    if ans.claims:
        lines.append("**Scriptural Citations:**")
        for c in ans.claims:
            cites = ", ".join(f"`{u}`" for u in c.cited_uids)
            trad = f" *({c.sampradaya})*" if c.sampradaya else ""
            lines.append(f"- {c.statement}{trad} — {cites}")
    if ans.tradition_notes:
        lines.extend(["", f"**Tradition Notes:** {ans.tradition_notes}"])
    return "\n".join(lines)


def emit_answer(ctx: Context, node_input: GroundedAnswer | dict[str, Any]) -> Event:
    """Format verified grounded answer as the final user-facing ADK Event."""
    ans = (
        node_input
        if isinstance(node_input, GroundedAnswer)
        else GroundedAnswer.model_validate(node_input)
    )
    return Event(message=_format_user_response(ans), output=ans)


def abstain_or_prune(ctx: Context, node_input: GroundedAnswer | dict[str, Any]) -> Event:
    """2nd-failure guard: deterministically strip uncited claims or emit clean abstention."""
    draft = (
        node_input
        if isinstance(node_input, GroundedAnswer)
        else GroundedAnswer.model_validate(node_input)
    )
    raw_verses = ctx.state.get("temp:hydrated_verses", [])
    hydrated = [HydratedVerse.model_validate(v) for v in raw_verses]
    safe_ans = prune_or_abstain(draft, hydrated)
    return Event(message=_format_user_response(safe_ans), output=safe_ans)


def build_bhakti_workflow() -> Workflow:
    """Construct the ADK 2.0 graph Workflow with fan-out/JoinNode and conditional retry back-edge."""
    profile_agents = _build_profile_agents()
    join_profile = JoinNode(name="join_profile")
    join_hits = JoinNode(name="join_hits")
    include_thoughts = os.getenv("BHAKTI_INCLUDE_THOUGHTS", "true").lower() in ("1", "true", "yes")
    answer_thinking = _thinking_level_from_env("BHAKTI_ANSWER_THINKING_LEVEL", types.ThinkingLevel.MEDIUM)

    answer_agent = Agent(
        name="answer_agent",
        model=os.getenv("BHAKTI_ANSWER_MODEL", "gemini-3.1-pro-preview"),
        mode="single_turn",
        input_schema=HydratedContext,
        output_schema=GroundedAnswer,
        static_instruction=ANSWER_SYSTEM_INSTRUCTION,
        instruction="Answer the user question strictly from the provided hydrated verses.",
        generate_content_config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(
                thinking_level=answer_thinking,
                include_thoughts=include_thoughts,
            ),
        ),
    )

    edges: list[Any] = [("START", capture_query)]
    for pa in profile_agents:
        edges.append((capture_query, pa, join_profile))
    edges.append((capture_query, bm25_retrieve, join_hits))
    edges.append((join_profile, profile_retrieve, join_hits))
    edges.append((join_hits, fuse_and_hydrate, answer_agent, citation_gate))
    edges.append(
        (
            citation_gate,
            {
                "PASS": emit_answer,
                "RETRY": answer_agent,
                "ABSTAIN": abstain_or_prune,
                DEFAULT_ROUTE: abstain_or_prune,
            },
        )
    )

    return Workflow(name="bhakti_agent", edges=edges)


root_agent = build_bhakti_workflow()

app = App(
    name="bhakti_agent",
    root_agent=root_agent,
    context_cache_config=ContextCacheConfig(min_tokens=1024, ttl_seconds=1800),
)

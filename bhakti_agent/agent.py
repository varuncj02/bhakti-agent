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

from bhakti_agent.citation_gate import prune_or_abstain, verify_grounded_answer
from bhakti_agent.retrieval_nodes import (
    bm25_retrieve,
    fuse_and_hydrate,
    get_active_bank,
    profile_retrieve,
)
from bhakti_agent.schemas import GroundedAnswer, HydratedContext, HydratedVerse
from profile_embed.prompts import build_target_profile_system_instruction
from profile_embed.schemas import build_target_profile_schema

ANSWER_SYSTEM_INSTRUCTION = """\
You are a rigorous Hanuman scripture scholar answering strictly from the provided hydrated verses.
Rules:
1. Every factual claim MUST cite exact `uid` values present in the provided `verses` list.
2. NEVER invent verses, UIDs, or folklore stories not supported by the provided verses. If the verses do not answer the question, set `abstained=true` and clearly explain that the indexed Phase 1a scriptures do not support the claim.
3. Keep readings from different traditions (`sampradaya`) explicitly separate in `tradition_notes` rather than blending them.
4. Any Devanagari or Sanskrit IAST quoted in `direct_answer` or `claims[*].statement` MUST be copied verbatim from the provided verses.
5. If `retry_feedback` is non-empty, fix every listed verification error precisely.
"""


def capture_query(ctx: Context, node_input: str) -> Event:
    """Deterministic entry node saving user question in temp state and forwarding it."""
    q = str(node_input).strip()
    return Event(output=q, state={"temp:user_query": q, "temp:attempts": 0})


def _build_profile_agents() -> list[Agent]:
    """Build 3 parallel single-turn ADK Agents covering all 47 seed questions (<=20 per call)."""
    bank = get_active_bank()
    groups = bank.pack_into_call_groups(max_per_call=20)
    profile_model = os.getenv("BHAKTI_PROFILE_MODEL", "gemini-3-flash-preview")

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
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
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
    errors = verify_grounded_answer(draft, hydrated, run_nli=run_nli)
    if not errors:
        return Event(route="PASS", output=draft, state={"temp:attempts": attempts})

    if attempts < 2:
        retry_payload = HydratedContext(
            query=str(ctx.state.get("temp:user_query", "")),
            verses=hydrated,
            distinct_sampradayas=sorted({v.sampradaya for v in hydrated if v.sampradaya}),
            retry_feedback=errors,
        )
        return Event(route="RETRY", output=retry_payload, state={"temp:attempts": attempts})

    return Event(route="ABSTAIN", output=draft, state={"temp:attempts": attempts})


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

    answer_agent = Agent(
        name="answer_agent",
        model=os.getenv("BHAKTI_ANSWER_MODEL", "gemini-3.1-pro-preview"),
        mode="single_turn",
        input_schema=HydratedContext,
        output_schema=GroundedAnswer,
        static_instruction=ANSWER_SYSTEM_INSTRUCTION,
        instruction="Answer the user question strictly from the provided hydrated verses.",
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

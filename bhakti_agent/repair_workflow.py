"""Google ADK 2.0 Repair Workflow for failing calibration questions (max 2 repair loops)."""

from __future__ import annotations

import os
from typing import Any

from google.adk import Agent, Context, Event, Workflow
from pydantic import BaseModel, Field


class FailedQuestionCase(BaseModel):
    qid: str
    prompt_question: str
    definition: str
    failed_checks: list[str]
    disagreement_examples: list[str] = Field(default_factory=list)


class RepairedQuestionDraft(BaseModel):
    qid: str
    revised_question: str
    revised_definition: str = Field(
        description="Updated definition with explicit include/exclude rules for borderline cases."
    )
    paraphrase_p1: str = Field(
        description="Natural alternative wording testing stability without changing meaning."
    )


def build_repair_workflow() -> Workflow:
    """ADK 2.0 workflow that rewrites failing questions up to 2 attempts."""
    repair_agent = Agent(
        name="question_repair_agent",
        model=os.getenv("BHAKTI_REPAIR_MODEL", "gemini-3.1-pro-preview"),
        mode="single_turn",
        input_schema=FailedQuestionCase,
        output_schema=RepairedQuestionDraft,
        instruction=(
            "Rewrite the question and its definition so borderline disagreement verses are unambiguously "
            "decided from the verse text alone, with explicit include and exclude rules. "
            "Never import sectarian commentary."
        ),
    )

    def repair_gate(ctx: Context, node_input: RepairedQuestionDraft | dict[str, Any]) -> Event:
        draft = (
            node_input
            if isinstance(node_input, RepairedQuestionDraft)
            else RepairedQuestionDraft.model_validate(node_input)
        )
        attempts = int(ctx.state.get("temp:repair_attempts", 0)) + 1
        valid = bool(draft.revised_question.strip() and draft.revised_definition.strip() and draft.paraphrase_p1.strip())
        if valid:
            return Event(route="ACCEPT", output=draft, state={"temp:repair_attempts": attempts})
        if attempts < 2:
            return Event(route="RETRY", output=draft, state={"temp:repair_attempts": attempts})
        return Event(route="DROP", output=draft, state={"temp:repair_attempts": attempts})

    def accept_repair(ctx: Context, node_input: RepairedQuestionDraft | dict[str, Any]) -> Event:
        return Event(output={"status": "repaired", "draft": node_input})

    def drop_question(ctx: Context, node_input: RepairedQuestionDraft | dict[str, Any]) -> Event:
        return Event(output={"status": "dropped", "draft": node_input})

    return Workflow(
        name="question_repair_workflow",
        edges=[
            ("START", repair_agent, repair_gate),
            (
                repair_gate,
                {
                    "ACCEPT": accept_repair,
                    "RETRY": repair_agent,
                    "DROP": drop_question,
                },
            ),
        ],
    )

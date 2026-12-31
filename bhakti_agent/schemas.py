"""Typed Pydantic schemas exchanged across ADK 2.0 Workflow edges."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from profile_embed.models import DimensionExplanation, RetrievalHit, TargetPick


class HydratedVerse(BaseModel):
    """Verbatim verse fetched from Cloud Postgres for grounding and citation checks."""

    uid: str
    scripture: str
    kanda: str = ""
    sarga: str = ""
    verse_num: str = ""
    raw_devanagari: str = ""
    raw_iast: str = ""
    translation: str = ""
    sampradaya: str = ""
    explanations: list[DimensionExplanation] = Field(default_factory=list)


class RetrievalChannelOutput(BaseModel):
    """Structured output of a deterministic retrieval FunctionNode."""

    query: str
    channel: str
    hits: list[RetrievalHit] = Field(default_factory=list)
    active_picks: list[TargetPick] = Field(default_factory=list)
    dropped_picks: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class HydratedContext(BaseModel):
    """Typed input passed into `answer_agent` (initial turn or retry with gate feedback)."""

    query: str
    verses: list[HydratedVerse] = Field(default_factory=list)
    distinct_sampradayas: list[str] = Field(default_factory=list)
    retrieval_summary: str = Field(
        default="",
        description="Compact diagnostic summary of active profile picks, channel counts, and fusion explanations.",
    )
    retry_feedback: list[str] = Field(default_factory=list)


class GroundedClaim(BaseModel):
    """One atomic factual/scriptural claim paired with its supporting verse UIDs."""

    statement: str = Field(description="Single factual claim grounded strictly in the cited verses.")
    cited_uids: list[str] = Field(description="Exact verse UIDs from the provided context supporting this claim.")
    sampradaya: str = Field(
        default="",
        description="Tradition tag of the cited verse(s) when presenting tradition-specific readings.",
    )


class GroundedAnswer(BaseModel):
    """Structured output produced by `answer_agent` before `citation_gate` verification."""

    abstained: bool = Field(
        description="True if the provided verses do not support answering the user's question."
    )
    answer_mode: Literal["direct", "exemplary_guidance", "abstained"] = Field(
        default="direct",
        description=(
            "Use 'direct' for explicit textual/factual answers, 'exemplary_guidance' for life or "
            "devotional guidance grounded in narrative examples/prayers/counsel from the verses, "
            "and 'abstained' when scripture does not support the claim."
        ),
    )
    reasoning_summary: str = Field(
        default="",
        description=(
            "Concise 1-3 sentence trace explaining why this answer_mode was chosen and how the "
            "cited hydrated verses support the response (for ADK trace inspection)."
        ),
    )
    direct_answer: str = Field(
        description="Concise grounded summary answer, or clear abstention message if unsupported."
    )
    claims: list[GroundedClaim] = Field(
        default_factory=list,
        description="Individual claims, each with exact verse UID citations.",
    )
    tradition_notes: str = Field(
        default="",
        description="Explicitly keeps distinct sampradaya readings apart when multiple traditions appear.",
    )

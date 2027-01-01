"""Explicit wire-format contracts between online ADK agent runs (`bhakti_agent/`) and `bhakti_eval/`.

`bhakti_eval` NEVER imports `bhakti_agent` or `google.adk`. Instead, it consumes the JSON event
stream emitted by the ADK `/run` HTTP API (or recorded traces) through these typed models.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any, Literal

from pydantic import BaseModel, Field

AnswerMode = Literal["direct", "exemplary_guidance", "abstained"]


class ObservedVerse(BaseModel):
    """Hydrated verse observed in `temp:hydrated_verses` from an ADK agent run."""

    uid: str
    scripture: str
    kanda: str = ""
    sarga: str = ""
    verse_num: str = ""
    raw_devanagari: str = ""
    raw_iast: str = ""
    translation: str = ""
    sampradaya: str = ""
    explanations: list[dict[str, Any]] = Field(default_factory=list)


class ObservedClaim(BaseModel):
    """One cited claim observed inside `answer_agent`'s structured JSON payload."""

    statement: str
    cited_uids: list[str] = Field(default_factory=list)
    sampradaya: str = ""


class ObservedAnswer(BaseModel):
    """Structured answer contract emitted by `answer_agent` over the ADK `/run` wire."""

    abstained: bool
    answer_mode: AnswerMode = "direct"
    reasoning_summary: str = ""
    direct_answer: str
    claims: list[ObservedClaim] = Field(default_factory=list)
    tradition_notes: str = ""


class AgentRunTrace(BaseModel):
    """Normalized observation parsed from a raw ADK `/run` event list."""

    structured_answer: ObservedAnswer | None = None
    final_answer: str = ""
    hydrated_verses: list[ObservedVerse] = Field(default_factory=list)
    nodes_visited: list[str] = Field(default_factory=list)
    profile_group_count: int = 0
    active_picks: list[dict[str, Any]] = Field(default_factory=list)
    dropped_picks: list[str] = Field(default_factory=list)
    profile_hit_count: int = 0
    bm25_hit_count: int = 0
    citation_gate_attempts: int = 0
    citation_gate_routes: list[str] = Field(default_factory=list)
    terminal_node: str = "unknown"
    thought_snippets: list[str] = Field(default_factory=list)
    latency_s: float = 0.0

    @property
    def trajectory(self) -> Any:
        from bhakti_eval.schemas import TrajectoryReport

        return TrajectoryReport(
            nodes_visited=list(self.nodes_visited),
            profile_group_count=self.profile_group_count,
            active_picks=list(self.active_picks),
            dropped_picks=list(self.dropped_picks),
            profile_hit_count=self.profile_hit_count,
            bm25_hit_count=self.bm25_hit_count,
            hydrated_uids=[v.uid for v in self.hydrated_verses],
            hydrated_scriptures=sorted({v.scripture for v in self.hydrated_verses if v.scripture}),
            hydrated_sampradayas=sorted({v.sampradaya for v in self.hydrated_verses if v.sampradaya}),
            citation_gate_attempts=self.citation_gate_attempts,
            citation_gate_routes=list(self.citation_gate_routes),
            terminal_node=self.terminal_node,
            thought_snippets=list(self.thought_snippets),
            has_thoughts=bool(self.thought_snippets),
        )


def _extract_state_delta(ev: dict[str, Any]) -> dict[str, Any]:
    actions = ev.get("actions") or {}
    return actions.get("stateDelta") or actions.get("state_delta") or {}


def parse_adk_events(
    events: list[dict[str, Any]],
    *,
    latency_s: float = 0.0,
) -> AgentRunTrace:
    """Parse raw ADK 2.0 `/run` event dicts into a typed `AgentRunTrace`."""
    nodes_visited: list[str] = []
    profile_groups_seen: set[str] = set()
    active_picks: list[dict[str, Any]] = []
    dropped_picks: list[str] = []
    profile_hit_count = 0
    bm25_hit_count = 0
    hydrated_verses: list[ObservedVerse] = []
    gate_routes: list[str] = []
    gate_attempts = 0
    thought_snippets: list[str] = []
    structured: ObservedAnswer | None = None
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
            hydrated_verses = [ObservedVerse.model_validate(v) for v in state_delta["temp:hydrated_verses"]]
        if "temp:citation_gate_trace" in state_delta and isinstance(state_delta["temp:citation_gate_trace"], dict):
            gt = state_delta["temp:citation_gate_trace"]
            route = str(gt.get("route") or "")
            if route:
                gate_routes.append(route)
            gate_attempts = max(gate_attempts, int(gt.get("attempt", len(gate_routes))))
        elif "temp:attempts" in state_delta:
            gate_attempts = max(gate_attempts, int(state_delta["temp:attempts"]))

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
                    structured = ObservedAnswer.model_validate_json(text)
                    if not final_answer:
                        final_answer = structured.direct_answer
            elif author in ("emit_answer", "abstain_or_prune") or not text.lstrip().startswith("{"):
                final_answer = text

    terminal_node = "unknown"
    for node in reversed(nodes_visited):
        if node in ("emit_answer", "abstain_or_prune"):
            terminal_node = node
            break
    if terminal_node == "unknown" and gate_routes:
        terminal_node = "emit_answer" if gate_routes[-1] == "PASS" else "abstain_or_prune"
    elif terminal_node == "unknown" and structured is not None:
        terminal_node = "emit_answer"
        if gate_attempts == 0:
            gate_attempts = sum(1 for n in nodes_visited if n == "answer_agent")

    return AgentRunTrace(
        structured_answer=structured,
        final_answer=final_answer,
        hydrated_verses=hydrated_verses,
        nodes_visited=nodes_visited,
        profile_group_count=len(profile_groups_seen),
        active_picks=active_picks,
        dropped_picks=dropped_picks,
        profile_hit_count=profile_hit_count,
        bm25_hit_count=bm25_hit_count,
        citation_gate_attempts=gate_attempts,
        citation_gate_routes=gate_routes,
        terminal_node=terminal_node,
        thought_snippets=thought_snippets,
        latency_s=latency_s,
    )

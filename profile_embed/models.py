"""Canonical data models for verses, question bank, annotations, posteriors, and retrieval."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TranslationRecord(BaseModel):
    """English or vernacular translation attached to a verse."""

    translator: str
    language: str = "en"
    text: str


class VerseRecord(BaseModel):
    """Canonical verse record written to data/03_enriched_jsonl/.

    Text-level tags (`canon_layer`, `sampradaya`) are strictly stored for downstream
    filtering and answer separation and are NEVER exposed to labeling prompts.
    """

    uid: str
    alt_uids: list[str] = Field(default_factory=list)
    scripture: str
    kanda: str = ""
    sarga: int | str = 0
    verse_num: int | str = 0
    language: Literal["sa", "awa"] = "sa"
    raw_devanagari: str = ""
    raw_iast: str = ""
    raw_slp1: str = ""
    segments: list[str] = Field(default_factory=list)
    lemmas: str = ""
    translations: list[TranslationRecord] = Field(default_factory=list)
    episode_id: str = ""
    episode_title: str = ""
    episode_title_approved: bool = False
    canon_layer: str = ""
    sampradaya: str = ""

    @field_validator("segments")
    @classmethod
    def _strip_empty_segments(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()]

    @property
    def primary_translation(self) -> str:
        return self.translations[0].text if self.translations else ""


class GateCondition(BaseModel):
    """Pass-2 gating rule for conditional questions."""

    kind: Literal["always", "scripture_in", "dim_not_default", "dim_in_options"] = "always"
    scriptures: list[str] = Field(default_factory=list)
    source_dim: str = ""
    allowed_options: list[str] = Field(default_factory=list)
    min_prob: float = 0.5


class QuestionSpec(BaseModel):
    """Definition of a single profile question in the bank."""

    qid: str
    group: str
    prompt_question: str
    definition: str
    options: list[str]
    default_option: str
    scope: Literal["verse", "context"] = "verse"
    strict: bool = False
    pass_num: Literal[1, 2] = 1
    gate: GateCondition = Field(default_factory=GateCondition)
    status: Literal["active", "candidate", "repaired", "dropped"] = "active"
    paraphrases: dict[str, str] = Field(default_factory=dict)

    @property
    def is_doctrine(self) -> bool:
        return self.group.lower() == "doctrine"


class QuestionBank(BaseModel):
    """Versioned bank of profile questions with permanent integer option IDs.

    Once an `(qid, option)` pair receives an integer ID, it is never renumbered so
    existing Qdrant sparse vectors remain valid across boosting rounds.
    """

    version: str = "v0"
    questions: list[QuestionSpec] = Field(default_factory=list)
    option_id_map: dict[str, int] = Field(default_factory=dict)

    def ensure_option_ids(self) -> None:
        next_id = max(self.option_id_map.values(), default=-1) + 1
        for q in self.questions:
            for opt in q.options:
                key = f"{q.qid}={opt}"
                if key not in self.option_id_map:
                    self.option_id_map[key] = next_id
                    next_id += 1

    def option_id(self, qid: str, option: str) -> int:
        return self.option_id_map[f"{qid}={option}"]

    def by_id(self, qid: str) -> QuestionSpec:
        for q in self.questions:
            if q.qid == qid:
                return q
        raise KeyError(f"Unknown question ID: {qid}")

    def active_questions(self, pass_num: int | None = None) -> list[QuestionSpec]:
        out = [q for q in self.questions if q.status in ("active", "repaired")]
        if pass_num is not None:
            out = [q for q in out if q.pass_num == pass_num]
        return out

    def total_options(self) -> int:
        return sum(len(q.options) for q in self.questions)

    def pack_into_call_groups(
        self,
        max_per_call: int = 20,
        pass_num: int | None = None,
        statuses: tuple[str, ...] = ("active", "repaired"),
    ) -> list[list[QuestionSpec]]:
        """Pack questions into deterministic call batches of at most `max_per_call`."""
        selected = [
            q
            for q in self.questions
            if q.status in statuses and (pass_num is None or q.pass_num == pass_num)
        ]
        batches: list[list[QuestionSpec]] = []
        current: list[QuestionSpec] = []
        for q in selected:
            if len(current) >= max_per_call:
                batches.append(current)
                current = []
            current.append(q)
        if current:
            batches.append(current)
        return batches


class AnnotationRow(BaseModel):
    """One row per verse x question x view in annotations.jsonl."""

    uid: str
    qid: str
    view: str
    answer: str
    raw_answer: str
    evidence: list[int] = Field(default_factory=list)
    evidence_valid: bool = True
    status: Literal["ok", "unclear", "invalid", "missing"] = "ok"


class PosteriorRow(BaseModel):
    """Calibrated option probability distribution for one verse x question."""

    uid: str
    qid: str
    probs: dict[str, float]
    top_option: str
    evidence: list[int] = Field(default_factory=list)


class TargetPick(BaseModel):
    """Single pinned dimension in a query's target profile."""

    qid: str
    option: str
    strength: float = Field(ge=0.0, le=1.0)
    priority: Literal["required", "preferred"] = "required"


class TargetProfile(BaseModel):
    """Merged target profile produced by parallel ADK query-profiling nodes."""

    query: str
    picks: list[TargetPick] = Field(default_factory=list)


class DimensionExplanation(BaseModel):
    """Human-readable reason why a verse matched a query's target profile."""

    qid: str
    option: str
    prob: float
    contribution: float


class RetrievalHit(BaseModel):
    """Structured search hit returned by retrieval FunctionNodes."""

    uid: str
    score: float
    channel: Literal["profile", "bm25", "rrf", "dense"] = "rrf"
    scripture: str = ""
    sampradaya: str = ""
    explanations: list[DimensionExplanation] = Field(default_factory=list)

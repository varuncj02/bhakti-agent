"""Flat strict Pydantic schema builders for Gemini structured outputs and ADK output_schema.

All generated schemas avoid optional fields and `anyOf` unions so they stay well
within Gemini's structured-output complexity limits.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from profile_embed.models import QuestionSpec


def build_label_group_schema(
    questions: list[QuestionSpec],
    model_name: str = "LabelGroupResponse",
) -> type[BaseModel]:
    """Compile a list of up to 20 questions into a flat Pydantic model.

    Each question field holds `{answer: Literal[...options, "unclear"], evidence: list[int]}`.
    """
    fields: dict[str, tuple[type, object]] = {}
    for q in questions:
        allowed = (*q.options, "unclear")
        answer_literal = Literal[allowed]  # type: ignore[valid-type]
        item_model = create_model(
            f"Ans_{q.qid}",
            __config__=ConfigDict(extra="forbid"),
            answer=(answer_literal, Field(description=f"Allowed option or 'unclear' for {q.qid}")),
            evidence=(
                list[int],
                Field(
                    description=(
                        "0-indexed segment numbers supporting a non-default answer; "
                        "empty list for default option or 'unclear'."
                    )
                ),
            ),
        )
        fields[q.qid] = (item_model, Field(description=q.prompt_question))
    return create_model(model_name, __config__=ConfigDict(extra="forbid"), **fields)


def build_target_profile_schema(
    questions: list[QuestionSpec],
    model_name: str = "TargetProfileGroupResponse",
) -> type[BaseModel]:
    """Compile a list of questions into a flat Pydantic schema for query target profiling.

    Each question returns `{option: Literal["unspecified", ...options], priority: Literal["none", "preferred", "required"]}`.
    """
    fields: dict[str, tuple[type, object]] = {}
    for q in questions:
        allowed = ("unspecified", *q.options)
        opt_literal = Literal[allowed]  # type: ignore[valid-type]
        item_model = create_model(
            f"Pick_{q.qid}",
            __config__=ConfigDict(extra="forbid"),
            option=(
                opt_literal,
                Field(description=f"Desired option for a matching verse, or 'unspecified' for {q.qid}"),
            ),
            priority=(
                Literal["none", "preferred", "required"],
                Field(description="'none' if unspecified; 'required' (1.0) or 'preferred' (0.5) if pinned."),
            ),
        )
        fields[q.qid] = (item_model, Field(description=q.prompt_question))
    return create_model(model_name, __config__=ConfigDict(extra="forbid"), **fields)


def normalize_answer(raw_answer: str, q: QuestionSpec) -> tuple[str, str]:
    """Case-insensitive match against `q.options` + `'unclear'`.

    Returns `(normalized_answer, status)` where status is `'ok'`, `'unclear'`, or `'invalid'`.
    """
    cleaned = raw_answer.strip().lower()
    if cleaned == "unclear":
        return "unclear", "unclear"
    lookup = {opt.lower(): opt for opt in q.options}
    if cleaned in lookup:
        return lookup[cleaned], "ok"
    return cleaned, "invalid"


def validate_evidence(
    answer: str,
    evidence: list[int],
    num_segments: int,
    q: QuestionSpec,
) -> bool:
    """Validate evidence segment indices according to Phase 1 rules."""
    if answer in (q.default_option, "unclear"):
        return True
    if not evidence:
        return False
    return all(isinstance(idx, int) and 0 <= idx < num_segments for idx in evidence)

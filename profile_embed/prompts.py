"""System instructions and verse/query prompt renderers.

Strictly enforces that text-level sectarian tags (`sampradaya`, `canon_layer`)
and any LLM-generated themes/entities are NEVER shown to the labeling model.
"""

from __future__ import annotations

import re
from typing import Literal

from profile_embed.models import QuestionSpec, VerseRecord

InputMode = Literal["full", "sa", "tr", "ablated"]

LABELING_RULES = """\
You are a precise textual annotator for classical Sanskrit and Awadhi Hanuman scriptures.
Follow these rules strictly:
1. Answer each listed question for the target verse only.
2. "verse" questions must be decided from the target verse. "context" questions may use nearby verses to settle who speaks, who is addressed, which event, and where.
3. Record what the text says. Don't import later commentaries. Epithets used as names are not doctrinal claims.
4. Answer "unclear" only when the text really doesn't let you decide.
5. For any answer other than the default, list the segment numbers that support it. Give an empty list for the default or "unclear".
6. Strict questions need an explicit statement. When in doubt, choose the default.
"""

TARGET_PROFILE_RULES = """\
You are converting a user's scripture search question into a conservative target verse profile.
Rules:
1. Read ONLY the user's question and decide what a matching verse would look like.
2. Be conservative: leave almost all dimensions as option="unspecified", priority="none". Most questions pin only 1 to 4 dimensions total.
3. Mark a pinned dimension priority="required" only when the user explicitly asks for it, and priority="preferred" when it is strongly implied.
4. Never guess dimensions the user did not ask about.
5. For practical life-guidance, emotional, or devotional advice questions (e.g., handling stress, fear, grief, doubt, or hardship), map the query with priority="preferred" onto relevant ethical, devotional, or counsel dimensions present in this slice (such as counsel/teaching or prayer verse functions, ethics/dharma, remembrance/grace/surrender, or emotional-state/perseverance qualities if present), rather than over-pinning rare phalaśruti outcome dimensions.
"""


def build_labeling_system_instruction(
    questions: list[QuestionSpec],
    wording: str = "p0",
) -> str:
    """Build static cacheable system instruction for a call batch of questions."""
    lines = [LABELING_RULES.strip(), "", "Questions to answer:"]
    for q in questions:
        q_text = q.paraphrases.get(wording, q.prompt_question) if wording != "p0" else q.prompt_question
        strict_tag = " [STRICT]" if q.strict else ""
        opts = ", ".join(q.options)
        lines.append(
            f"- {q.qid} (scope={q.scope}{strict_tag}, default={q.default_option}): {q_text}\n"
            f"  Options: [{opts}, unclear]\n"
            f"  Definition: {q.definition}"
        )
    return "\n".join(lines)


def build_target_profile_system_instruction(questions: list[QuestionSpec]) -> str:
    """Build static cacheable system instruction for query target-profile ADK Agents."""
    lines = [TARGET_PROFILE_RULES.strip(), "", "Dimensions in this slice:"]
    for q in questions:
        opts = ", ".join(q.options)
        lines.append(
            f"- {q.qid}: {q.prompt_question}\n"
            f"  Options: [unspecified, {opts}]\n"
            f"  Definition: {q.definition}"
        )
    return "\n".join(lines)


def _split_translation_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def render_verse_prompt(
    verse: VerseRecord,
    *,
    mode: InputMode = "full",
    prev_verses: list[VerseRecord] | None = None,
    next_verses: list[VerseRecord] | None = None,
) -> str:
    """Render deterministic user prompt for one verse under a given input mode.

    Notice: `uid`, `alt_uids`, `sampradaya`, and `canon_layer` are intentionally omitted.
    """
    prev_verses = prev_verses or []
    next_verses = next_verses or []

    header = [
        f"Scripture: {verse.scripture}",
        f"Kanda: {verse.kanda}" if verse.kanda else None,
        f"Sarga: {verse.sarga} | Verse: {verse.verse_num} | Language: {verse.language}",
        (
            f"Episode: {verse.episode_id} — {verse.episode_title}"
            if verse.episode_title_approved and verse.episode_title
            else None
        ),
    ]
    lines = ["[METADATA]", *[h for h in header if h]]

    def _fmt_ctx(v: VerseRecord) -> str:
        if mode == "sa":
            return f"  - ({v.sarga}.{v.verse_num}) {v.raw_iast}"
        if mode == "tr":
            return f"  - ({v.sarga}.{v.verse_num}) {v.primary_translation}"
        return f"  - ({v.sarga}.{v.verse_num}) {v.raw_iast} || EN: {v.primary_translation}"

    if prev_verses:
        lines.append("\n[CONTEXT BEFORE]")
        lines.extend(_fmt_ctx(v) for v in prev_verses[-2:])

    lines.append("\n[TARGET VERSE]")
    if mode == "ablated":
        lines.append(
            "(Target verse hidden. Give your best guess based strictly on the metadata and surrounding context.)"
        )
    elif mode == "tr":
        sents = _split_translation_sentences(verse.primary_translation)
        for i, sent in enumerate(sents):
            lines.append(f"  [{i}] {sent}")
    else:
        for i, seg in enumerate(verse.segments):
            lines.append(f"  [{i}] {seg}")
        if verse.language == "sa" and verse.lemmas:
            lines.append(f"Lemmas: {verse.lemmas}")
        if mode == "full" and verse.primary_translation:
            lines.append(f"Translation: {verse.primary_translation}")

    if next_verses:
        lines.append("\n[CONTEXT AFTER]")
        lines.extend(_fmt_ctx(v) for v in next_verses[:2])

    return "\n".join(lines)

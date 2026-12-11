"""Phase 1b Question Boosting: overlap dedup filter and pair-flip candidate scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass

from profile_embed.models import QuestionSpec, TargetProfile

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "verse", "with",
}


def content_words(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def lexical_overlap_ratio(text_a: str, text_b: str) -> float:
    """Share of content words in `text_a` that appear in `text_b`."""
    wa = content_words(text_a)
    if not wa:
        return 0.0
    wb = content_words(text_b)
    return len(wa & wb) / len(wa)


def filter_duplicate_candidates(
    candidates: list[QuestionSpec],
    existing: list[QuestionSpec],
    max_overlap: float = 0.50,
) -> list[QuestionSpec]:
    """Drop any candidate whose question overlaps an existing question by > max_overlap."""
    kept: list[QuestionSpec] = []
    existing_texts = [q.prompt_question for q in existing]
    for cand in candidates:
        too_close = any(
            lexical_overlap_ratio(cand.prompt_question, ex_txt) > max_overlap
            for ex_txt in existing_texts
        )
        if not too_close:
            kept.append(cand)
            existing_texts.append(cand.prompt_question)
    return kept


@dataclass
class MistakeCase:
    """One search mistake: question where wrong verse B outranked relevant verse A."""

    query_id: str
    relevant_uid: str  # A
    wrong_uid: str  # B
    target: TargetProfile


@dataclass
class CandidateScore:
    qid: str
    pinned_cases: int
    pair_flip: float
    accepted: bool


def score_candidate_pair_flip(
    qid: str,
    cases: list[MistakeCase],
    posteriors_by_uid: dict[str, dict[str, dict[str, float]]],
    *,
    reliability_passed: bool,
    min_cases: int = 5,
    min_pair_flip: float = 0.15,
) -> CandidateScore:
    """Compute pair-flip = mean(s * (p_A - p_B)) over mistake cases pinning candidate `qid`."""
    deltas: list[float] = []
    for c in cases:
        for pick in c.target.picks:
            if pick.qid == qid:
                p_a = float(posteriors_by_uid.get(c.relevant_uid, {}).get(qid, {}).get(pick.option, 0.0))
                p_b = float(posteriors_by_uid.get(c.wrong_uid, {}).get(qid, {}).get(pick.option, 0.0))
                deltas.append(pick.strength * (p_a - p_b))
    n_pinned = len(deltas)
    pf = (sum(deltas) / n_pinned) if n_pinned else 0.0
    accepted = reliability_passed and n_pinned >= min_cases and pf >= min_pair_flip
    return CandidateScore(
        qid=qid,
        pinned_cases=n_pinned,
        pair_flip=round(pf, 4),
        accepted=accepted,
    )

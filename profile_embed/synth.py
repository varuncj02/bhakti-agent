"""Synthetic question generation, anti-leakage filters, in-memory BM25, and 5-system evaluation."""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from profile_embed.boosting import lexical_overlap_ratio
from profile_embed.models import QuestionBank, RetrievalHit, TargetProfile, VerseRecord
from profile_embed.retrieval import (
    ProfileWeights,
    compute_retrieval_metrics,
    paired_bootstrap_ci,
    score_verse_profile,
    tokenize_bm25_terms,
    weighted_rrf_fuse,
)

QuestionStyle = Literal[
    "devotee_plain",
    "conceptual_no_names",
    "narrative_why",
    "scholar_precise",
    "practice_benefit",
    "scoped",
    "comparative",
]

ALL_STYLES: tuple[QuestionStyle, ...] = (
    "devotee_plain",
    "conceptual_no_names",
    "narrative_why",
    "scholar_precise",
    "practice_benefit",
    "scoped",
    "comparative",
)

_SCRIPTURE_NAMES_RE = re.compile(
    r"\b(?:sundara\s*k[aā][nṇ][dḍ]a|valmiki|vālmīki|adhy[aā]tma|ramayana|rāmāyaṇa|"
    r"hanum[aā]n\s*c[aā]l[iī]s[aā]|chalisa|v[aā]yu\s*stuti|par[aā][sś]ara)\b",
    re.IGNORECASE,
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_VERSE_NUM_RE = re.compile(r"\b(?:verse|sloka|śloka|sarga|canto)\s*\d+|\b\d+\.\d+\b", re.IGNORECASE)


class SyntheticQuestion(BaseModel):
    """One synthetic evaluation/training question tied to its source verse and episode split."""

    query_id: str
    source_uid: str
    episode_id: str
    split: Literal["train", "dev", "test"]
    style: QuestionStyle
    text: str
    relevant_uids: list[str] = Field(default_factory=list)


class SynthBatchItem(BaseModel):
    style: QuestionStyle
    question: str


class SynthBatchOutput(BaseModel):
    questions: list[SynthBatchItem] = Field(description="Exactly 3 realistic questions in distinct styles.")


class PoolJudgeVerdict(BaseModel):
    verdict: Literal["full", "partial", "no"] = Field(
        description="'full' if this verse directly answers the question, 'partial' if related, 'no' otherwise."
    )


def episode_split(episode_id: str) -> Literal["train", "dev", "test"]:
    """Deterministic 60/20/20 split by hash of episode_id (zero adjacent-verse leakage)."""
    bucket = int(hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "dev"
    return "test"


def sample_verses_evenly_by_episode(
    verses: list[VerseRecord],
    *,
    n: int = 1500,
    max_per_episode: int = 6,
    seed: int = 42,
) -> list[VerseRecord]:
    """Sample up to `n` verses evenly across episodes (at most `max_per_episode` per episode)."""
    by_ep: dict[str, list[VerseRecord]] = defaultdict(list)
    for v in verses:
        by_ep[v.episode_id or v.scripture].append(v)

    rng = random.Random(seed)
    pools: list[list[VerseRecord]] = []
    for ep in sorted(by_ep):
        items = list(by_ep[ep])
        rng.shuffle(items)
        pools.append(items[:max_per_episode])

    chosen: list[VerseRecord] = []
    round_idx = 0
    while len(chosen) < n:
        added = False
        for pool in pools:
            if round_idx < len(pool) and len(chosen) < n:
                chosen.append(pool[round_idx])
                added = True
        if not added:
            break
        round_idx += 1
    return chosen


def has_copied_trigram(question: str, translation: str) -> bool:
    """True if `question` copies any 3-word consecutive phrase from `translation`."""
    q_words = re.findall(r"[a-zA-Z]+", question.lower())
    t_words = re.findall(r"[a-zA-Z]+", translation.lower())
    if len(q_words) < 3 or len(t_words) < 3:
        return False
    t_trigrams = {tuple(t_words[i : i + 3]) for i in range(len(t_words) - 2)}
    return any(tuple(q_words[i : i + 3]) in t_trigrams for i in range(len(q_words) - 2))


def filter_synthetic_question(
    question: str,
    style: QuestionStyle,
    translation: str,
    *,
    max_lexical_overlap: float = 0.60,
) -> tuple[bool, str]:
    """Apply all Phase 1 anti-leakage filters to a generated synthetic question."""
    q = question.strip()
    if len(q) < 12:
        return False, "too_short"
    if _DEVANAGARI_RE.search(q):
        return False, "devanagari_quote"
    if _VERSE_NUM_RE.search(q):
        return False, "verse_number"
    if style != "scoped" and _SCRIPTURE_NAMES_RE.search(q):
        return False, "scripture_name_outside_scoped"
    if translation and has_copied_trigram(q, translation):
        return False, "copied_trigram"
    if translation and lexical_overlap_ratio(q, translation) > max_lexical_overlap:
        return False, "lexical_overlap_gt_60pct"
    return True, "ok"


class InMemoryBM25:
    """Fast deterministic Okapi BM25 over translation + lemmas + IAST for offline dev/test eval."""

    def __init__(self, verses: list[VerseRecord], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.uids: list[str] = []
        self.tfs: list[dict[str, float]] = []
        self.doc_lens: list[float] = []
        df: Counter[str] = Counter()

        for v in verses:
            text = " ".join(p for p in [v.primary_translation, v.lemmas, v.raw_iast] if p)
            tf: dict[str, float] = defaultdict(float)
            for term, weight in tokenize_bm25_terms(text):
                tf[term] += weight
            self.uids.append(v.uid)
            self.tfs.append(dict(tf))
            self.doc_lens.append(sum(tf.values()))
            for term in tf:
                df[term] += 1

        n_docs = max(1, len(self.uids))
        total_dl = sum(self.doc_lens)
        self.avgdl = (total_dl / n_docs) if total_dl > 0.0 else 1.0
        self.idf = {tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for tok, freq in df.items()}

    def search(self, query: str, top_k: int = 50) -> list[RetrievalHit]:
        q_terms = tokenize_bm25_terms(query)
        scores: list[tuple[float, str]] = []
        for uid, tf, dl in zip(self.uids, self.tfs, self.doc_lens, strict=True):
            s = 0.0
            for term, q_weight in q_terms:
                f = tf.get(term, 0.0)
                if f <= 0.0:
                    continue
                idf = self.idf.get(term, 0.0)
                s += (
                    q_weight
                    * idf
                    * (f * (self.k1 + 1.0))
                    / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
                )
            if s > 0.0:
                scores.append((s, uid))
        scores.sort(reverse=True)
        return [RetrievalHit(uid=uid, score=round(sc, 6), channel="bm25") for sc, uid in scores[:top_k]]


def rank_profile_in_memory(
    target: TargetProfile,
    posteriors_by_uid: dict[str, dict[str, dict[str, float]]],
    weights: ProfileWeights,
    *,
    hard_labels: bool = False,
    top_k: int = 50,
) -> list[RetrievalHit]:
    """Rank all verses by profile score (soft posteriors or hard top-1 ablation)."""
    scored: list[tuple[float, str]] = []
    for uid, vp in posteriors_by_uid.items():
        if hard_labels:
            hard_vp: dict[str, dict[str, float]] = {}
            for qid, probs in vp.items():
                top_o = max(probs.items(), key=lambda kv: kv[1])[0]
                hard_vp[qid] = {o: (1.0 if o == top_o else 0.0) for o in probs}
            s, _ = score_verse_profile(target, hard_vp, weights)
        else:
            s, _ = score_verse_profile(target, vp, weights)
        scored.append((s, uid))
    scored.sort(reverse=True)
    return [RetrievalHit(uid=uid, score=round(sc, 6), channel="profile") for sc, uid in scored[:top_k]]


def evaluate_five_systems(
    *,
    questions: list[SyntheticQuestion],
    targets_by_qid: dict[str, TargetProfile],
    verses: list[VerseRecord],
    posteriors_by_uid: dict[str, dict[str, dict[str, float]]],
    prior_weights: ProfileWeights,
    learned_weights: ProfileWeights,
    bank: QuestionBank,
    rrf_weights: dict[str, float] | None = None,
) -> dict[str, dict]:
    """Compare all 5 Phase 1 systems with paired bootstrap 95% CIs vs BM25 and per-style metrics."""
    bm25 = InMemoryBM25(verses)
    relevant_by_q = {
        q.query_id: set(q.relevant_uids) | {q.source_uid}
        for q in questions
    }

    ranked: dict[str, dict[str, list[str]]] = {
        "bm25": {},
        "profile_prior": {},
        "profile_hard_labels": {},
        "profile_learned": {},
        "rrf_bm25+profile": {},
    }

    for q in questions:
        b_hits = bm25.search(q.text, top_k=50)
        tgt = targets_by_qid.get(q.query_id, TargetProfile(query=q.text))
        p_prior = rank_profile_in_memory(tgt, posteriors_by_uid, prior_weights, hard_labels=False, top_k=50)
        p_hard = rank_profile_in_memory(tgt, posteriors_by_uid, prior_weights, hard_labels=True, top_k=50)
        p_learn = rank_profile_in_memory(tgt, posteriors_by_uid, learned_weights, hard_labels=False, top_k=50)
        fused = weighted_rrf_fuse(
            {"bm25": b_hits, "profile": p_learn},
            channel_weights=rrf_weights or {"bm25": 1.0, "profile": 1.0},
            top_n=50,
        )
        ranked["bm25"][q.query_id] = [h.uid for h in b_hits]
        ranked["profile_prior"][q.query_id] = [h.uid for h in p_prior]
        ranked["profile_hard_labels"][q.query_id] = [h.uid for h in p_hard]
        ranked["profile_learned"][q.query_id] = [h.uid for h in p_learn]
        ranked["rrf_bm25+profile"][q.query_id] = [h.uid for h in fused]

    def _per_query_mrr(sys_name: str, qids: list[str]) -> list[float]:
        out: list[float] = []
        for qid in qids:
            rel = relevant_by_q[qid]
            rr = 0.0
            for idx, u in enumerate(ranked[sys_name].get(qid, []), start=1):
                if u in rel:
                    rr = 1.0 / idx
                    break
            out.append(rr)
        return out

    qids_all = [q.query_id for q in questions]
    bm25_mrrs = _per_query_mrr("bm25", qids_all)

    summary: dict[str, dict] = {}
    for sys_name, sys_ranked in ranked.items():
        metrics = compute_retrieval_metrics(sys_ranked, relevant_by_q)
        ci = (
            paired_bootstrap_ci(_per_query_mrr(sys_name, qids_all), bm25_mrrs)
            if sys_name != "bm25"
            else (0.0, 0.0, 0.0)
        )
        by_style: dict[str, dict[str, float]] = {}
        for style in ALL_STYLES:
            st_qids = [q.query_id for q in questions if q.style == style]
            if st_qids:
                by_style[style] = compute_retrieval_metrics(
                    {k: sys_ranked[k] for k in st_qids},
                    {k: relevant_by_q[k] for k in st_qids},
                )
        summary[sys_name] = {
            "metrics": metrics,
            "mrr_diff_vs_bm25_ci95": {"mean": ci[0], "lo": ci[1], "hi": ci[2]},
            "by_style": by_style,
        }
    return summary


def render_eval_markdown(split: str, summary: dict[str, dict]) -> str:
    """Render 5-system evaluation table with paired bootstrap 95% CIs vs BM25."""
    lines = [
        f"# Retrieval Evaluation ({split})",
        "",
        "| System | R@1 | R@5 | **R@8** | R@20 | MRR | nDCG@10 | ΔMRR vs BM25 (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sys_name, data in summary.items():
        m = data["metrics"]
        ci = data["mrr_diff_vs_bm25_ci95"]
        ci_s = "baseline" if sys_name == "bm25" else f"{ci['mean']:+.4f} [{ci['lo']:+.4f}, {ci['hi']:+.4f}]"
        lines.append(
            f"| `{sys_name}` | {m['recall@1']:.3f} | {m['recall@5']:.3f} | **{m['recall@8']:.3f}** | "
            f"{m['recall@20']:.3f} | {m['mrr']:.3f} | {m['ndcg@10']:.3f} | {ci_s} |"
        )
    return "\n".join(lines) + "\n"

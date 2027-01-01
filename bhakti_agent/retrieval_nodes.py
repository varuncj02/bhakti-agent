"""Deterministic ADK 2.0 FunctionNodes for Qdrant sparse retrieval, RRF fusion, and Postgres hydration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from google.adk import Context, Event

from bhakti_agent.schemas import HydratedContext, HydratedVerse, RetrievalChannelOutput
from profile_embed.models import QuestionBank, QuestionSpec, TargetPick, TargetProfile
from profile_embed.retrieval import (
    ProfileWeights,
    build_bm25_sparse,
    initialize_rarity_weights,
    is_dimension_indexed,
    is_option_populated,
    query_qdrant_channel,
    query_sparse_vector,
    weighted_rrf_fuse,
)
from profile_embed.seed import build_seed_bank

_BANK_CACHE: QuestionBank | None = None
_WEIGHTS_CACHE: ProfileWeights | None = None


def reset_runtime_caches() -> None:
    """Clear module-level bank/weights caches (useful in tests)."""
    global _BANK_CACHE, _WEIGHTS_CACHE
    _BANK_CACHE = None
    _WEIGHTS_CACHE = None


def get_active_bank() -> QuestionBank:
    global _BANK_CACHE
    if _BANK_CACHE is None:
        bank_path = os.getenv("BHAKTI_BANK_PATH", "")
        if bank_path and Path(bank_path).exists():
            _BANK_CACHE = QuestionBank.model_validate_json(Path(bank_path).read_text(encoding="utf-8"))
        else:
            _BANK_CACHE = build_seed_bank()
    return _BANK_CACHE


def get_active_weights(bank: QuestionBank) -> ProfileWeights:
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is None:
        weights_path = os.getenv("BHAKTI_WEIGHTS_PATH", "")
        if weights_path and Path(weights_path).exists():
            _WEIGHTS_CACHE = ProfileWeights.from_dict(
                json.loads(Path(weights_path).read_text(encoding="utf-8"))
            )
        else:
            _WEIGHTS_CACHE = initialize_rarity_weights(bank, [])
    return _WEIGHTS_CACHE


def get_indexed_questions(
    bank: QuestionBank | None = None,
    weights: ProfileWeights | None = None,
) -> list[QuestionSpec]:
    """Return active questions that have real posterior coverage in the mounted weights.

    Falls back to all active questions when no weights file is mounted (e.g., offline tests).
    """
    b = bank or get_active_bank()
    w = weights or get_active_weights(b)
    active = b.active_questions()
    indexed = [q for q in active if is_dimension_indexed(q, w)]
    return indexed or active


def _get_qdrant_client():
    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL", "")
    if not url:
        return None
    return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=30)


def bm25_retrieve(ctx: Context, node_input: str) -> Event:
    """Deterministic FunctionNode: query Qdrant `bm25` named sparse vector directly."""
    query = str(node_input).strip()
    filters = ctx.state.get("search_filters") or None
    client = _get_qdrant_client()
    if client is None:
        return Event(
            output=RetrievalChannelOutput(
                query=query,
                channel="bm25",
                hits=[],
                diagnostics={"status": "qdrant_unconfigured", "query_tokens": 0, "hit_count": 0},
            )
        )

    idx, val = build_bm25_sparse(query)
    hits = query_qdrant_channel(
        client=client,
        collection_name=os.getenv("QDRANT_COLLECTION", "bhakti_verses_v1"),
        using="bm25",
        indices=idx,
        values=val,
        limit=100,
        filters=filters,
    )
    diag = {
        "query_tokens": len(idx),
        "hit_count": len(hits),
        "top_score": round(hits[0].score, 4) if hits else 0.0,
    }
    return Event(
        output=RetrievalChannelOutput(query=query, channel="bm25", hits=hits, diagnostics=diag),
        state={"temp:bm25_trace": diag},
    )


def filter_target_picks(
    bank: QuestionBank,
    weights: ProfileWeights,
    raw_picks: list[TargetPick],
) -> tuple[list[TargetPick], list[str]]:
    """Drop picks targeting unindexed dimensions or zero-support options so they never
    inflict uniform phantom mismatch penalties across every verse in Qdrant.
    """
    kept: list[TargetPick] = []
    dropped: list[str] = []
    by_qid = {q.qid: q for q in bank.questions}
    for pick in raw_picks:
        q = by_qid.get(pick.qid)
        if q is None or pick.option not in q.options:
            dropped.append(f"{pick.qid}={pick.option} (unknown_dimension_or_option)")
            continue
        if not is_dimension_indexed(q, weights):
            dropped.append(f"{pick.qid}={pick.option} (unindexed_dimension)")
            continue
        if not is_option_populated(q, pick.option, weights):
            dropped.append(f"{pick.qid}={pick.option} (zero_corpus_support)")
            continue
        kept.append(pick)
    return kept, dropped


def profile_retrieve(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Deterministic FunctionNode: merge parallel target-profile slices and query Qdrant `profile`."""
    bank = get_active_bank()
    weights = get_active_weights(bank)
    query = str(ctx.state.get("temp:user_query", ""))
    filters = ctx.state.get("search_filters") or None

    raw_picks: list[TargetPick] = []
    for payload in (node_input or {}).values():
        data = payload.model_dump() if hasattr(payload, "model_dump") else (payload or {})
        if not isinstance(data, dict):
            continue
        for qid, val in data.items():
            if not isinstance(val, dict):
                continue
            opt = val.get("option", "unspecified")
            prio = val.get("priority", "none")
            if opt != "unspecified" and prio != "none":
                raw_picks.append(
                    TargetPick(
                        qid=qid,
                        option=opt,
                        strength=1.0 if prio == "required" else 0.5,
                        priority=prio,
                    )
                )

    picks, dropped_picks = filter_target_picks(bank, weights, raw_picks)
    target = TargetProfile(query=query, picks=picks)
    client = _get_qdrant_client()
    indexed_count = len(get_indexed_questions(bank, weights))

    if client is None or not picks:
        reason = "qdrant_unconfigured" if client is None else "no_active_indexed_picks"
        diag = {
            "status": reason,
            "indexed_dims": indexed_count,
            "active_picks": len(picks),
            "dropped_picks": len(dropped_picks),
            "hit_count": 0,
        }
        return Event(
            output=RetrievalChannelOutput(
                query=query,
                channel="profile",
                hits=[],
                active_picks=picks,
                dropped_picks=dropped_picks,
                diagnostics=diag,
            ),
            state={
                "temp:profile_trace": {
                    "active_picks": [p.model_dump() for p in picks],
                    "dropped_picks": dropped_picks,
                    **diag,
                }
            },
        )

    idx, val = query_sparse_vector(bank, target, weights)
    hits = query_qdrant_channel(
        client=client,
        collection_name=os.getenv("QDRANT_COLLECTION", "bhakti_verses_v1"),
        using="profile",
        indices=idx,
        values=val,
        limit=100,
        filters=filters,
        target=target,
        weights=weights,
    )
    diag = {
        "indexed_dims": indexed_count,
        "active_picks": len(picks),
        "dropped_picks": len(dropped_picks),
        "hit_count": len(hits),
        "top_score": round(hits[0].score, 4) if hits else 0.0,
    }
    return Event(
        output=RetrievalChannelOutput(
            query=query,
            channel="profile",
            hits=hits,
            active_picks=picks,
            dropped_picks=dropped_picks,
            diagnostics=diag,
        ),
        state={
            "temp:profile_trace": {
                "active_picks": [p.model_dump() for p in picks],
                "dropped_picks": dropped_picks,
                **diag,
            }
        },
    )


def hydrate_verses_from_postgres(uids: list[str]) -> dict[str, HydratedVerse]:
    """Fetch verbatim Devanagari, IAST, translation, and sampradaya from Cloud Postgres."""
    db_url = os.getenv("DATABASE_URL", "")
    if not db_url or not uids:
        return {}

    import psycopg

    out: dict[str, HydratedVerse] = {}
    with psycopg.connect(db_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
                SELECT uid, scripture, kanda, sarga, verse_num,
                       raw_devanagari, raw_iast, translations, sampradaya
                FROM verses
                WHERE uid = ANY(%s)
                """,
            (uids,),
        )
        for row in cur.fetchall():
            translations = row[7] if isinstance(row[7], list) else json.loads(row[7] or "[]")
            tr_text = translations[0].get("text", "") if translations else ""
            out[row[0]] = HydratedVerse(
                uid=row[0],
                scripture=row[1],
                kanda=row[2],
                sarga=str(row[3]),
                verse_num=str(row[4]),
                raw_devanagari=row[5],
                raw_iast=row[6],
                translation=tr_text,
                sampradaya=row[8],
            )
    return out


def _build_retrieval_summary(
    channel_outputs: dict[str, RetrievalChannelOutput],
    fused: list[Any],
) -> str:
    parts: list[str] = []
    prof = channel_outputs.get("profile")
    bm25 = channel_outputs.get("bm25")
    if prof:
        pick_str = ", ".join(f"{p.qid}={p.option}({p.priority})" for p in prof.active_picks) or "none"
        parts.append(f"profile_picks=[{pick_str}]")
        if prof.dropped_picks:
            parts.append(f"dropped_picks=[{'; '.join(prof.dropped_picks)}]")
        top_p = f"{prof.hits[0].score:.2f}" if prof.hits else "n/a"
        parts.append(f"profile_hits={len(prof.hits)} (top={top_p})")
    if bm25:
        top_b = f"{bm25.hits[0].score:.2f}" if bm25.hits else "n/a"
        parts.append(f"bm25_hits={len(bm25.hits)} (top={top_b})")
    if fused:
        top_uids = ", ".join(h.uid for h in fused[:4])
        parts.append(f"top_fused=[{top_uids}]")
    return " | ".join(parts)


def fuse_and_hydrate(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Deterministic FunctionNode: weighted RRF fusion of profile + BM25 + Postgres hydration."""
    channel_hits = {}
    channel_outputs: dict[str, RetrievalChannelOutput] = {}
    query = str(ctx.state.get("temp:user_query", ""))
    for out in (node_input or {}).values():
        if isinstance(out, RetrievalChannelOutput):
            parsed = out
        elif isinstance(out, dict):
            parsed = RetrievalChannelOutput.model_validate(out)
        else:
            continue
        channel_outputs[parsed.channel] = parsed
        channel_hits[parsed.channel] = parsed.hits
        if parsed.query:
            query = parsed.query

    w_prof = float(os.getenv("BHAKTI_RRF_PROFILE_WEIGHT", "1.0"))
    w_bm25 = float(os.getenv("BHAKTI_RRF_BM25_WEIGHT", "1.0"))
    top_n = int(os.getenv("BHAKTI_RRF_TOP_N", "12"))
    fused = weighted_rrf_fuse(
        channel_hits,
        channel_weights={"profile": w_prof, "bm25": w_bm25},
        top_n=top_n,
    )

    uids = [h.uid for h in fused]
    hydrated_map = hydrate_verses_from_postgres(uids)
    verses: list[HydratedVerse] = []
    for h in fused:
        if h.uid in hydrated_map:
            hv = hydrated_map[h.uid]
            hv.explanations = h.explanations
            verses.append(hv)

    traditions = sorted({v.sampradaya for v in verses if v.sampradaya})
    retrieval_summary = _build_retrieval_summary(channel_outputs, fused)
    hydrated_ctx = HydratedContext(
        query=query,
        verses=verses,
        distinct_sampradayas=traditions,
        retrieval_summary=retrieval_summary,
    )
    # Persist hydrated UIDs/text snapshot and retrieval summary in temp scope for citation_gate & trace UI
    return Event(
        output=hydrated_ctx,
        state={
            "temp:attempts": 0,
            "temp:retrieval_summary": retrieval_summary,
            "temp:hydrated_verses": [v.model_dump() for v in verses],
        },
    )

"""Deterministic ADK 2.0 FunctionNodes for Qdrant sparse retrieval, RRF fusion, and Postgres hydration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from google.adk import Context, Event

from bhakti_agent.schemas import HydratedContext, HydratedVerse, RetrievalChannelOutput
from profile_embed.models import QuestionBank, TargetPick, TargetProfile
from profile_embed.retrieval import (
    ProfileWeights,
    build_bm25_sparse,
    initialize_rarity_weights,
    query_qdrant_channel,
    query_sparse_vector,
    weighted_rrf_fuse,
)
from profile_embed.seed import build_seed_bank

_BANK_CACHE: QuestionBank | None = None
_WEIGHTS_CACHE: ProfileWeights | None = None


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
        return Event(output=RetrievalChannelOutput(query=query, channel="bm25", hits=[]))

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
    return Event(output=RetrievalChannelOutput(query=query, channel="bm25", hits=hits))


def profile_retrieve(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Deterministic FunctionNode: merge parallel target-profile slices and query Qdrant `profile`."""
    bank = get_active_bank()
    weights = get_active_weights(bank)
    query = str(ctx.state.get("temp:user_query", ""))
    filters = ctx.state.get("search_filters") or None

    picks: list[TargetPick] = []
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
                picks.append(
                    TargetPick(
                        qid=qid,
                        option=opt,
                        strength=1.0 if prio == "required" else 0.5,
                        priority=prio,
                    )
                )

    target = TargetProfile(query=query, picks=picks)
    client = _get_qdrant_client()
    if client is None or not picks:
        return Event(output=RetrievalChannelOutput(query=query, channel="profile", hits=[]))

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
    return Event(output=RetrievalChannelOutput(query=query, channel="profile", hits=hits))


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


def fuse_and_hydrate(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Deterministic FunctionNode: weighted RRF fusion of profile + BM25 + Postgres hydration."""
    channel_hits = {}
    query = str(ctx.state.get("temp:user_query", ""))
    for out in (node_input or {}).values():
        if isinstance(out, RetrievalChannelOutput):
            channel_hits[out.channel] = out.hits
            if out.query:
                query = out.query
        elif isinstance(out, dict):
            parsed = RetrievalChannelOutput.model_validate(out)
            channel_hits[parsed.channel] = parsed.hits
            if parsed.query:
                query = parsed.query

    w_prof = float(os.getenv("BHAKTI_RRF_PROFILE_WEIGHT", "1.0"))
    w_bm25 = float(os.getenv("BHAKTI_RRF_BM25_WEIGHT", "1.0"))
    fused = weighted_rrf_fuse(
        channel_hits,
        channel_weights={"profile": w_prof, "bm25": w_bm25},
        top_n=8,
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
    hydrated_ctx = HydratedContext(
        query=query,
        verses=verses,
        distinct_sampradayas=traditions,
    )
    # Persist only hydrated UIDs/text snapshot in temp scope for citation_gate verification
    return Event(
        output=hydrated_ctx,
        state={
            "temp:attempts": 0,
            "temp:hydrated_verses": [v.model_dump() for v in verses],
        },
    )

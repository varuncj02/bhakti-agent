"""Sparse profile vector math, weight learning, paired bootstrap eval, and Qdrant RRF search."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from profile_embed.models import (
    DimensionExplanation,
    PosteriorRow,
    QuestionBank,
    QuestionSpec,
    RetrievalHit,
    TargetProfile,
    VerseRecord,
)

# Any dimension with >= 1 normalized posterior row over <= 18 options has min_o w_{d,o} <= ln(18) ~= 2.89.
# A weight >= 9.0 corresponds to freq <= 1.2e-4 (the eps=1e-4 floor for zero observed probability mass).
UNOBSERVED_WEIGHT_THRESHOLD = 9.0


@dataclass
class ProfileWeights:
    """Learned (or prior) positive match weights w_{d,o} and mismatch penalties lambda_d."""

    w: dict[str, float]  # key: f"{qid}={option}" -> >= 0
    lam: dict[str, float]  # key: qid -> >= 0
    indexed_qids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"w": self.w, "lam": self.lam}
        if self.indexed_qids:
            out["indexed_qids"] = list(self.indexed_qids)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileWeights:
        return cls(
            w=dict(data["w"]),
            lam=dict(data["lam"]),
            indexed_qids=list(data.get("indexed_qids", [])),
        )


def is_dimension_indexed(
    q: QuestionSpec,
    weights: ProfileWeights,
    *,
    max_unobserved_w: float = UNOBSERVED_WEIGHT_THRESHOLD,
) -> bool:
    """Return True if dimension `q` has real posterior coverage in `weights`.

    Handles both new weight files (explicit `indexed_qids` or zeroed unlabeled weights)
    and legacy weight files (where unlabeled dims hit the eps=1e-4 floor ~= 9.21 on every option).
    """
    if weights.indexed_qids:
        return q.qid in weights.indexed_qids
    if not q.options:
        return False
    opt_ws = [float(weights.w.get(f"{q.qid}={opt}", 0.0)) for opt in q.options]
    if float(weights.lam.get(q.qid, 0.0)) <= 0.0 and max(opt_ws, default=0.0) <= 0.0:
        return False
    return not all(w >= max_unobserved_w for w in opt_ws)


def is_option_populated(
    q: QuestionSpec,
    option: str,
    weights: ProfileWeights,
    *,
    max_unobserved_w: float = UNOBSERVED_WEIGHT_THRESHOLD,
) -> bool:
    """Return True if `(q.qid, option)` has non-zero support in the indexed corpus."""
    if not is_dimension_indexed(q, weights, max_unobserved_w=max_unobserved_w):
        return False
    w_do = float(weights.w.get(f"{q.qid}={option}", 0.0))
    return 0.0 < w_do < max_unobserved_w


def initialize_rarity_weights(
    bank: QuestionBank,
    posteriors: list[PosteriorRow],
    eps: float = 1e-4,
) -> ProfileWeights:
    """Initialize w_{d,o} = log(1 / freq(d,o)) and lambda_d = 0.5 * median_o w_{d,o}.

    - When `posteriors` is empty (offline fallback without a mounted weights file), returns
      neutral uniform weights (`w=1.0, lam=0.5`) across all questions.
    - When `posteriors` is non-empty, unlabeled dimensions (e.g., Pass-2 dims before Pass 2
      is executed) receive zero weights (`w=0.0, lam=0.0`) and are omitted from `indexed_qids`
      so they never inflict phantom mismatch penalties during Qdrant sparse search.
    """
    if not posteriors:
        return ProfileWeights(
            w={f"{q.qid}={opt}": 1.0 for q in bank.questions for opt in q.options},
            lam={q.qid: 0.5 for q in bank.questions},
            indexed_qids=[],
        )

    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for row in posteriors:
        counts[row.qid] += 1
        for opt, p in row.probs.items():
            sums[f"{row.qid}={opt}"] += p

    w: dict[str, float] = {}
    lam: dict[str, float] = {}
    indexed_qids: list[str] = []
    for q in bank.questions:
        n_q = counts.get(q.qid, 0)
        if n_q <= 0:
            for opt in q.options:
                w[f"{q.qid}={opt}"] = 0.0
            lam[q.qid] = 0.0
            continue
        indexed_qids.append(q.qid)
        dim_ws: list[float] = []
        for opt in q.options:
            key = f"{q.qid}={opt}"
            freq = max(eps, sums.get(key, 0.0) / n_q)
            val = max(0.0, math.log(1.0 / min(1.0, freq)))
            w[key] = val
            dim_ws.append(val)
        lam[q.qid] = 0.5 * float(np.median(dim_ws)) if dim_ws else 0.5
    return ProfileWeights(w=w, lam=lam, indexed_qids=indexed_qids)


def verse_sparse_vector(
    bank: QuestionBank,
    verse_posteriors: dict[str, dict[str, float]],
    min_prob: float = 0.02,
) -> tuple[list[int], list[float]]:
    """Build unweighted sparse verse vector from calibrated probabilities (omitting < min_prob)."""
    indices: list[int] = []
    values: list[float] = []
    for q in bank.questions:
        probs = verse_posteriors.get(q.qid)
        if not probs:
            continue
        for opt in q.options:
            p = float(probs.get(opt, 0.0))
            if p >= min_prob:
                indices.append(bank.option_id(q.qid, opt))
                values.append(p)
    return indices, values


def query_sparse_vector(
    bank: QuestionBank,
    target: TargetProfile,
    weights: ProfileWeights,
) -> tuple[list[int], list[float]]:
    """Build weighted sparse query vector whose dot product with raw verse probabilities
    equals `sum_{(d,o,s)} s * (w_{d,o} * p_v(d=o) - lam_d * (1 - p_v(d=o)))` exactly.
    """
    acc: dict[int, float] = defaultdict(float)
    for pick in target.picks:
        q = bank.by_id(pick.qid)
        w_do = weights.w.get(f"{q.qid}={pick.option}", 1.0)
        lam_d = weights.lam.get(q.qid, 0.5)
        for opt in q.options:
            idx = bank.option_id(q.qid, opt)
            if opt == pick.option:
                acc[idx] += pick.strength * w_do
            else:
                acc[idx] -= pick.strength * lam_d
    sorted_items = sorted(acc.items())
    return [i for i, _ in sorted_items], [v for _, v in sorted_items]


def score_verse_profile(
    target: TargetProfile,
    verse_posteriors: dict[str, dict[str, float]],
    weights: ProfileWeights,
) -> tuple[float, list[DimensionExplanation]]:
    """Direct formula evaluation + per-dimension contribution breakdown for explanations."""
    total = 0.0
    explanations: list[DimensionExplanation] = []
    for pick in target.picks:
        p = float(verse_posteriors.get(pick.qid, {}).get(pick.option, 0.0))
        w_do = weights.w.get(f"{pick.qid}={pick.option}", 1.0)
        lam_d = weights.lam.get(pick.qid, 0.5)
        contrib = pick.strength * (w_do * p - lam_d * (1.0 - p))
        total += contrib
        explanations.append(
            DimensionExplanation(
                qid=pick.qid,
                option=pick.option,
                prob=round(p, 4),
                contribution=round(contrib, 4),
            )
        )
    explanations.sort(key=lambda e: e.contribution, reverse=True)
    return total, explanations


@dataclass
class TrainingQuery:
    """One synthetic training query with candidate pool and relevant UID set."""

    query_id: str
    target: TargetProfile
    candidate_uids: list[str]
    relevant_uids: set[str]


def learn_profile_weights(
    bank: QuestionBank,
    prior_weights: ProfileWeights,
    train_queries: list[TrainingQuery],
    verse_posteriors: dict[str, dict[str, dict[str, float]]],
    *,
    l2_reg: float = 0.05,
    max_iter: int = 100,
) -> ProfileWeights:
    """Learn non-negative w_{d,o} and lambda_d via softmax listwise loss + L2 pull to prior."""
    w_keys = [f"{q.qid}={opt}" for q in bank.questions for opt in q.options]
    lam_keys = [q.qid for q in bank.questions]
    w_idx = {k: i for i, k in enumerate(w_keys)}
    lam_idx = {k: len(w_keys) + i for i, k in enumerate(lam_keys)}

    theta0 = np.array(
        [prior_weights.w.get(k, 1.0) for k in w_keys]
        + [prior_weights.lam.get(k, 0.5) for k in lam_keys],
        dtype=float,
    )

    # Precompute sparse feature matrices per query for fast optimization
    prepared: list[tuple[np.ndarray, np.ndarray]] = []
    n_params = len(theta0)
    for tq in train_queries:
        if not tq.candidate_uids or not tq.relevant_uids:
            continue
        rel_mask = np.array([u in tq.relevant_uids for u in tq.candidate_uids], dtype=bool)
        if not rel_mask.any():
            continue
        mat = np.zeros((len(tq.candidate_uids), n_params), dtype=float)
        for row_i, uid in enumerate(tq.candidate_uids):
            vp = verse_posteriors.get(uid, {})
            for pick in tq.target.picks:
                p = float(vp.get(pick.qid, {}).get(pick.option, 0.0))
                wk = f"{pick.qid}={pick.option}"
                if wk in w_idx:
                    mat[row_i, w_idx[wk]] += pick.strength * p
                if pick.qid in lam_idx:
                    mat[row_i, lam_idx[pick.qid]] -= pick.strength * (1.0 - p)
        prepared.append((mat, rel_mask))

    if not prepared:
        return prior_weights

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        total_loss = 0.0
        grad = np.zeros_like(theta)
        for mat, rel_mask in prepared:
            scores = mat @ theta
            s_max = float(np.max(scores))
            exp_s = np.exp(scores - s_max)
            denom = float(np.sum(exp_s))
            rel_sum = float(np.sum(exp_s[rel_mask]))
            total_loss += -math.log(max(rel_sum / denom, 1e-12))

            p_all = exp_s / denom
            p_rel = np.zeros_like(exp_s)
            p_rel[rel_mask] = exp_s[rel_mask] / max(rel_sum, 1e-12)
            grad += mat.T @ (p_all - p_rel)

        n_q = len(prepared)
        diff = theta - theta0
        total_loss = total_loss / n_q + 0.5 * l2_reg * float(np.dot(diff, diff))
        grad = grad / n_q + l2_reg * diff
        return total_loss, grad

    bounds = [(0.0, None)] * n_params
    res = minimize(
        loss_and_grad,
        theta0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iter},
    )
    opt_theta = np.maximum(0.0, res.x)
    return ProfileWeights(
        w={k: round(float(opt_theta[w_idx[k]]), 6) for k in w_keys},
        lam={k: round(float(opt_theta[lam_idx[k]]), 6) for k in lam_keys},
        indexed_qids=list(prior_weights.indexed_qids),
    )


def compute_retrieval_metrics(
    ranked_uids_by_q: dict[str, list[str]],
    relevant_by_q: dict[str, set[str]],
) -> dict[str, float]:
    """Compute Recall@1/5/8/20, MRR, and nDCG@10 across queries."""
    recalls = {1: [], 5: [], 8: [], 20: []}
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for qid, rel in relevant_by_q.items():
        if not rel:
            continue
        ranked = ranked_uids_by_q.get(qid, [])
        for k, bucket in recalls.items():
            hits = sum(1 for u in ranked[:k] if u in rel)
            bucket.append(hits / len(rel))
        rr = 0.0
        for rank, u in enumerate(ranked, start=1):
            if u in rel:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        dcg = sum(1.0 / math.log2(rank + 1) for rank, u in enumerate(ranked[:10], start=1) if u in rel)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel), 10) + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "recall@1": round(float(np.mean(recalls[1])) if recalls[1] else 0.0, 4),
        "recall@5": round(float(np.mean(recalls[5])) if recalls[5] else 0.0, 4),
        "recall@8": round(float(np.mean(recalls[8])) if recalls[8] else 0.0, 4),
        "recall@20": round(float(np.mean(recalls[20])) if recalls[20] else 0.0, 4),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        "ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
    }


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for mean(scores_a - scores_b). Returns (mean_diff, lo, hi)."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diffs = a - b
    if len(diffs) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return (
        round(float(diffs.mean()), 4),
        round(float(np.percentile(means, 2.5)), 4),
        round(float(np.percentile(means, 97.5)), 4),
    )


def ensure_qdrant_collection(client: Any, collection_name: str = "bhakti_verses_v1") -> None:
    """Create Qdrant collection with named sparse vectors `profile` and `bm25` (IDF) and payload indexes."""
    from qdrant_client import models

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={},
            sparse_vectors_config={
                "profile": models.SparseVectorParams(),
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )
    if hasattr(client, "create_payload_index"):
        for field_name in ("scripture", "kanda", "sampradaya", "canon_layer"):
            try:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:  # noqa: BLE001, S110 - index may already exist on Qdrant Cloud
                pass


_IAST_TRAILING_MODIFIERS: tuple[str, ...] = ("ḥ", "ṃ", "ṁ")
# Ordered longest-first so multi-character endings are matched cleanly.
_SANSKRIT_CASE_SUFFIXES: tuple[str, ...] = (
    "ānām",
    "ānāṃ",
    "yāḥ",
    "yāṃ",
    "yām",
    "sya",
    "ena",
    "eṇa",
    "āya",
    "eṣu",
)


def _strip_diacritics(text: str) -> str:
    """Remove Unicode combining diacritical marks via NFD decomposition."""
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def _phonetic_canonical(raw_form: str) -> str:
    """Compute a deterministic Indic phonetic canonical form (without namespace prefix)."""
    s = raw_form.replace("ṛ", "ri").replace("ṝ", "ri")
    s = _strip_diacritics(s)
    s = (
        s.replace("aa", "a")
        .replace("ee", "i")
        .replace("ii", "i")
        .replace("oo", "u")
        .replace("uu", "u")
    )
    s = (
        s.replace("sh", "s")
        .replace("chh", "c")
        .replace("ch", "c")
        .replace("th", "t")
        .replace("w", "v")
    )
    # Normalize anusvara `m` before velar/palatal/dental stops (e.g. saṃkaṭa -> sankata)
    s = re.sub(r"m(?=[kgcjtd])", "n", s)
    if len(s) >= 5 and s[-1] in ("h", "m"):
        s = s[:-1]
    return s


def tokenize_bm25_terms(text: str) -> list[tuple[str, float]]:
    """Tokenize text into 4-layer weighted BM25 terms for cross-script Sanskrit/IAST/ASCII recall.

    For each NFC-normalized, lowercased Unicode word token, emits deduplicated `(term, weight)`
    pairs (keeping the maximum weight when multiple layers produce the same term):
      1. Exact raw NFC lowercased token (`weight=1.0`) — exact IAST precision & index compat.
      2. ASCII diacritic-folded token via NFD combining-mark removal (`weight=1.0`).
      3. IAST visarga/anusvāra-stripped & guarded Sanskrit nominal case-stem fold (`weight=0.75`).
      4. `"ph:"`-namespaced Indic phonetic canonical token (`weight=0.5`), emitted for the token
         and any distinct Layer-3 stripped/stemmed forms.
    """
    normalized = unicodedata.normalize("NFC", text).lower()
    raw_tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    emitted: list[tuple[str, float]] = []

    for tok in raw_tokens:
        per_token: dict[str, float] = {}

        def _add(term: str, weight: float, bucket: dict[str, float] = per_token) -> None:
            if term and weight > bucket.get(term, 0.0):
                bucket[term] = weight

        # Layer 1: Exact raw NFC lowercased token
        _add(tok, 1.0)

        # Layer 2: ASCII diacritic-folded token
        ascii_tok = _strip_diacritics(tok)
        _add(ascii_tok, 1.0)

        # Layer 3: IAST visarga/anusvāra stripping + guarded Sanskrit nominal case-stem fold
        layer3_raw_forms: list[str] = []
        if tok.endswith(_IAST_TRAILING_MODIFIERS) and len(tok) - 1 >= 3:
            stripped_raw = tok[:-1]
            layer3_raw_forms.append(stripped_raw)
            _add(_strip_diacritics(stripped_raw), 0.75)

        has_diacritic = ascii_tok != tok
        if has_diacritic or len(tok) >= 6:
            for suffix in _SANSKRIT_CASE_SUFFIXES:
                if tok.endswith(suffix):
                    stem_raw = tok[: -len(suffix)]
                    if len(stem_raw) >= 4:
                        layer3_raw_forms.append(stem_raw)
                        _add(_strip_diacritics(stem_raw), 0.75)
                    break

        # Layer 4: "ph:"-namespaced Indic phonetic canonical form
        for raw_form in (tok, *layer3_raw_forms):
            phon = _phonetic_canonical(raw_form)
            if phon:
                _add(f"ph:{phon}", 0.5)

        emitted.extend(per_token.items())

    return emitted


def build_bm25_sparse(text: str, vocab_size: int = 2**20) -> tuple[list[int], list[float]]:
    """Lightweight deterministic hashed weighted-TF sparse vector for Qdrant IDF BM25."""
    tf: dict[int, float] = defaultdict(float)
    for term, weight in tokenize_bm25_terms(text):
        h = int(hashlib.blake2b(term.encode("utf-8"), digest_size=4).hexdigest(), 16) % vocab_size
        tf[h] += weight
    items = sorted(tf.items())
    return [i for i, _ in items], [v for _, v in items]


def _compact_posteriors(
    verse_post: dict[str, dict[str, float]],
    min_prob: float = 0.02,
) -> dict[str, dict[str, float]]:
    """Keep only non-trivial posterior probabilities (>= min_prob) to shrink Qdrant payloads."""
    out: dict[str, dict[str, float]] = {}
    for qid, probs in verse_post.items():
        kept = {opt: round(float(p), 4) for opt, p in probs.items() if float(p) >= min_prob}
        if kept:
            out[qid] = kept
    return out


def _upsert_with_retry(
    client: Any,
    collection_name: str,
    points: list[Any],
    *,
    max_attempts: int = 4,
    base_delay_s: float = 1.0,
) -> None:
    """Upsert a batch of points to Qdrant with exponential backoff on transient resets/timeouts."""
    import time

    for attempt in range(1, max_attempts + 1):
        try:
            client.upsert(collection_name=collection_name, points=points)
            return
        except Exception:
            if attempt >= max_attempts:
                raise
            time.sleep(base_delay_s * (2 ** (attempt - 1)))


def _verse_index_fingerprint(
    p_idx: list[int],
    p_val: list[float],
    b_idx: list[int],
    b_val: list[float],
    payload: dict[str, Any],
) -> str:
    """Deterministic SHA-256 fingerprint of a verse's sparse vectors and Qdrant payload."""
    blob = json.dumps(
        {
            "p_i": p_idx,
            "p_v": p_val,
            "b_i": b_idx,
            "b_v": b_val,
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def index_verses_to_qdrant(
    *,
    client: Any,
    collection_name: str,
    bank: QuestionBank,
    verses: list[VerseRecord],
    posteriors_by_uid: dict[str, dict[str, dict[str, float]]],
    batch_size: int = 64,
    manifest_path: Path | None = None,
    incremental: bool = True,
    only_uids: set[str] | None = None,
) -> int:
    """Upsert verse profile + BM25 sparse vectors and compact filterable payloads into Qdrant.

    When `incremental=True` and `manifest_path` is provided, verses whose sparse vectors and
    payload match their previously indexed SHA-256 fingerprint are skipped (zero redundant
    writes). Qdrant computes BM25 IDF dynamically server-side, so old points stay valid when
    new scriptures are appended.
    """
    import uuid

    from qdrant_client import models

    ensure_qdrant_collection(client, collection_name)
    prior_hashes: dict[str, str] = {}
    if manifest_path is not None and manifest_path.exists():
        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_manifest, dict):
                prior_hashes = {str(k): str(v) for k, v in raw_manifest.items()}
        except Exception:  # noqa: BLE001
            prior_hashes = {}

    target_verses = [v for v in verses if only_uids is None or v.uid in only_uids]
    updated_hashes = dict(prior_hashes)
    points: list[Any] = []
    pending_hashes: list[tuple[str, str]] = []
    total = 0

    for v in target_verses:
        v_post = posteriors_by_uid.get(v.uid, {})
        p_idx, p_val = verse_sparse_vector(bank, v_post)
        bm25_text = " ".join(
            part for part in [v.primary_translation, v.lemmas, v.raw_iast] if part
        )
        b_idx, b_val = build_bm25_sparse(bm25_text)
        payload = {
            "uid": v.uid,
            "scripture": v.scripture,
            "kanda": v.kanda,
            "sarga": str(v.sarga),
            "sampradaya": v.sampradaya,
            "canon_layer": v.canon_layer,
            "episode_id": v.episode_id,
            "posteriors": _compact_posteriors(v_post),
        }
        fp = _verse_index_fingerprint(p_idx, p_val, b_idx, b_val, payload)
        if incremental and prior_hashes.get(v.uid) == fp:
            continue

        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, v.uid))
        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "profile": models.SparseVector(indices=p_idx, values=p_val),
                    "bm25": models.SparseVector(indices=b_idx, values=b_val),
                },
                payload=payload,
            )
        )
        pending_hashes.append((v.uid, fp))
        if len(points) >= batch_size:
            _upsert_with_retry(client, collection_name, points)
            for uid, h in pending_hashes:
                updated_hashes[uid] = h
            total += len(points)
            points = []
            pending_hashes = []
    if points:
        _upsert_with_retry(client, collection_name, points)
        for uid, h in pending_hashes:
            updated_hashes[uid] = h
        total += len(points)

    if manifest_path is not None and (total > 0 or not manifest_path.exists()):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(updated_hashes, sort_keys=True), encoding="utf-8")
        tmp_path.replace(manifest_path)

    return total


def query_qdrant_channel(
    *,
    client: Any,
    collection_name: str,
    using: str,
    indices: list[int],
    values: list[float],
    limit: int = 20,
    filters: dict[str, str] | None = None,
    target: TargetProfile | None = None,
    weights: ProfileWeights | None = None,
) -> list[RetrievalHit]:
    """Query one named sparse channel (`profile` or `bm25`) with pre-scoring payload filters."""
    from qdrant_client import models

    if not indices:
        return []
    q_filter = None
    if filters:
        must = [
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filters.items()
            if v
        ]
        if must:
            q_filter = models.Filter(must=must)

    resp = client.query_points(
        collection_name=collection_name,
        query=models.SparseVector(indices=indices, values=values),
        using=using,
        query_filter=q_filter,
        limit=limit,
        with_payload=True,
    )
    hits: list[RetrievalHit] = []
    for pt in resp.points:
        pl = pt.payload or {}
        explanations: list[DimensionExplanation] = []
        if using == "profile" and target and weights:
            _, explanations = score_verse_profile(target, pl.get("posteriors", {}), weights)
        hits.append(
            RetrievalHit(
                uid=str(pl.get("uid", pt.id)),
                score=float(pt.score),
                channel="profile" if using == "profile" else "bm25",
                scripture=str(pl.get("scripture", "")),
                sampradaya=str(pl.get("sampradaya", "")),
                explanations=explanations[:4],
            )
        )
    return hits


def weighted_rrf_fuse(
    channel_hits: dict[str, list[RetrievalHit]],
    channel_weights: dict[str, float] | None = None,
    *,
    k: int = 60,
    top_n: int = 12,
) -> list[RetrievalHit]:
    """Deterministic weighted Reciprocal Rank Fusion over channel hits."""
    weights = channel_weights or {"profile": 1.0, "bm25": 1.0}
    rrf_scores: dict[str, float] = defaultdict(float)
    meta: dict[str, RetrievalHit] = {}
    for ch, hits in channel_hits.items():
        w = weights.get(ch, 1.0)
        for rank, h in enumerate(hits, start=1):
            rrf_scores[h.uid] += w / (k + rank)
            if h.uid not in meta or (h.explanations and not meta[h.uid].explanations):
                meta[h.uid] = h

    ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return [
        RetrievalHit(
            uid=uid,
            score=round(score, 6),
            channel="rrf",
            scripture=meta[uid].scripture,
            sampradaya=meta[uid].sampradaya,
            explanations=meta[uid].explanations,
        )
        for uid, score in ranked
    ]

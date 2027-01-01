"""Tests for sparse vector dot-product equivalence, weight learning, RRF, boosting, and alignment."""

from __future__ import annotations

import hashlib
import unicodedata
from types import SimpleNamespace

from pipelines.parse_and_align import align_sarga_monotonic, parse_gretil_sundara_kanda
from profile_embed.boosting import (
    MistakeCase,
    filter_duplicate_candidates,
    score_candidate_pair_flip,
)
from profile_embed.models import QuestionSpec, RetrievalHit, TargetPick, TargetProfile, VerseRecord
from profile_embed.retrieval import (
    ProfileWeights,
    TrainingQuery,
    build_bm25_sparse,
    compute_retrieval_metrics,
    learn_profile_weights,
    paired_bootstrap_ci,
    query_sparse_vector,
    score_verse_profile,
    tokenize_bm25_terms,
    verse_sparse_vector,
    weighted_rrf_fuse,
)
from profile_embed.seed import build_seed_bank
from profile_embed.synth import InMemoryBM25


def _sparse_dot(i1: list[int], v1: list[float], i2: list[int], v2: list[float]) -> float:
    m2 = dict(zip(i2, v2, strict=True))
    return sum(val * m2.get(idx, 0.0) for idx, val in zip(i1, v1, strict=True))


def test_qdrant_sparse_dot_product_matches_formula_exactly() -> None:
    bank = build_seed_bank()
    weights = ProfileWeights(
        w={"speaker=hanuman": 2.4, "b_dasya=yes": 1.8},
        lam={"speaker": 0.9, "b_dasya": 0.6},
    )
    verse_post = {
        "speaker": {"hanuman": 0.75, "narrator": 0.15, "rama": 0.10},
        "b_dasya": {"yes": 0.80, "no": 0.20},
    }
    target = TargetProfile(
        query="What does Hanuman teach about servant devotion?",
        picks=[
            TargetPick(qid="speaker", option="hanuman", strength=1.0, priority="required"),
            TargetPick(qid="b_dasya", option="yes", strength=0.5, priority="preferred"),
        ],
    )

    v_idx, v_val = verse_sparse_vector(bank, verse_post, min_prob=0.0)
    q_idx, q_val = query_sparse_vector(bank, target, weights)
    dot = _sparse_dot(q_idx, q_val, v_idx, v_val)
    direct, expl = score_verse_profile(target, verse_post, weights)

    assert abs(dot - direct) < 1e-9
    assert len(expl) == 2
    assert expl[0].qid == "speaker"


def test_weight_learning_and_rrf_and_bootstrap() -> None:
    bank = build_seed_bank()
    prior = ProfileWeights(
        w={f"{q.qid}={o}": 1.0 for q in bank.questions for o in q.options},
        lam={q.qid: 0.5 for q in bank.questions},
    )
    post = {
        "u1": {"speaker": {"hanuman": 0.95, "narrator": 0.05}, "b_dasya": {"yes": 0.9, "no": 0.1}},
        "u2": {"speaker": {"hanuman": 0.10, "narrator": 0.90}, "b_dasya": {"yes": 0.1, "no": 0.9}},
    }
    tq = TrainingQuery(
        query_id="q1",
        target=TargetProfile(
            query="Hanuman servant devotion",
            picks=[
                TargetPick(qid="speaker", option="hanuman", strength=1.0, priority="required"),
                TargetPick(qid="b_dasya", option="yes", strength=1.0, priority="required"),
            ],
        ),
        candidate_uids=["u1", "u2"],
        relevant_uids={"u1"},
    )
    learned = learn_profile_weights(bank, prior, [tq], post, max_iter=30)
    assert all(v >= 0.0 for v in learned.w.values())
    assert all(v >= 0.0 for v in learned.lam.values())
    assert learned.w["speaker=hanuman"] > prior.w["speaker=hanuman"]

    fused = weighted_rrf_fuse(
        {
            "profile": [RetrievalHit(uid="u1", score=3.0, channel="profile"), RetrievalHit(uid="u2", score=1.0, channel="profile")],
            "bm25": [RetrievalHit(uid="u2", score=5.0, channel="bm25"), RetrievalHit(uid="u1", score=4.0, channel="bm25")],
        },
        channel_weights={"profile": 1.5, "bm25": 1.0},
    )
    assert fused[0].uid == "u1"

    metrics = compute_retrieval_metrics({"q1": ["u1", "u2"]}, {"q1": {"u1"}})
    assert metrics["recall@1"] == 1.0 and metrics["mrr"] == 1.0

    mean_d, lo, hi = paired_bootstrap_ci([1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5])
    assert mean_d == 0.5 and lo > 0.0 and hi >= lo


def test_boosting_dedup_and_pair_flip() -> None:
    bank = build_seed_bank()
    dup = QuestionSpec(
        qid="dup_q",
        group="Boosted",
        prompt_question="Does the verse show Hanuman's physical strength, might, or valor?",
        definition="Duplicate test",
        options=["no", "yes"],
        default_option="no",
    )
    fresh = QuestionSpec(
        qid="fresh_q",
        group="Boosted",
        prompt_question="Does Hanuman carry Rāma's signet ring to prove his identity?",
        definition="Ring token verification",
        options=["no", "yes"],
        default_option="no",
    )
    kept = filter_duplicate_candidates([dup, fresh], bank.questions)
    assert [q.qid for q in kept] == ["fresh_q"]

    cases = [
        MistakeCase(
            query_id=f"q{i}",
            relevant_uid=f"a{i}",
            wrong_uid=f"b{i}",
            target=TargetProfile(
                query="ring",
                picks=[TargetPick(qid="fresh_q", option="yes", strength=1.0, priority="required")],
            ),
        )
        for i in range(6)
    ]
    posts = {
        **{f"a{i}": {"fresh_q": {"yes": 0.9, "no": 0.1}} for i in range(6)},
        **{f"b{i}": {"fresh_q": {"yes": 0.1, "no": 0.9}} for i in range(6)},
    }
    res = score_candidate_pair_flip("fresh_q", cases, posts, reliability_passed=True)
    assert res.accepted is True
    assert res.pinned_cases == 6
    assert res.pair_flip >= 0.75


def test_gretil_parser_and_monotonic_alignment() -> None:
    sample = (
        "R_5,001.001a tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ\n"
        "R_5,001.001c iyeṣa padamanveṣṭuṃ cāraṇācarite pathi\n"
        "R_5,001.002a duṣkaraṃ niṣpratidvandvaṃ cikīrṣan karma vānaraḥ\n"
        "R_5,001.002c samudagraśirogrīvo gavāṃ patir ivābabhau\n"
    )
    bori = parse_gretil_sundara_kanda(sample)
    assert len(bori) == 2
    assert bori[0].uid == "iti:valmiki_ramayana:bori:05:001:001"
    assert len(bori[0].segments) == 2

    southern = [
        VerseRecord(
            uid="iti:valmiki_ramayana:south:05:001:001",
            scripture="Valmiki Ramayana",
            raw_iast="tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ | iyeṣa padamanveṣṭuṃ cāraṇācarite pathi ||",
            segments=["tato rāvaṇanītāyāḥ", "iyeṣa padamanveṣṭuṃ"],
        ),
        VerseRecord(
            uid="iti:valmiki_ramayana:south:05:001:002",
            scripture="Valmiki Ramayana",
            raw_iast="extra southern interpolated verse not present in critical edition",
            segments=["extra southern"],
        ),
        VerseRecord(
            uid="iti:valmiki_ramayana:south:05:001:003",
            scripture="Valmiki Ramayana",
            raw_iast="duṣkaraṃ niṣpratidvandvaṃ cikīrṣan karma vānaraḥ | samudagraśirogrīvo gavāṃ patir ivābabhau ||",
            segments=["duṣkaraṃ niṣpratidvandvaṃ", "samudagraśirogrīvo"],
        ),
    ]
    pairs, rate = align_sarga_monotonic(bori, southern, min_similarity=0.60)
    assert rate == 1.0
    assert any(b is None and s is not None and s.uid.endswith(":002") for b, s, _ in pairs)


def test_unlabeled_and_legacy_zero_support_dimension_guards() -> None:
    from profile_embed.models import PosteriorRow
    from profile_embed.retrieval import (
        initialize_rarity_weights,
        is_dimension_indexed,
        is_option_populated,
    )

    bank = build_seed_bank()
    q_p1 = bank.by_id("speaker")
    q_p2 = bank.by_id("q_protector")
    q_benefit = bank.by_id("p_benefit")

    # New weights from Pass-1-only posteriors: Pass-2 dims get w=0, lam=0 and excluded from indexed_qids
    posteriors = [
        PosteriorRow(
            uid="u1",
            qid="speaker",
            probs={"hanuman": 0.9, "narrator": 0.1},
            top_option="hanuman",
        ),
        PosteriorRow(
            uid="u1",
            qid="p_benefit",
            probs={"none": 1.0},
            top_option="none",
        ),
    ]
    w_new = initialize_rarity_weights(bank, posteriors)
    assert is_dimension_indexed(q_p1, w_new) is True
    assert is_dimension_indexed(q_p2, w_new) is False
    assert w_new.lam["q_protector"] == 0.0
    assert is_option_populated(q_p1, "hanuman", w_new) is True
    assert is_option_populated(q_benefit, "protection_fearlessness", w_new) is False

    # Legacy weights file (no indexed_qids; unlabeled Pass-2 dims sit at eps floor ~9.2103 on all options)
    w_legacy = ProfileWeights(
        w={
            **{f"speaker={o}": (0.5 if o == "hanuman" else 2.3) for o in q_p1.options},
            **{f"q_protector={o}": 9.21034 for o in q_p2.options},
            **{f"p_benefit={o}": (0.01 if o == "none" else 9.21034) for o in q_benefit.options},
        },
        lam={"speaker": 1.15, "q_protector": 4.60517, "p_benefit": 4.60517},
    )
    assert is_dimension_indexed(q_p1, w_legacy) is True
    assert is_dimension_indexed(q_p2, w_legacy) is False
    assert is_option_populated(q_benefit, "protection_fearlessness", w_legacy) is False
    assert is_option_populated(q_p1, "hanuman", w_legacy) is True


def test_tokenize_bm25_terms_four_layers_and_edge_cases() -> None:
    # Empty and punctuation-only inputs produce no terms
    assert tokenize_bm25_terms("") == []
    assert tokenize_bm25_terms("--- !!! ??? ... ___") == []

    # NFC vs NFD equivalence
    nfc_sita = unicodedata.normalize("NFC", "Sītā")
    nfd_sita = unicodedata.normalize("NFD", "Sītā")
    assert nfc_sita != nfd_sita
    assert tokenize_bm25_terms(nfc_sita) == tokenize_bm25_terms(nfd_sita)

    # Per-token deduplication keeps max weight (1.0 for exact+ASCII "sita", 0.5 for phonetic)
    sita_terms = tokenize_bm25_terms("sita")
    assert sita_terms == [("sita", 1.0), ("ph:sita", 0.5)]

    # Layer 1 + Layer 2 + Layer 3 (visarga strip) + Layer 4 (phonetic)
    anirveda_map = dict(tokenize_bm25_terms("anirvedaḥ"))
    assert anirveda_map["anirvedaḥ"] == 1.0
    assert anirveda_map["anirvedah"] == 1.0
    assert anirveda_map["anirveda"] == 0.75
    assert anirveda_map["ph:anirveda"] == 0.5

    # Layer 3 guarded Sanskrit nominal case-stem fold + Layer 4 phonetic on stem
    sitayah_map = dict(tokenize_bm25_terms("sītāyāḥ"))
    assert sitayah_map["sītāyāḥ"] == 1.0
    assert sitayah_map["sitayah"] == 1.0
    assert sitayah_map["sitaya"] == 0.75
    assert sitayah_map["sita"] == 0.75
    assert sitayah_map["ph:sita"] == 0.5

    lankayam_map = dict(tokenize_bm25_terms("laṅkāyāṃ"))
    assert lankayam_map["lanka"] == 0.75
    assert lankayam_map["ph:lanka"] == 0.5

    ramasya_map = dict(tokenize_bm25_terms("rāmasya"))
    assert ramasya_map["rama"] == 0.75
    assert ramasya_map["ph:rama"] == 0.5

    kosalendra_map = dict(tokenize_bm25_terms("kosalendrasya"))
    assert kosalendra_map["kosalendra"] == 0.75
    assert kosalendra_map["ph:kosalendra"] == 0.5

    # Short ASCII words and short IAST tokens are NOT over-stripped
    assert dict(tokenize_bm25_terms("arena")) == {"arena": 1.0, "ph:arena": 0.5}
    ham_map = dict(tokenize_bm25_terms("haṃ"))
    assert "ha" not in ham_map
    assert ham_map["haṃ"] == 1.0
    assert ham_map["ham"] == 1.0
    assert ham_map["ph:ham"] == 0.5

    # Repeated words emit per-occurrence terms so TF accumulates across repetitions
    rep = tokenize_bm25_terms("anirvedaḥ śriyo mūlam anirvedaḥ")
    assert sum(w for term, w in rep if term == "anirvedaḥ") == 2.0
    assert sum(w for term, w in rep if term == "anirveda") == 1.5


def test_build_bm25_sparse_cross_script_overlap_and_english_precision() -> None:
    vocab_size = 2**20

    # Determinism, sorted indices, and exact raw-token backward compatibility
    idx_a, val_a = build_bm25_sparse("anirvedaḥ śriyo mūlam", vocab_size=vocab_size)
    idx_b, val_b = build_bm25_sparse("anirvedaḥ śriyo mūlam", vocab_size=vocab_size)
    assert idx_a == idx_b and val_a == val_b
    assert idx_a == sorted(idx_a)
    assert len(idx_a) == len(set(idx_a))

    raw_hash = int(hashlib.blake2b("anirvedaḥ".encode(), digest_size=4).hexdigest(), 16) % vocab_size
    assert dict(zip(idx_a, val_a, strict=True))[raw_hash] >= 1.0

    # All required cross-script / IAST / ASCII / visarga / stem / phonetic pairs overlap strongly
    cross_script_pairs = [
        ("anirveda", "anirvedaḥ"),
        ("anirveda", "anirvedah"),
        ("chudamani", "cūḍāmaṇiṃ"),
        ("chudamani", "cūḍāmaṇi"),
        ("choodamani", "cūḍāmaṇiṃ"),
        ("lanka", "laṅkā"),
        ("lanka", "laṅkāyāṃ"),
        ("sita", "sītā"),
        ("sita", "sītāyāḥ"),
        ("sita", "seetha"),
        ("seetha", "sītāyāḥ"),
        ("krishna", "kṛṣṇa"),
        ("ashoka", "aśoka"),
        ("chalisa", "cālīsā"),
        ("phalashruti", "phalaśruti"),
        ("daso'ham", "dāso'haṃ"),
    ]
    for query_text, verse_text in cross_script_pairs:
        qi, qv = build_bm25_sparse(query_text, vocab_size=vocab_size)
        vi, vv = build_bm25_sparse(verse_text, vocab_size=vocab_size)
        shared = set(qi) & set(vi)
        dot = _sparse_dot(qi, qv, vi, vv)
        assert shared, f"Expected shared BM25 buckets for {query_text!r} <-> {verse_text!r}"
        assert dot > 0.0, f"Expected positive BM25 dot product for {query_text!r} <-> {verse_text!r}"

    # Ordinary English words remain distinct on exact channels and strongly prefer self-match
    for word_a, word_b in [("show", "sow"), ("thin", "tin"), ("chat", "cat")]:
        terms_a = dict(tokenize_bm25_terms(word_a))
        terms_b = dict(tokenize_bm25_terms(word_b))
        assert terms_a[word_a] == 1.0 and word_b not in terms_a
        assert terms_b[word_b] == 1.0 and word_a not in terms_b

        ia, va = build_bm25_sparse(word_a, vocab_size=vocab_size)
        ib, vb = build_bm25_sparse(word_b, vocab_size=vocab_size)
        self_dot = _sparse_dot(ia, va, ia, va)
        cross_dot = _sparse_dot(ia, va, ib, vb)
        assert self_dot > 4.0 * cross_dot


def test_in_memory_bm25_folding_parity() -> None:
    verses = [
        VerseRecord(
            uid="v:anirveda",
            scripture="Valmiki Ramayana",
            raw_iast="anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham",
        ),
        VerseRecord(
            uid="v:chudamani",
            scripture="Valmiki Ramayana",
            raw_iast="dadau tasmai cūḍāmaṇiṃ śubham",
        ),
        VerseRecord(
            uid="v:lanka",
            scripture="Valmiki Ramayana",
            raw_iast="dagdhāyāṃ laṅkāyāṃ vānaraḥ cintayāmāsa",
        ),
        VerseRecord(
            uid="v:sita",
            scripture="Valmiki Ramayana",
            raw_iast="tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ",
        ),
        VerseRecord(
            uid="v:krishna",
            scripture="Adhyatma Ramayana",
            raw_iast="kṛṣṇa bhakti yoga smaraṇam",
        ),
        VerseRecord(
            uid="v:show",
            scripture="Valmiki Ramayana",
            raw_iast="hanuman show courage",
        ),
        VerseRecord(
            uid="v:sow",
            scripture="Valmiki Ramayana",
            raw_iast="farmer sow seeds",
        ),
    ]
    bm25 = InMemoryBM25(verses)

    expected_top1 = {
        "anirveda": "v:anirveda",
        "chudamani": "v:chudamani",
        "lanka": "v:lanka",
        "sita": "v:sita",
        "seetha": "v:sita",
        "krishna": "v:krishna",
    }
    for query, want_uid in expected_top1.items():
        hits = bm25.search(query, top_k=5)
        assert hits, f"Expected BM25 hits for query {query!r}"
        assert hits[0].uid == want_uid
        assert hits[0].score > 0.0

    show_hits = bm25.search("show", top_k=5)
    assert show_hits[0].uid == "v:show"

    # Degenerate empty corpus / empty verse text must not divide by zero
    empty_bm25 = InMemoryBM25([VerseRecord(uid="v:empty", scripture="Valmiki Ramayana", raw_iast="")])
    assert empty_bm25.search("anirveda") == []
    assert InMemoryBM25([]).search("anirveda") == []


def test_weighted_rrf_fuse_default_top_n_and_override() -> None:
    profile_hits = [RetrievalHit(uid=f"u{i:02d}", score=100.0 - i, channel="profile") for i in range(20)]
    bm25_hits = [RetrievalHit(uid=f"u{i:02d}", score=50.0 - i, channel="bm25") for i in range(20)]
    channel_hits = {"profile": profile_hits, "bm25": bm25_hits}

    fused_default = weighted_rrf_fuse(channel_hits)
    assert len(fused_default) == 12
    assert fused_default[0].uid == "u00"

    fused_override = weighted_rrf_fuse(channel_hits, top_n=5)
    assert len(fused_override) == 5


def test_fuse_and_hydrate_default_top_n_12_and_env_override(monkeypatch) -> None:
    import bhakti_agent.retrieval_nodes as rn
    from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput

    profile_hits = [RetrievalHit(uid=f"u{i:02d}", score=20.0 - i, channel="profile") for i in range(20)]
    bm25_hits = [RetrievalHit(uid=f"u{i:02d}", score=20.0 - i, channel="bm25") for i in range(20)]
    node_input = {
        "profile_retrieve": RetrievalChannelOutput(query="chudamani token", channel="profile", hits=profile_hits),
        "bm25_retrieve": RetrievalChannelOutput(query="chudamani token", channel="bm25", hits=bm25_hits),
    }

    def _fake_hydrate(uids: list[str]) -> dict[str, HydratedVerse]:
        return {
            uid: HydratedVerse(
                uid=uid,
                scripture="Valmiki Ramayana",
                raw_iast="cūḍāmaṇiṃ",
                translation="crest jewel",
                sampradaya="pan_hindu_epic",
            )
            for uid in uids
        }

    monkeypatch.setattr(rn, "hydrate_verses_from_postgres", _fake_hydrate)
    ctx = SimpleNamespace(state={"temp:user_query": "chudamani token"})

    # Default when BHAKTI_RRF_TOP_N is unset must be 12
    monkeypatch.delenv("BHAKTI_RRF_TOP_N", raising=False)
    ev_default = rn.fuse_and_hydrate(ctx, node_input)
    assert len(ev_default.output.verses) == 12
    assert len(ev_default.actions.state_delta["temp:hydrated_verses"]) == 12

    # Explicit smaller override
    monkeypatch.setenv("BHAKTI_RRF_TOP_N", "5")
    ev_small = rn.fuse_and_hydrate(ctx, node_input)
    assert len(ev_small.output.verses) == 5

    # Explicit larger override
    monkeypatch.setenv("BHAKTI_RRF_TOP_N", "15")
    ev_large = rn.fuse_and_hydrate(ctx, node_input)
    assert len(ev_large.output.verses) == 15


def test_incremental_qdrant_indexing_skips_unchanged_verses(tmp_path) -> None:
    from profile_embed.retrieval import index_verses_to_qdrant

    class _FakeQdrant:
        def __init__(self) -> None:
            self.upserted: list[str] = []

        def collection_exists(self, _name: str) -> bool:
            return True

        def upsert(self, collection_name: str, points: list) -> None:
            for pt in points:
                self.upserted.append(pt.payload["uid"])

    bank = build_seed_bank()
    v1 = VerseRecord(uid="u1", scripture="Valmiki Ramayana", raw_iast="anirvedaḥ śriyo mūlam", segments=["a"])
    v2 = VerseRecord(uid="u2", scripture="Hanuman Chalisa", raw_iast="jaya hanumāna", segments=["b"])
    posts = {"u1": {"speaker": {"hanuman": 0.9}}, "u2": {"speaker": {"narrator": 0.9}}}
    manifest = tmp_path / "index_manifest.json"
    client = _FakeQdrant()

    # 1. Initial index upserts both verses and writes manifest
    n1 = index_verses_to_qdrant(
        client=client, collection_name="test", bank=bank, verses=[v1, v2], posteriors_by_uid=posts, manifest_path=manifest
    )
    assert n1 == 2
    assert client.upserted == ["u1", "u2"]
    assert manifest.exists()

    # 2. Second incremental run with zero changes is a 0-write no-op
    client.upserted.clear()
    n2 = index_verses_to_qdrant(
        client=client, collection_name="test", bank=bank, verses=[v1, v2], posteriors_by_uid=posts, manifest_path=manifest
    )
    assert n2 == 0
    assert client.upserted == []

    # 3. Appending a new verse v3 only upserts v3 (never touches u1 or u2)
    v3 = VerseRecord(uid="u3", scripture="Vayu Stuti", raw_iast="śrīmadviṣṇvaṅghri", segments=["c"])
    posts["u3"] = {"speaker": {"narrator": 0.95}}
    n3 = index_verses_to_qdrant(
        client=client, collection_name="test", bank=bank, verses=[v1, v2, v3], posteriors_by_uid=posts, manifest_path=manifest
    )
    assert n3 == 1
    assert client.upserted == ["u3"]

    # 4. --full (incremental=False) forces full re-upsert; only_uids scopes cleanly
    client.upserted.clear()
    n4 = index_verses_to_qdrant(
        client=client,
        collection_name="test",
        bank=bank,
        verses=[v1, v2, v3],
        posteriors_by_uid=posts,
        manifest_path=manifest,
        incremental=False,
        only_uids={"u2"},
    )
    assert n4 == 1
    assert client.upserted == ["u2"]


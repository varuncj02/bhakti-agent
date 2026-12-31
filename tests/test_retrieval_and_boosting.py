"""Tests for sparse vector dot-product equivalence, weight learning, RRF, boosting, and alignment."""

from __future__ import annotations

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
    compute_retrieval_metrics,
    learn_profile_weights,
    paired_bootstrap_ci,
    query_sparse_vector,
    score_verse_profile,
    verse_sparse_vector,
    weighted_rrf_fuse,
)
from profile_embed.seed import build_seed_bank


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

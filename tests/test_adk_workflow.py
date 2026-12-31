"""Tests for Google ADK 2.0 Workflow graph wiring, citation_gate, and golden evalset."""

from __future__ import annotations

import json
from pathlib import Path

from bhakti_agent import app, root_agent
from bhakti_agent.citation_gate import prune_or_abstain, verify_grounded_answer
from bhakti_agent.repair_workflow import build_repair_workflow
from bhakti_agent.schemas import GroundedAnswer, GroundedClaim, HydratedVerse


def test_adk2_workflow_and_app_construct_cleanly() -> None:
    assert root_agent.name == "bhakti_agent"
    assert app.name == "bhakti_agent"
    assert app.root_agent is root_agent
    assert app.context_cache_config is not None
    assert app.context_cache_config.ttl_seconds == 1800

    repair_wf = build_repair_workflow()
    assert repair_wf.name == "question_repair_workflow"


def test_citation_gate_uid_verbatim_sanskrit_sampradaya_and_nli() -> None:
    verses = [
        HydratedVerse(
            uid="iti:valmiki_ramayana:bori:05:001:001",
            scripture="Valmiki Ramayana",
            raw_devanagari="ततो रावणनीतायाः सीतायाः शत्रुकर्शनः",
            raw_iast="tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ",
            translation="Then the vanquisher of foes desired to search for Sita, carried away by Ravana.",
            sampradaya="pan_hindu_epic",
        ),
        HydratedVerse(
            uid="sto:vayu_stuti:001",
            scripture="Vayu Stuti",
            raw_devanagari="श्रीमद्विष्ण्वङ्घ्रिनिष्ठा",
            raw_iast="śrīmadviṣṇvaṅghriniṣṭhā",
            translation="Steadfast devotion at the feet of Vishnu.",
            sampradaya="dvaita",
        ),
    ]

    # 1. Clean grounded answer passes with mock NLI
    good = GroundedAnswer(
        abstained=False,
        direct_answer="Hanuman set out to find Sītā (śatrukarśanaḥ) and Vāyu Stuti praises devotion to Viṣṇu.",
        claims=[
            GroundedClaim(
                statement="Hanuman desired to search for Sītā (ततो रावणनीतायाः).",
                cited_uids=["iti:valmiki_ramayana:bori:05:001:001"],
                sampradaya="pan_hindu_epic",
            ),
            GroundedClaim(
                statement="Vāyu Stuti praises steadfast devotion at Viṣṇu's feet.",
                cited_uids=["sto:vayu_stuti:001"],
                sampradaya="dvaita",
            ),
        ],
        tradition_notes="Sundara Kāṇḍa is pan-Hindu epic narration; Vāyu Stuti reflects the Dvaita tradition.",
    )
    errs = verify_grounded_answer(good, verses, run_nli=True, nli_checker=lambda _c, _v: (True, "ok"))
    assert errs == []

    # 2. Non-verbatim Devanagari + hallucinated UID + missing tradition_notes are caught
    bad = GroundedAnswer(
        abstained=False,
        direct_answer="Hanuman applied सिन्दूर to his entire body.",
        claims=[
            GroundedClaim(
                statement="Fabricated claim citing nonexistent verse.",
                cited_uids=["iti:fake:999"],
            ),
            GroundedClaim(
                statement="Valid epic claim.",
                cited_uids=["iti:valmiki_ramayana:bori:05:001:001"],
            ),
            GroundedClaim(
                statement="Valid Dvaita claim.",
                cited_uids=["sto:vayu_stuti:001"],
            ),
        ],
        tradition_notes="",
    )
    bad_errs = verify_grounded_answer(bad, verses, run_nli=True, nli_checker=lambda _c, _v: (True, "ok"))
    assert any("Devanagari" in e for e in bad_errs)
    assert any("unknown or unhydrated UIDs" in e for e in bad_errs)
    assert any("multiple traditions" in e for e in bad_errs)

    # 3. 2nd-failure deterministic prune drops invalid claim; all-invalid forces abstention
    pruned = prune_or_abstain(bad, verses)
    assert pruned.abstained is False
    assert len(pruned.claims) == 2

    all_bad = GroundedAnswer(
        abstained=False,
        direct_answer="Folklore story.",
        claims=[GroundedClaim(statement="Folklore.", cited_uids=["iti:fake:999"])],
    )
    abstained = prune_or_abstain(all_bad, verses)
    assert abstained.abstained is True
    assert abstained.claims == []


def test_golden_evalset_is_valid_json() -> None:
    data = json.loads(Path("evals/hanuman_golden.evalset.json").read_text(encoding="utf-8"))
    assert data["eval_set_id"] == "hanuman_golden_v1"
    assert len(data["eval_cases"]) >= 24


def test_indexed_only_profile_agents_and_thought_traces(tmp_path: Path, monkeypatch) -> None:
    from bhakti_agent.agent import _build_profile_agents, build_bhakti_workflow
    from bhakti_agent.citation_gate import verify_grounded_answer_detailed
    from bhakti_agent.retrieval_nodes import filter_target_picks, reset_runtime_caches
    from profile_embed.models import PosteriorRow, TargetPick
    from profile_embed.retrieval import initialize_rarity_weights
    from profile_embed.seed import build_seed_bank

    bank = build_seed_bank()
    # Simulate Pass-1-only posteriors (34 dims labeled, 13 Pass-2 dims unlabeled)
    posteriors = []
    for q in bank.active_questions(pass_num=1):
        probs = {opt: (0.8 if opt == q.default_option else 0.2 / max(1, len(q.options) - 1)) for opt in q.options}
        posteriors.append(PosteriorRow(uid="u1", qid=q.qid, probs=probs, top_option=q.default_option))
    weights = initialize_rarity_weights(bank, posteriors)

    w_file = tmp_path / "weights_prior.json"
    w_file.write_text(json.dumps(weights.to_dict()), encoding="utf-8")
    monkeypatch.setenv("BHAKTI_WEIGHTS_PATH", str(w_file))
    reset_runtime_caches()
    try:
        profile_agents = _build_profile_agents()
        # 34 Pass-1 dims pack cleanly into 2 groups (20 + 14) instead of 3!
        assert len(profile_agents) == 2
        for pa in profile_agents:
            assert pa.generate_content_config is not None
            assert pa.generate_content_config.thinking_config is not None
            assert pa.generate_content_config.thinking_config.include_thoughts is True

        wf = build_bhakti_workflow()
        assert wf.name == "bhakti_agent"

        kept, dropped = filter_target_picks(
            bank,
            weights,
            [
                TargetPick(qid="verse_function", option="prayer_petition", strength=0.5, priority="preferred"),
                TargetPick(qid="q_protector", option="yes", strength=0.5, priority="preferred"),
            ],
        )
        assert [p.qid for p in kept] == ["verse_function"]
        assert any("q_protector=yes (unindexed_dimension)" in d for d in dropped)
    finally:
        reset_runtime_caches()

    # Verify exemplary_guidance mode + detailed NLI verdicts
    verse = HydratedVerse(
        uid="iti:valmiki_ramayana:south:05:012:010",
        scripture="Valmiki Ramayana",
        raw_iast="anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham",
        translation="Freedom from despair is the root of prosperity; freedom from despair is supreme happiness.",
        sampradaya="pan_hindu_epic",
    )
    ans = GroundedAnswer(
        abstained=False,
        answer_mode="exemplary_guidance",
        reasoning_summary="Sundara Kāṇḍa models perseverance over despair through Hanumān's self-counsel.",
        direct_answer="In the Sundara Kāṇḍa, Hanumān counsels himself that freedom from despair is the root of prosperity.",
        claims=[
            GroundedClaim(
                statement="Hanumān reflects that freedom from despair (anirvedaḥ) is the root of prosperity.",
                cited_uids=[verse.uid],
                sampradaya="pan_hindu_epic",
            )
        ],
    )
    errs, verdicts = verify_grounded_answer_detailed(
        ans, [verse], run_nli=True, nli_checker=lambda _c, _v: (True, "ok")
    )
    assert errs == []
    assert len(verdicts) == 1
    assert verdicts[0]["nli_entailed"] is True
    assert verdicts[0]["verbatim_ok"] is True

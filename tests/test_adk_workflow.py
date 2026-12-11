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
    assert data["eval_set_id"] == "hanuman_golden_v0"
    assert len(data["eval_cases"]) >= 3

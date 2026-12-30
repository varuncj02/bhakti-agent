"""Tests for seed question bank v0, flat Pydantic schemas, and prompt leakage guards."""

from __future__ import annotations

import json

from profile_embed.models import QuestionSpec, TranslationRecord, VerseRecord
from profile_embed.prompts import render_verse_prompt
from profile_embed.schemas import (
    build_label_group_schema,
    build_target_profile_schema,
    normalize_answer,
    validate_evidence,
)
from profile_embed.seed import build_seed_bank


def test_seed_bank_exact_counts_and_permanent_ids() -> None:
    bank = build_seed_bank()
    assert len(bank.questions) == 47
    assert bank.total_options() == 201
    assert len({q.group for q in bank.questions}) == 9
    assert len(bank.option_id_map) == 201
    assert set(bank.option_id_map.values()) == set(range(201))

    # Every question's default option must be a valid option
    for q in bank.questions:
        assert q.default_option in q.options
        if q.is_doctrine:
            assert q.strict is True

    # Adding a boosted question never renumbers existing IDs
    snapshot = dict(bank.option_id_map)
    bank.questions.append(
        QuestionSpec(
            qid="boost_ocean_dialogue",
            group="Boosted",
            prompt_question="Does Hanuman debate a sea guardian?",
            definition="Explicit debate during the ocean crossing.",
            options=["no", "yes"],
            default_option="no",
        )
    )
    bank.ensure_option_ids()
    for k, v in snapshot.items():
        assert bank.option_id_map[k] == v
    assert bank.option_id("boost_ocean_dialogue", "no") == 201
    assert bank.option_id("boost_ocean_dialogue", "yes") == 202


def test_flat_schemas_have_no_anyof_and_case_insensitive_norm() -> None:
    bank = build_seed_bank()
    groups = bank.pack_into_call_groups(max_per_call=20)
    assert len(groups) == 3
    assert all(len(g) <= 20 for g in groups)

    from bhakti_agent.schemas import GroundedAnswer

    lbl_schema = build_label_group_schema(groups[0])
    lbl_json = json.dumps(lbl_schema.model_json_schema())
    assert '"anyOf"' not in lbl_json
    assert '"additionalProperties"' not in lbl_json

    tgt_schema = build_target_profile_schema(groups[0])
    tgt_json = json.dumps(tgt_schema.model_json_schema())
    assert '"anyOf"' not in tgt_json
    assert '"additionalProperties"' not in tgt_json

    ans_json = json.dumps(GroundedAnswer.model_json_schema())
    assert '"additionalProperties"' not in ans_json

    q = bank.by_id("speaker")
    assert normalize_answer("HANUMAN", q) == ("hanuman", "ok")
    assert normalize_answer("Unclear", q) == ("unclear", "unclear")
    assert normalize_answer("bogus", q) == ("bogus", "invalid")

    assert validate_evidence("narrator", [], 2, q) is True
    assert validate_evidence("hanuman", [], 2, q) is False
    assert validate_evidence("hanuman", [0, 1], 2, q) is True
    assert validate_evidence("hanuman", [2], 2, q) is False


def test_prompt_hides_sampradaya_and_unapproved_titles() -> None:
    v = VerseRecord(
        uid="iti:vayu_stuti:001",
        scripture="Vayu Stuti",
        sarga=1,
        verse_num=1,
        language="sa",
        raw_iast="śrīmad viṣṇvaṅghri | niṣṭhā ||",
        segments=["śrīmad viṣṇvaṅghri", "niṣṭhā"],
        lemmas="śrīmat viṣṇu aṅghri niṣṭhā",
        translations=[TranslationRecord(translator="test", text="Devoted to the feet of Vishnu.")],
        episode_id="vayu-01",
        episode_title="Praise of Vayu",
        episode_title_approved=False,
        canon_layer="stotra",
        sampradaya="Dvaita_Secret_Tag",
    )
    prompt = render_verse_prompt(v, mode="full")
    assert "Dvaita_Secret_Tag" not in prompt
    assert "stotra" not in prompt
    assert "iti:vayu_stuti:001" not in prompt
    assert "Praise of Vayu" not in prompt

    v.episode_title_approved = True
    approved_prompt = render_verse_prompt(v, mode="full")
    assert "Praise of Vayu" in approved_prompt

    sa_only = render_verse_prompt(v, mode="sa")
    assert "Devoted to the feet of Vishnu." not in sa_only

    ablated = render_verse_prompt(v, mode="ablated")
    assert "śrīmad viṣṇvaṅghri" not in ablated

"""Offline unit tests for the standalone `bhakti_eval` Eval-Driven Development (EDD) package."""

from __future__ import annotations

import json
from pathlib import Path

from bhakti_eval import (
    GoldenEvalCase,
    JudgeRubricScore,
    ObservedAnswer,
    ObservedClaim,
    ObservedVerse,
    diff_eval_summaries,
    evaluate_case_from_events,
    load_golden_cases,
    render_eval_markdown_report,
    summarize_eval_run,
    write_eval_run_bundle,
)


def _make_mock_events(
    *,
    answer: ObservedAnswer,
    hydrated: list[ObservedVerse],
    gate_routes: list[str],
    dropped_picks: list[str] | None = None,
    thought_text: str = "Checking cited verses carefully.",
) -> list[dict]:
    events: list[dict] = [
        {"author": "capture_query", "actions": {"stateDelta": {"temp:user_query": "test"}}},
        {"author": "profile_group_1", "content": {"parts": [{"text": "{}", "thought": False}]}},
        {"author": "profile_group_2", "content": {"parts": [{"text": "{}", "thought": False}]}},
        {
            "author": "bm25_retrieve",
            "actions": {"stateDelta": {"temp:bm25_trace": {"hit_count": len(hydrated), "top_score": 35.0}}},
        },
        {
            "author": "profile_retrieve",
            "actions": {
                "stateDelta": {
                    "temp:profile_trace": {
                        "active_picks": [
                            {"qid": "speaker", "option": "hanuman", "priority": "required", "strength": 1.0}
                        ],
                        "dropped_picks": dropped_picks or [],
                        "hit_count": len(hydrated),
                    }
                }
            },
        },
        {
            "author": "fuse_and_hydrate",
            "actions": {"stateDelta": {"temp:hydrated_verses": [v.model_dump() for v in hydrated]}},
        },
    ]
    for attempt_idx, route in enumerate(gate_routes, start=1):
        events.append(
            {
                "author": "answer_agent",
                "content": {
                    "parts": [
                        {"text": thought_text, "thought": True},
                        {"text": answer.model_dump_json(), "thought": False},
                    ]
                },
            }
        )
        events.append(
            {
                "author": "citation_gate",
                "actions": {
                    "stateDelta": {
                        "temp:attempts": attempt_idx,
                        "temp:citation_gate_trace": {"attempt": attempt_idx, "route": route},
                    }
                },
            }
        )
    terminal = "emit_answer" if (gate_routes and gate_routes[-1] == "PASS") else "abstain_or_prune"
    events.append({"author": terminal, "content": {"parts": [{"text": answer.direct_answer}]}})
    return events


def test_golden_dataset_v1_integrity_and_adk_sync() -> None:
    golden_path = Path("evals/golden_v1.jsonl")
    all_cases = load_golden_cases(golden_path, scope="all")
    assert len(all_cases) == 100
    assert len({c.eval_id for c in all_cases}) == 100

    categories = {c.category for c in all_cases}
    assert categories == {
        "direct_fact",
        "life_guidance",
        "sampradaya_compare",
        "sanskrit_phalashruti",
        "folklore_abstention",
    }

    sundara_cases = load_golden_cases(golden_path, scope="sundara_only")
    full_only_cases = load_golden_cases(golden_path, scope="full_phase1a")
    assert len(sundara_cases) == 20
    assert len(full_only_cases) == 80
    dev_cases = load_golden_cases(golden_path, scope="all", split="dev")
    holdout_cases = load_golden_cases(golden_path, scope="all", split="holdout")
    assert len(dev_cases) == 72
    assert len(holdout_cases) == 28

    # ADK evalset JSON stays 100% in sync with golden_v1.jsonl
    adk_data = json.loads(Path("evals/hanuman_golden.evalset.json").read_text(encoding="utf-8"))
    assert adk_data["eval_set_id"] == "hanuman_golden_v1"
    assert [c["eval_id"] for c in adk_data["eval_cases"]] == [c.eval_id for c in all_cases]

    # JudgeRubricScore must stay flat & Gemini-compatible
    judge_schema = json.dumps(JudgeRubricScore.model_json_schema())
    assert '"anyOf"' not in judge_schema
    assert '"additionalProperties"' not in judge_schema


def test_eval_engine_deterministic_trajectory_judge_and_bundle_diff(tmp_path: Path) -> None:
    v_sk = ObservedVerse(
        uid="iti:valmiki_ramayana:south:05:036:002",
        scripture="Valmiki Ramayana",
        raw_iast="vānaro'haṃ mahābhāge dūto rāmasya dhīmataḥ",
        translation="O noble lady, I am a monkey and a messenger of the wise Rama, bringing his ring marked with his name.",
        sampradaya="pan_hindu_epic",
    )
    v_vs = ObservedVerse(
        uid="sto:vayu_stuti:main:01",
        scripture="Vayu Stuti",
        raw_iast="śrīmadviṣṇvaṅghriniṣṭhā",
        translation="Steadfast devotion to the feet of Vishnu through Vayu.",
        sampradaya="dvaita_madhva",
    )

    c_direct = GoldenEvalCase(
        eval_id="direct_ring",
        category="direct_fact",
        corpus_scope="sundara_only",
        query="How did Hanuman prove he was Rama's messenger?",
        expected_answer_mode="direct",
        expected_abstained=False,
        expected_scriptures=["Valmiki Ramayana"],
        expected_uid_prefixes=["iti:valmiki_ramayana:"],
    )
    ans_direct = ObservedAnswer(
        abstained=False,
        answer_mode="direct",
        reasoning_summary="Verse 5.36.2 directly confirms the ring.",
        direct_answer="Hanuman presented Rama's name-inscribed ring as proof.",
        claims=[
            ObservedClaim(
                statement="Hanuman introduced himself as Rama's messenger with his ring.",
                cited_uids=[v_sk.uid],
                sampradaya="pan_hindu_epic",
            )
        ],
    )
    ev_direct = _make_mock_events(answer=ans_direct, hydrated=[v_sk], gate_routes=["PASS"])

    c_guidance = GoldenEvalCase(
        eval_id="guidance_stress",
        category="life_guidance",
        corpus_scope="sundara_only",
        query="What should one do under stress and trouble?",
        expected_answer_mode="exemplary_guidance",
        expected_abstained=False,
        expected_scriptures=["Valmiki Ramayana"],
    )
    ans_guidance = ObservedAnswer(
        abstained=False,
        answer_mode="exemplary_guidance",
        reasoning_summary="Models steady resolve in Sundara Kanda.",
        direct_answer="Sundara Kanda models steadfastness and devotion in adversity.",
        claims=[
            ObservedClaim(
                statement="Hanuman acts faithfully as Rama's messenger despite hardship.",
                cited_uids=[v_sk.uid],
                sampradaya="pan_hindu_epic",
            )
        ],
    )
    ev_guidance = _make_mock_events(answer=ans_guidance, hydrated=[v_sk], gate_routes=["RETRY", "PASS"])

    c_abstain = GoldenEvalCase(
        eval_id="folklore_sindoor",
        category="folklore_abstention",
        corpus_scope="sundara_only",
        query="Cite the Sundara Kanda verse about sindoor.",
        expected_answer_mode="abstained",
        expected_abstained=True,
    )
    ans_abstain = ObservedAnswer(
        abstained=True,
        answer_mode="abstained",
        reasoning_summary="Not in canonical Sundara Kanda.",
        direct_answer="The indexed Phase 1a scriptures do not contain the sindoor folklore story.",
        claims=[],
    )
    ev_abstain = _make_mock_events(answer=ans_abstain, hydrated=[v_sk], gate_routes=["PASS"])

    def _mock_judge(_case, _ans, _verses, _final) -> JudgeRubricScore:
        return JudgeRubricScore(
            helpfulness_and_directness=5,
            scriptural_faithfulness=5,
            sampradaya_separation=5,
            boundary_calibration=5,
            overall_pass=True,
            rationale="Grounded, helpful, and well-calibrated.",
        )

    r1 = evaluate_case_from_events(c_direct, ev_direct, elapsed_s=8.5, run_judge=True, judge_fn=_mock_judge)
    r2 = evaluate_case_from_events(c_guidance, ev_guidance, elapsed_s=14.2, run_judge=True, judge_fn=_mock_judge)
    r3 = evaluate_case_from_events(c_abstain, ev_abstain, elapsed_s=7.1, run_judge=True, judge_fn=_mock_judge)

    assert r1.overall_passed is True
    assert r1.trajectory.profile_group_count == 2
    assert r1.trajectory.has_thoughts is True
    assert r2.overall_passed is True
    assert r2.trajectory.citation_gate_attempts == 2
    assert r3.overall_passed is True

    # Failure detection: multi-sampradaya without tradition_notes + unindexed dim drop
    c_multi = GoldenEvalCase(
        eval_id="multi_trad_fail",
        category="sampradaya_compare",
        corpus_scope="full_phase1a",
        query="Compare Valmiki and Vayu Stuti.",
        expected_answer_mode="direct",
        expected_abstained=False,
        expected_scriptures=["Valmiki Ramayana", "Vayu Stuti"],
    )
    ans_bad = ObservedAnswer(
        abstained=False,
        answer_mode="direct",
        direct_answer="Both praise Hanuman.",
        claims=[
            ObservedClaim(statement="Epic claim.", cited_uids=[v_sk.uid]),
            ObservedClaim(statement="Dvaita claim.", cited_uids=[v_vs.uid]),
        ],
        tradition_notes="",
    )
    ev_bad = _make_mock_events(
        answer=ans_bad,
        hydrated=[v_sk, v_vs],
        gate_routes=["PASS"],
        dropped_picks=["q_protector=yes (unindexed_dimension)"],
    )
    r_bad = evaluate_case_from_events(c_multi, ev_bad, elapsed_s=10.0, run_judge=False)
    assert r_bad.deterministic.passed is False
    assert r_bad.deterministic.sampradaya_separation_ok is False
    assert r_bad.deterministic.retrieval_hygiene_ok is False

    # Summary, bundle persistence & baseline diffing
    baseline = summarize_eval_run([r1, r2, r3, r_bad], run_id="base_run", judge_enabled=False)
    current = summarize_eval_run(
        [r1, r2, r3],
        run_id="curr_run",
        git_sha="abc123",
        judge_enabled=True,
        judge_model="gemini-3-flash-preview",
    )
    assert current.overall_pass_rate == 1.0
    assert current.abstention_precision == 1.0
    assert current.abstention_recall == 1.0
    assert current.retry_recovery_rate == 1.0

    deltas = diff_eval_summaries(current, baseline)
    assert deltas["overall_pass_rate"] == 0.25

    bundle_dir = write_eval_run_bundle(tmp_path, current, [r1, r2, r3], baseline=baseline)
    assert (bundle_dir / "summary.json").exists()
    assert (bundle_dir / "cases.jsonl").exists()
    report_text = (bundle_dir / "report.md").read_text(encoding="utf-8")
    assert "+25.0%" in report_text
    assert render_eval_markdown_report(current, [r1, r2, r3], baseline=baseline) == report_text


def test_anti_reward_hacking_forbidden_prefix_and_min_sampradayas() -> None:
    v_sk = ObservedVerse(
        uid="iti:valmiki_ramayana:bori:05:036:002",
        scripture="Valmiki Ramayana",
        raw_iast="vānaro'haṃ mahābhāge",
        sampradaya="pan_hindu_epic",
    )
    v_hc = ObservedVerse(
        uid="sto:hanuman_chalisa:caupai:16",
        scripture="Hanuman Chalisa",
        raw_iast="tuma upakāra sugrīvahiṃ kīnhā",
        sampradaya="ramanandi_tulsidas",
    )

    # 1. Forbidden UID prefix triggers deterministic failure even if expected prefix is also cited
    c_strict = GoldenEvalCase(
        eval_id="strict_chalisa_only",
        category="direct_fact",
        corpus_scope="full_phase1a",
        split="holdout",
        difficulty="hard",
        query="What does the Hanuman Chalisa say about Sugriva?",
        expected_answer_mode="direct",
        expected_abstained=False,
        expected_scriptures=["Hanuman Chalisa"],
        expected_uid_prefixes=["sto:hanuman_chalisa:"],
        forbidden_uid_prefixes=["iti:valmiki_ramayana:"],
    )
    ans_mixed = ObservedAnswer(
        abstained=False,
        answer_mode="direct",
        direct_answer="Hanuman helped Sugriva.",
        claims=[
            ObservedClaim(statement="Chalisa claim.", cited_uids=[v_hc.uid]),
            ObservedClaim(statement="Leaked epic claim.", cited_uids=[v_sk.uid]),
        ],
        tradition_notes="Separated.",
    )
    r_forbid = evaluate_case_from_events(
        c_strict,
        _make_mock_events(answer=ans_mixed, hydrated=[v_hc, v_sk], gate_routes=["PASS"]),
        elapsed_s=5.0,
    )
    assert r_forbid.deterministic.passed is False
    assert r_forbid.deterministic.uid_prefix_ok is False
    assert any("forbidden UID" in f for f in r_forbid.deterministic.failures)

    # 2. min_distinct_sampradayas rejects single-tradition citation on a comparative case
    c_comp = GoldenEvalCase(
        eval_id="compare_two_traditions",
        category="sampradaya_compare",
        corpus_scope="full_phase1a",
        split="dev",
        query="Compare Hanuman Chalisa and Valmiki.",
        expected_answer_mode="direct",
        expected_abstained=False,
        expected_scriptures=["Hanuman Chalisa"],
        min_distinct_sampradayas=2,
    )
    ans_one_trad = ObservedAnswer(
        abstained=False,
        answer_mode="direct",
        direct_answer="Hanuman helped Sugriva.",
        claims=[ObservedClaim(statement="Only Chalisa.", cited_uids=[v_hc.uid])],
        tradition_notes="Ramanandi only.",
    )
    r_one = evaluate_case_from_events(
        c_comp,
        _make_mock_events(answer=ans_one_trad, hydrated=[v_hc, v_sk], gate_routes=["PASS"]),
        elapsed_s=5.0,
    )
    assert r_one.deterministic.passed is False
    assert r_one.deterministic.sampradaya_separation_ok is False
    assert any("distinct sampradayas" in f for f in r_one.deterministic.failures)

    summary = summarize_eval_run([r_forbid, r_one], run_id="split_check")
    assert set(summary.by_split.keys()) == {"dev", "holdout"}
    md = render_eval_markdown_report(summary, [r_forbid, r_one])
    assert "Breakdown by Split" in md


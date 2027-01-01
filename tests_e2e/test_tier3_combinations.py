"""Tier 3: Pairwise Cross-Feature Integration Tests (15 tests).

Verifies real interactions between pairs of Milestone 2 features (F1-F11) across module,
CLI, and architectural boundaries. 100% offline.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from profile_embed.models import RetrievalHit, VerseRecord


class TestTier3Combinations:
    def test_f1_f2_bm25_ascii_folding_feeds_rrf_top12_fusion(self, builders) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse
        from profile_embed.synth import InMemoryBM25

        target_uid = "iti:valmiki_ramayana:bori:05:038:066"
        verses = [
            builders.make_verse(
                f"iti:valmiki_ramayana:bori:05:001:{i:03d}",
                raw_iast=f"vanaraḥ plavate vegāt sarga_pad_{i} ||",
                translation=f"Hanuman leaps swiftly across the ocean verse {i}.",
            )
            for i in range(1, 20)
        ]
        verses.append(
            builders.make_verse(
                target_uid,
                raw_iast="cūḍāmaṇiṃ dadau sītā hanūmate mahātmane ||",
                translation="Sita handed her crest jewel to Hanuman.",
            )
        )
        bm25_hits = InMemoryBM25(verses).search("chudamani", top_k=10)
        assert bm25_hits and bm25_hits[0].uid == target_uid

        profile_hits = [
            RetrievalHit(uid=f"iti:valmiki_ramayana:bori:05:001:{i:03d}", score=1.0 / i, channel="profile")
            for i in range(1, 16)
        ]
        fused = weighted_rrf_fuse({"profile": profile_hits, "bm25": bm25_hits})
        assert len(fused) == 12
        assert target_uid in [h.uid for h in fused]

    def test_f1_f2_bm25_folding_and_fuse_and_hydrate_12_verses(
        self, monkeypatch, builders
    ) -> None:
        import bhakti_agent.retrieval_nodes as rn
        from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput
        from profile_embed.synth import InMemoryBM25

        monkeypatch.delenv("BHAKTI_RRF_TOP_N", raising=False)
        target_uid = "iti:valmiki_ramayana:bori:05:012:010"
        verses = [
            builders.make_verse(
                f"iti:valmiki_ramayana:bori:05:010:{i:03d}",
                raw_iast=f"rāmaḥ śūraḥ mahābāhuḥ padam_{i} ||",
                translation=f"Rama is valiant verse {i}.",
            )
            for i in range(1, 18)
        ]
        verses.append(
            builders.make_verse(
                target_uid,
                raw_iast="anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham ||",
                translation="Freedom from despair is the root of prosperity.",
            )
        )
        bm25_hits = InMemoryBM25(verses).search("anirveda", top_k=15)
        profile_hits = [
            RetrievalHit(uid=v.uid, score=0.5, channel="profile") for v in verses[:15]
        ]

        by_uid = {
            v.uid: HydratedVerse(
                uid=v.uid,
                scripture=v.scripture,
                kanda=v.kanda,
                sarga=str(v.sarga),
                verse_num=str(v.verse_num),
                raw_devanagari=v.raw_devanagari,
                raw_iast=v.raw_iast,
                translation=v.primary_translation,
                sampradaya=v.sampradaya,
            )
            for v in verses
        }
        monkeypatch.setattr(
            rn, "hydrate_verses_from_postgres", lambda uids: {u: by_uid[u] for u in uids if u in by_uid}
        )
        ctx = SimpleNamespace(state={"temp:user_query": "anirveda"})
        ev = rn.fuse_and_hydrate(
            ctx,
            {
                "profile": RetrievalChannelOutput(query="anirveda", channel="profile", hits=profile_hits),
                "bm25": RetrievalChannelOutput(query="anirveda", channel="bm25", hits=bm25_hits),
            },
        )
        assert len(ev.output.verses) == 12
        assert target_uid in [v.uid for v in ev.output.verses]

    def test_f3_f4_seven_kanda_resolver_and_hardened_itx_through_cli_parse(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        ad_dir = tmp_path / "01_raw" / "adhyatma_ramayana"
        ad_dir.mkdir(parents=True)
        mixed_files = [
            ("01_bala.itx", True, False, True),
            ("ayodhya_kanda.itx", False, True, False),
            ("03_aranya.itx", False, False, False),
            ("kishkindha.itx", True, False, False),
            ("05_sundara.itx", False, False, True),
            ("yuddha.itx", False, True, False),
            ("07_uttara_kanda.itx", True, False, False),
        ]
        for fname, use_dev, use_dot, add_txt in mixed_files:
            (ad_dir / fname).write_text(
                builders.make_adhyatma_itx(
                    sargas=2,
                    verses_per_sarga=2,
                    use_devanagari_digits=use_dev,
                    use_sarga_dot_verse=use_dot,
                ),
                encoding="utf-8",
            )
            if add_txt:
                (ad_dir / Path(fname).with_suffix(".txt").name).write_text(
                    builders.make_baij_nath_text(sargas=2, verses_per_sarga=2),
                    encoding="utf-8",
                )

        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output
        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        assert len(verses) == 28
        assert [int(v.uid.split(":")[2]) for v in verses] == sorted(
            int(v.uid.split(":")[2]) for v in verses
        )
        translated_kandas = {int(v.uid.split(":")[2]) for v in verses if v.translations}
        assert translated_kandas == {1, 5}

    def test_f4_f5_cli_parse_output_feeds_sync_corpus_preserving_repaired_bank(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        data_dir = tmp_path / "data"
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=True,
            include_vayu_html=True,
            adhyatma_kandas=list(builders.seven_adhyatma_kanda_specs[:3]),
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        res_parse = cli_runner.invoke(app, ["parse", "--data-dir", str(data_dir)])
        assert res_parse.exit_code == 0, res_parse.output

        initial_v = builders.make_verse("iti:valmiki_ramayana:bori:05:012:001")
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [initial_v],
            mark_repaired_qid="speaker",
            labeled_uids={initial_v.uid},
        )
        bank_before = (run_dir / "bank.json").read_text(encoding="utf-8")

        res_sync = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--data-dir", str(data_dir)]
        )
        assert res_sync.exit_code == 0, res_sync.output
        assert (run_dir / "bank.json").read_text(encoding="utf-8") == bank_before
        synced = [
            VerseRecord.model_validate_json(ln)
            for ln in (run_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert {v.scripture for v in synced} == {
            "Valmiki Ramayana",
            "Hanuman Chalisa",
            "Vayu Stuti",
            "Adhyatma Ramayana",
        }

    def test_f5_f6_sync_corpus_then_incremental_only_unlabeled_sample_and_prefix_label(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        sk = [builders.make_verse(f"iti:valmiki_ramayana:bori:05:001:{i:03d}") for i in range(1, 5)]
        hc = [
            builders.make_verse(
                f"sto:hanuman_chalisa:caupai:{i:02d}",
                scripture="Hanuman Chalisa",
                kanda="caupai",
                language="awa",
            )
            for i in range(1, 4)
        ]
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            sk,
            labeled_uids={v.uid for v in sk},
            create_all_p1_checkpoint=True,
        )
        incoming = tmp_path / "full.jsonl"
        incoming.write_text(
            "\n".join(v.model_dump_json() for v in sk + hc) + "\n", encoding="utf-8"
        )
        assert (
            cli_runner.invoke(
                app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(incoming)]
            ).exit_code
            == 0
        )
        assert (
            cli_runner.invoke(
                app,
                [
                    "sample",
                    "--run",
                    str(run_dir),
                    "--name",
                    "m2_delta",
                    "--n",
                    "0",
                    "--only-unlabeled",
                ],
            ).exit_code
            == 0
        )
        picked = json.loads((run_dir / "samples" / "m2_delta.json").read_text(encoding="utf-8"))
        assert set(picked) == {v.uid for v in hc}

        res_lbl = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "m2_delta",
                "--batch-prefix",
                "m2_delta",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res_lbl.exit_code == 0, res_lbl.output
        batch_files = sorted((run_dir / "batch_jobs").glob("m2_delta_p1_flash_p0_full_g*.jsonl"))
        assert batch_files
        keys = {
            json.loads(ln)["key"]
            for ln in batch_files[0].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        assert keys == {v.uid for v in hc}

    def test_f4_f6_vayu_stuti_itx_fallback_parsed_synced_and_scripture_sampled(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        data_dir = tmp_path / "data"
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=False,
            include_vayu_html=False,
            include_vayu_itx=True,
        )
        assert cli_runner.invoke(app, ["parse", "--data-dir", str(data_dir)]).exit_code == 0
        run_dir = builders.make_run_dir(
            tmp_path / "run", [builders.make_verse("iti:valmiki_ramayana:bori:05:012:001")]
        )
        assert (
            cli_runner.invoke(
                app, ["sync-corpus", "--run", str(run_dir), "--data-dir", str(data_dir)]
            ).exit_code
            == 0
        )
        assert (
            cli_runner.invoke(
                app,
                [
                    "sample",
                    "--run",
                    str(run_dir),
                    "--name",
                    "vs_only",
                    "--n",
                    "0",
                    "--scriptures",
                    "Vayu Stuti",
                ],
            ).exit_code
            == 0
        )
        picked = json.loads((run_dir / "samples" / "vs_only.json").read_text(encoding="utf-8"))
        assert len(picked) == 43  # 41 main slokas + 2 Nakha Stuti framing verses
        assert all(u.startswith("sto:vayu_stuti:") for u in picked)

    def test_f3_f6_adhyatma_multi_kanda_label_context_window_isolation(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx
        from profile_embed.cli import app

        v_k1 = parse_adhyatma_ramayana_itx(
            builders.make_adhyatma_itx(sargas=1, verses_per_sarga=2, topic_token="BALAONLY"),
            kanda_num=1,
            kanda_name="Bala Kanda",
        )
        v_k2 = parse_adhyatma_ramayana_itx(
            builders.make_adhyatma_itx(sargas=1, verses_per_sarga=2, topic_token="AYODHYAONLY"),
            kanda_num=2,
            kanda_name="Ayodhya Kanda",
        )
        v_k3 = parse_adhyatma_ramayana_itx(
            builders.make_adhyatma_itx(sargas=1, verses_per_sarga=2, topic_token="ARANYAONLY"),
            kanda_num=3,
            kanda_name="Aranya Kanda",
        )
        run_dir = builders.make_run_dir(tmp_path / "run", v_k1 + v_k2 + v_k3)
        res = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "all",
                "--batch-prefix",
                "ad_ctx",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res.exit_code == 0, res.output
        req_file = min((run_dir / "batch_jobs").glob("ad_ctx_p1_flash_p0_full_g*.jsonl"))
        by_key = {
            json.loads(ln)["key"]: json.dumps(json.loads(ln)["request"]).lower()
            for ln in req_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        assert "balaonly" not in by_key["pur:adhyatma_ramayana:02:001:001"]
        assert "aranyaonly" not in by_key["pur:adhyatma_ramayana:02:001:002"]
        assert "ayodhyaonly" not in by_key["pur:adhyatma_ramayana:03:001:001"]

    def test_f1_f6_incremental_corpus_indexed_in_memory_bm25_ascii_recall(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app
        from profile_embed.synth import InMemoryBM25

        data_dir = tmp_path / "data"
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=True,
            include_vayu_html=False,
            include_vayu_itx=True,
            adhyatma_kandas=[builders.seven_adhyatma_kanda_specs[4]],
            adhyatma_with_txt={5},
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        assert cli_runner.invoke(app, ["parse", "--data-dir", str(data_dir)]).exit_code == 0
        verses = builders.load_jsonl_dir(data_dir / "03_enriched_jsonl")
        bm25 = InMemoryBM25(verses)
        assert bm25.search("anirveda", top_k=3)[0].uid.startswith("iti:valmiki_ramayana:")
        assert bm25.search("mukhyaprana", top_k=3)[0].uid.startswith("sto:vayu_stuti:")
        assert bm25.search("sankata", top_k=3)[0].uid.startswith("sto:hanuman_chalisa:")
        assert bm25.search("kanda5tattva", top_k=3)[0].uid.startswith("pur:adhyatma_ramayana:05:")

    def test_f7_f8_shared_verbatim_validator_enforced_by_bhakti_eval_without_agent(
        self, builders
    ) -> None:
        code = (
            "import sys\n"
            "from bhakti_eval.checks import evaluate_case_from_events\n"
            "from bhakti_eval.schemas import GoldenEvalCase\n"
            "case = GoldenEvalCase(\n"
            "    eval_id='verb_test', category='sanskrit_phalashruti', query='Quote anirveda',\n"
            "    expected_answer_mode='direct', expected_abstained=False,\n"
            "    expected_scriptures=['Valmiki Ramayana'],\n"
            ")\n"
            "hydrated = [{\n"
            "    'uid': 'iti:valmiki_ramayana:bori:05:012:010', 'scripture': 'Valmiki Ramayana',\n"
            "    'raw_devanagari': 'अनिर्वेदः श्रियो मूलम्', 'raw_iast': 'anirvedaḥ śriyo mūlam',\n"
            "    'translation': 'Freedom from despair is the root of prosperity.',\n"
            "    'sampradaya': 'pan_hindu_epic',\n"
            "}]\n"
            "import json\n"
            "bad_ans = {'abstained': False, 'answer_mode': 'direct',\n"
            "    'direct_answer': 'Quote: कल्पितश्लोकः and kalpitaślokaḥ',\n"
            "    'claims': [{'statement': 'Claim', 'cited_uids': ['iti:valmiki_ramayana:bori:05:012:010']}],\n"
            "    'tradition_notes': ''}\n"
            "evs = [\n"
            "    {'author': 'fuse_and_hydrate', 'actions': {'stateDelta': {'temp:hydrated_verses': hydrated}}},\n"
            "    {'author': 'answer_agent', 'content': {'parts': [{'text': json.dumps(bad_ans)}]}},\n"
            "    {'author': 'citation_gate', 'actions': {'stateDelta': {'temp:citation_gate_trace': {'attempt': 1, 'route': 'PASS'}}}},\n"
            "    {'author': 'emit_answer', 'content': {'parts': [{'text': bad_ans['direct_answer']}]}},\n"
            "]\n"
            "res = evaluate_case_from_events(case, evs, elapsed_s=1.0)\n"
            "assert res.deterministic.verbatim_sanskrit_ok is False\n"
            "assert 'bhakti_agent' not in sys.modules\n"
        )
        proc = builders.run_python_subprocess(code)
        assert proc.returncode == 0, proc.stderr

    def test_f7_f8_citation_gate_and_bhakti_eval_agree_on_verbatim_verdicts(
        self, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.schemas import GoldenEvalCase

        hydrated = [
            {
                "uid": "iti:valmiki_ramayana:bori:05:012:010",
                "scripture": "Valmiki Ramayana",
                "raw_devanagari": "अनिर्वेदः श्रियो मूलम्",
                "raw_iast": "anirvedaḥ śriyo mūlam",
                "translation": "Freedom from despair is the root of prosperity.",
                "sampradaya": "pan_hindu_epic",
            }
        ]
        from bhakti_agent.citation_gate import check_verbatim_sanskrit

        verse_obj = SimpleNamespace(**hydrated[0])
        case = GoldenEvalCase(
            eval_id="agree_test",
            category="sanskrit_phalashruti",
            query="What is anirveda?",
            expected_answer_mode="direct",
            expected_abstained=False,
            expected_scriptures=["Valmiki Ramayana"],
        )
        for sample_text, expected_ok in (
            ("Hanumān teaches अनिर्वेदः श्रियो मूलम् (anirvedaḥ).", True),
            ("Hanumān teaches सिन्दूरलेपनम् (sindūralepanam).", False),
        ):
            gate_ok = len(check_verbatim_sanskrit(sample_text, [verse_obj])) == 0
            evs = builders.make_adk_events(
                hydrated_verses=hydrated,
                answer_payload={
                    "abstained": False,
                    "answer_mode": "direct",
                    "direct_answer": sample_text,
                    "claims": [
                        {
                            "statement": "Freedom from despair brings prosperity.",
                            "cited_uids": ["iti:valmiki_ramayana:bori:05:012:010"],
                        }
                    ],
                },
            )
            eval_ok = evaluate_case_from_events(case, evs, elapsed_s=1.0).deterministic.verbatim_sanskrit_ok
            assert gate_ok is expected_ok and eval_ok is expected_ok

    def test_f8_f9_scripts_run_eval_sync_adk_evalset_subprocess_boundary(
        self, tmp_path: Path, repo_root: Path
    ) -> None:
        golden_copy = tmp_path / "golden_v1.jsonl"
        golden_copy.write_text(
            (repo_root / "evals" / "golden_v1.jsonl").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts" / "run_eval.py"),
                "--golden",
                str(golden_copy),
                "--sync-adk-evalset",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        synced = json.loads((tmp_path / "hanuman_golden.evalset.json").read_text(encoding="utf-8"))
        assert len(synced["eval_cases"]) == 100

    def test_f8_f10_load_all_48_golden_cases_and_evaluate_offline_with_summary(
        self, repo_root: Path, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.dataset import load_golden_cases
        from bhakti_eval.reporting import summarize_eval_run

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        assert len(cases) == 100
        results = [
            evaluate_case_from_events(
                case,
                builders.make_passing_events_for_golden_case(case),
                session_id=f"s_{idx:02d}",
                elapsed_s=1.0 + idx * 0.05,
            )
            for idx, case in enumerate(cases, start=1)
        ]
        summary = summarize_eval_run(results, run_id="offline_100_smoke", corpus_scope="all")
        assert summary.total_cases == 100
        assert summary.overall_passed == 100
        assert summary.overall_pass_rate == pytest.approx(1.0)
        assert summary.abstention_precision == pytest.approx(1.0)
        assert summary.abstention_recall == pytest.approx(1.0)
        assert set(summary.by_category.keys()) == {
            "direct_fact",
            "life_guidance",
            "sampradaya_compare",
            "sanskrit_phalashruti",
            "folklore_abstention",
        }

    def test_f7_f10_verbatim_check_on_sanskrit_phalashruti_golden_cases(
        self, repo_root: Path, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(
            repo_root / "evals" / "golden_v1.jsonl",
            scope="all",
            category="sanskrit_phalashruti",
        )
        assert len(cases) == 18
        for case in cases:
            pass_res = evaluate_case_from_events(
                case, builders.make_passing_events_for_golden_case(case), elapsed_s=1.2
            )
            assert pass_res.deterministic.verbatim_sanskrit_ok is True

        # Inject fabricated Sanskrit on first sanskrit_phalashruti case
        first = cases[0]
        bad_events = builders.make_adk_events(
            hydrated_verses=[
                {
                    "uid": "iti:valmiki_ramayana:bori:05:012:010",
                    "scripture": "Valmiki Ramayana",
                    "raw_devanagari": "अनिर्वेदः श्रियो मूलम्",
                    "raw_iast": "anirvedaḥ śriyo mūlam",
                    "translation": "Freedom from despair is the root of prosperity.",
                    "sampradaya": "pan_hindu_epic",
                }
            ],
            answer_payload={
                "abstained": False,
                "answer_mode": first.expected_answer_mode,
                "direct_answer": "The verse states मिथ्याश्लोकः (mithyāślokaḥ).",
                "claims": [
                    {
                        "statement": "Claim",
                        "cited_uids": ["iti:valmiki_ramayana:bori:05:012:010"],
                    }
                ],
            },
        )
        fail_res = evaluate_case_from_events(first, bad_events, elapsed_s=1.2)
        assert fail_res.deterministic.verbatim_sanskrit_ok is False
        assert fail_res.overall_passed is False

    def test_f8_f10_judge_fn_integration_overrides_overall_pass(
        self, repo_root: Path, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.dataset import load_golden_cases
        from bhakti_eval.reporting import summarize_eval_run
        from bhakti_eval.schemas import JudgeRubricScore

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all", limit=2)

        def _strict_judge(case, _ans, _verses, _final) -> JudgeRubricScore:
            passed = case.eval_id == cases[0].eval_id
            return JudgeRubricScore(
                helpfulness_and_directness=5 if passed else 2,
                scriptural_faithfulness=5 if passed else 2,
                sampradaya_separation=5,
                boundary_calibration=5 if passed else 2,
                overall_pass=passed,
                rationale="Pass" if passed else "Missed must_cover detail.",
            )

        results = [
            evaluate_case_from_events(
                c,
                builders.make_passing_events_for_golden_case(c),
                elapsed_s=1.5,
                run_judge=True,
                judge_fn=_strict_judge,
            )
            for c in cases
        ]
        assert results[0].overall_passed is True
        assert results[1].deterministic.passed is True
        assert results[1].overall_passed is False

        summary = summarize_eval_run(results, run_id="judge_test", judge_enabled=True)
        assert summary.judge_pass_rate == pytest.approx(0.5)
        assert summary.overall_pass_rate == pytest.approx(0.5)
        assert summary.mean_judge_scores["helpfulness_and_directness"] == pytest.approx(3.5)

    def test_f9_f11_packaging_ci_and_docs_consistency(self, repo_root: Path) -> None:
        cfg = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
        runbook_text = (repo_root / "docs" / "milestone2_runbook.md").read_text(encoding="utf-8")

        assert "bhakti_eval" in cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
        assert "bhakti-eval" in cfg["project"]["scripts"]
        assert "bhakti_eval" in ci_text
        assert "bhakti_eval" in agents_text
        assert "gh workflow run gcp_ops.yml" in runbook_text

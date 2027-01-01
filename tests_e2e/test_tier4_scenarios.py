"""Tier 4: Realistic End-to-End Operator & User Workflows (7 scenarios).

Exercises complete multi-step Milestone 2 workflows end-to-end across corpus ingestion,
incremental pipeline expansion, retrieval recall rescue, decoupled evaluation bundles,
subprocess architectural isolation, and benchmark parity. 100% offline.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from profile_embed.models import QuestionBank, RetrievalHit, VerseRecord


class TestTier4Scenarios:
    def test_scenario_m1_to_m2_incremental_corpus_expansion_workflow(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        """Full M1 -> M2 operator workflow without re-labeling Sundara Kanda or clobbering bank."""
        from profile_embed.cli import app

        data_dir = tmp_path / "data"
        run_dir = tmp_path / "runs" / "p1a"

        # Step 1: Milestone 1 state — Sundara Kanda only, repaired bank, labeled Pass-1, all_p1 checkpoint
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=False,
            include_vayu_html=False,
        )
        assert cli_runner.invoke(app, ["parse", "--data-dir", str(data_dir)]).exit_code == 0
        sk_verses = [
            VerseRecord.model_validate_json(ln)
            for ln in (data_dir / "03_enriched_jsonl" / "phase1a.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(sk_verses) == 6
        sk_uids = {v.uid for v in sk_verses}

        builders.make_run_dir(
            run_dir,
            sk_verses,
            mark_repaired_qid="speaker",
            mark_dropped_qid="addressee",
            populate_all_p1_paraphrases=True,
            labeled_uids=sk_uids,
            create_all_p1_checkpoint=True,
        )
        bank_before_json = (run_dir / "bank.json").read_text(encoding="utf-8")
        ann_before = (run_dir / "annotations.jsonl").read_text(encoding="utf-8")
        orig_checkpoint = (run_dir / "batch_jobs" / "all_p1_flash_p0_full_g0.state.json").read_text(
            encoding="utf-8"
        )

        # Step 2: Drop Milestone 2 raw scriptures (Chalisa 43 + Vayu Stuti ITX + 7 Adhyatma kandas)
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=True,
            include_vayu_html=False,
            include_vayu_itx=True,
            adhyatma_kandas=list(builders.seven_adhyatma_kanda_specs),
            adhyatma_with_txt={1, 5},
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )

        # Step 3: Parse full Phase 1a -> sync-corpus -> sample --only-unlabeled --n 0 -> label --dry-run
        res_parse = cli_runner.invoke(app, ["parse", "--data-dir", str(data_dir)])
        assert res_parse.exit_code == 0, res_parse.output

        res_sync = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--data-dir", str(data_dir)]
        )
        assert res_sync.exit_code == 0, res_sync.output

        # Repaired bank, annotations, and M1 checkpoint must be byte-identical
        assert (run_dir / "bank.json").read_text(encoding="utf-8") == bank_before_json
        assert (run_dir / "annotations.jsonl").read_text(encoding="utf-8") == ann_before
        assert (run_dir / "batch_jobs" / "all_p1_flash_p0_full_g0.state.json").read_text(
            encoding="utf-8"
        ) == orig_checkpoint

        res_sample = cli_runner.invoke(
            app,
            [
                "sample",
                "--run",
                str(run_dir),
                "--name",
                "m2_new",
                "--n",
                "0",
                "--only-unlabeled",
            ],
        )
        assert res_sample.exit_code == 0, res_sample.output
        m2_uids = json.loads((run_dir / "samples" / "m2_new.json").read_text(encoding="utf-8"))
        # 43 Chalisa + 43 Vayu Stuti (41 main + 2 Nakha) + 14 Adhyatma (7 kandas x 2) = 100 new verses
        assert len(m2_uids) == 100
        assert sk_uids.isdisjoint(m2_uids), "Sundara Kanda verses must NEVER be re-sampled"

        res_label = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "m2_new",
                "--batch-prefix",
                "m2_full",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res_label.exit_code == 0, res_label.output
        batch_files = sorted((run_dir / "batch_jobs").glob("m2_full_p1_flash_p0_full_g*.jsonl"))
        assert len(batch_files) >= 1
        req_lines = [
            json.loads(ln)
            for ln in batch_files[0].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        req_keys = {r["key"] for r in req_lines}
        assert req_keys == set(m2_uids)
        assert sk_uids.isdisjoint(req_keys)

        # Verify context-window isolation at kanda boundary (Kanda 2 verse 1 must not see Kanda 1)
        by_key = {r["key"]: json.dumps(r["request"]).lower() for r in req_lines}
        assert "kanda1tattva" not in by_key["pur:adhyatma_ramayana:02:001:001"]
        assert "kanda2tattva" not in by_key["pur:adhyatma_ramayana:01:001:002"]

    def test_scenario_offline_full_eval_run_bundle_and_baseline_regression_diff(
        self, tmp_path: Path, repo_root: Path, builders
    ) -> None:
        """Complete offline bhakti_eval run across all 5 categories with retry recovery & baseline diff."""
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.dataset import load_golden_cases
        from bhakti_eval.reporting import (
            diff_eval_summaries,
            render_eval_markdown_report,
            summarize_eval_run,
            write_eval_run_bundle,
        )
        from bhakti_eval.schemas import EvalRunSummary, JudgeRubricScore

        # Pick 1 representative golden case from each of the 5 categories
        golden_path = repo_root / "evals" / "golden_v1.jsonl"
        selected_cases = [
            load_golden_cases(golden_path, scope="all", category=cat, limit=1)[0]
            for cat in (
                "direct_fact",
                "life_guidance",
                "sampradaya_compare",
                "sanskrit_phalashruti",
                "folklore_abstention",
            )
        ]

        def _mock_judge(_case, _ans, _verses, _final) -> JudgeRubricScore:
            return JudgeRubricScore(
                helpfulness_and_directness=5,
                scriptural_faithfulness=5,
                sampradaya_separation=5,
                boundary_calibration=5,
                overall_pass=True,
                rationale="Meets all golden criteria.",
            )

        results = []
        for idx, case in enumerate(selected_cases):
            events = builders.make_passing_events_for_golden_case(case)
            if idx == 1:
                # Simulate a 1-retry recovery on the life_guidance case (RETRY -> PASS)
                hydrated = events[7]["actions"]["stateDelta"]["temp:hydrated_verses"]
                ans_json = next(
                    p["text"]
                    for ev in events
                    if ev.get("author") == "answer_agent"
                    for p in ev["content"]["parts"]
                    if not p.get("thought")
                )
                events = builders.make_adk_events(
                    hydrated_verses=hydrated,
                    answer_payload=json.loads(ans_json),
                    gate_routes=["RETRY", "PASS"],
                    terminal_node="emit_answer",
                )
            results.append(
                evaluate_case_from_events(
                    case,
                    events,
                    session_id=f"eval_sess_{idx}",
                    elapsed_s=2.0 + idx * 0.5,
                    run_judge=True,
                    judge_fn=_mock_judge,
                )
            )

        summary = summarize_eval_run(
            results,
            run_id="20261231_m2_verified",
            git_sha="m2testsha",
            corpus_scope="all",
            judge_enabled=True,
            judge_model="gemini-3-flash-preview",
        )
        assert summary.total_cases == 5
        assert summary.overall_passed == 5
        assert summary.overall_pass_rate == pytest.approx(1.0)
        assert summary.retry_recovery_rate == pytest.approx(1.0)
        assert summary.first_pass_gate_rate == pytest.approx(0.8)
        assert summary.judge_pass_rate == pytest.approx(1.0)

        # Compare against pre-M2 76.9% baseline
        baseline = EvalRunSummary(
            run_id="20261231_183956_6b8b354b08bc",
            created_at="2026-12-31T18:39:56Z",
            corpus_scope="sundara_only",
            total_cases=13,
            overall_passed=10,
            overall_pass_rate=0.7692,
            deterministic_pass_rate=0.7692,
            trajectory_pass_rate=1.0,
            abstention_precision=0.5714,
            abstention_recall=1.0,
            first_pass_gate_rate=0.8462,
            latency_p50_s=4.5,
        )
        deltas = diff_eval_summaries(summary, baseline)
        assert deltas["overall_pass_rate"] == pytest.approx(0.2308)
        assert deltas["abstention_precision"] > 0.4

        bundle_dir = write_eval_run_bundle(tmp_path, summary, results, baseline=baseline)
        summary_disk = EvalRunSummary.model_validate_json(
            (bundle_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary_disk.run_id == "20261231_m2_verified"
        case_lines = [
            ln for ln in (bundle_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        assert len(case_lines) == 5
        report_md = (bundle_dir / "report.md").read_text(encoding="utf-8")
        assert report_md == render_eval_markdown_report(summary, results, baseline=baseline)
        assert "+23.1%" in report_md

    def test_scenario_subprocess_architectural_isolation_and_cli_smoke(
        self, tmp_path: Path, repo_root: Path, builders
    ) -> None:
        """Verify runtime-agent vs eval-package isolation across clean subprocesses & CLI wrappers."""
        # 1. Importing bhakti_eval must NEVER import bhakti_agent or google.adk
        proc_eval = builders.run_python_subprocess(
            "import sys, bhakti_eval\n"
            "from bhakti_eval import load_golden_cases, evaluate_case_from_events, summarize_eval_run\n"
            "assert not any(m == 'bhakti_agent' or m.startswith('bhakti_agent.') for m in sys.modules)\n"
            "assert not any(m == 'google.adk' or m.startswith('google.adk.') for m in sys.modules)\n"
        )
        assert proc_eval.returncode == 0, proc_eval.stderr

        # 2. Importing bhakti_agent lazily must NOT build ADK workflow, and bhakti_agent.evals is gone
        proc_agent = builders.run_python_subprocess(
            "import sys, bhakti_agent\n"
            "assert not any(m == 'bhakti_agent.agent' or m.startswith('google.adk') for m in sys.modules)\n"
            "try:\n"
            "    import bhakti_agent.evals\n"
            "    raise AssertionError('bhakti_agent.evals should be deleted')\n"
            "except ModuleNotFoundError:\n"
            "    pass\n"
        )
        assert proc_agent.returncode == 0, proc_agent.stderr

        # 3. scripts/run_eval.py --sync-adk-evalset works identically to bhakti_eval.cli:main
        golden_copy = tmp_path / "golden_v1.jsonl"
        golden_copy.write_text(
            (repo_root / "evals" / "golden_v1.jsonl").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        proc_cli = subprocess.run(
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
        assert proc_cli.returncode == 0, proc_cli.stderr
        assert (tmp_path / "hanuman_golden.evalset.json").exists()

        # 4. scripts/live_agent_probe.py imports cleanly in isolation with stdlib only
        proc_probe = builders.run_python_subprocess(
            "import scripts.live_agent_probe as p\n"
            "assert callable(p.run_probe)\n"
        )
        assert proc_probe.returncode == 0, proc_probe.stderr

    def test_scenario_pre_m2_false_abstention_rescue_via_bm25_and_rrf12(
        self, monkeypatch, builders
    ) -> None:
        """Reproduce the 3 pre-M2 Sundara Kanda false-abstention queries and verify top-12 recall."""
        import bhakti_agent.retrieval_nodes as rn
        from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput
        from profile_embed.synth import InMemoryBM25

        monkeypatch.delenv("BHAKTI_RRF_TOP_N", raising=False)

        target_chudamani = "iti:valmiki_ramayana:bori:05:038:066"
        target_lanka = "iti:valmiki_ramayana:bori:05:055:010"
        target_anirveda = "iti:valmiki_ramayana:bori:05:012:010"

        verses = [
            builders.make_verse(
                f"iti:valmiki_ramayana:bori:05:001:{i:03d}",
                raw_iast=f"samudraṃ laṅghayitvā sa vānaraḥ prāptaḥ pada{i} ||",
                translation=f"The monkey leaped over the ocean in episode verse {i}.",
            )
            for i in range(1, 23)
        ]
        verses.extend(
            [
                builders.make_verse(
                    target_chudamani,
                    raw_iast="cūḍāmaṇiṃ dadau sītā hanūmate mahātmane ||",
                    translation="Sita handed over her jewel token for Rama.",
                ),
                builders.make_verse(
                    target_lanka,
                    raw_iast="laṅkāyāṃ dagdhāyāṃ sītāyāḥ śokam āpnoti mārutiḥ ||",
                    translation="After the conflagration, Hanuman felt distress over Sita.",
                ),
                builders.make_verse(
                    target_anirveda,
                    raw_iast="anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham ||",
                    translation="Freedom from dejection is the root of prosperity.",
                ),
            ]
        )

        bm25 = InMemoryBM25(verses)
        hydrated_map = {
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
            rn,
            "hydrate_verses_from_postgres",
            lambda uids: {u: hydrated_map[u] for u in uids if u in hydrated_map},
        )
        # Profile channel returns distractors only; BM25 ASCII folding + top_n=12 must rescue each target
        distractor_profile = [
            RetrievalHit(uid=f"iti:valmiki_ramayana:bori:05:001:{i:03d}", score=1.0 / i, channel="profile")
            for i in range(1, 16)
        ]

        for query, expected_uid in (
            ("chudamani", target_chudamani),
            ("lanka sita", target_lanka),
            ("anirveda", target_anirveda),
        ):
            bm25_hits = bm25.search(query, top_k=12)
            ctx = SimpleNamespace(state={"temp:user_query": query})
            ev = rn.fuse_and_hydrate(
                ctx,
                {
                    "profile": RetrievalChannelOutput(
                        query=query, channel="profile", hits=distractor_profile
                    ),
                    "bm25": RetrievalChannelOutput(query=query, channel="bm25", hits=bm25_hits),
                },
            )
            hydrated_uids = [v.uid for v in ev.output.verses]
            assert len(hydrated_uids) == 12
            assert expected_uid in hydrated_uids, (
                f"Expected {expected_uid} to be rescued in top-12 for ASCII query {query!r}"
            )

    def test_scenario_heterogeneous_seven_kanda_adhyatma_ingestion(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        """Ingest messy real-world 7-kanda Adhyatma raw drop with mixed formats & partial translations."""
        from profile_embed.cli import app

        ad_dir = tmp_path / "01_raw" / "adhyatma_ramayana"
        ad_dir.mkdir(parents=True)

        # Heterogeneous filenames & ITX styles across all 7 kandas + 1 unresolvable file
        (ad_dir / "README_extra.itx").write_text("% Not a kanda\n", encoding="utf-8")
        specs = [
            (
                "01_Bala_Kanda.itx",
                {"sargas": 2, "verses_per_sarga": 2, "use_devanagari_digits": True},
                1.0,
            ),
            (
                "ayodhyakanda.itx",
                {"sargas": 2, "verses_per_sarga": 2, "use_ordinal_sargas": True},
                0.5,
            ),
            (
                "03_aranya.itx",
                {
                    "sargas": 2,
                    "verses_per_sarga": 2,
                    "omit_sarga_headers": True,
                    "include_preamble_and_colophon": False,
                },
                None,
            ),
            (
                "Kishkindha.itx",
                {"sargas": 1, "verses_per_sarga": 3, "use_sarga_dot_verse": True},
                None,
            ),
            ("adhyatma_sundara_v2.itx", {"sargas": 2, "verses_per_sarga": 2}, 1.0),
            (
                "06_yuddha.itx",
                {"sargas": 1, "verses_per_sarga": 2, "use_devanagari_digits": True},
                None,
            ),
            ("uttara_kanda_2025.itx", {"sargas": 1, "verses_per_sarga": 2}, None),
        ]
        for fname, kwargs, cov in specs:
            (ad_dir / fname).write_text(builders.make_adhyatma_itx(**kwargs), encoding="utf-8")
            if cov is not None:
                (ad_dir / Path(fname).with_suffix(".txt").name).write_text(
                    builders.make_baij_nath_text(
                        sargas=kwargs["sargas"],
                        verses_per_sarga=kwargs["verses_per_sarga"],
                        coverage_fraction=cov,
                    ),
                    encoding="utf-8",
                )

        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output

        verses = builders.load_jsonl_dir(tmp_path / "03_enriched_jsonl")
        # 4 + 4 + 4 + 3 + 4 + 2 + 2 = 23 verses across all 7 kandas
        assert len(verses) == 23
        assert len({v.uid for v in verses}) == 23
        kanda_nums = [int(v.uid.split(":")[2]) for v in verses]
        assert set(kanda_nums) == {1, 2, 3, 4, 5, 6, 7}
        assert kanda_nums == sorted(kanda_nums)

        # Verify partial translation kanda 2 has 2/4 translated, kanda 1 & 5 have 4/4, kanda 3 has 0
        by_kanda: dict[int, list[VerseRecord]] = {k: [] for k in range(1, 8)}
        for v in verses:
            by_kanda[int(v.uid.split(":")[2])].append(v)
        assert sum(1 for v in by_kanda[1] if v.translations) == 4
        assert sum(1 for v in by_kanda[2] if v.translations) == 2
        assert sum(1 for v in by_kanda[3] if v.translations) == 0
        assert sum(1 for v in by_kanda[5] if v.translations) == 4

    def test_scenario_milestone2_benchmark_parity_and_release_readiness(
        self, tmp_path: Path, repo_root: Path
    ) -> None:
        """Verify 48-case golden benchmark exports cleanly to exact committed ADK evalset parity."""
        from bhakti_eval.dataset import export_adk_evalset_json, load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        assert len(cases) == 100

        fresh_out = tmp_path / "fresh.evalset.json"
        export_adk_evalset_json(cases, fresh_out)
        fresh_data = json.loads(fresh_out.read_text(encoding="utf-8"))
        committed_data = json.loads(
            (repo_root / "evals" / "hanuman_golden.evalset.json").read_text(encoding="utf-8")
        )
        assert fresh_data["eval_cases"] == committed_data["eval_cases"]

        runbook = (repo_root / "docs" / "milestone2_runbook.md").read_text(encoding="utf-8")
        assert "gs://bhakti-agent-prod-bhakti-data/01_raw" in runbook
        assert "gh workflow run gcp_ops.yml" in runbook
        assert re.search(r"sync-corpus|--only-unlabeled", runbook)

    def test_scenario_run_prep_keep_bank_idempotent_refresh(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        """Verify `run-prep --skip-postgres --keep-bank` refreshes corpus with 0 LLM calls."""
        from profile_embed.cli import app

        data_dir = tmp_path / "data"
        run_dir = tmp_path / "run"

        # Seed existing run directory with repaired bank + all p1 paraphrases + frozen calib sample
        old_v = builders.make_verse("iti:valmiki_ramayana:bori:05:012:001")
        builders.make_run_dir(
            run_dir,
            [old_v],
            mark_repaired_qid="speaker",
            populate_all_p1_paraphrases=True,
        )
        (run_dir / "samples").mkdir(exist_ok=True)
        (run_dir / "samples" / "calib.json").write_text(json.dumps([old_v.uid]), encoding="utf-8")
        bank_before = QuestionBank.model_validate_json(
            (run_dir / "bank.json").read_text(encoding="utf-8")
        )

        # Populate expanded raw data dir and run `run-prep --skip-postgres --keep-bank`
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=True,
            include_vayu_html=True,
            adhyatma_kandas=[builders.seven_adhyatma_kanda_specs[0]],
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        res = cli_runner.invoke(
            app,
            [
                "run-prep",
                "--run",
                str(run_dir),
                "--data-dir",
                str(data_dir),
                "--skip-postgres",
                "--keep-bank",
            ],
        )
        assert res.exit_code == 0, res.output

        bank_after = QuestionBank.model_validate_json(
            (run_dir / "bank.json").read_text(encoding="utf-8")
        )
        assert bank_after.by_id("speaker").status == "repaired"
        assert bank_after.by_id("speaker").definition == bank_before.by_id("speaker").definition
        assert bank_after.option_id_map == bank_before.option_id_map
        assert json.loads((run_dir / "samples" / "calib.json").read_text(encoding="utf-8")) == [
            old_v.uid
        ]
        assert not (run_dir / "cost_ledger.jsonl").exists()

        synced_verses = [
            VerseRecord.model_validate_json(ln)
            for ln in (run_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert {v.scripture for v in synced_verses} == {
            "Valmiki Ramayana",
            "Hanuman Chalisa",
            "Vayu Stuti",
            "Adhyatma Ramayana",
        }

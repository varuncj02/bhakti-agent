"""Tests for async Gemini Batch submit/collect, OpenAPI schema serialization, cost tracking, and Postgres sync."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from pipelines.load_postgres import load_verses_to_postgres
from profile_embed.cli import app
from profile_embed.llm_gemini import (
    CostLedger,
    poll_batch_once,
    pydantic_to_gemini_schema,
    record_batch_results_cost,
    submit_batch_async,
    write_batch_jsonl,
)
from profile_embed.models import AnnotationRow, QuestionBank, TranslationRecord, VerseRecord
from profile_embed.schemas import build_label_group_schema
from profile_embed.seed import build_seed_bank


def _sample_verses() -> list[VerseRecord]:
    return [
        VerseRecord(
            uid="iti:valmiki_ramayana:bori:05:001:001",
            scripture="Valmiki Ramayana",
            kanda="Sundara Kanda",
            sarga=1,
            verse_num=1,
            language="sa",
            raw_iast="tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ | iyeṣa padam anveṣṭuṃ cāraṇācarite pathi ||",
            segments=["tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ", "iyeṣa padam anveṣṭuṃ cāraṇācarite pathi"],
            translations=[
                TranslationRecord(
                    translator="valmikiramayan.net",
                    text="Hanuman desired to leap across the sky to search for Sita.",
                )
            ],
            episode_id="sundara-01",
        ),
        VerseRecord(
            uid="iti:valmiki_ramayana:bori:05:001:002",
            scripture="Valmiki Ramayana",
            kanda="Sundara Kanda",
            sarga=1,
            verse_num=2,
            language="sa",
            raw_iast="duṣkaraṃ niṣpratidvandvaṃ cikīrṣan karma vānaraḥ |",
            segments=["duṣkaraṃ niṣpratidvandvaṃ cikīrṣan karma vānaraḥ"],
            translations=[
                TranslationRecord(
                    translator="valmikiramayan.net",
                    text="Wishing to perform an incomparable feat, the vanara shone brightly.",
                )
            ],
            episode_id="sundara-01",
        ),
    ]


def test_pydantic_to_gemini_schema_inlines_defs_and_strips_additional_properties(tmp_path: Path) -> None:
    bank = build_seed_bank()
    grp = bank.questions[:3]
    schema = build_label_group_schema(grp, model_name="TestBatchSchema")
    openapi = pydantic_to_gemini_schema(schema)

    serialized = json.dumps(openapi)
    assert "$defs" not in serialized
    assert "$ref" not in serialized
    assert "additionalProperties" not in serialized
    assert openapi["type"] == "OBJECT"
    assert "propertyOrdering" in openapi
    assert openapi["properties"]["speaker"]["properties"]["answer"]["type"] == "STRING"
    assert openapi["properties"]["speaker"]["properties"]["evidence"]["type"] == "ARRAY"

    req_path = tmp_path / "req.jsonl"
    write_batch_jsonl(
        requests_path=req_path,
        items=[("uid_1", "verse text")],
        system_instruction="Label verse.",
        response_schema=schema,
    )
    line = json.loads(req_path.read_text(encoding="utf-8").splitlines()[0])
    assert line["key"] == "uid_1"
    assert "$defs" not in json.dumps(line["request"]["generationConfig"]["responseSchema"])


def test_async_submit_poll_and_deduped_batch_cost(tmp_path: Path) -> None:
    req_path = tmp_path / "job.jsonl"
    req_path.write_text('{"key":"u1","request":{}}\n', encoding="utf-8")
    state_path = req_path.with_suffix(".state.json")

    fake_client = MagicMock()
    fake_client.files.upload.return_value = SimpleNamespace(name="files/abc123")
    fake_client.batches.create.return_value = SimpleNamespace(
        name="batches/job-001", state="JOB_STATE_PENDING"
    )

    # First submit uploads and creates batch job
    st1 = submit_batch_async(
        model="gemini-3-flash-preview",
        requests_path=req_path,
        state_path=state_path,
        client=fake_client,
    )
    assert st1["job_name"] == "batches/job-001"
    assert fake_client.batches.create.call_count == 1

    # Second submit is idempotent (no duplicate API call)
    st2 = submit_batch_async(
        model="gemini-3-flash-preview",
        requests_path=req_path,
        state_path=state_path,
        client=fake_client,
    )
    assert st2["job_name"] == "batches/job-001"
    assert fake_client.batches.create.call_count == 1

    # Poll #1: still running
    fake_client.batches.get.return_value = SimpleNamespace(state="JOB_STATE_RUNNING", dest=None)
    status, res_path, _ = poll_batch_once(requests_path=req_path, state_path=state_path, client=fake_client)
    assert status == "running"
    assert res_path is None

    # Poll #2: succeeded + downloads results JSONL
    result_line = json.dumps(
        {
            "key": "u1",
            "response": {
                "candidates": [{"content": {"parts": [{"text": "{}"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "cachedContentTokenCount": 200,
                    "candidatesTokenCount": 300,
                    "thoughtsTokenCount": 100,
                },
            },
        }
    )
    fake_client.batches.get.return_value = SimpleNamespace(
        state="JOB_STATE_SUCCEEDED",
        dest=SimpleNamespace(file_name="files/out-001", inlined_responses=None),
    )
    fake_client.files.download.return_value = (result_line + "\n").encode("utf-8")

    status2, res_path2, _ = poll_batch_once(requests_path=req_path, state_path=state_path, client=fake_client)
    assert status2 == "succeeded"
    assert res_path2 is not None and res_path2.exists()

    # Cost accounting records once and deduplicates by job_id
    ledger = CostLedger(tmp_path / "cost_ledger.jsonl")
    usd1 = record_batch_results_cost(
        results_path=res_path2,
        ledger=ledger,
        stage="label_calib_p1",
        model="gemini-3-flash-preview",
        job_id="batches/job-001",
    )
    usd2 = record_batch_results_cost(
        results_path=res_path2,
        ledger=ledger,
        stage="label_calib_p1",
        model="gemini-3-flash-preview",
        job_id="batches/job-001",
    )
    assert usd1 > 0
    assert usd2 == 0.0
    summary = ledger.summarize()
    assert summary["by_stage"]["label_calib_p1"] == round(usd1, 4)


def test_cli_label_submit_only_and_collect(tmp_path: Path) -> None:
    runner = CliRunner()
    corpus_file = tmp_path / "enriched.jsonl"
    verses = _sample_verses()
    corpus_file.write_text("\n".join(v.model_dump_json() for v in verses) + "\n", encoding="utf-8")
    run_dir = tmp_path / "run"

    res = runner.invoke(app, ["init", "--run", str(run_dir), "--corpus", str(corpus_file)])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["sample", "--run", str(run_dir), "--name", "calib", "--n", "2", "--min-per-text", "2"])
    assert res.exit_code == 0, res.output

    # Mock GenAI client for --submit-only and --collect on a single view + single dimension
    fake_client = MagicMock()
    fake_client.files.upload.return_value = SimpleNamespace(name="files/u-1")
    fake_client.batches.create.return_value = SimpleNamespace(name="batches/b-1", state="JOB_STATE_PENDING")

    with patch("profile_embed.cli.make_genai_client", return_value=fake_client):
        sub_res = runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "calib",
                "--views",
                "flash_p0_full",
                "--dims",
                "speaker",
                "--submit-only",
            ],
        )
    assert sub_res.exit_code == 0, sub_res.output
    assert "Submitted/active: 1 batch jobs" in sub_res.output
    state_files = list((run_dir / "batch_jobs").glob("calib_p1_*flash_p0_full_g0.state.json"))
    assert len(state_files) == 1
    state_file = state_files[0]

    # Now simulate succeeded batch with 1 valid line + 1 error line (error line must not crash collect)
    lines = [
        json.dumps(
            {
                "key": verses[0].uid,
                "response": {
                    "candidates": [
                        {"content": {"parts": [{"text": json.dumps({"speaker": {"answer": "narrator", "evidence": []}})}]}}
                    ],
                    "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 50},
                },
            }
        ),
        json.dumps({"key": verses[1].uid, "error": {"code": 429, "message": "transient error"}}),
    ]
    fake_client.batches.get.return_value = SimpleNamespace(
        state="JOB_STATE_SUCCEEDED",
        dest=SimpleNamespace(file_name="files/res-1", inlined_responses=None),
    )
    fake_client.files.download.return_value = ("\n".join(lines) + "\n").encode("utf-8")

    with patch("profile_embed.cli.make_genai_client", return_value=fake_client):
        col_res = runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "calib",
                "--views",
                "flash_p0_full",
                "--dims",
                "speaker",
                "--collect",
            ],
        )
    assert col_res.exit_code == 0, col_res.output
    assert "+1 annotations (1 item errors)" in " ".join(col_res.output.split())
    assert (run_dir / "annotations.jsonl").exists()
    assert len((run_dir / "annotations.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert (run_dir / "cost_ledger.jsonl").exists()
    assert json.loads(state_file.read_text(encoding="utf-8"))["ingested"] is True


def test_cli_label_defers_quota_full_model_and_submits_other_models(tmp_path: Path) -> None:
    runner = CliRunner()
    corpus_file = tmp_path / "enriched.jsonl"
    verses = _sample_verses()
    corpus_file.write_text("\n".join(v.model_dump_json() for v in verses) + "\n", encoding="utf-8")
    run_dir = tmp_path / "run"

    assert runner.invoke(app, ["init", "--run", str(run_dir), "--corpus", str(corpus_file)]).exit_code == 0
    assert (
        runner.invoke(app, ["sample", "--run", str(run_dir), "--name", "calib", "--n", "2", "--min-per-text", "2"]).exit_code
        == 0
    )

    class QuotaError(Exception):
        code = 429

    fake_client = MagicMock()
    fake_client.files.upload.return_value = SimpleNamespace(name="files/u")

    def _create_side_effect(*, model: str, src: str, config: dict):
        if model == "gemini-3-flash-preview":
            raise QuotaError("429 RESOURCE_EXHAUSTED concurrent tokens")
        return SimpleNamespace(name=f"batches/{model}", state="JOB_STATE_PENDING")

    fake_client.batches.create.side_effect = _create_side_effect

    with patch("profile_embed.cli.make_genai_client", return_value=fake_client):
        res = runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "calib",
                "--views",
                "flash_p0_full,flash_p1_full,pro_p0_full",
                "--dims",
                "speaker",
                "--submit-only",
            ],
        )

    assert res.exit_code == 0, res.output
    assert "Submitted/active: 1 batch jobs" in res.output
    assert "Deferred 2 batches" in res.output
    # flash_p1_full was skipped without uploading once gemini-3-flash-preview hit 429
    assert fake_client.files.upload.call_count == 2
    assert len(list((run_dir / "batch_jobs").glob("calib_p1_*pro_p0_full_g0.state.json"))) == 1
    assert len(list((run_dir / "batch_jobs").glob("calib_p1_*flash_p0_full_g0.state.json"))) == 0


def test_load_verses_to_postgres_batches_and_reconciles_stale(tmp_path: Path) -> None:
    verses = _sample_verses()
    p = tmp_path / "phase1a.jsonl"
    p.write_text("\n".join(v.model_dump_json() for v in verses) + "\n", encoding="utf-8")

    mock_cur = MagicMock()
    mock_cur.rowcount = 1690
    mock_conn = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    fake_psycopg = SimpleNamespace(connect=MagicMock(return_value=mock_conn))
    with patch.dict("sys.modules", {"psycopg": fake_psycopg}):
        n = load_verses_to_postgres([p], database_url="postgresql://example/db", batch_size=1)

    assert n == 2
    assert mock_cur.executemany.call_count == 2
    # Verify stale reconciliation DELETE was issued with the canonical UIDs
    delete_calls = [
        c for c in mock_cur.execute.call_args_list if "DELETE FROM verses" in str(c.args[0])
    ]
    assert len(delete_calls) == 1
    assert delete_calls[0].args[1] == ([v.uid for v in verses],)
    mock_conn.commit.assert_called_once()


def test_cli_label_shards_large_sample_with_max_verses_per_batch(tmp_path: Path) -> None:
    runner = CliRunner()
    corpus_file = tmp_path / "enriched.jsonl"
    verses = _sample_verses()
    corpus_file.write_text("\n".join(v.model_dump_json() for v in verses) + "\n", encoding="utf-8")
    run_dir = tmp_path / "run"

    assert runner.invoke(app, ["init", "--run", str(run_dir), "--corpus", str(corpus_file)]).exit_code == 0

    res = runner.invoke(
        app,
        [
            "label",
            "--run",
            str(run_dir),
            "--sample",
            "all",
            "--views",
            "flash_p0_full",
            "--dims",
            "speaker",
            "--max-verses-per-batch",
            "1",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    chunk_files = sorted((run_dir / "batch_jobs").glob("all_p1_*flash_p0_full_g0_c*.jsonl"))
    assert len(chunk_files) == 2


def test_qdrant_upsert_retries_on_connection_reset_and_compacts_posteriors() -> None:
    from profile_embed.retrieval import _compact_posteriors, _upsert_with_retry

    compact = _compact_posteriors({"speaker": {"hanuman": 0.98123, "narrator": 0.004, "sita": 0.014}})
    assert compact == {"speaker": {"hanuman": 0.9812}}

    client = MagicMock()
    calls = {"n": 0}

    def _flaky_upsert(**kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionResetError("[Errno 104] Connection reset by peer")

    client.upsert.side_effect = _flaky_upsert
    _upsert_with_retry(client, "bhakti_verses_v1", [{"id": 1}], max_attempts=4, base_delay_s=0.0)
    assert calls["n"] == 3


def _m2_expanded_verses() -> list[VerseRecord]:
    """Sundara Kanda (2) + Hanuman Chalisa (3) + Adhyatma Bala (2) + Adhyatma Ayodhya (2)."""
    sk = _sample_verses()
    hc = [
        VerseRecord(
            uid="sto:hanuman_chalisa:doha_open:01",
            scripture="Hanuman Chalisa",
            kanda="opening_doha",
            sarga=1,
            verse_num=1,
            language="awa",
            raw_iast="śrī guru caraṇa saroja raja ||",
            segments=["śrī guru caraṇa saroja raja"],
            episode_id="chalisa-opening",
            canon_layer="bhakti_stotra",
            sampradaya="ramanandi_tulsidas",
        ),
        VerseRecord(
            uid="sto:hanuman_chalisa:doha_open:02",
            scripture="Hanuman Chalisa",
            kanda="opening_doha",
            sarga=1,
            verse_num=2,
            language="awa",
            raw_iast="buddhihīna tanu jānike ||",
            segments=["buddhihīna tanu jānike"],
            episode_id="chalisa-opening",
            canon_layer="bhakti_stotra",
            sampradaya="ramanandi_tulsidas",
        ),
        VerseRecord(
            uid="sto:hanuman_chalisa:caupai:01",
            scripture="Hanuman Chalisa",
            kanda="caupai",
            sarga=1,
            verse_num=3,
            language="awa",
            raw_iast="jaya hanumāna jñāna guṇa sāgara ||",
            segments=["jaya hanumāna jñāna guṇa sāgara"],
            episode_id="chalisa-praise",
            canon_layer="bhakti_stotra",
            sampradaya="ramanandi_tulsidas",
        ),
    ]
    adh = [
        VerseRecord(
            uid="pur:adhyatma_ramayana:01:001:001",
            scripture="Adhyatma Ramayana",
            kanda="Bala Kanda",
            sarga=1,
            verse_num=1,
            language="sa",
            raw_iast="yaḥ pṛthvībharavāraṇāya ||",
            segments=["yaḥ pṛthvībharavāraṇāya"],
            episode_id="adhyatma-01-01",
            canon_layer="purana_ramayana",
            sampradaya="advaita_ramayana",
        ),
        VerseRecord(
            uid="pur:adhyatma_ramayana:01:001:002",
            scripture="Adhyatma Ramayana",
            kanda="Bala Kanda",
            sarga=1,
            verse_num=2,
            language="sa",
            raw_iast="bālakāṇḍe dvitīyaḥ ślokaḥ ||",
            segments=["bālakāṇḍe dvitīyaḥ ślokaḥ"],
            episode_id="adhyatma-01-01",
            canon_layer="purana_ramayana",
            sampradaya="advaita_ramayana",
        ),
        VerseRecord(
            uid="pur:adhyatma_ramayana:02:001:001",
            scripture="Adhyatma Ramayana",
            kanda="Ayodhya Kanda",
            sarga=1,
            verse_num=1,
            language="sa",
            raw_iast="ayodhyākāṇḍe prathamaḥ ślokaḥ ||",
            segments=["ayodhyākāṇḍe prathamaḥ ślokaḥ"],
            episode_id="adhyatma-02-01",
            canon_layer="purana_ramayana",
            sampradaya="advaita_ramayana",
        ),
        VerseRecord(
            uid="pur:adhyatma_ramayana:02:001:002",
            scripture="Adhyatma Ramayana",
            kanda="Ayodhya Kanda",
            sarga=1,
            verse_num=2,
            language="sa",
            raw_iast="ayodhyākāṇḍe dvitīyaḥ ślokaḥ ||",
            segments=["ayodhyākāṇḍe dvitīyaḥ ślokaḥ"],
            episode_id="adhyatma-02-01",
            canon_layer="purana_ramayana",
            sampradaya="advaita_ramayana",
        ),
    ]
    return [*sk, *hc, *adh]


def _mutate_bank_as_repaired(run_dir: Path) -> dict[str, int]:
    """Simulate a post-Milestone-1 repaired bank.json with custom wording, status, and p1 paraphrases."""
    bank = QuestionBank.model_validate_json((run_dir / "bank.json").read_text(encoding="utf-8"))
    q0 = bank.by_id("speaker")
    q0.prompt_question = "REPAIRED QUESTION WORDING: Who is speaking in this verse?"
    q0.definition = "REPAIRED DEFINITION WITH EXPLICIT INCLUDE/EXCLUDE RULES"
    q0.status = "repaired"
    for q in bank.questions:
        q.paraphrases["p1"] = f"PARAPHRASED_P1_{q.qid}"
    bank.ensure_option_ids()
    (run_dir / "bank.json").write_text(bank.model_dump_json(indent=2), encoding="utf-8")
    return dict(bank.option_id_map)


def test_sync_corpus_and_keep_bank_preserve_repaired_bank_and_warn_on_removed_annotated(
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    run_dir = tmp_path / "run_p1a"
    sk_verses = _sample_verses()
    sk_file = tmp_path / "sk.jsonl"
    sk_file.write_text("\n".join(v.model_dump_json() for v in sk_verses) + "\n", encoding="utf-8")

    # 1. sync-corpus MUST fail clearly when bank.json does not exist
    missing_res = runner.invoke(app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(sk_file)])
    assert missing_res.exit_code != 0
    assert "init" in missing_res.output.lower()

    # 2. Initialize run, repair bank.json, seed annotations & checkpoints
    assert runner.invoke(app, ["init", "--run", str(run_dir), "--corpus", str(sk_file)]).exit_code == 0
    orig_opt_map = _mutate_bank_as_repaired(run_dir)
    orig_bank_bytes = (run_dir / "bank.json").read_text(encoding="utf-8")

    (run_dir / "samples").mkdir(exist_ok=True)
    calib_path = run_dir / "samples" / "calib.json"
    calib_path.write_text(json.dumps([sk_verses[0].uid]), encoding="utf-8")

    ann_path = run_dir / "annotations.jsonl"
    ann_row = AnnotationRow(
        uid=sk_verses[1].uid,
        qid="speaker",
        view="flash_p0_full",
        answer="narrator",
        raw_answer="narrator",
        evidence=[],
        evidence_valid=True,
        status="ok",
    )
    ann_path.write_text(ann_row.model_dump_json() + "\n", encoding="utf-8")

    # 3. sync-corpus expanding to M2 scriptures preserves bank.json + reports per-scripture diff
    expanded = _m2_expanded_verses()
    exp_file = tmp_path / "expanded.jsonl"
    exp_file.write_text("\n".join(v.model_dump_json() for v in expanded) + "\n", encoding="utf-8")

    sync_res = runner.invoke(app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(exp_file)])
    assert sync_res.exit_code == 0, sync_res.output
    sync_flat = " ".join(sync_res.output.split())
    assert "+7 added" in sync_flat
    assert "Hanuman Chalisa" in sync_flat
    assert "Adhyatma Ramayana" in sync_flat
    assert (run_dir / "bank.json").read_text(encoding="utf-8") == orig_bank_bytes
    assert len((run_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()) == len(expanded)

    # 4. sync-corpus dropping an already-annotated UID prints LOUD warning
    dropped_file = tmp_path / "dropped.jsonl"
    dropped_verses = [v for v in expanded if v.uid != sk_verses[1].uid]
    dropped_file.write_text("\n".join(v.model_dump_json() for v in dropped_verses) + "\n", encoding="utf-8")
    drop_res = runner.invoke(app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(dropped_file)])
    assert drop_res.exit_code == 0, drop_res.output
    assert "WARNING" in drop_res.output
    assert sk_verses[1].uid in drop_res.output

    # 5. init --keep-bank preserves repaired bank.json & option_id_map
    init_res = runner.invoke(
        app,
        ["init", "--run", str(run_dir), "--corpus", str(exp_file), "--keep-bank"],
    )
    assert init_res.exit_code == 0, init_res.output
    reloaded_bank = QuestionBank.model_validate_json((run_dir / "bank.json").read_text(encoding="utf-8"))
    assert reloaded_bank.by_id("speaker").status == "repaired"
    assert reloaded_bank.by_id("speaker").prompt_question.startswith("REPAIRED QUESTION WORDING")
    assert reloaded_bank.by_id("speaker").paraphrases["p1"] == "PARAPHRASED_P1_speaker"
    assert reloaded_bank.option_id_map == orig_opt_map

    # 6. run-prep --keep-bank preserves BOTH repaired bank.json AND existing samples/calib.json
    data_dir = tmp_path / "data"
    adh_dir = data_dir / "01_raw" / "adhyatma_ramayana"
    adh_dir.mkdir(parents=True)
    (adh_dir / "01_bala_kanda.itx").write_text("shrIrAmaM rAmabhadraM ca || 1 ||\n", encoding="utf-8")
    rp_res = runner.invoke(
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
    assert rp_res.exit_code == 0, rp_res.output
    assert "Preserved existing" in rp_res.output
    assert json.loads(calib_path.read_text(encoding="utf-8")) == [sk_verses[0].uid]
    assert (run_dir / "bank.json").read_text(encoding="utf-8") == orig_bank_bytes

    # 7. sync-corpus omitting --corpus defaults cleanly to <data-dir>/03_enriched_jsonl/*.jsonl
    default_sync = runner.invoke(app, ["sync-corpus", "--run", str(run_dir), "--data-dir", str(data_dir)])
    assert default_sync.exit_code == 0, default_sync.output
    assert (run_dir / "bank.json").read_text(encoding="utf-8") == orig_bank_bytes


def test_incremental_sample_and_collision_safe_label_with_context_guards(tmp_path: Path) -> None:
    runner = CliRunner()
    run_dir = tmp_path / "run_m2"
    all_verses = _m2_expanded_verses()
    sk_uids = {v.uid for v in all_verses if v.scripture == "Valmiki Ramayana"}
    m2_uids = {v.uid for v in all_verses if v.scripture != "Valmiki Ramayana"}

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text("\n".join(v.model_dump_json() for v in all_verses) + "\n", encoding="utf-8")
    assert runner.invoke(app, ["init", "--run", str(run_dir), "--corpus", str(corpus_file)]).exit_code == 0

    bank = QuestionBank.model_validate_json((run_dir / "bank.json").read_text(encoding="utf-8"))
    p1_qids = [q.qid for q in bank.questions if q.pass_num == 1 and q.status in {"active", "repaired"}]
    assert len(p1_qids) > 0

    # Mark ALL Sundara Kanda verses as fully labeled for Pass 1 under flash_p0_full
    with (run_dir / "annotations.jsonl").open("w", encoding="utf-8") as af:
        for uid in sorted(sk_uids):
            for qid in p1_qids:
                q = bank.by_id(qid)
                af.write(
                    AnnotationRow(
                        uid=uid,
                        qid=qid,
                        view="flash_p0_full",
                        answer=q.default_option,
                        raw_answer=q.default_option,
                        evidence=[],
                        evidence_valid=True,
                        status="ok",
                    ).model_dump_json()
                    + "\n"
                )

    # 1. sample --scriptures (case-insensitive) + error on 0 matches
    bad_sc = runner.invoke(
        app, ["sample", "--run", str(run_dir), "--name", "bad", "--scriptures", "Nonexistent Text"]
    )
    assert bad_sc.exit_code != 0

    hc_sc = runner.invoke(
        app,
        [
            "sample",
            "--run",
            str(run_dir),
            "--name",
            "hc_only",
            "--scriptures",
            "hanuman chalisa",
            "--n",
            "0",
        ],
    )
    assert hc_sc.exit_code == 0, hc_sc.output
    assert json.loads((run_dir / "samples" / "hc_only.json").read_text(encoding="utf-8")) == sorted(
        v.uid for v in all_verses if v.scripture == "Hanuman Chalisa"
    )

    # 2. sample --only-unlabeled --n 0 selects 100% of M2 verses and 0 Sundara Kanda verses
    m2_res = runner.invoke(
        app,
        [
            "sample",
            "--run",
            str(run_dir),
            "--name",
            "m2_p1",
            "--only-unlabeled",
            "--pass",
            "1",
            "--prod-view",
            "flash_p0_full",
            "--statuses",
            "active,repaired",
            "--n",
            "0",
        ],
    )
    assert m2_res.exit_code == 0, m2_res.output
    m2_sample = json.loads((run_dir / "samples" / "m2_p1.json").read_text(encoding="utf-8"))
    assert m2_sample == sorted(m2_uids)
    assert not (set(m2_sample) & sk_uids)

    # 3. sample --only-unlabeled when filtered to already-labeled scripture returns clean [] (idempotent)
    empty_res = runner.invoke(
        app,
        [
            "sample",
            "--run",
            str(run_dir),
            "--name",
            "sk_unlabeled",
            "--scriptures",
            "Valmiki Ramayana",
            "--only-unlabeled",
            "--n",
            "0",
        ],
    )
    assert empty_res.exit_code == 0, empty_res.output
    assert json.loads((run_dir / "samples" / "sk_unlabeled.json").read_text(encoding="utf-8")) == []

    # 3b. sample --only-unlabeled with 0 matching questions fails clearly
    no_q_res = runner.invoke(
        app,
        [
            "sample",
            "--run",
            str(run_dir),
            "--name",
            "bad_q",
            "--only-unlabeled",
            "--statuses",
            "nonexistent_status",
        ],
    )
    assert no_q_res.exit_code != 0

    # 4. Pre-create existing Milestone-1 `all_p1_*` checkpoints so we can verify:
    #    (a) `label --sample all` warns loudly when checkpoint skips unlabeled pairs
    #    (b) `label --sample m2_p1 --dry-run` creates disjoint `m2_p1_p1_*` files with ZERO collision
    jobs_dir = run_dir / "batch_jobs"
    jobs_dir.mkdir(exist_ok=True)
    # Match exact filename for `--sample all --dims speaker --views flash_p0_full`
    import hashlib

    d_hash = hashlib.sha256(b"speaker").hexdigest()[:6]
    m1_state = jobs_dir / f"all_p1_d1_{d_hash}_flash_p0_full_g0.state.json"
    m1_state.write_text(json.dumps({"job_name": "batches/m1", "ingested": True}), encoding="utf-8")

    warn_res = runner.invoke(
        app,
        [
            "label",
            "--run",
            str(run_dir),
            "--sample",
            "all",
            "--views",
            "flash_p0_full",
            "--dims",
            "speaker",
            "--dry-run",
        ],
    )
    assert warn_res.exit_code == 0, warn_res.output
    assert "WARNING" in warn_res.output
    assert "unlabeled" in warn_res.output

    # 5. label --sample m2_p1 --dry-run (and custom --batch-prefix) has zero collision & zero SK re-labeling
    lbl_res = runner.invoke(
        app,
        [
            "label",
            "--run",
            str(run_dir),
            "--sample",
            "m2_p1",
            "--views",
            "flash_p0_full",
            "--dims",
            "speaker",
            "--dry-run",
        ],
    )
    assert lbl_res.exit_code == 0, lbl_res.output
    m2_batch_files = list(jobs_dir.glob("m2_p1_p1_*flash_p0_full_g0.jsonl"))
    assert len(m2_batch_files) == 1

    # Also test explicit --batch-prefix
    pref_res = runner.invoke(
        app,
        [
            "label",
            "--run",
            str(run_dir),
            "--sample",
            "m2_p1",
            "--batch-prefix",
            "wave2_custom",
            "--views",
            "flash_p0_full",
            "--dims",
            "speaker",
            "--dry-run",
        ],
    )
    assert pref_res.exit_code == 0, pref_res.output
    assert len(list(jobs_dir.glob("wave2_custom_p1_*flash_p0_full_g0.jsonl"))) == 1

    # Inspect generated prompt payloads for zero SK UIDs and strict context-window boundaries!
    reqs = {
        rec["key"]: rec["request"]["contents"][0]["parts"][0]["text"]
        for rec in (json.loads(ln) for ln in m2_batch_files[0].read_text(encoding="utf-8").splitlines())
    }
    assert set(reqs.keys()) == m2_uids
    assert not (set(reqs.keys()) & sk_uids)

    # (a) Hanuman Chalisa opening doha 01 must NOT inherit Sundara Kanda as [CONTEXT BEFORE]
    hc_open1_prompt = reqs["sto:hanuman_chalisa:doha_open:01"]
    assert "duṣkaraṃ" not in hc_open1_prompt
    assert "vānaraḥ" not in hc_open1_prompt
    # (b) Hanuman Chalisa caupai 01 SHOULD keep continuous intra-scripture opening dohas as [CONTEXT BEFORE]
    hc_caupai1_prompt = reqs["sto:hanuman_chalisa:caupai:01"]
    assert "buddhihīna tanu jānike" in hc_caupai1_prompt
    # (c) Hanuman Chalisa caupai 01 must NOT inherit Adhyatma Ramayana Bala Kanda as [CONTEXT AFTER]
    assert "pṛthvībharavāraṇāya" not in hc_caupai1_prompt
    # (d) Adhyatma Ayodhya Kanda 2.1.1 must NOT inherit Bala Kanda 1.1.2 as [CONTEXT BEFORE]
    adh_ayodhya1_prompt = reqs["pur:adhyatma_ramayana:02:001:001"]
    assert "bālakāṇḍe" not in adh_ayodhya1_prompt
    assert "ayodhyākāṇḍe dvitīyaḥ" in adh_ayodhya1_prompt
    # (e) Adhyatma Bala Kanda 1.1.2 must NOT inherit Ayodhya Kanda 2.1.1 as [CONTEXT AFTER]
    adh_bala2_prompt = reqs["pur:adhyatma_ramayana:01:001:002"]
    assert "ayodhyākāṇḍe" not in adh_bala2_prompt
    assert "pṛthvībharavāraṇāya" in adh_bala2_prompt




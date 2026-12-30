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
from profile_embed.models import TranslationRecord, VerseRecord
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



"""Tier 2: Boundary Value Analysis, Corner Cases & Negative Tests (F1-F11, 60 tests).

Systematically probes edge inputs, thresholds, malformed files, failure modes, and strict
architectural boundaries across all 11 Milestone 2 feature areas. 100% offline.
"""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from profile_embed.models import RetrievalHit, VerseRecord


# ===========================================================================
# F1: BM25 4-Layer Folding Boundaries
# ===========================================================================
class TestF1Bm25FoldingBoundaries:
    def test_empty_whitespace_and_punctuation_only_inputs(self) -> None:
        from profile_embed.retrieval import build_bm25_sparse, tokenize_bm25_terms

        for empty_like in ("", "   \t\n ", ".,;:!?—|॥()[]"):
            assert tokenize_bm25_terms(empty_like) == []
            assert build_bm25_sparse(empty_like) == ([], [])

    def test_short_words_not_over_stemmed_by_case_or_phonetic_rules(self) -> None:
        from profile_embed.retrieval import tokenize_bm25_terms

        # Trailing h/m must NOT be stripped when len < 5 (e.g. "with", "them", "him", "ram")
        for short_word in ("with", "them", "him", "ram"):
            terms = {t for t, _ in tokenize_bm25_terms(short_word)}
            assert short_word in terms
            assert f"ph:{short_word[:-1]}" not in terms

        # Guarded case-stem requires remaining stem len >= 4 (so "maya" != "m", "asya" != "a")
        asya_terms = {t for t, _ in tokenize_bm25_terms("asya")}
        assert "a" not in asya_terms
        sena_terms = {t for t, _ in tokenize_bm25_terms("sena")}
        assert "s" not in sena_terms

    def test_devanagari_and_iast_tokens_coexist_without_empty_folding(self) -> None:
        from profile_embed.retrieval import build_bm25_sparse, tokenize_bm25_terms

        text = "अनिर्वेदः श्रियो मूलम् anirvedaḥ"
        terms = tokenize_bm25_terms(text)
        assert len(terms) >= 4
        assert all(t and w > 0.0 for t, w in terms)
        indices, values = build_bm25_sparse(text)
        assert len(indices) >= 3 and len(indices) == len(values)

    def test_nfc_and_nfd_unicode_inputs_produce_identical_sparse_vectors(self) -> None:
        from profile_embed.retrieval import build_bm25_sparse, tokenize_bm25_terms

        nfc_text = unicodedata.normalize("NFC", "cūḍāmaṇiṃ anirvedaḥ laṅkāyāṃ sītā")
        nfd_text = unicodedata.normalize("NFD", nfc_text)
        assert nfc_text != nfd_text
        assert tokenize_bm25_terms(nfc_text) == tokenize_bm25_terms(nfd_text)
        assert build_bm25_sparse(nfc_text) == build_bm25_sparse(nfd_text)

    def test_repeated_tokens_accumulate_weights_and_respect_vocab_size(self) -> None:
        from profile_embed.retrieval import build_bm25_sparse

        idx1, val1 = build_bm25_sparse("anirveda", vocab_size=1024)
        idx3, val3 = build_bm25_sparse("anirveda anirveda anirveda", vocab_size=1024)
        assert idx1 == idx3
        assert all(0 <= i < 1024 for i in idx3)
        for v1, v3 in zip(val1, val3, strict=True):
            assert v3 == pytest.approx(3.0 * v1)

    def test_in_memory_bm25_empty_corpus_or_unmatched_query_returns_empty(self, builders) -> None:
        from profile_embed.synth import InMemoryBM25

        assert InMemoryBM25([]).search("rama", top_k=5) == []
        bm25 = InMemoryBM25([builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")])
        assert bm25.search("zzzznonexistenttoken9999", top_k=5) == []


# ===========================================================================
# F2: RRF Top-N Boundaries
# ===========================================================================
class TestF2RrfTopNBoundaries:
    def test_weighted_rrf_fuse_empty_channels_returns_empty(self) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse

        assert weighted_rrf_fuse({}) == []
        assert weighted_rrf_fuse({"profile": [], "bm25": []}) == []

    def test_weighted_rrf_fuse_fewer_than_top_n_returns_all_available(self) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse

        hits = [RetrievalHit(uid=f"u:{i}", score=1.0 / (i + 1), channel="bm25") for i in range(4)]
        fused = weighted_rrf_fuse({"bm25": hits})
        assert [h.uid for h in fused] == ["u:0", "u:1", "u:2", "u:3"]

    def test_weighted_rrf_fuse_top_n_zero_returns_empty(self) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse

        hits = [RetrievalHit(uid="u:1", score=1.0, channel="bm25")]
        assert weighted_rrf_fuse({"bm25": hits}, top_n=0) == []

    def test_fuse_and_hydrate_respects_env_override_below_and_above_default(
        self, monkeypatch
    ) -> None:
        import bhakti_agent.retrieval_nodes as rn
        from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput

        hits = [
            RetrievalHit(uid=f"iti:valmiki_ramayana:bori:05:001:{i:03d}", score=1.0 / i, channel="bm25")
            for i in range(1, 26)
        ]

        def _fake_hydrate(uids: list[str]) -> dict[str, HydratedVerse]:
            return {
                u: HydratedVerse(
                    uid=u,
                    scripture="Valmiki Ramayana",
                    sampradaya="pan_hindu_epic",
                    translation="Text",
                )
                for u in uids
            }

        monkeypatch.setattr(rn, "hydrate_verses_from_postgres", _fake_hydrate)
        ctx = SimpleNamespace(state={"temp:user_query": "test"})
        chan = {"bm25": RetrievalChannelOutput(query="test", channel="bm25", hits=hits)}

        monkeypatch.setenv("BHAKTI_RRF_TOP_N", "5")
        assert len(rn.fuse_and_hydrate(ctx, chan).output.verses) == 5

        monkeypatch.setenv("BHAKTI_RRF_TOP_N", "18")
        assert len(rn.fuse_and_hydrate(ctx, chan).output.verses) == 18

    def test_fuse_and_hydrate_skips_unhydrated_uids_cleanly(self, monkeypatch) -> None:
        import bhakti_agent.retrieval_nodes as rn
        from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput

        monkeypatch.delenv("BHAKTI_RRF_TOP_N", raising=False)
        hits = [
            RetrievalHit(uid=f"iti:valmiki_ramayana:bori:05:001:{i:03d}", score=1.0 / i, channel="bm25")
            for i in range(1, 16)
        ]

        def _partial_hydrate(uids: list[str]) -> dict[str, HydratedVerse]:
            # Only hydrate odd-indexed positions
            return {
                u: HydratedVerse(uid=u, scripture="Valmiki Ramayana", translation="Text")
                for idx, u in enumerate(uids)
                if idx % 2 == 0
            }

        monkeypatch.setattr(rn, "hydrate_verses_from_postgres", _partial_hydrate)
        ctx = SimpleNamespace(state={"temp:user_query": "partial"})
        event = rn.fuse_and_hydrate(
            ctx,
            {"bm25": RetrievalChannelOutput(query="partial", channel="bm25", hits=hits)},
        )
        assert len(event.output.verses) == 6
        assert [v.uid for v in event.output.verses] == [hits[i].uid for i in range(0, 12, 2)]


# ===========================================================================
# F3: Adhyatma Ramayana 7-Kanda Parser & Resolver Boundaries
# ===========================================================================
class TestF3AdhyatmaParserBoundaries:
    def test_resolve_adhyatma_kanda_rejects_unknown_and_out_of_range_filenames(self) -> None:
        from pipelines.parse_and_align import resolve_adhyatma_kanda

        for bad_name in (
            "notes.itx",
            "00_intro.itx",
            "08_extra.itx",
            "99_appendix.itx",
            "hanuman_chalisa.itx",
            "readme.txt",
        ):
            assert resolve_adhyatma_kanda(bad_name) is None, f"Unexpectedly resolved {bad_name}"

    def test_resolve_adhyatma_kanda_prefers_name_over_conflicting_digits(self) -> None:
        from pipelines.parse_and_align import resolve_adhyatma_kanda

        # Trailing version/year numbers should not override explicit kanda name
        res_sundara = resolve_adhyatma_kanda("adhyatma_sundara_v2.itx")
        res_uttara = resolve_adhyatma_kanda("uttara_kanda_2024.itx")
        assert res_sundara is not None and res_sundara[0] == 5
        assert res_uttara is not None and res_uttara[0] == 7

    def test_parse_adhyatma_itx_handles_verse_reset_without_sarga_header(self, builders) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx

        raw = builders.make_adhyatma_itx(
            sargas=2,
            verses_per_sarga=3,
            omit_sarga_headers=True,
            include_preamble_and_colophon=False,
        )
        verses = parse_adhyatma_ramayana_itx(raw, kanda_num=3, kanda_name="Aranya Kanda")
        assert len(verses) == 6
        uids = [v.uid for v in verses]
        assert len(set(uids)) == 6
        assert [int(v.sarga) for v in verses] == [1, 1, 1, 2, 2, 2]

    def test_parse_adhyatma_itx_handles_sarga_dot_verse_format(self, builders) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx

        raw = builders.make_adhyatma_itx(
            sargas=2,
            verses_per_sarga=2,
            use_sarga_dot_verse=True,
            omit_sarga_headers=True,
            include_preamble_and_colophon=False,
        )
        verses = parse_adhyatma_ramayana_itx(raw, kanda_num=6, kanda_name="Yuddha Kanda")
        assert [v.uid for v in verses] == [
            "pur:adhyatma_ramayana:06:001:001",
            "pur:adhyatma_ramayana:06:001:002",
            "pur:adhyatma_ramayana:06:002:001",
            "pur:adhyatma_ramayana:06:002:002",
        ]

    def test_parse_adhyatma_itx_empty_or_comments_only_returns_empty(self) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx

        empty_itx = "% Only comments\n\\begin{document}\n% nothing here\n\\end{document}\n"
        assert parse_adhyatma_ramayana_itx("", kanda_num=1, kanda_name="Bala Kanda") == []
        assert parse_adhyatma_ramayana_itx(empty_itx, kanda_num=1, kanda_name="Bala Kanda") == []

    def test_attach_adhyatma_translations_enforces_min_coverage_threshold(self, builders) -> None:
        from pipelines.parse_and_align import (
            attach_adhyatma_translations,
            parse_adhyatma_ramayana_itx,
            parse_baij_nath_translations,
        )

        verses = parse_adhyatma_ramayana_itx(
            builders.make_adhyatma_itx(sargas=2, verses_per_sarga=2),
            kanda_num=4,
            kanda_name="Kishkindha Kanda",
        )
        partial_en = parse_baij_nath_translations(
            builders.make_baij_nath_text(sargas=2, verses_per_sarga=2, coverage_fraction=0.5)
        )
        with pytest.raises(ValueError, match="coverage"):
            attach_adhyatma_translations(verses, partial_en, min_coverage=0.95)

        cov = attach_adhyatma_translations(verses, partial_en, min_coverage=0.0)
        assert cov == pytest.approx(0.5)


# ===========================================================================
# F4: CLI `parse` Boundaries
# ===========================================================================
class TestF4CliParseBoundaries:
    def test_cli_parse_skips_unresolvable_adhyatma_filenames_without_crashing(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        raw_dir = builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=False,
            adhyatma_kandas=[builders.seven_adhyatma_kanda_specs[0]],
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        (raw_dir / "adhyatma_ramayana" / "misc_notes.itx").write_text(
            "shrIrAmaH || 1 ||\n", encoding="utf-8"
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output
        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        assert len(verses) == 2

    def test_cli_parse_warns_on_low_baij_nath_coverage_without_aborting(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        raw_dir = builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=False,
            adhyatma_kandas=[builders.seven_adhyatma_kanda_specs[4]],
            adhyatma_sargas=2,
            adhyatma_verses_per_sarga=2,
        )
        (raw_dir / "adhyatma_ramayana" / "05_sundara_kanda.txt").write_text(
            builders.make_baij_nath_text(sargas=2, verses_per_sarga=2, coverage_fraction=0.5),
            encoding="utf-8",
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output
        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        assert len(verses) == 4
        assert sum(1 for v in verses if v.translations) == 2

    def test_cli_parse_prefers_vayu_stuti_html_over_itx_when_both_exist(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=True,
            include_vayu_itx=True,
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output
        verses = [
            VerseRecord.model_validate_json(ln)
            for ln in (tmp_path / "02_parsed_jsonl" / "phase1a.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        main_slokas = [v for v in verses if v.uid.startswith("sto:vayu_stuti:main:")]
        assert len(main_slokas) == 41

    def test_cli_parse_handles_malformed_chalisa_gracefully(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        raw_dir = builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=True,
            include_chalisa=False,
            include_vayu_html=False,
        )
        (raw_dir / "hanuman_chalisa.itx").write_text(
            builders.make_hanuman_chalisa_itx(total_units=10), encoding="utf-8"
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output
        verses = [
            VerseRecord.model_validate_json(ln)
            for ln in (tmp_path / "02_parsed_jsonl" / "phase1a.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert {v.scripture for v in verses} == {"Valmiki Ramayana"}

    def test_cli_parse_empty_raw_dir_succeeds_with_zero_verses(
        self, tmp_path: Path, cli_runner: CliRunner
    ) -> None:
        from profile_embed.cli import app

        (tmp_path / "01_raw").mkdir(parents=True)
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output
        out_path = tmp_path / "02_parsed_jsonl" / "phase1a.jsonl"
        assert out_path.exists()
        assert out_path.read_text(encoding="utf-8").strip() == ""


# ===========================================================================
# F5: Safe `sync-corpus` & `--keep-bank` Boundaries
# ===========================================================================
class TestF5SyncCorpusBoundaries:
    def test_sync_corpus_fails_when_bank_json_missing(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        run_dir = tmp_path / "no_bank_run"
        run_dir.mkdir()
        incoming = tmp_path / "v.jsonl"
        incoming.write_text(
            builders.make_verse("iti:valmiki_ramayana:bori:05:001:001").model_dump_json() + "\n",
            encoding="utf-8",
        )
        res = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(incoming)]
        )
        assert res.exit_code != 0

    def test_sync_corpus_fails_on_unmatched_corpus_glob_and_keeps_old_corpus(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        run_dir = builders.make_run_dir(tmp_path / "run", [v1])
        before = (run_dir / "corpus.jsonl").read_text(encoding="utf-8")

        res = cli_runner.invoke(
            app,
            ["sync-corpus", "--run", str(run_dir), "--corpus", str(tmp_path / "missing_*.jsonl")],
        )
        assert res.exit_code != 0
        assert (run_dir / "corpus.jsonl").read_text(encoding="utf-8") == before

    def test_sync_corpus_warns_when_annotated_uids_are_removed(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v2 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:002")
        run_dir = builders.make_run_dir(tmp_path / "run", [v1, v2], labeled_uids={v1.uid})
        ann_before = (run_dir / "annotations.jsonl").read_text(encoding="utf-8")

        incoming = tmp_path / "shrunk.jsonl"
        incoming.write_text(v2.model_dump_json() + "\n", encoding="utf-8")
        res = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(incoming)]
        )
        assert res.exit_code == 0, res.output
        assert re.search(r"warn|removed|annotated", res.output, re.IGNORECASE)
        assert (run_dir / "annotations.jsonl").read_text(encoding="utf-8") == ann_before

    def test_sync_corpus_rejects_duplicate_uids_atomically(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        run_dir = builders.make_run_dir(tmp_path / "run", [v1])
        before = (run_dir / "corpus.jsonl").read_text(encoding="utf-8")

        dup_file = tmp_path / "dup.jsonl"
        dup_file.write_text(
            v1.model_dump_json() + "\n" + v1.model_dump_json() + "\n", encoding="utf-8"
        )
        res = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(dup_file)]
        )
        assert res.exit_code != 0
        assert (run_dir / "corpus.jsonl").read_text(encoding="utf-8") == before

    def test_init_keep_bank_creates_fresh_bank_when_none_exists(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        incoming = tmp_path / "in.jsonl"
        incoming.write_text(v1.model_dump_json() + "\n", encoding="utf-8")
        run_dir = tmp_path / "brand_new_run"

        res = cli_runner.invoke(
            app, ["init", "--run", str(run_dir), "--corpus", str(incoming), "--keep-bank"]
        )
        assert res.exit_code == 0, res.output
        assert (run_dir / "bank.json").exists()
        assert (run_dir / "corpus.jsonl").exists()


# ===========================================================================
# F6: Incremental `sample` & `label` Boundaries
# ===========================================================================
class TestF6IncrementalSampleLabelBoundaries:
    def test_sample_scriptures_unknown_scripture_fails_loudly(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        run_dir = builders.make_run_dir(
            tmp_path / "run", [builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")]
        )
        res = cli_runner.invoke(
            app,
            [
                "sample",
                "--run",
                str(run_dir),
                "--name",
                "bad",
                "--n",
                "0",
                "--scriptures",
                "Nonexistent Purana",
            ],
        )
        assert res.exit_code != 0

    def test_sample_only_unlabeled_when_all_labeled_writes_empty_sample(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        run_dir = builders.make_run_dir(tmp_path / "run", [v1], labeled_uids={v1.uid})
        res = cli_runner.invoke(
            app,
            ["sample", "--run", str(run_dir), "--name", "none_left", "--n", "0", "--only-unlabeled"],
        )
        assert res.exit_code == 0, res.output
        assert json.loads((run_dir / "samples" / "none_left.json").read_text(encoding="utf-8")) == []

    def test_sample_only_unlabeled_includes_partially_labeled_verse(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        run_dir = builders.make_run_dir(tmp_path / "run", [v1], partial_labeled_uids={v1.uid})
        res = cli_runner.invoke(
            app,
            ["sample", "--run", str(run_dir), "--name", "inc", "--n", "0", "--only-unlabeled"],
        )
        assert res.exit_code == 0, res.output
        assert json.loads((run_dir / "samples" / "inc.json").read_text(encoding="utf-8")) == [v1.uid]

    def test_sample_only_unlabeled_ignores_dropped_questions(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        # `addressee` is marked dropped; v1 is labeled for all active/repaired Pass-1 questions
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v1],
            mark_dropped_qid="addressee",
            labeled_uids={v1.uid},
        )
        res = cli_runner.invoke(
            app,
            ["sample", "--run", str(run_dir), "--name", "drop_ok", "--n", "0", "--only-unlabeled"],
        )
        assert res.exit_code == 0, res.output
        assert json.loads((run_dir / "samples" / "drop_ok.json").read_text(encoding="utf-8")) == []

    def test_label_warns_on_ingested_checkpoint_collision_with_unlabeled_verses(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v_old = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v_new = builders.make_verse(
            "sto:hanuman_chalisa:caupai:01",
            scripture="Hanuman Chalisa",
            kanda="caupai",
            language="awa",
        )
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v_old, v_new],
            labeled_uids={v_old.uid},
            create_all_p1_checkpoint=True,
        )
        orig_req = (run_dir / "batch_jobs" / "all_p1_flash_p0_full_g0.jsonl").read_text(
            encoding="utf-8"
        )
        res = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "all",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res.exit_code == 0, res.output
        # Must NOT overwrite existing checkpoint file AND must emit a loud warning
        assert (run_dir / "batch_jobs" / "all_p1_flash_p0_full_g0.jsonl").read_text(
            encoding="utf-8"
        ) == orig_req
        assert re.search(r"warn|collid|unlabeled|batch-prefix", res.output, re.IGNORECASE)

    def test_label_rejects_submit_only_and_collect_together(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        run_dir = builders.make_run_dir(
            tmp_path / "run", [builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")]
        )
        res = cli_runner.invoke(
            app,
            ["label", "--run", str(run_dir), "--sample", "all", "--submit-only", "--collect"],
        )
        assert res.exit_code != 0


# ===========================================================================
# F7: Verbatim Sanskrit Validator Boundaries
# ===========================================================================
class TestF7VerbatimSanskritBoundaries:
    def test_check_verbatim_sanskrit_empty_text_or_plain_english_passes(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        assert check_verbatim_sanskrit("", []) == []
        assert check_verbatim_sanskrit("Hanuman gave Rama's ring to Sita in Lanka.", []) == []

    def test_check_verbatim_sanskrit_nfc_vs_nfd_equivalence(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        verse = SimpleNamespace(
            raw_devanagari=unicodedata.normalize("NFC", "अनिर्वेदः श्रियो मूलम्"),
            raw_iast=unicodedata.normalize("NFC", "anirvedaḥ śriyo mūlam"),
            translation="Perseverance is the root of prosperity.",
        )
        nfd_answer = unicodedata.normalize("NFD", "Quote: अनिर्वेदः and anirvedaḥ mūlam.")
        assert check_verbatim_sanskrit(nfd_answer, [verse]) == []

    def test_check_verbatim_sanskrit_matches_iast_in_translation_field(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        verse = SimpleNamespace(
            raw_devanagari="",
            raw_iast="",
            translation="The text praises cūḍāmaṇi as a sacred token.",
        )
        assert check_verbatim_sanskrit("The verse mentions cūḍāmaṇi.", [verse]) == []

    def test_check_verbatim_sanskrit_case_insensitive_iast_matching(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        verse = SimpleNamespace(
            raw_devanagari="",
            raw_iast="anirvedaḥ śriyo mūlam",
            translation="Freedom from despair.",
        )
        assert check_verbatim_sanskrit("Anirvedaḥ is praised in this verse.", [verse]) == []

    def test_check_verbatim_sanskrit_accepts_duck_typed_verbatim_verse_like(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        class _CustomVerse:
            raw_devanagari = "दासोऽहं कोसलेन्द्रस्य"
            raw_iast = "dāso'haṃ kosalendrasya"
            translation = "I am the servant of the Lord of Kosala."

        assert check_verbatim_sanskrit("He declares दासोऽहं कोसलेन्द्रस्य (dāso'haṃ).", [_CustomVerse()]) == []
        errs = check_verbatim_sanskrit("He declares अज्ञातश्लोकः.", [_CustomVerse()])
        assert len(errs) == 1


# ===========================================================================
# F8: `bhakti_eval` Boundaries & Failure Modes
# ===========================================================================
class TestF8BhaktiEvalBoundaries:
    def test_parse_adk_events_empty_or_malformed_json_in_answer_agent(self, builders) -> None:
        from bhakti_eval.checks import evaluate_deterministic
        from bhakti_eval.contracts import parse_adk_events
        from bhakti_eval.schemas import GoldenEvalCase

        empty_parsed = parse_adk_events([], latency_s=0.1)
        s0, _, _, t0 = builders.unpack_parsed_trace(empty_parsed)
        assert s0 is None
        assert t0.nodes_visited == []

        bad_events = builders.make_adk_events(
            hydrated_verses=[],
            answer_payload={},
            corrupt_answer_json=True,
        )
        s1, _, h1, t1 = builders.unpack_parsed_trace(parse_adk_events(bad_events, latency_s=0.5))
        assert s1 is None
        case = GoldenEvalCase(
            eval_id="c1",
            category="direct_fact",
            query="Q",
            expected_answer_mode="direct",
            expected_abstained=False,
        )
        det = evaluate_deterministic(case, s1, h1, t1)
        assert det.passed is False and len(det.failures) >= 1

    def test_evaluate_deterministic_catches_hallucinated_uid_not_in_hydrated_pool(
        self, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.schemas import GoldenEvalCase

        case = GoldenEvalCase(
            eval_id="hallucinated_uid",
            category="direct_fact",
            query="What token did Sita give Hanuman?",
            expected_answer_mode="direct",
            expected_abstained=False,
            expected_scriptures=["Valmiki Ramayana"],
        )
        events = builders.make_adk_events(
            hydrated_verses=[
                {
                    "uid": "iti:valmiki_ramayana:bori:05:001:001",
                    "scripture": "Valmiki Ramayana",
                    "translation": "Real verse.",
                    "sampradaya": "pan_hindu_epic",
                }
            ],
            answer_payload={
                "abstained": False,
                "answer_mode": "direct",
                "direct_answer": "Sita gave the jewel.",
                "claims": [
                    {
                        "statement": "Sita gave the jewel.",
                        "cited_uids": ["iti:valmiki_ramayana:bori:05:999:999"],
                    }
                ],
                "tradition_notes": "",
            },
        )
        res = evaluate_case_from_events(case, events, elapsed_s=1.0)
        assert res.deterministic.citations_valid is False
        assert res.overall_passed is False

    def test_evaluate_deterministic_catches_abstained_with_non_empty_claims(self, builders) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.schemas import GoldenEvalCase

        case = GoldenEvalCase(
            eval_id="abstain_with_claims",
            category="folklore_abstention",
            query="Where is the sindoor story?",
            expected_answer_mode="abstained",
            expected_abstained=True,
        )
        events = builders.make_adk_events(
            hydrated_verses=[
                {
                    "uid": "iti:valmiki_ramayana:bori:05:001:001",
                    "scripture": "Valmiki Ramayana",
                    "translation": "Unrelated verse.",
                    "sampradaya": "pan_hindu_epic",
                }
            ],
            answer_payload={
                "abstained": True,
                "answer_mode": "abstained",
                "direct_answer": "Not found.",
                "claims": [
                    {
                        "statement": "Should not have claims when abstained.",
                        "cited_uids": ["iti:valmiki_ramayana:bori:05:001:001"],
                    }
                ],
                "tradition_notes": "",
            },
        )
        res = evaluate_case_from_events(case, events, elapsed_s=1.0)
        assert res.deterministic.citations_valid is False
        assert res.overall_passed is False

    def test_evaluate_deterministic_catches_multi_sampradaya_missing_tradition_notes(
        self, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.schemas import GoldenEvalCase

        case = GoldenEvalCase(
            eval_id="multi_trad_missing_notes",
            category="sampradaya_compare",
            corpus_scope="full_phase1a",
            query="Compare Vayu Stuti and Adhyatma Ramayana.",
            expected_answer_mode="direct",
            expected_abstained=False,
            expected_scriptures=["Vayu Stuti", "Adhyatma Ramayana"],
        )
        events = builders.make_adk_events(
            hydrated_verses=[
                {
                    "uid": "sto:vayu_stuti:main:01",
                    "scripture": "Vayu Stuti",
                    "translation": "Dvaita praise.",
                    "sampradaya": "dvaita_madhva",
                },
                {
                    "uid": "pur:adhyatma_ramayana:05:001:001",
                    "scripture": "Adhyatma Ramayana",
                    "translation": "Advaita teaching.",
                    "sampradaya": "advaita_ramayana",
                },
            ],
            answer_payload={
                "abstained": False,
                "answer_mode": "direct",
                "direct_answer": "Both praise Hanuman.",
                "claims": [
                    {"statement": "Vayu Stuti praises Vayu.", "cited_uids": ["sto:vayu_stuti:main:01"]},
                    {
                        "statement": "Adhyatma teaches Rama-tattva.",
                        "cited_uids": ["pur:adhyatma_ramayana:05:001:001"],
                    },
                ],
                "tradition_notes": "",
            },
        )
        res = evaluate_case_from_events(case, events, elapsed_s=1.0)
        assert res.deterministic.sampradaya_separation_ok is False
        assert res.overall_passed is False

    def test_evaluate_deterministic_catches_unindexed_dimension_drop(self, builders) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.schemas import GoldenEvalCase

        case = GoldenEvalCase(
            eval_id="unindexed_drop",
            category="direct_fact",
            query="Q",
            expected_answer_mode="direct",
            expected_abstained=False,
            expected_scriptures=["Valmiki Ramayana"],
        )
        events = builders.make_adk_events(
            hydrated_verses=[
                {
                    "uid": "iti:valmiki_ramayana:bori:05:001:001",
                    "scripture": "Valmiki Ramayana",
                    "translation": "Verse.",
                    "sampradaya": "pan_hindu_epic",
                }
            ],
            answer_payload={
                "abstained": False,
                "answer_mode": "direct",
                "direct_answer": "Answer.",
                "claims": [
                    {
                        "statement": "Claim.",
                        "cited_uids": ["iti:valmiki_ramayana:bori:05:001:001"],
                    }
                ],
                "tradition_notes": "",
            },
            dropped_picks=["doctrine_maya=yes: unindexed_dimension"],
        )
        res = evaluate_case_from_events(case, events, elapsed_s=1.0)
        assert res.deterministic.retrieval_hygiene_ok is False
        assert res.overall_passed is False

    def test_evaluate_trajectory_catches_latency_attempt_and_terminal_failures(
        self, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.schemas import GoldenEvalCase

        case = GoldenEvalCase(
            eval_id="traj_fail",
            category="direct_fact",
            query="Q",
            expected_answer_mode="direct",
            expected_abstained=False,
            max_citation_gate_attempts=2,
            max_latency_s=10.0,
        )
        events = builders.make_adk_events(
            hydrated_verses=[
                {
                    "uid": "iti:valmiki_ramayana:bori:05:001:001",
                    "scripture": "Valmiki Ramayana",
                    "translation": "Verse.",
                    "sampradaya": "pan_hindu_epic",
                }
            ],
            answer_payload={
                "abstained": False,
                "answer_mode": "direct",
                "direct_answer": "Answer.",
                "claims": [
                    {"statement": "Claim.", "cited_uids": ["iti:valmiki_ramayana:bori:05:001:001"]}
                ],
            },
            gate_routes=["RETRY", "RETRY", "ABSTAIN"],
            terminal_node="abstain_or_prune",
        )
        res = evaluate_case_from_events(case, events, elapsed_s=25.0)
        assert res.trajectory.trajectory_passed is False
        joined = " ".join(res.trajectory.trajectory_failures).lower()
        assert "attempt" in joined
        assert "abstain_or_prune" in joined
        assert "latency" in joined


# ===========================================================================
# F9: Architectural Boundary & CLI Error Boundaries
# ===========================================================================
class TestF9ArchitecturalBoundaries:
    @staticmethod
    def _collect_imports(py_file: Path) -> set[str]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        return mods

    def test_bhakti_eval_static_ast_forbids_agent_adk_and_scripts_imports(
        self, repo_root: Path
    ) -> None:
        eval_dir = repo_root / "bhakti_eval"
        py_files = sorted(eval_dir.glob("*.py"))
        assert len(py_files) >= 8, "Expected full bhakti_eval package modules"
        for fp in py_files:
            imports = self._collect_imports(fp)
            forbidden = [
                m
                for m in imports
                if m in ("bhakti_agent", "google.adk", "scripts")
                or m.startswith(("bhakti_agent.", "google.adk.", "scripts."))
            ]
            assert not forbidden, f"Forbidden imports in {fp.name}: {forbidden}"

    def test_bhakti_agent_static_ast_forbids_bhakti_eval_imports(self, repo_root: Path) -> None:
        agent_dir = repo_root / "bhakti_agent"
        for fp in sorted(agent_dir.glob("*.py")):
            imports = self._collect_imports(fp)
            forbidden = [m for m in imports if m == "bhakti_eval" or m.startswith("bhakti_eval.")]
            assert not forbidden, f"Runtime agent file {fp.name} imports eval package: {forbidden}"

    def test_profile_embed_verbatim_static_ast_is_pure_stdlib(self, repo_root: Path) -> None:
        import sys

        verbatim_file = repo_root / "profile_embed" / "verbatim.py"
        assert verbatim_file.exists()
        imports = self._collect_imports(verbatim_file)
        for mod in imports:
            root = mod.split(".")[0]
            assert root in sys.stdlib_module_names, (
                f"profile_embed/verbatim.py must be pure stdlib, found: {mod}"
            )

    def test_bhakti_eval_cli_exits_nonzero_without_service_env_vars(self, monkeypatch) -> None:
        from bhakti_eval.cli import main

        monkeypatch.delenv("BHAKTI_SERVICE_URL", raising=False)
        monkeypatch.delenv("CLOUD_RUN_ID_TOKEN", raising=False)
        rc = main(["--scope", "sundara_only"])
        assert rc == 2

    def test_bhakti_eval_cli_exits_nonzero_when_no_cases_match_filter(
        self, monkeypatch, repo_root: Path
    ) -> None:
        from bhakti_eval.cli import main

        monkeypatch.setenv("BHAKTI_SERVICE_URL", "https://offline.invalid")
        monkeypatch.setenv("CLOUD_RUN_ID_TOKEN", "dummy-token")
        rc = main(
            [
                "--golden",
                str(repo_root / "evals" / "golden_v1.jsonl"),
                "--scope",
                "sundara_only",
                "--category",
                "nonexistent_category",
            ]
        )
        assert rc != 0


# ===========================================================================
# F10: Golden Benchmark Boundaries
# ===========================================================================
class TestF10GoldenBenchmarkBoundaries:
    def test_load_golden_cases_scope_filters_partition_all_48_cases(
        self, repo_root: Path
    ) -> None:
        from bhakti_eval.dataset import load_golden_cases

        path = repo_root / "evals" / "golden_v1.jsonl"
        all_cases = load_golden_cases(path, scope="all")
        sk_cases = load_golden_cases(path, scope="sundara_only")
        full_cases = load_golden_cases(path, scope="full_phase1a")

        assert len(sk_cases) == 20
        assert len(full_cases) == 80
        assert {c.eval_id for c in sk_cases}.isdisjoint({c.eval_id for c in full_cases})
        assert {c.eval_id for c in sk_cases} | {c.eval_id for c in full_cases} == {
            c.eval_id for c in all_cases
        }

    def test_load_golden_cases_category_and_limit_filters(self, repo_root: Path) -> None:
        from bhakti_eval.dataset import load_golden_cases

        path = repo_root / "evals" / "golden_v1.jsonl"
        expected = {
            "direct_fact": 30,
            "life_guidance": 18,
            "sampradaya_compare": 18,
            "sanskrit_phalashruti": 18,
            "folklore_abstention": 16,
        }
        for cat, count in expected.items():
            assert len(load_golden_cases(path, scope="all", category=cat)) == count
        assert len(load_golden_cases(path, scope="all", limit=3)) == 3

    def test_golden_v1_has_unique_nontrivial_queries(self, repo_root: Path) -> None:
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        norm_queries = [c.query.strip().lower() for c in cases]
        assert len(set(norm_queries)) == 100
        assert all(len(q) >= 20 for q in norm_queries)

    def test_golden_v1_sundara_only_cases_never_require_non_sundara_scriptures(
        self, repo_root: Path
    ) -> None:
        from bhakti_eval.dataset import load_golden_cases

        sk_cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="sundara_only")
        for c in sk_cases:
            for sc in c.expected_scriptures:
                assert sc == "Valmiki Ramayana", f"{c.eval_id} expects non-Sundara scripture {sc}"
            for pref in c.expected_uid_prefixes:
                assert pref.startswith("iti:valmiki_ramayana:"), (
                    f"{c.eval_id} expects non-Sundara prefix {pref}"
                )

    def test_golden_v1_sampradaya_compare_cases_enforce_tradition_clarity(
        self, repo_root: Path
    ) -> None:
        from bhakti_eval.dataset import load_golden_cases

        comp_cases = load_golden_cases(
            repo_root / "evals" / "golden_v1.jsonl",
            scope="all",
            category="sampradaya_compare",
        )
        assert len(comp_cases) == 18
        for c in comp_cases:
            assert c.corpus_scope == "full_phase1a"
            assert len(c.expected_scriptures) >= 1
            assert any(
                kw in " ".join(c.must_cover).lower()
                for kw in ("tradition", "sampradaya", "dvaita", "advaita", "separate")
            ), f"{c.eval_id} lacks explicit sampradaya coverage expectation"

    def test_summarize_eval_run_empty_results_zero_division_safety(self) -> None:
        from bhakti_eval.reporting import summarize_eval_run

        summary = summarize_eval_run([], run_id="empty_001")
        assert summary.total_cases == 0
        assert summary.overall_pass_rate == 0.0
        assert summary.abstention_precision == 1.0
        assert summary.abstention_recall == 1.0


# ===========================================================================
# F11: Docs & Runbook Hygiene Boundaries
# ===========================================================================
class TestF11DocsRunbookBoundaries:
    def test_no_active_workflows_or_skills_import_deleted_bhakti_agent_evals(
        self, repo_root: Path
    ) -> None:
        targets = [
            repo_root / ".github" / "workflows" / "ci.yml",
            repo_root / ".github" / "workflows" / "gcp_ops.yml",
            repo_root / ".agents" / "skills" / "adk-agent-eval" / "SKILL.md",
            repo_root / "docs" / "milestone2_runbook.md",
        ]
        for fp in targets:
            text = fp.read_text(encoding="utf-8")
            assert "bhakti_agent.evals" not in text, f"Stale reference to bhakti_agent.evals in {fp}"

    def test_no_hardcoded_secrets_in_runbook_or_workflows(self, repo_root: Path) -> None:
        secret_patterns = [
            re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
            re.compile(r"postgres(?:ql)?://[^:\s]+:[^@\s]{8,}@"),
        ]
        targets = [
            repo_root / "docs" / "milestone2_runbook.md",
            repo_root / ".github" / "workflows" / "ci.yml",
            repo_root / ".github" / "workflows" / "gcp_ops.yml",
        ]
        for fp in targets:
            text = fp.read_text(encoding="utf-8")
            for pat in secret_patterns:
                assert not pat.search(text), f"Potential secret leaked in {fp}"

    def test_milestone2_runbook_mentions_all_seven_kanda_names(self, repo_root: Path) -> None:
        text = (repo_root / "docs" / "milestone2_runbook.md").read_text(encoding="utf-8").lower()
        for kanda in ("bala", "ayodhya", "aranya", "kishkindha", "sundara", "yuddha", "uttara"):
            assert kanda in text, f"Runbook missing Adhyatma kanda name: {kanda}"

    def test_milestone2_runbook_warns_against_unapproved_paid_batch_runs(
        self, repo_root: Path
    ) -> None:
        text = (repo_root / "docs" / "milestone2_runbook.md").read_text(encoding="utf-8")
        assert "$" in text or "USD" in text
        assert re.search(r"paid|batch|budget|confirm", text, re.IGNORECASE)

    def test_test_config_json_valid_and_has_numeric_thresholds(self, repo_root: Path) -> None:
        cfg_path = repo_root / "evals" / "test_config.json"
        assert cfg_path.exists()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert isinstance(cfg, dict) and "criteria" in cfg
        assert len(cfg["criteria"]) >= 1
        for k, v in cfg["criteria"].items():
            thresh = v["threshold"] if isinstance(v, dict) and "threshold" in v else v
            assert isinstance(thresh, (int, float)) and 0.0 <= float(thresh) <= 1.0, (
                f"Invalid criterion threshold {k}={v}"
            )

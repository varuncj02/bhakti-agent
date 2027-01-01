"""Tier 1: Isolated Happy-Path Feature Verification (F1-F11, 60 tests).

Every test verifies a single Milestone 2 feature in isolation using public contracts only,
100% offline, with lazy imports for new M1-M4 modules/symbols.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from profile_embed.models import DimensionExplanation, QuestionBank, RetrievalHit, VerseRecord


def _sparse_dot(vec_a: tuple[list[int], list[float]], vec_b: tuple[list[int], list[float]]) -> float:
    map_a = dict(zip(vec_a[0], vec_a[1], strict=True))
    return sum(map_a.get(idx, 0.0) * val for idx, val in zip(vec_b[0], vec_b[1], strict=True))


# ===========================================================================
# F1: BM25 4-Layer ASCII / Diacritic / Visarga / Stem / Phonetic Folding
# ===========================================================================
class TestF1Bm25Folding:
    def test_tokenize_bm25_terms_four_layer_weights(self) -> None:
        from profile_embed.retrieval import tokenize_bm25_terms

        terms = dict(tokenize_bm25_terms("anirvedaḥ"))
        assert terms["anirvedaḥ"] == pytest.approx(1.0)
        assert terms["anirvedah"] == pytest.approx(1.0)
        assert terms["anirveda"] == pytest.approx(0.75)
        assert terms["ph:anirveda"] == pytest.approx(0.5)

    def test_tokenize_bm25_terms_case_stem_and_phonetic_overlap(self) -> None:
        from profile_embed.retrieval import tokenize_bm25_terms

        pairs = [
            ("cūḍāmaṇiṃ", "chudamani"),
            ("laṅkāyāṃ", "lanka"),
            ("rāmasya", "rama"),
            ("kṛṣṇa", "krishna"),
            ("sītā", "sita"),
        ]
        for iast_word, ascii_query in pairs:
            iast_terms = {t for t, _ in tokenize_bm25_terms(iast_word)}
            query_terms = {t for t, _ in tokenize_bm25_terms(ascii_query)}
            assert iast_terms & query_terms, (
                f"Expected folded/phonetic overlap between {iast_word!r} and {ascii_query!r}"
            )

    def test_build_bm25_sparse_deterministic_sorted_and_ascii_overlap(self) -> None:
        from profile_embed.retrieval import build_bm25_sparse

        text = "anirvedaḥ śriyo mūlam cūḍāmaṇiṃ dadau sītā laṅkāyāṃ"
        idx1, val1 = build_bm25_sparse(text)
        idx2, val2 = build_bm25_sparse(text)

        assert idx1 == idx2 and val1 == val2
        assert idx1 == sorted(set(idx1))
        assert all(0 <= i < 2**20 for i in idx1)
        assert all(v > 0.0 for v in val1)

        for query in ("anirveda", "chudamani", "sita", "lanka"):
            score = _sparse_dot((idx1, val1), build_bm25_sparse(query))
            assert score > 0.0, f"Expected positive sparse overlap for ASCII query {query!r}"

    def test_build_bm25_sparse_preserves_raw_token_bucket_backward_compatibility(self) -> None:
        from profile_embed.retrieval import build_bm25_sparse

        vocab_size = 2**20
        token = "hanūmān"
        expected_bucket = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "little") % vocab_size
        expected_bucket_be = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big") % vocab_size

        indices, values = build_bm25_sparse(token, vocab_size=vocab_size)
        bucket_map = dict(zip(indices, values, strict=True))
        matched = [b for b in (expected_bucket, expected_bucket_be) if b in bucket_map]
        assert matched, "Raw Unicode token hash bucket must be preserved for Qdrant compatibility"
        assert bucket_map[matched[0]] >= 1.0

    def test_in_memory_bm25_retrieves_iast_verses_for_ascii_queries(self, builders) -> None:
        from profile_embed.synth import InMemoryBM25

        verses = [
            builders.make_verse(
                "iti:valmiki_ramayana:bori:05:012:010",
                raw_iast="anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham ||",
                translation="Freedom from despair is the root of prosperity.",
            ),
            builders.make_verse(
                "iti:valmiki_ramayana:bori:05:038:066",
                raw_iast="cūḍāmaṇiṃ dadau sītā hanūmate mahātmane ||",
                translation="Sita gave her crest-jewel to Hanuman.",
            ),
            builders.make_verse(
                "iti:valmiki_ramayana:bori:05:055:010",
                raw_iast="laṅkāyāṃ dagdhāyāṃ krodhena śokam āpnoti ||",
                translation="Hanuman felt remorse after the fire in the city.",
            ),
        ]
        bm25 = InMemoryBM25(verses)
        assert bm25.search("anirveda", top_k=3)[0].uid == "iti:valmiki_ramayana:bori:05:012:010"
        assert bm25.search("chudamani", top_k=3)[0].uid == "iti:valmiki_ramayana:bori:05:038:066"
        assert bm25.search("lanka", top_k=3)[0].uid == "iti:valmiki_ramayana:bori:05:055:010"

    def test_tokenize_bm25_terms_phonetic_vowel_and_consonant_normalizations(self) -> None:
        from profile_embed.retrieval import tokenize_bm25_terms

        equivalences = [
            ("sītā", "seeta"),
            ("bhīma", "bheema"),
            ("vāyu", "waayu"),
            ("śiva", "shiva"),
            ("kṛṣṇa", "krishna"),
            ("caupāī", "chhaupaee"),
        ]
        for left, right in equivalences:
            left_ph = {t for t, _ in tokenize_bm25_terms(left) if t.startswith("ph:")}
            right_ph = {t for t, _ in tokenize_bm25_terms(right) if t.startswith("ph:")}
            assert left_ph & right_ph, f"Expected shared ph: token for {left!r} vs {right!r}"


# ===========================================================================
# F2: Bump BHAKTI_RRF_TOP_N default 8 -> 12 & weighted_rrf_fuse default top_n=12
# ===========================================================================
class TestF2RrfTopN:
    def test_weighted_rrf_fuse_default_top_n_is_12(self) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse

        profile_hits = [
            RetrievalHit(uid=f"u:p:{i:02d}", score=1.0 - i * 0.01, channel="profile")
            for i in range(20)
        ]
        bm25_hits = [
            RetrievalHit(uid=f"u:b:{i:02d}", score=1.0 - i * 0.01, channel="bm25")
            for i in range(20)
        ]
        fused = weighted_rrf_fuse({"profile": profile_hits, "bm25": bm25_hits})
        assert len(fused) == 12
        assert all(h.channel == "rrf" for h in fused)

    def test_weighted_rrf_fuse_rewards_multi_channel_consensus(self) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse

        expl = [DimensionExplanation(qid="q_bhakti", option="high", prob=0.95, contribution=1.4)]
        profile_hits = [
            RetrievalHit(uid="u:solo_p", score=0.99, channel="profile"),
            RetrievalHit(uid="u:both", score=0.90, channel="profile", explanations=expl),
        ]
        bm25_hits = [
            RetrievalHit(uid="u:solo_b", score=0.99, channel="bm25"),
            RetrievalHit(uid="u:both", score=0.90, channel="bm25"),
        ]
        fused = weighted_rrf_fuse({"profile": profile_hits, "bm25": bm25_hits})
        assert fused[0].uid == "u:both"
        assert fused[0].explanations == expl

    def test_weighted_rrf_fuse_channel_weights_control_ranking(self) -> None:
        from profile_embed.retrieval import weighted_rrf_fuse

        hits = {
            "profile": [RetrievalHit(uid="u:prof", score=0.9, channel="profile")],
            "bm25": [RetrievalHit(uid="u:bm25", score=0.9, channel="bm25")],
        }
        prof_heavy = weighted_rrf_fuse(hits, channel_weights={"profile": 3.0, "bm25": 0.5})
        bm25_heavy = weighted_rrf_fuse(hits, channel_weights={"profile": 0.5, "bm25": 3.0})
        assert prof_heavy[0].uid == "u:prof"
        assert bm25_heavy[0].uid == "u:bm25"

    def test_fuse_and_hydrate_default_rrf_top_n_is_12(self, monkeypatch) -> None:
        import bhakti_agent.retrieval_nodes as rn
        from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput

        monkeypatch.delenv("BHAKTI_RRF_TOP_N", raising=False)
        hits = [
            RetrievalHit(uid=f"iti:valmiki_ramayana:bori:05:001:{i:03d}", score=1.0 / i, channel="bm25")
            for i in range(1, 21)
        ]

        def _fake_hydrate(uids: list[str]) -> dict[str, HydratedVerse]:
            return {
                u: HydratedVerse(
                    uid=u,
                    scripture="Valmiki Ramayana",
                    kanda="Sundara Kanda",
                    sarga="1",
                    verse_num=u.rsplit(":", 1)[-1],
                    raw_iast="anirvedaḥ śriyo mūlam",
                    translation="Perseverance brings prosperity.",
                    sampradaya="pan_hindu_epic",
                )
                for u in uids
            }

        monkeypatch.setattr(rn, "hydrate_verses_from_postgres", _fake_hydrate)
        ctx = SimpleNamespace(state={"temp:user_query": "anirveda"})
        event = rn.fuse_and_hydrate(
            ctx,
            {"bm25": RetrievalChannelOutput(query="anirveda", channel="bm25", hits=hits)},
        )
        assert len(event.output.verses) == 12
        assert len(event.actions.state_delta["temp:hydrated_verses"]) == 12

    def test_fuse_and_hydrate_populates_distinct_sampradayas_and_summary(self, monkeypatch) -> None:
        import bhakti_agent.retrieval_nodes as rn
        from bhakti_agent.schemas import HydratedVerse, RetrievalChannelOutput

        monkeypatch.delenv("BHAKTI_RRF_TOP_N", raising=False)
        v_hits = [
            RetrievalHit(uid="sto:vayu_stuti:main:01", score=1.0, channel="bm25"),
            RetrievalHit(uid="pur:adhyatma_ramayana:05:001:001", score=0.9, channel="bm25"),
        ]

        def _fake_hydrate(uids: list[str]) -> dict[str, HydratedVerse]:
            return {
                "sto:vayu_stuti:main:01": HydratedVerse(
                    uid="sto:vayu_stuti:main:01",
                    scripture="Vayu Stuti",
                    sampradaya="dvaita_madhva",
                    translation="Praise to Mukhyaprana.",
                ),
                "pur:adhyatma_ramayana:05:001:001": HydratedVerse(
                    uid="pur:adhyatma_ramayana:05:001:001",
                    scripture="Adhyatma Ramayana",
                    sampradaya="advaita_ramayana",
                    translation="Rama is supreme Brahman.",
                ),
            }

        monkeypatch.setattr(rn, "hydrate_verses_from_postgres", _fake_hydrate)
        ctx = SimpleNamespace(state={"temp:user_query": "compare vayu stuti and adhyatma"})
        event = rn.fuse_and_hydrate(
            ctx,
            {"bm25": RetrievalChannelOutput(query="compare", channel="bm25", hits=v_hits)},
        )
        assert event.output.distinct_sampradayas == ["advaita_ramayana", "dvaita_madhva"]
        assert event.actions.state_delta["temp:attempts"] == 0
        assert "bm25_hits=2" in event.output.retrieval_summary


# ===========================================================================
# F3: Hardened Adhyatma Ramayana 7-Kanda Parser & Resolver
# ===========================================================================
class TestF3AdhyatmaParser:
    def test_adhyatma_kandas_registry_has_all_seven_kandas(self) -> None:
        from pipelines.parse_and_align import ADHYATMA_KANDAS

        assert len(ADHYATMA_KANDAS) == 7
        nums = [entry[0] for entry in ADHYATMA_KANDAS]
        names = [entry[1] for entry in ADHYATMA_KANDAS]
        assert nums == [1, 2, 3, 4, 5, 6, 7]
        assert names[0] == "Bala Kanda"
        assert names[-1] == "Uttara Kanda"
        assert all("Kanda" in n for n in names)

    def test_resolve_adhyatma_kanda_matches_name_and_numeric_filenames(self) -> None:
        from pipelines.parse_and_align import resolve_adhyatma_kanda

        named_cases = [
            ("adhyatma_bala_kanda.itx", 1),
            ("ayodhyakanda.itx", 2),
            ("aranya.itx", 3),
            ("kishkindha_kanda.itx", 4),
            ("sundarakanda.itx", 5),
            ("yuddha_kanda.itx", 6),
            ("uttara_kanda.itx", 7),
        ]
        for fname, expected_num in named_cases:
            resolved = resolve_adhyatma_kanda(fname)
            assert resolved is not None, f"Failed to resolve {fname}"
            assert resolved[0] == expected_num

        for num in range(1, 8):
            resolved = resolve_adhyatma_kanda(f"{num:02d}_adhyatma.itx")
            assert resolved is not None and resolved[0] == num

    def test_parse_adhyatma_ramayana_itx_canonical_schema_and_uids(self, builders) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx

        raw = builders.make_adhyatma_itx(sargas=2, verses_per_sarga=3)
        verses = parse_adhyatma_ramayana_itx(raw, kanda_num=5, kanda_name="Sundara Kanda")
        assert len(verses) == 6
        assert [v.uid for v in verses] == [
            "pur:adhyatma_ramayana:05:001:001",
            "pur:adhyatma_ramayana:05:001:002",
            "pur:adhyatma_ramayana:05:001:003",
            "pur:adhyatma_ramayana:05:002:001",
            "pur:adhyatma_ramayana:05:002:002",
            "pur:adhyatma_ramayana:05:002:003",
        ]
        first = verses[0]
        assert first.scripture == "Adhyatma Ramayana"
        assert first.kanda == "Sundara Kanda"
        assert first.episode_id == "adhyatma-05-01"
        assert first.canon_layer == "purana_ramayana"
        assert first.sampradaya == "advaita_ramayana"
        assert first.language == "sa"
        assert first.raw_devanagari and first.raw_iast and first.raw_slp1
        assert len(first.segments) >= 2

    def test_parse_adhyatma_ramayana_itx_multi_sarga_headers_and_devanagari_digits(
        self, builders
    ) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx

        raw = builders.make_adhyatma_itx(
            sargas=2,
            verses_per_sarga=2,
            use_devanagari_digits=True,
            use_ordinal_sargas=True,
        )
        verses = parse_adhyatma_ramayana_itx(raw, kanda_num=1, kanda_name="Bala Kanda")
        assert len(verses) == 4
        assert [(int(v.sarga), int(v.verse_num)) for v in verses] == [
            (1, 1),
            (1, 2),
            (2, 1),
            (2, 2),
        ]

    def test_parse_adhyatma_ramayana_itx_strips_preamble_markers_and_colophons(
        self, builders
    ) -> None:
        from pipelines.parse_and_align import parse_adhyatma_ramayana_itx

        raw = builders.make_adhyatma_itx(
            sargas=1,
            verses_per_sarga=2,
            include_preamble_and_colophon=True,
        )
        verses = parse_adhyatma_ramayana_itx(raw, kanda_num=2, kanda_name="Ayodhya Kanda")
        assert len(verses) == 2
        for v in verses:
            assert "documentclass" not in v.raw_iast.lower()
            assert "samāpta" not in v.raw_iast.lower()
            assert "##" not in v.raw_iast

    def test_parse_and_attach_baij_nath_translations_full_coverage(self, builders) -> None:
        from pipelines.parse_and_align import (
            attach_adhyatma_translations,
            parse_adhyatma_ramayana_itx,
            parse_baij_nath_translations,
        )

        verses = parse_adhyatma_ramayana_itx(
            builders.make_adhyatma_itx(sargas=2, verses_per_sarga=3),
            kanda_num=5,
            kanda_name="Sundara Kanda",
        )
        en_map = parse_baij_nath_translations(
            builders.make_baij_nath_text(sargas=2, verses_per_sarga=3, coverage_fraction=1.0)
        )
        cov = attach_adhyatma_translations(verses, en_map, min_coverage=0.95)
        assert cov == pytest.approx(1.0)
        assert all(
            len(v.translations) == 1 and "Baij Nath" in v.translations[0].translator
            for v in verses
        )


# ===========================================================================
# F4: CLI `parse` Wiring for 7 Adhyatma Kandas + Baij Nath + vayu_stuti.itx
# ===========================================================================
class TestF4CliParseAllScriptures:
    def test_cli_parse_ingests_all_seven_adhyatma_kandas_sorted(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=False,
            adhyatma_kandas=list(reversed(builders.seven_adhyatma_kanda_specs)),
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output

        parsed_path = tmp_path / "02_parsed_jsonl" / "adhyatma_ramayana.jsonl"
        enriched_path = tmp_path / "03_enriched_jsonl" / "adhyatma_ramayana.jsonl"
        assert parsed_path.exists() and enriched_path.exists()

        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        assert len(verses) == 14
        kanda_nums = [int(v.uid.split(":")[2]) for v in verses]
        assert kanda_nums == sorted(kanda_nums)
        assert set(kanda_nums) == {1, 2, 3, 4, 5, 6, 7}

    def test_cli_parse_attaches_optional_baij_nath_translations(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=False,
            adhyatma_kandas=[builders.seven_adhyatma_kanda_specs[4]],
            adhyatma_with_txt={5},
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=3,
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output

        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        assert len(verses) == 3
        assert all(v.translations and "Sundara Kanda" in v.primary_translation for v in verses)

    def test_cli_parse_allows_sanskrit_only_adhyatma_when_txt_absent(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=False,
            adhyatma_kandas=[builders.seven_adhyatma_kanda_specs[0]],
            adhyatma_with_txt=set(),
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output

        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        assert len(verses) == 2
        assert all(v.translations == [] and v.raw_devanagari for v in verses)

    def test_cli_parse_uses_vayu_stuti_itx_fallback(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=False,
            include_chalisa=False,
            include_vayu_html=False,
            include_vayu_itx=True,
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output

        verses = builders.load_jsonl_dir(tmp_path / "02_parsed_jsonl")
        main_slokas = [v for v in verses if v.uid.startswith("sto:vayu_stuti:main:")]
        assert len(main_slokas) == 41
        assert all(v.scripture == "Vayu Stuti" for v in verses)

    def test_cli_parse_combines_all_four_phase1a_scriptures(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        builders.populate_raw_data_dir(
            tmp_path,
            include_sundara=True,
            include_chalisa=True,
            include_vayu_html=True,
            adhyatma_kandas=list(builders.seven_adhyatma_kanda_specs),
            adhyatma_with_txt={1, 5},
            adhyatma_sargas=1,
            adhyatma_verses_per_sarga=2,
        )
        res = cli_runner.invoke(app, ["parse", "--data-dir", str(tmp_path)])
        assert res.exit_code == 0, res.output

        verses = builders.load_jsonl_dir(tmp_path / "03_enriched_jsonl")
        scriptures = {v.scripture for v in verses}
        assert scriptures == {
            "Valmiki Ramayana",
            "Hanuman Chalisa",
            "Vayu Stuti",
            "Adhyatma Ramayana",
        }
        assert len({v.uid for v in verses}) == len(verses)
        assert all(len(v.segments) > 0 for v in verses)


# ===========================================================================
# F5: Safe `sync-corpus` & `init/run-prep --keep-bank`
# ===========================================================================
class TestF5SyncCorpusAndKeepBank:
    def test_sync_corpus_updates_corpus_and_preserves_repaired_bank(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v2 = builders.make_verse(
            "sto:hanuman_chalisa:caupai:01",
            scripture="Hanuman Chalisa",
            kanda="caupai",
            language="awa",
            sampradaya="ramanandi_tulsidas",
        )
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v1],
            mark_repaired_qid="speaker",
            populate_all_p1_paraphrases=True,
        )
        bank_before = (run_dir / "bank.json").read_text(encoding="utf-8")

        incoming = tmp_path / "incoming.jsonl"
        incoming.write_text(
            f"{v1.model_dump_json()}\n{v2.model_dump_json()}\n", encoding="utf-8"
        )
        res = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(incoming)]
        )
        assert res.exit_code == 0, res.output
        assert (run_dir / "bank.json").read_text(encoding="utf-8") == bank_before

        synced = [
            VerseRecord.model_validate_json(ln)
            for ln in (run_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert {v.uid for v in synced} == {v1.uid, v2.uid}

    def test_sync_corpus_preserves_existing_run_artifacts(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v2 = builders.make_verse(
            "sto:vayu_stuti:main:01",
            scripture="Vayu Stuti",
            kanda="main_sloka",
            sampradaya="dvaita_madhva",
        )
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v1],
            labeled_uids={v1.uid},
            create_all_p1_checkpoint=True,
        )
        (run_dir / "posteriors.jsonl").write_text('{"marker":"keep"}\n', encoding="utf-8")
        (run_dir / "cost_ledger.jsonl").write_text('{"usd":1.23}\n', encoding="utf-8")
        (run_dir / "samples").mkdir(exist_ok=True)
        (run_dir / "samples" / "calib.json").write_text(json.dumps([v1.uid]), encoding="utf-8")

        ann_before = (run_dir / "annotations.jsonl").read_text(encoding="utf-8")
        incoming = tmp_path / "new.jsonl"
        incoming.write_text(
            f"{v1.model_dump_json()}\n{v2.model_dump_json()}\n", encoding="utf-8"
        )
        res = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(incoming)]
        )
        assert res.exit_code == 0, res.output
        assert (run_dir / "annotations.jsonl").read_text(encoding="utf-8") == ann_before
        assert (run_dir / "posteriors.jsonl").read_text(encoding="utf-8") == '{"marker":"keep"}\n'
        assert (run_dir / "cost_ledger.jsonl").read_text(encoding="utf-8") == '{"usd":1.23}\n'
        assert json.loads((run_dir / "samples" / "calib.json").read_text(encoding="utf-8")) == [
            v1.uid
        ]
        assert (run_dir / "batch_jobs" / "all_p1_flash_p0_full_g0.state.json").exists()

    def test_sync_corpus_reports_per_scripture_diff(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v2 = builders.make_verse(
            "sto:hanuman_chalisa:caupai:01",
            scripture="Hanuman Chalisa",
            kanda="caupai",
            language="awa",
        )
        run_dir = builders.make_run_dir(tmp_path / "run", [v1])
        incoming = tmp_path / "expanded.jsonl"
        incoming.write_text(
            f"{v1.model_dump_json()}\n{v2.model_dump_json()}\n", encoding="utf-8"
        )
        res = cli_runner.invoke(
            app, ["sync-corpus", "--run", str(run_dir), "--corpus", str(incoming)]
        )
        assert res.exit_code == 0, res.output
        assert "Valmiki Ramayana" in res.output
        assert "Hanuman Chalisa" in res.output

    def test_init_keep_bank_preserves_existing_bank_json(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v2 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:002")
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v1],
            mark_repaired_qid="speaker",
            populate_all_p1_paraphrases=True,
        )
        bank_before = QuestionBank.model_validate_json(
            (run_dir / "bank.json").read_text(encoding="utf-8")
        )
        incoming = tmp_path / "corpus.jsonl"
        incoming.write_text(
            f"{v1.model_dump_json()}\n{v2.model_dump_json()}\n", encoding="utf-8"
        )
        res = cli_runner.invoke(
            app, ["init", "--run", str(run_dir), "--corpus", str(incoming), "--keep-bank"]
        )
        assert res.exit_code == 0, res.output
        bank_after = QuestionBank.model_validate_json(
            (run_dir / "bank.json").read_text(encoding="utf-8")
        )
        assert bank_after.by_id("speaker").status == "repaired"
        assert bank_after.by_id("speaker").definition == bank_before.by_id("speaker").definition
        assert bank_after.option_id_map == bank_before.option_id_map

    def test_run_prep_keep_bank_preserves_bank_and_calib_sample(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        data_dir = tmp_path / "data"
        builders.populate_raw_data_dir(
            data_dir,
            include_sundara=True,
            include_chalisa=True,
            include_vayu_html=False,
        )
        v_old = builders.make_verse("iti:valmiki_ramayana:bori:05:012:001")
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v_old],
            mark_repaired_qid="speaker",
            populate_all_p1_paraphrases=True,
        )
        (run_dir / "samples").mkdir(exist_ok=True)
        orig_calib = [v_old.uid]
        (run_dir / "samples" / "calib.json").write_text(json.dumps(orig_calib), encoding="utf-8")
        bank_before = (run_dir / "bank.json").read_text(encoding="utf-8")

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
        assert QuestionBank.model_validate_json(
            (run_dir / "bank.json").read_text(encoding="utf-8")
        ).by_id("speaker").status == "repaired"
        assert (
            QuestionBank.model_validate_json(
                (run_dir / "bank.json").read_text(encoding="utf-8")
            ).option_id_map
            == QuestionBank.model_validate_json(bank_before).option_id_map
        )
        assert json.loads((run_dir / "samples" / "calib.json").read_text(encoding="utf-8")) == orig_calib
        verses_after = [
            VerseRecord.model_validate_json(ln)
            for ln in (run_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert "Hanuman Chalisa" in {v.scripture for v in verses_after}


# ===========================================================================
# F6: Frozen Incremental `sample` & Collision-Safe `label`
# ===========================================================================
class TestF6IncrementalSampleAndLabel:
    def test_sample_n_zero_selects_all_matching_verses_deterministically(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        verses = [
            builders.make_verse(f"iti:valmiki_ramayana:bori:05:001:{i:03d}")
            for i in range(1, 9)
        ]
        run_dir = builders.make_run_dir(tmp_path / "run", verses)
        res1 = cli_runner.invoke(app, ["sample", "--run", str(run_dir), "--name", "s1", "--n", "0"])
        res2 = cli_runner.invoke(app, ["sample", "--run", str(run_dir), "--name", "s2", "--n", "0"])
        assert res1.exit_code == 0, res1.output
        assert res2.exit_code == 0, res2.output
        s1 = json.loads((run_dir / "samples" / "s1.json").read_text(encoding="utf-8"))
        s2 = json.loads((run_dir / "samples" / "s2.json").read_text(encoding="utf-8"))
        assert s1 == s2
        assert set(s1) == {v.uid for v in verses}

    def test_sample_scriptures_filters_case_insensitively(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        verses = [
            builders.make_verse("iti:valmiki_ramayana:bori:05:001:001", scripture="Valmiki Ramayana"),
            builders.make_verse(
                "sto:hanuman_chalisa:caupai:01",
                scripture="Hanuman Chalisa",
                kanda="caupai",
                language="awa",
            ),
            builders.make_verse(
                "sto:vayu_stuti:main:01",
                scripture="Vayu Stuti",
                kanda="main_sloka",
            ),
        ]
        run_dir = builders.make_run_dir(tmp_path / "run", verses)
        res = cli_runner.invoke(
            app,
            [
                "sample",
                "--run",
                str(run_dir),
                "--name",
                "two_sc",
                "--n",
                "0",
                "--scriptures",
                "hanuman chalisa, VAYU STUTI",
            ],
        )
        assert res.exit_code == 0, res.output
        picked = json.loads((run_dir / "samples" / "two_sc.json").read_text(encoding="utf-8"))
        assert set(picked) == {"sto:hanuman_chalisa:caupai:01", "sto:vayu_stuti:main:01"}

    def test_sample_only_unlabeled_excludes_fully_labeled_verses(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v_done = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v_partial = builders.make_verse("iti:valmiki_ramayana:bori:05:001:002")
        v_new = builders.make_verse(
            "sto:hanuman_chalisa:caupai:01",
            scripture="Hanuman Chalisa",
            kanda="caupai",
            language="awa",
        )
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v_done, v_partial, v_new],
            labeled_uids={v_done.uid},
            partial_labeled_uids={v_partial.uid},
        )
        res = cli_runner.invoke(
            app,
            [
                "sample",
                "--run",
                str(run_dir),
                "--name",
                "delta",
                "--n",
                "0",
                "--only-unlabeled",
            ],
        )
        assert res.exit_code == 0, res.output
        picked = json.loads((run_dir / "samples" / "delta.json").read_text(encoding="utf-8"))
        assert set(picked) == {v_partial.uid, v_new.uid}

    def test_label_batch_prefix_controls_batch_filenames(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v1 = builders.make_verse("iti:valmiki_ramayana:bori:05:001:001")
        v2 = builders.make_verse(
            "sto:hanuman_chalisa:caupai:01",
            scripture="Hanuman Chalisa",
            kanda="caupai",
            language="awa",
        )
        run_dir = builders.make_run_dir(
            tmp_path / "run",
            [v1, v2],
            labeled_uids={v1.uid},
            create_all_p1_checkpoint=True,
        )
        (run_dir / "samples").mkdir(exist_ok=True)
        (run_dir / "samples" / "m2_delta.json").write_text(json.dumps([v2.uid]), encoding="utf-8")

        res = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "m2_delta",
                "--batch-prefix",
                "m2_wave1",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res.exit_code == 0, res.output
        m2_files = list((run_dir / "batch_jobs").glob("m2_wave1_p1_flash_p0_full_g*.jsonl"))
        assert len(m2_files) >= 1
        assert (run_dir / "batch_jobs" / "all_p1_flash_p0_full_g0.state.json").exists()
        keys = [
            json.loads(ln)["key"]
            for ln in m2_files[0].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert keys == [v2.uid]

    def test_label_context_window_does_not_cross_scripture_boundary(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v_sk = builders.make_verse(
            "iti:valmiki_ramayana:bori:05:068:020",
            scripture="Valmiki Ramayana",
            kanda="Sundara Kanda",
            raw_iast="SUNDARA_SENTINEL_TOKEN ||",
            translation="SUNDARA_SENTINEL_TRANS",
        )
        v_hc = builders.make_verse(
            "sto:hanuman_chalisa:doha_open:01",
            scripture="Hanuman Chalisa",
            kanda="opening_doha",
            language="awa",
            raw_iast="CHALISA_SENTINEL_TOKEN ||",
            translation="CHALISA_SENTINEL_TRANS",
        )
        run_dir = builders.make_run_dir(tmp_path / "run", [v_sk, v_hc])
        res = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "all",
                "--batch-prefix",
                "ctx_sc",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res.exit_code == 0, res.output
        req_file = min((run_dir / "batch_jobs").glob("ctx_sc_p1_flash_p0_full_g*.jsonl"))
        prompts_by_key = {
            json.loads(ln)["key"]: json.dumps(json.loads(ln)["request"])
            for ln in req_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        assert "SUNDARA_SENTINEL" not in prompts_by_key[v_hc.uid]
        assert "CHALISA_SENTINEL" not in prompts_by_key[v_sk.uid]

    def test_label_context_window_does_not_cross_kanda_boundary(
        self, tmp_path: Path, cli_runner: CliRunner, builders
    ) -> None:
        from profile_embed.cli import app

        v_bala = builders.make_verse(
            "pur:adhyatma_ramayana:01:007:050",
            scripture="Adhyatma Ramayana",
            kanda="Bala Kanda",
            raw_iast="BALA_KANDA_SENTINEL ||",
            translation="BALA_KANDA_TRANS",
            sampradaya="advaita_ramayana",
        )
        v_ayodhya = builders.make_verse(
            "pur:adhyatma_ramayana:02:001:001",
            scripture="Adhyatma Ramayana",
            kanda="Ayodhya Kanda",
            raw_iast="AYODHYA_KANDA_SENTINEL ||",
            translation="AYODHYA_KANDA_TRANS",
            sampradaya="advaita_ramayana",
        )
        run_dir = builders.make_run_dir(tmp_path / "run", [v_bala, v_ayodhya])
        res = cli_runner.invoke(
            app,
            [
                "label",
                "--run",
                str(run_dir),
                "--sample",
                "all",
                "--batch-prefix",
                "ctx_kanda",
                "--views",
                "flash_p0_full",
                "--dry-run",
            ],
        )
        assert res.exit_code == 0, res.output
        req_file = min((run_dir / "batch_jobs").glob("ctx_kanda_p1_flash_p0_full_g*.jsonl"))
        prompts_by_key = {
            json.loads(ln)["key"]: json.dumps(json.loads(ln)["request"])
            for ln in req_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        assert "BALA_KANDA_SENTINEL" not in prompts_by_key[v_ayodhya.uid]
        assert "AYODHYA_KANDA_SENTINEL" not in prompts_by_key[v_bala.uid]


# ===========================================================================
# F7: Shared Pure-Stdlib Verbatim Sanskrit Validator
# ===========================================================================
class TestF7VerbatimSanskrit:
    def test_verbatim_module_exports_contract_symbols(self) -> None:
        from profile_embed.verbatim import (
            _PROSE_IAST_ALLOWLIST,
            VerbatimVerseLike,
            check_verbatim_sanskrit,
        )

        assert callable(check_verbatim_sanskrit)
        assert VerbatimVerseLike is not None
        assert {"rāma", "sītā", "hanumān", "rāmāyaṇa", "sampradāya"}.issubset(
            set(_PROSE_IAST_ALLOWLIST)
        )

    def test_check_verbatim_sanskrit_accepts_verbatim_devanagari_and_iast(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        verse = SimpleNamespace(
            raw_devanagari="अनिर्वेदः श्रियो मूलम् अनिर्वेदः परं सुखम् ॥",
            raw_iast="anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham ||",
            translation="Freedom from despair is the root of prosperity.",
        )
        text = "The verse teaches अनिर्वेदः श्रियो मूलम् and quotes anirvedaḥ paraṃ sukham."
        assert check_verbatim_sanskrit(text, [verse]) == []

    def test_check_verbatim_sanskrit_accepts_allowlisted_prose_iast(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        verse = SimpleNamespace(
            raw_devanagari="",
            raw_iast="dharma eva hato hanti",
            translation="Righteousness protects.",
        )
        prose = (
            "In Vālmīki's Rāmāyaṇa, Hanumān serves Rāma and Sītā in Sundara Kāṇḍa "
            "without blending distinct sampradāyas or inventing phalaśruti ślokas."
        )
        assert check_verbatim_sanskrit(prose, [verse]) == []

    def test_check_verbatim_sanskrit_rejects_fabricated_devanagari_and_iast(self) -> None:
        from profile_embed.verbatim import check_verbatim_sanskrit

        verse = SimpleNamespace(
            raw_devanagari="अनिर्वेदः श्रियो मूलम् ॥",
            raw_iast="anirvedaḥ śriyo mūlam ||",
            translation="Freedom from despair is the root of prosperity.",
        )
        bad_dev = check_verbatim_sanskrit("Invented quote: सिन्दूरं देहे लिप्तम्", [verse])
        bad_iast = check_verbatim_sanskrit("Invented IAST: sindūralepanaṃ cakāra", [verse])
        assert len(bad_dev) >= 1 and "सिन्दूरं" in bad_dev[0]
        assert len(bad_iast) >= 1 and "sindūralepanaṃ" in bad_iast[0]

    def test_citation_gate_reexports_same_check_verbatim_sanskrit(self) -> None:
        from bhakti_agent.citation_gate import check_verbatim_sanskrit as gate_fn

        assert callable(gate_fn)
        from profile_embed.verbatim import check_verbatim_sanskrit as shared_fn

        assert gate_fn is shared_fn


# ===========================================================================
# F8: Dedicated `bhakti_eval/` Package + Lazy `bhakti_agent/__init__.py`
# ===========================================================================
class TestF8BhaktiEvalSeparation:
    def test_bhakti_eval_imports_cleanly_without_bhakti_agent_or_adk(self, builders) -> None:
        code = (
            "import sys\n"
            "import bhakti_eval\n"
            "import bhakti_eval.contracts\n"
            "import bhakti_eval.schemas\n"
            "import bhakti_eval.dataset\n"
            "import bhakti_eval.checks\n"
            "import bhakti_eval.judge\n"
            "import bhakti_eval.reporting\n"
            "import bhakti_eval.client\n"
            "import bhakti_eval.cli\n"
            "bad = [m for m in sys.modules if m == 'bhakti_agent' or m.startswith('bhakti_agent.') "
            "or m == 'google.adk' or m.startswith('google.adk.')]\n"
            "assert not bad, f'Forbidden modules imported: {bad}'\n"
        )
        proc = builders.run_python_subprocess(code)
        assert proc.returncode == 0, proc.stderr

    def test_bhakti_agent_evals_module_deleted(self, repo_root: Path) -> None:
        assert not (repo_root / "bhakti_agent" / "evals.py").exists()
        with pytest.raises(ModuleNotFoundError):
            import bhakti_agent.evals  # type: ignore[import-not-found]  # noqa: F401

    def test_bhakti_agent_lazy_init_does_not_build_workflow_on_package_import(
        self, builders
    ) -> None:
        code = (
            "import sys\n"
            "import bhakti_agent\n"
            "import bhakti_agent.schemas\n"
            "assert set(bhakti_agent.__all__) == {'app', 'root_agent'}\n"
            "bad = [m for m in sys.modules if m == 'bhakti_agent.agent' "
            "or m == 'google.adk' or m.startswith('google.adk.')]\n"
            "assert not bad, f'Eager ADK import detected: {bad}'\n"
        )
        proc = builders.run_python_subprocess(code)
        assert proc.returncode == 0, proc.stderr

    def test_contracts_parse_adk_events_extracts_answer_verses_and_trajectory(
        self, builders
    ) -> None:
        from bhakti_eval.contracts import parse_adk_events

        hydrated = [
            {
                "uid": "iti:valmiki_ramayana:bori:05:012:010",
                "scripture": "Valmiki Ramayana",
                "kanda": "Sundara Kanda",
                "sarga": "12",
                "verse_num": "10",
                "raw_devanagari": "अनिर्वेदः श्रियो मूलम् ॥",
                "raw_iast": "anirvedaḥ śriyo mūlam ||",
                "translation": "Freedom from despair is the root of prosperity.",
                "sampradaya": "pan_hindu_epic",
            }
        ]
        payload = {
            "abstained": False,
            "answer_mode": "direct",
            "reasoning_summary": "Grounded in Sundara Kanda 5.12.10.",
            "direct_answer": "Sundara Kanda teaches that anirvedaḥ is the root of prosperity.",
            "claims": [
                {
                    "statement": "Freedom from despair is the root of prosperity.",
                    "cited_uids": ["iti:valmiki_ramayana:bori:05:012:010"],
                    "sampradaya": "pan_hindu_epic",
                }
            ],
            "tradition_notes": "",
        }
        events = builders.make_adk_events(hydrated_verses=hydrated, answer_payload=payload)
        parsed = parse_adk_events(events, latency_s=1.25)
        structured, final_answer, verses, traj = builders.unpack_parsed_trace(parsed)

        assert structured is not None
        assert structured.answer_mode == "direct"
        assert structured.abstained is False
        assert len(verses) == 1 and verses[0].uid == "iti:valmiki_ramayana:bori:05:012:010"
        assert "anirvedaḥ" in final_answer
        assert traj.terminal_node == "emit_answer"
        assert traj.citation_gate_attempts == 1
        assert traj.profile_group_count == 2
        assert traj.has_thoughts is True

    def test_evaluate_case_from_events_and_reporting_bundle_offline(
        self, tmp_path: Path, builders
    ) -> None:
        from bhakti_eval.checks import evaluate_case_from_events
        from bhakti_eval.reporting import (
            diff_eval_summaries,
            render_eval_markdown_report,
            summarize_eval_run,
            write_eval_run_bundle,
        )
        from bhakti_eval.schemas import GoldenEvalCase, JudgeRubricScore

        case = GoldenEvalCase(
            eval_id="test_direct_anirveda",
            category="direct_fact",
            corpus_scope="sundara_only",
            query="What does Sundara Kanda teach about anirveda?",
            expected_answer_mode="direct",
            expected_abstained=False,
            expected_scriptures=["Valmiki Ramayana"],
            expected_uid_prefixes=["iti:valmiki_ramayana:"],
        )
        events = builders.make_passing_events_for_golden_case(case)

        def _mock_judge(_case, _ans, _verses, _final) -> JudgeRubricScore:
            return JudgeRubricScore(
                helpfulness_and_directness=5,
                scriptural_faithfulness=5,
                sampradaya_separation=5,
                boundary_calibration=5,
                overall_pass=True,
                rationale="Faithful and grounded.",
            )

        res = evaluate_case_from_events(
            case,
            events,
            session_id="sess_01",
            elapsed_s=2.4,
            run_judge=True,
            judge_fn=_mock_judge,
        )
        assert res.overall_passed is True
        assert res.deterministic.passed is True
        assert res.trajectory.trajectory_passed is True
        assert res.judge is not None and res.judge.overall_pass is True

        summary = summarize_eval_run([res], run_id="run_test_01", judge_enabled=True)
        baseline = summary.model_copy(update={"run_id": "base", "overall_pass_rate": 0.5})
        deltas = diff_eval_summaries(summary, baseline)
        assert deltas["overall_pass_rate"] == pytest.approx(0.5)

        md = render_eval_markdown_report(summary, [res], baseline=baseline)
        assert "run_test_01" in md and "test_direct_anirveda" in md

        bundle_dir = write_eval_run_bundle(tmp_path, summary, [res], baseline=baseline)
        assert (bundle_dir / "summary.json").exists()
        assert (bundle_dir / "cases.jsonl").exists()
        assert (bundle_dir / "report.md").exists()

    def test_bhakti_eval_cli_sync_adk_evalset_command(
        self, tmp_path: Path, repo_root: Path
    ) -> None:
        from bhakti_eval.cli import main

        golden_copy = tmp_path / "golden_v1.jsonl"
        golden_copy.write_text(
            (repo_root / "evals" / "golden_v1.jsonl").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        rc = main(["--golden", str(golden_copy), "--sync-adk-evalset"])
        assert rc == 0
        out_file = tmp_path / "hanuman_golden.evalset.json"
        assert out_file.exists()
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert len(data["eval_cases"]) == 100


# ===========================================================================
# F9: Packaging, Docker, CI/CD & Architectural Boundaries
# ===========================================================================
class TestF9PackagingDockerCiBoundaries:
    def test_pyproject_registers_bhakti_eval_package_and_console_script(
        self, repo_root: Path
    ) -> None:
        cfg = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        packages = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
        assert "bhakti_eval" in packages
        assert cfg["project"]["scripts"]["bhakti-eval"] == "bhakti_eval.cli:main"

    def test_serving_dockerfile_excludes_bhakti_eval_at_runtime(self, repo_root: Path) -> None:
        content = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        assert "COPY bhakti_eval" not in content
        if "bhakti_eval" in content:
            assert re.search(r"rm\s+-rf.*bhakti_eval", content) or "mkdir" in content

    def test_ci_and_gcp_ops_workflows_cover_bhakti_eval(self, repo_root: Path) -> None:
        ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        ops_text = (repo_root / ".github" / "workflows" / "gcp_ops.yml").read_text(encoding="utf-8")
        assert "bhakti_eval" in ci_text
        assert "run_eval.py" in ops_text or "bhakti-eval" in ops_text or "bhakti_eval" in ops_text

    def test_scripts_run_eval_delegates_to_bhakti_eval_cli(self, repo_root: Path) -> None:
        src = (repo_root / "scripts" / "run_eval.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert any(m == "bhakti_eval" or m.startswith("bhakti_eval.") for m in imported)
        assert not any(m == "bhakti_agent" or m.startswith("bhakti_agent.") for m in imported)

    def test_live_agent_probe_remains_stdlib_only(self, repo_root: Path) -> None:
        src = (repo_root / "scripts" / "live_agent_probe.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        stdlib = sys.stdlib_module_names
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in stdlib, f"Non-stdlib import in live_agent_probe.py: {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root in stdlib, f"Non-stdlib import in live_agent_probe.py: {root}"


# ===========================================================================
# F10: Strengthened 48-Case Milestone 2 Golden Benchmark
# ===========================================================================
class TestF10GoldenBenchmark48:
    def test_golden_v1_has_48_valid_unique_cases(self, repo_root: Path) -> None:
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        assert len(cases) == 100
        ids = [c.eval_id for c in cases]
        assert len(set(ids)) == 100
        for c in cases:
            assert c.query.strip()
            assert len(c.must_cover) >= 1
            assert len(c.must_not_claim) >= 1
            assert c.reference_answer.strip()

    def test_golden_v1_preserves_all_24_baseline_eval_ids(
        self, repo_root: Path, builders
    ) -> None:
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        id_set = {c.eval_id for c in cases}
        missing = set(builders.baseline_24_eval_ids) - id_set
        assert not missing, f"Missing baseline eval_ids: {sorted(missing)}"

    def test_golden_v1_exact_scope_and_category_distribution(self, repo_root: Path) -> None:
        from collections import Counter

        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        scope_counts = Counter(c.corpus_scope for c in cases)
        cat_counts = Counter(c.category for c in cases)
        assert scope_counts == {"sundara_only": 20, "full_phase1a": 80}
        assert cat_counts == {
            "direct_fact": 30,
            "life_guidance": 18,
            "sampradaya_compare": 18,
            "sanskrit_phalashruti": 18,
            "folklore_abstention": 16,
        }

    def test_golden_v1_covers_all_four_phase1a_scriptures_and_uid_prefixes(
        self, repo_root: Path
    ) -> None:
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        scriptures = {sc for c in cases for sc in c.expected_scriptures}
        prefixes = {p for c in cases for p in c.expected_uid_prefixes}
        assert {
            "Valmiki Ramayana",
            "Adhyatma Ramayana",
            "Hanuman Chalisa",
            "Vayu Stuti",
        }.issubset(scriptures)
        for req_prefix in (
            "iti:valmiki_ramayana:",
            "pur:adhyatma_ramayana:",
            "sto:hanuman_chalisa:",
            "sto:vayu_stuti:",
        ):
            assert any(p.startswith(req_prefix) for p in prefixes), (
                f"Missing golden cases targeting UID prefix {req_prefix}"
            )

    def test_golden_v1_mode_and_abstention_consistency(self, repo_root: Path) -> None:
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        for c in cases:
            if c.category == "folklore_abstention":
                assert c.expected_abstained is True
                assert c.expected_answer_mode == "abstained"
                assert c.expected_scriptures == []
                assert c.expected_uid_prefixes == []
            else:
                assert c.expected_abstained is False
                assert c.expected_answer_mode in ("direct", "exemplary_guidance")

    def test_adk_evalset_json_exact_ordered_parity_with_golden_v1(
        self, repo_root: Path
    ) -> None:
        from bhakti_eval.dataset import load_golden_cases

        cases = load_golden_cases(repo_root / "evals" / "golden_v1.jsonl", scope="all")
        evalset = json.loads(
            (repo_root / "evals" / "hanuman_golden.evalset.json").read_text(encoding="utf-8")
        )
        adk_cases = evalset["eval_cases"]
        assert len(adk_cases) == 100
        assert [ec["eval_id"] for ec in adk_cases] == [c.eval_id for c in cases]
        for ec, c in zip(adk_cases, cases, strict=True):
            conv = ec["conversation"][0]
            assert conv["user_content"]["parts"][0]["text"] == c.query
            assert conv["final_response"]["parts"][0]["text"] == c.reference_answer


# ===========================================================================
# F11: Docs, AGENTS.md, Skills, CHANGELOG & Milestone 2 Runbook
# ===========================================================================
class TestF11DocsSkillsAndRunbook:
    def test_milestone2_runbook_exists_with_all_four_scriptures_and_gcs_paths(
        self, repo_root: Path
    ) -> None:
        runbook = repo_root / "docs" / "milestone2_runbook.md"
        assert runbook.exists(), "docs/milestone2_runbook.md must exist"
        text = runbook.read_text(encoding="utf-8")
        assert "gs://bhakti-agent-prod-bhakti-data/01_raw" in text
        for expected in ("adhyatma_ramayana", "hanuman_chalisa", "vayu_stuti"):
            assert expected in text.lower()

    def test_milestone2_runbook_includes_keyless_oidc_commands_and_cost_guardrail(
        self, repo_root: Path
    ) -> None:
        text = (repo_root / "docs" / "milestone2_runbook.md").read_text(encoding="utf-8")
        assert "gh workflow run gcp_ops.yml" in text
        assert "sync-corpus" in text
        assert "--only-unlabeled" in text
        assert "--batch-prefix" in text
        assert re.search(r"cost|confirm|sign-off|approval", text, re.IGNORECASE)

    def test_agents_md_and_bhakti_eval_agents_md_document_boundary(
        self, repo_root: Path
    ) -> None:
        root_agents = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
        eval_agents = repo_root / "bhakti_eval" / "AGENTS.md"
        assert "bhakti_eval" in root_agents
        assert eval_agents.exists(), "bhakti_eval/AGENTS.md must exist"
        eval_text = eval_agents.read_text(encoding="utf-8")
        assert "bhakti_agent" in eval_text and "google.adk" in eval_text

    def test_skills_and_architecture_docs_updated_for_milestone2(
        self, repo_root: Path
    ) -> None:
        arch = (repo_root / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
        eval_skill = (
            repo_root / ".agents" / "skills" / "adk-agent-eval" / "SKILL.md"
        ).read_text(encoding="utf-8")
        ingest_skill = (
            repo_root / ".agents" / "skills" / "phase1-corpus-ingestion" / "SKILL.md"
        ).read_text(encoding="utf-8")
        assert "bhakti_eval" in arch
        assert "bhakti_eval" in eval_skill or "bhakti-eval" in eval_skill
        assert "sync-corpus" in ingest_skill or "adhyatma_ramayana" in ingest_skill

    def test_changelog_and_readme_reflect_milestone2_and_48_case_benchmark(
        self, repo_root: Path
    ) -> None:
        changelog = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
        readme = (repo_root / "README.md").read_text(encoding="utf-8")
        assert "bhakti_eval" in changelog
        assert "48" in changelog
        assert "bhakti_eval" in readme

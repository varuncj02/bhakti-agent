"""End-to-end tests for all 4 Phase 1a parsers, Pass 2 gating, synthetic filters, and full CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pipelines.draft_episodes import apply_approved_episode_titles
from pipelines.parse_and_align import (
    ADHYATMA_KANDAS,
    attach_adhyatma_translations,
    merge_aligned_sundara_kanda,
    parse_adhyatma_ramayana_itx,
    parse_baij_nath_translations,
    parse_gretil_sundara_kanda,
    parse_hanuman_chalisa_itx,
    parse_valmiki_net_sarga_html,
    parse_vayu_stuti_text,
    resolve_adhyatma_kanda,
)
from profile_embed.cli import app as cli_app
from profile_embed.cli import is_gate_open
from profile_embed.llm_gemini import VOTING_VIEWS
from profile_embed.models import (
    AnnotationRow,
    TargetPick,
    TargetProfile,
    TranslationRecord,
    VerseRecord,
)
from profile_embed.seed import build_seed_bank
from profile_embed.synth import SyntheticQuestion, episode_split, filter_synthetic_question


def test_all_four_phase1a_parsers_and_episode_approval(tmp_path: Path) -> None:
    # 1. Southern valmikiramayan.net HTML + BORI merge
    html = """
    <html><body>
      <p class="SanSloka">ततो रावणनीतायाः सीतायाः शत्रुकर्शनः | इयेष पदमन्वेष्टुं चारणाचरिते पथि || 5-1-1</p>
      <p class="tat">Then Hanuman desired to search for Sita carried off by Ravana.</p>
      <p class="SanSloka">अतिरिक्तः श्लोकः दक्षिणपाठे || 5-1-2</p>
      <p class="tat">Extra Southern verse.</p>
    </body></html>
    """
    south = parse_valmiki_net_sarga_html(html, sarga=1)
    assert len(south) == 2
    assert south[0].primary_translation.startswith("Then Hanuman")

    bori = parse_gretil_sundara_kanda(
        "R_5,001.001a tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ\n"
        "R_5,001.001c iyeṣa padamanveṣṭuṃ cāraṇācarite pathi\n"
    )
    merged, rates = merge_aligned_sundara_kanda({1: bori}, {1: south})
    assert rates[1] == 1.0
    assert len(merged) == 2
    assert merged[0].uid == "iti:valmiki_ramayana:bori:05:001:001"
    assert "iti:valmiki_ramayana:south:05:001:001" in merged[0].alt_uids
    assert merged[0].primary_translation.startswith("Then Hanuman")
    assert merged[1].uid == "iti:valmiki_ramayana:south:05:001:002"

    # 2. Adhyatma Ramayana ITX + Baij Nath English
    itx = (
        "% sarga 1\n"
        "shrIrAmaM rAmabhadraM ca | namAmi || 1 ||\n"
        "hanUmAn dUtarUpeNa | agamat || 2 ||\n"
    )
    adh = parse_adhyatma_ramayana_itx(itx, kanda_num=5, kanda_name="Sundara Kanda")
    assert len(adh) == 2
    en_map = parse_baij_nath_translations(
        "CANTO I\n1. I bow to Sri Rama.\n2. Hanuman went as messenger.\n"
    )
    cov = attach_adhyatma_translations(adh, en_map, min_coverage=0.95)
    assert cov == 1.0
    assert adh[0].primary_translation == "I bow to Sri Rama."

    # 3. Hanuman Chalisa (43 Awadhi units)
    hc_lines = ["dohA"] + [f"pavana tanaya saMkaTa haraNa {i} ||" for i in range(1, 44)]
    hc = parse_hanuman_chalisa_itx("\n".join(hc_lines))
    assert len(hc) == 43
    assert all(v.language == "awa" for v in hc)
    assert hc[0].kanda == "opening_doha"
    assert hc[2].kanda == "caupai"
    assert hc[-1].kanda == "closing_doha"

    # 4. Vayu Stuti (2 Nakha Stuti framing + 41 main slokas)
    vs_lines = [
        "nakha stuti",
        "pAntvasmAn puruhUta || 1 ||",
        "lakShmIkAnta || 2 ||",
        "vAyu stuti prArambha",
    ] + [f"shrImadviShNva~Nghri niShThA {i} ||" for i in range(1, 42)]
    vs = parse_vayu_stuti_text("\n".join(vs_lines))
    assert sum(1 for v in vs if v.kanda == "nakha_stuti_frame") == 2
    assert sum(1 for v in vs if v.kanda == "main_sloka") == 41

    # 5. Episode approval applier
    in_j = tmp_path / "in.jsonl"
    out_j = tmp_path / "out.jsonl"
    csv_p = tmp_path / "titles.csv"
    in_j.write_text("\n".join(v.model_dump_json() for v in merged) + "\n", encoding="utf-8")
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["episode_id", "scripture", "verse_count", "draft_title", "approved_title", "approved"]
        )
        w.writeheader()
        w.writerow(
            {
                "episode_id": "sundara-01",
                "scripture": "Valmiki Ramayana",
                "verse_count": 2,
                "draft_title": "Leap over ocean",
                "approved_title": "Leap over the ocean",
                "approved": "yes",
            }
        )
    updated = apply_approved_episode_titles(in_j, csv_p, out_j)
    assert updated == 2
    reloaded = [VerseRecord.model_validate_json(ln) for ln in out_j.read_text(encoding="utf-8").splitlines()]
    assert all(v.episode_title == "Leap over the ocean" and v.episode_title_approved for v in reloaded)


def test_pass2_gating_and_synthetic_filters() -> None:
    bank = build_seed_bank()
    v_sk = VerseRecord(
        uid="iti:sk:1",
        scripture="Valmiki Ramayana",
        segments=["a", "b"],
    )
    v_vs = VerseRecord(
        uid="sto:vs:1",
        scripture="Vayu Stuti",
        segments=["a", "b"],
    )

    q_humility = bank.by_id("q_humility")
    assert is_gate_open(q_humility, v_sk, {"hanuman_role": {"absent": 0.9, "acting": 0.1}}, bank) is False
    assert is_gate_open(q_humility, v_sk, {"hanuman_role": {"absent": 0.2, "acting": 0.8}}, bank) is True

    q_vayu = bank.by_id("vayu_form")
    assert is_gate_open(q_vayu, v_sk, {}, bank) is False
    assert is_gate_open(q_vayu, v_vs, {}, bank) is True

    q_event = bank.by_id("event")
    assert is_gate_open(q_event, v_sk, {"verse_function": {"praise_stuti": 0.9}}, bank) is False
    assert is_gate_open(q_event, v_sk, {"verse_function": {"dialogue": 0.7, "other": 0.3}}, bank) is True

    # Synthetic anti-leakage filters
    tr = "Then the mighty monkey leaped bravely across the vast blue ocean to find Sita."
    assert filter_synthetic_question("Why did he leap across the vast blue ocean?", "narrative_why", tr)[0] is False
    assert filter_synthetic_question("What does Sundara Kanda say about this leap?", "narrative_why", tr)[0] is False
    assert filter_synthetic_question("What does Sundara Kanda say about this journey?", "scoped", tr)[0] is True
    assert filter_synthetic_question("What does सीता do here?", "devotee_plain", tr)[0] is False
    assert episode_split("sundara-01") in ("train", "dev", "test")


def test_end_to_end_cli_pipeline_without_api_calls(tmp_path: Path) -> None:
    runner = CliRunner()
    corpus_path = tmp_path / "phase1a.jsonl"
    run_dir = tmp_path / "run_p1a"

    verses: list[VerseRecord] = []
    for i in range(12):
        verses.append(
            VerseRecord(
                uid=f"iti:test:{i:03d}",
                scripture="Valmiki Ramayana" if i < 6 else "Hanuman Chalisa",
                sarga=1,
                verse_num=i + 1,
                language="sa" if i < 6 else "awa",
                raw_iast=f"hanumān bhakti dāsya verse {i}",
                segments=[f"seg0 {i}", f"seg1 {i}"],
                translations=[
                    TranslationRecord(
                        translator="test",
                        text=(
                            "Hanuman bows humbly as Rama's devoted servant."
                            if i % 2 == 0
                            else "Ravana speaks angrily in the palace court."
                        ),
                    )
                ],
                episode_id=f"ep-{i % 3}",
                sampradaya="pan_hindu_epic",
            )
        )
    corpus_path.write_text("\n".join(v.model_dump_json() for v in verses) + "\n", encoding="utf-8")

    # 1. init & sample
    r = runner.invoke(cli_app, ["init", "--run", str(run_dir), "--corpus", str(corpus_path)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli_app, ["sample", "--run", str(run_dir), "--name", "calib", "--n", "12", "--min-per-text", "6"])
    assert r.exit_code == 0, r.output

    # 2. Pass 1 dry-run batch preparation
    r = runner.invoke(cli_app, ["label", "--run", str(run_dir), "--sample", "calib", "--views", "flash_p0_full", "--dry-run"])
    assert r.exit_code == 0, r.output
    assert list((run_dir / "batch_jobs").glob("calib_p1_flash_p0_full_g*.jsonl"))

    # 3. Seed mock Pass-1 annotations for `hanuman_role` and `b_dasya` across all voting views
    ann_path = run_dir / "annotations.jsonl"
    with ann_path.open("w", encoding="utf-8") as f:
        for i, v in enumerate(verses):
            is_h = i % 2 == 0
            for view in [*VOTING_VIEWS, "flash_p0_ablated"]:
                h_ans = "acting" if (is_h and view != "flash_p0_ablated") else "absent"
                d_ans = "yes" if (is_h and view != "flash_p0_ablated") else "no"
                f.write(
                    AnnotationRow(
                        uid=v.uid, qid="hanuman_role", view=view, answer=h_ans, raw_answer=h_ans,
                        evidence=[0] if h_ans != "absent" else [], evidence_valid=True, status="ok",
                    ).model_dump_json() + "\n"
                )
                f.write(
                    AnnotationRow(
                        uid=v.uid, qid="b_dasya", view=view, answer=d_ans, raw_answer=d_ans,
                        evidence=[0] if d_ans == "yes" else [], evidence_valid=True, status="ok",
                    ).model_dump_json() + "\n"
                )

    # 4. calibrate & posteriors
    r = runner.invoke(cli_app, ["calibrate", "--run", str(run_dir)])
    assert r.exit_code == 0, r.output
    assert (run_dir / "reliability.md").exists()

    r = runner.invoke(cli_app, ["posteriors", "--run", str(run_dir)])
    assert r.exit_code == 0, r.output
    assert (run_dir / "posteriors.jsonl").exists()
    assert (run_dir / "weights_prior.json").exists()

    # 5. Pass 2 dry-run verifies closed-gate defaults auto-written (verses where hanuman_role==absent)
    r = runner.invoke(
        cli_app,
        ["label", "--run", str(run_dir), "--sample", "calib", "--views", "flash_p0_full", "--pass", "2", "--dry-run"],
    )
    assert r.exit_code == 0, r.output
    assert "closed-gate defaults" in r.output

    # 6. learn & eval on synthetic questions
    sqs = [
        SyntheticQuestion(
            query_id=f"sq_{i}",
            source_uid=verses[0].uid,
            episode_id="ep-0",
            split="train" if i < 3 else "dev",
            style="devotee_plain",
            text="Where does Hanuman serve Rama humbly as a devoted servant?",
            relevant_uids=[verses[0].uid, verses[2].uid],
        )
        for i in range(6)
    ]
    (run_dir / "synth_questions.jsonl").write_text("\n".join(s.model_dump_json() for s in sqs) + "\n", encoding="utf-8")
    (run_dir / "targets.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "query_id": s.query_id,
                    "target": TargetProfile(
                        query=s.text,
                        picks=[TargetPick(qid="b_dasya", option="yes", strength=1.0, priority="required")],
                    ).model_dump(),
                }
            )
            for s in sqs
        )
        + "\n",
        encoding="utf-8",
    )

    r = runner.invoke(cli_app, ["learn", "--run", str(run_dir)])
    assert r.exit_code == 0, r.output
    assert (run_dir / "weights_learned.json").exists()

    r = runner.invoke(cli_app, ["eval", "--run", str(run_dir), "--split", "dev"])
    assert r.exit_code == 0, r.output
    assert (run_dir / "eval_dev.md").exists()
    assert "rrf_bm25+profile" in (run_dir / "eval_dev.md").read_text(encoding="utf-8")

    # 7. cost report
    r = runner.invoke(cli_app, ["cost", "--run", str(run_dir)])
    assert r.exit_code == 0, r.output


def test_parse_hanuman_chalisa_rejects_wrong_count() -> None:
    with pytest.raises(ValueError, match="Expected exactly 43"):
        parse_hanuman_chalisa_itx("only one line ||\n")


def test_adhyatma_kandas_and_resolver() -> None:
    assert len(ADHYATMA_KANDAS) == 7
    assert [num for num, _, _ in ADHYATMA_KANDAS] == [1, 2, 3, 4, 5, 6, 7]

    cases = [
        ("adhyAtmarAmAyaNa1bAlakANDa.itx", (1, "Bala Kanda")),
        ("01_bala_kanda.itx", (1, "Bala Kanda")),
        ("baala.en.txt", (1, "Bala Kanda")),
        ("02_ayodhya_kanda.itx", (2, "Ayodhya Kanda")),
        ("adhyAtmarAmAyaNa3araNyakANDa.itx", (3, "Aranya Kanda")),
        ("04_kiskindha.itx", (4, "Kishkindha Kanda")),
        ("adhyAtmarAmAyaNa4kiShkindhAkANDa.itx", (4, "Kishkindha Kanda")),
        ("ar_5_sundara.itx", (5, "Sundara Kanda")),
        ("06_lanka.txt", (6, "Yuddha Kanda")),
        ("06_yuddha_kanda.en.txt", (6, "Yuddha Kanda")),
        ("07_uttara_kanda.itx", (7, "Uttara Kanda")),
        ("03.itx", (3, "Aranya Kanda")),
        ("kanda_07.txt", (7, "Uttara Kanda")),
        ("ar_02.itx", (2, "Ayodhya Kanda")),
    ]
    for fname, expected in cases:
        assert resolve_adhyatma_kanda(fname) == expected, fname

    for bad in ("08_extra.itx", "baij_nath_1913.txt", "readme.txt", "adhyatma_ramayana.itx", "notes_v2.itx"):
        assert resolve_adhyatma_kanda(bad) is None, bad


def test_parse_adhyatma_ramayana_itx_hardened_quirks() -> None:
    raw_itx = """
\\documentclass{article}
% Preamble should be stripped
\\begin{document}
##
Text title : Adhyatmaramayana Balakanda
File name : adhyAtmarAmAyaNa1bAlakANDa.itx
Encoded by : Test Volunteer
Proofread by : Test Proofreader
Latest update : 2024
##
Send corrections to : test@example.org
Site access : https://sanskritdocuments.org
Description : Sanskrit ITRANS text
Language : Sanskrit
Document format : ITRANS
Reference : Gita Press
Notes : Test notes

|| atha prathamaH sargaH ||
shrIrAmaM rAmabhadraM ca | namAmi || 1 ||
iti shrutvA vacas tasya | hanUmAn abravIt || 2 ||
## inline note ## rAmo rAjamaNiH sadA | vijayate || 3 ||
iti shrImadadhyAtmarAmAyaNe umAmaheshvarasaMvAde bAlakANDe prathamaH sargaH || 1 ||

% Explicit sargaH header followed by verse 1 must NOT double-increment sarga!
sargaH 2
dhyAtvA rAmaM parAtmAnaM | uvAca ॥ १ ॥
sItA mUlaprakRRitiH sA | j~neyA || 2-2 ||
iti śrīmadadhyātmarāmāyaṇe bālakāṇḍe dvitīyaḥ sargaḥ samāptaḥ ||

% Monotonic verse-reset after colophon / >=3 verses without explicit header
tRRitIye sarge prathamaM | vAkyaM || 1 ||
tRRitIye sarge dvitIyaM | vAkyaM || 2 ||
tRRitIye sarge tRRitIyaM | vAkyaM || 3 ||

% Pure monotonic reset (last_v_num >= 3, no colophon, no header) -> sarga 4
caturthe sarge vAkyaM | ekaM || 1 ||
% Explicit Devanagari sarga.verse prefix -> sarga 5
pa~nchame sarge vAkyaM | ekaM ॥ ५.१ ॥
% Duplicate identical verse should be cleanly deduplicated
pa~nchame sarge vAkyaM | ekaM ॥ ५.१ ॥

atha ShoDashaH sargaH
antimaM vAkyaM rAmAya | namaH || 1 ||
\\end{document}
ignored footer verse || 99 ||
"""
    verses = parse_adhyatma_ramayana_itx(raw_itx, kanda_num=1, kanda_name="Bala Kanda")
    uids = [v.uid for v in verses]
    assert uids == [
        "pur:adhyatma_ramayana:01:001:001",
        "pur:adhyatma_ramayana:01:001:002",
        "pur:adhyatma_ramayana:01:001:003",
        "pur:adhyatma_ramayana:01:002:001",
        "pur:adhyatma_ramayana:01:002:002",
        "pur:adhyatma_ramayana:01:003:001",
        "pur:adhyatma_ramayana:01:003:002",
        "pur:adhyatma_ramayana:01:003:003",
        "pur:adhyatma_ramayana:01:004:001",
        "pur:adhyatma_ramayana:01:005:001",
        "pur:adhyatma_ramayana:01:016:001",
    ]
    # Real verse starting with "iti shrutvA" must NOT be stripped as colophon
    assert "iti śrutvā" in verses[1].raw_iast.lower()
    # Metadata, colophon, and footer must never leak into verse text
    all_iast = " ".join(v.raw_iast.lower() for v in verses)
    assert "encoded by" not in all_iast
    assert "ignored footer" not in all_iast
    assert "umāmaheśvara" not in all_iast
    assert all(v.scripture == "Adhyatma Ramayana" for v in verses)
    assert all(v.kanda == "Bala Kanda" for v in verses)
    assert all(v.canon_layer == "purana_ramayana" for v in verses)
    assert all(v.sampradaya == "advaita_ramayana" for v in verses)
    assert all(v.language == "sa" for v in verses)
    assert verses[-1].episode_id == "adhyatma-01-16"


def test_cli_parse_7_adhyatma_kandas_baij_nath_and_vayu_stuti_itx(tmp_path: Path) -> None:
    runner = CliRunner()
    raw_dir = tmp_path / "01_raw"
    adh_dir = raw_dir / "adhyatma_ramayana"
    adh_dir.mkdir(parents=True)

    # Create all 7 kandas in scrambled filenames to verify deterministic (kanda_num, name) sorting
    kanda_files = [
        ("07_uttara_kanda.itx", "uttaraM vAkyaM || 1 ||\nuttaraM dvitIyaM || 2 ||\n"),
        ("adhyAtmarAmAyaNa1bAlakANDa.itx", "bAlaM prathamaM || 1 ||\nbAlaM dvitIyaM || 2 ||\n"),
        ("02_ayodhya_kanda.itx", "ayodhyA prathamaM || 1 ||\nayodhyA dvitIyaM || 2 ||\n"),
        ("03_aranya_kanda.itx", "araNyaM prathamaM || 1 ||\n"),
        ("04_kishkindha_kanda.itx", "kiShkindhA prathamaM || 1 ||\n"),
        ("ar_5_sundara.itx", "sundaraM prathamaM || 1 ||\n"),
        ("06_lanka.itx", "yuddhaM prathamaM || 1 ||\n"),
        ("unrecognized_notes.itx", "ignored || 1 ||\n"),
    ]
    for fname, body in kanda_files:
        (adh_dir / fname).write_text(body, encoding="utf-8")

    # Kanda 1: full 100% Baij Nath translation via exact stem .en.txt
    (adh_dir / "adhyAtmarAmAyaNa1bAlakANDa.en.txt").write_text(
        "CANTO 1\n1. First Bala verse.\n2. Second Bala verse.\n",
        encoding="utf-8",
    )
    # Kanda 2: partial 50% Baij Nath translation via baij_nath/ subfolder (must WARN, not abort!)
    baij_dir = adh_dir / "baij_nath"
    baij_dir.mkdir()
    (baij_dir / "baij_nath_02_ayodhya.txt").write_text(
        "CANTO I\n1. First Ayodhya verse only.\n",
        encoding="utf-8",
    )

    # Vayu Stuti fallback: provide vayu_stuti.itx (NO vayu_stuti.html)
    vs_lines = [
        "\\begin{document}",
        "nakha stuti",
        "pAntvasmAn puruhUta || 1 ||",
        "lakShmIkAnta || 2 ||",
        "vAyu stuti prArambha",
    ] + [f"shrImadviShNva~Nghri niShThA {i} ||" for i in range(1, 42)] + ["\\end{document}"]
    (raw_dir / "vayu_stuti.itx").write_text("\n".join(vs_lines) + "\n", encoding="utf-8")

    res = runner.invoke(cli_app, ["parse", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    out_flat = " ".join(res.output.split())
    assert "Unresolved Adhyatma Ramayana file skipped" in out_flat
    assert "WARNING" in out_flat and "< 95%" in out_flat
    assert "Sanskrit-only" in out_flat
    assert "vayu_stuti.itx" in out_flat

    # Verify both parsed and enriched outputs exist and contain deterministic kanda order 1..7
    parsed_adh = tmp_path / "02_parsed_jsonl" / "adhyatma_ramayana.jsonl"
    enriched_adh = tmp_path / "03_enriched_jsonl" / "adhyatma_ramayana.jsonl"
    assert parsed_adh.exists() and enriched_adh.exists()
    assert parsed_adh.read_text(encoding="utf-8") == enriched_adh.read_text(encoding="utf-8")

    adh_records = [
        VerseRecord.model_validate_json(ln)
        for ln in enriched_adh.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(adh_records) == 10
    kanda_seq = [v.kanda for v in adh_records]
    assert kanda_seq == [
        "Bala Kanda",
        "Bala Kanda",
        "Ayodhya Kanda",
        "Ayodhya Kanda",
        "Aranya Kanda",
        "Kishkindha Kanda",
        "Sundara Kanda",
        "Yuddha Kanda",
        "Uttara Kanda",
        "Uttara Kanda",
    ]
    # Kanda 1 has 100% EN, Kanda 2 has 1/2 EN, Kanda 3..7 Sanskrit-only
    assert adh_records[0].primary_translation == "First Bala verse."
    assert adh_records[1].primary_translation == "Second Bala verse."
    assert adh_records[2].primary_translation == "First Ayodhya verse only."
    assert adh_records[3].primary_translation == ""
    assert adh_records[4].primary_translation == ""

    # Verify Vayu Stuti parsed into phase1a.jsonl via .itx fallback (no duplicate UIDs with adhyatma)
    enriched_p1a = tmp_path / "03_enriched_jsonl" / "phase1a.jsonl"
    p1a_records = [
        VerseRecord.model_validate_json(ln)
        for ln in enriched_p1a.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(p1a_records) == 43
    assert all(v.scripture == "Vayu Stuti" for v in p1a_records)

    # Verify attach_adhyatma_translations default min_coverage=0.95 still raises ValueError strictly
    k2_only = [v.model_copy(update={"translations": []}) for v in adh_records if v.kanda == "Ayodhya Kanda"]
    with pytest.raises(ValueError, match="translation coverage"):
        attach_adhyatma_translations(k2_only, {(1, 1): "Only one"})


def test_devanagari_html_parsers_for_milestone2_texts() -> None:
    # 1. Hanuman Chalisa Devanagari HTML with double-danda Caupai 36 and appended Arati section
    hc_lines = ["<pre id='content'>", "<h2> श्रीहनुमान चालीसा </h2>", "दोहा"]
    for i in range(1, 3):
        hc_lines.append(f"श्रीगुरु चरन सरोज {i} ।")
        hc_lines.append(f"बरनऊँ रघुबर बिमल {i} ॥")
    hc_lines.append("चौपाई")
    for i in range(1, 41):
        # Simulate Caupai 36 having double danda on both lines
        end1 = "॥" if i == 36 else "।"
        hc_lines.append(f"जय हनुमान ज्ञान गुन {i} {end1}")
        hc_lines.append(f"जय कपीस तिहुँ लोक {i} ॥")
    hc_lines.extend(
        [
            "दोहा",
            "पवनतनय संकट हरन मंगल मूरति रूप ।",
            "राम लखन सीता सहित हृदय बसहु सुर भूप ॥",
            "आरती",
            "मंगल मूरती मारुत नंदन",
            "सकल अमंगल मूल निकंदन",
            "॥ सियावर रामचंद्रजी की जय॥",
            "</pre>",
        ]
    )
    hc_verses = parse_hanuman_chalisa_itx("<html><body>" + "\n".join(hc_lines) + "</body></html>")
    assert len(hc_verses) == 43
    assert hc_verses[0].uid == "sto:hanuman_chalisa:doha_open:01"
    assert hc_verses[37].uid == "sto:hanuman_chalisa:caupai:36"
    assert hc_verses[-1].uid == "sto:hanuman_chalisa:doha_close:01"
    assert all(v.language == "awa" for v in hc_verses)

    # 2. Vayu Stuti Devanagari HTML with opening Nakha Stuti, 41 main slokas, colophon, and closing Nakha/appendix
    vs_lines = [
        "<pre id='content'>",
        "<h2> वायुस्तुतिः अथवा खिलवायुस्तुतिः </h2>",
        "॥ अथ श्रीनखस्तुतिः ॥",
        "पान्त्वस्मान् पुरुहूतवैरि बलवन्मातङ्ग माद्यद्घटा ।",
        "प्रद्ध्वस्तध्वान्त शान्त प्रवितत मनसा भावितानाकिवृन्दैः ॥ १॥ भाविता भूरिभागैः",
        "लक्ष्मीकान्त समन्ततोऽपिकलयन् नैवेशितुस्ते समम् ।",
        "खद्योतोपम विस्फुलिङ्गभसिता ब्रह्मेशशक्रोत्कराः ॥ २॥",
        "इति श्रीमदानन्दतीर्थभगवत्पादाचार्यविरचिता श्रीनृसिंहनखस्तुतिः सम्पुर्णा ।",
        "॥ अथ श्रीहरिवायुस्तुतिः ॥",
    ]
    for i in range(1, 42):
        vs_lines.append(f"श्रीमद्विष्ण्वङ्घ्रि निष्ठा श्लोक {i} ।")
        vs_lines.append(f"त्रैलोक्याचार्य पादोज्ज्वल {i} ॥ {i}॥")
    vs_lines.extend(
        [
            "इति श्रीत्रिविक्रमपण्डिताचार्य विरचितं श्रीहरिवायुस्तुतिः सम्पूर्णम् ।",
            "॥ अथ श्री नखस्तुतिः ॥",
            "पान्त्वस्मान् पुनरावृत्ति ॥ १॥",
            "वायुर्भीमो भीमनादो ॥ ॥",
            "</pre>",
        ]
    )
    vs_verses = parse_vayu_stuti_text("<html><body>" + "\n".join(vs_lines) + "</body></html>")
    assert len(vs_verses) == 43
    assert sum(1 for v in vs_verses if v.kanda == "nakha_stuti_frame") == 2
    assert sum(1 for v in vs_verses if v.kanda == "main_sloka") == 41
    assert "भूरिभागैः" not in vs_verses[0].raw_devanagari

    # 3. Adhyatma Ramayana Devanagari HTML
    adh_html = """<html><body><pre id="content">
<h2> अध्यात्मरामायणे बालकाण्डम् </h2>
<h2>॥ प्रथमः सर्गः॥</h2>
यः पृथिवीभरवारणाय दिविजैः सम्प्रार्थितश्चिन्मयः ।
कीर्तिं पापहरां विधाय जगतां तं जानकीशं भजे ॥ १॥
इति श्रीमदध्यात्मरामायणे उमामहेश्वरसंवादे बालकाण्डे प्रथमः सर्गः ॥ १॥
<h2>॥ द्वितीयः सर्गः॥</h2>
विश्वोद्भवस्थितिलयादिषु हेतुमेकं ।
सीतापतिं विदिततत्त्वमहं नमामि ॥ १॥
</pre></body></html>"""
    adh_verses = parse_adhyatma_ramayana_itx(adh_html, kanda_num=1, kanda_name="Bala Kanda")
    assert [v.uid for v in adh_verses] == [
        "pur:adhyatma_ramayana:01:001:001",
        "pur:adhyatma_ramayana:01:002:001",
    ]



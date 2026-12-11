"""End-to-end tests for all 4 Phase 1a parsers, Pass 2 gating, synthetic filters, and full CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pipelines.draft_episodes import apply_approved_episode_titles
from pipelines.parse_and_align import (
    attach_adhyatma_translations,
    merge_aligned_sundara_kanda,
    parse_adhyatma_ramayana_itx,
    parse_baij_nath_translations,
    parse_gretil_sundara_kanda,
    parse_hanuman_chalisa_itx,
    parse_valmiki_net_sarga_html,
    parse_vayu_stuti_text,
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

"""Shared offline fixtures and synthetic data builders for Bhakti Agent E2E tests (Tiers 1-4).

Strict invariants:
- 100% offline: zero network, Gemini API, Qdrant, Neon, or Cloud Run calls.
- Zero top-level imports of Milestone 1-4 modules/symbols (`bhakti_eval`, `profile_embed.verbatim`,
  `tokenize_bm25_terms`, `resolve_adhyatma_kanda`, `ADHYATMA_KANDAS`) so `--collect-only` works
  cleanly across parallel implementation tracks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from profile_embed.models import AnnotationRow, TranslationRecord, VerseRecord
from profile_embed.seed import build_seed_bank

REPO_ROOT = Path(__file__).resolve().parents[1]

BASELINE_24_EVAL_IDS: tuple[str, ...] = (
    "direct_ashoka_signet_ring",
    "direct_hanuman_humility_servant",
    "direct_sita_chudamani_token",
    "direct_lanka_burning_remorse",
    "direct_chalisa_sun_fruit",
    "direct_adhyatma_rama_tattva",
    "guidance_stress_and_trouble",
    "guidance_overcoming_despair",
    "guidance_anger_emotional_control",
    "guidance_chalisa_fear_protection",
    "guidance_chalisa_illness_suffering",
    "guidance_service_without_ego",
    "sampradaya_vayu_vs_adhyatma_nature",
    "sampradaya_three_avataras_vayu",
    "sampradaya_rama_valmiki_vs_adhyatma",
    "sampradaya_chalisa_vs_vayu_stuti",
    "sanskrit_anirveda_prosperity",
    "sanskrit_dasoham_kosalendrasya",
    "phalashruti_chalisa_hundred_recitations",
    "phalashruti_vayu_stuti_recitation",
    "folklore_sindoor_body",
    "folklore_panchamukhi_ahiravana",
    "folklore_chest_tearing_rama_sita",
    "out_of_scope_modern_medical_dosage",
)

SEVEN_ADHYATMA_KANDA_SPECS: tuple[tuple[int, str, str], ...] = (
    (1, "Bala Kanda", "01_bala_kanda.itx"),
    (2, "Ayodhya Kanda", "02_ayodhya_kanda.itx"),
    (3, "Aranya Kanda", "03_aranya_kanda.itx"),
    (4, "Kishkindha Kanda", "04_kishkindha_kanda.itx"),
    (5, "Sundara Kanda", "05_sundara_kanda.itx"),
    (6, "Yuddha Kanda", "06_yuddha_kanda.itx"),
    (7, "Uttara Kanda", "07_uttara_kanda.itx"),
)

_DEV_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


class E2EBuilders:
    """Deterministic synthetic corpus, pipeline run-dir, and ADK trace builders."""

    baseline_24_eval_ids: tuple[str, ...] = BASELINE_24_EVAL_IDS
    seven_adhyatma_kanda_specs: tuple[tuple[int, str, str], ...] = SEVEN_ADHYATMA_KANDA_SPECS

    @staticmethod
    def make_verse(
        uid: str,
        *,
        scripture: str = "Valmiki Ramayana",
        kanda: str = "Sundara Kanda",
        sarga: int = 1,
        verse_num: int = 1,
        language: str = "sa",
        raw_devanagari: str = "अनिर्वेदः श्रियो मूलमनिर्वेदः परं सुखम् ॥",
        raw_iast: str = "anirvedaḥ śriyo mūlam | anirvedaḥ paraṃ sukham ||",
        translation: str = "Freedom from despair is the root of prosperity and supreme happiness.",
        translator: str = "Test Translator",
        episode_id: str = "sundara-01",
        canon_layer: str = "itihasa",
        sampradaya: str = "pan_hindu_epic",
        segments: list[str] | None = None,
    ) -> VerseRecord:
        segs = segments if segments is not None else [
            p.strip() for p in raw_iast.replace("||", "|").split("|") if p.strip()
        ]
        translations = (
            [TranslationRecord(translator=translator, text=translation)] if translation else []
        )
        return VerseRecord(
            uid=uid,
            scripture=scripture,
            kanda=kanda,
            sarga=sarga,
            verse_num=verse_num,
            language=language,  # type: ignore[arg-type]
            raw_devanagari=raw_devanagari,
            raw_iast=raw_iast,
            segments=segs or ["placeholder pada"],
            translations=translations,
            episode_id=episode_id,
            canon_layer=canon_layer,
            sampradaya=sampradaya,
        )

    @staticmethod
    def make_gretil_sundara_text(n_verses: int = 6, sarga: int = 12) -> str:
        """Build synthetic GRETIL BORI Sundara Kanda raw text (`R_5,SSS.VVV`)."""
        sample_pairs = [
            (
                "anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham",
                "anirvedo hi satataṃ sarvārtheṣu pravartakaḥ",
            ),
            (
                "cūḍāmaṇiṃ dadau sītā hanūmate mahātmane",
                "abhijñānaṃ tu rāmasya citrakūṭe yathā purā",
            ),
            (
                "laṅkāyāṃ dagdhāyāṃ sītāyāḥ śokam āpnoti mārutiḥ",
                "krodhena me mahān doṣaḥ kṛto vai jānakiṃ prati",
            ),
            (
                "dāso'haṃ kosalendrasya rāmasyākliṣṭakarmaṇaḥ",
                "hanūmān śatrusainyānāṃ nihantā mārutātmajaḥ",
            ),
            (
                "aṅgulīyam idaṃ devi rāmanāmāṅkitaṃ śubham",
                "pratyayārthaṃ tavānītaṃ tena dattam mahātmanā",
            ),
            (
                "krodhaṃ jayati yaḥ śūraḥ sa vai paṇḍita ucyate",
                "tasmāt krodho na kartavyaḥ kāryasiddhim abhīpsatā",
            ),
        ]
        lines: list[str] = []
        for idx in range(1, n_verses + 1):
            p1, p2 = sample_pairs[(idx - 1) % len(sample_pairs)]
            lines.append(f"R_5,{sarga:03d}.{idx:03d}a {p1}")
            lines.append(f"R_5,{sarga:03d}.{idx:03d}b {p2}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def make_adhyatma_itx(
        *,
        kanda_title: str = "sundarakANDaH",
        sargas: int = 2,
        verses_per_sarga: int = 3,
        use_devanagari_digits: bool = False,
        use_sarga_dot_verse: bool = False,
        use_ordinal_sargas: bool = False,
        omit_sarga_headers: bool = False,
        include_preamble_and_colophon: bool = True,
        topic_token: str = "rAmatattvam",
    ) -> str:
        """Build synthetic Adhyatma Ramayana ITX content exercising real ITX features."""
        ordinals = [
            "prathamaH",
            "dvitIyaH",
            "tRRitIyaH",
            "chaturthaH",
            "pa~nchamaH",
        ]
        lines: list[str] = []
        if include_preamble_and_colophon:
            lines.extend(
                [
                    "% Encoded in ITRANS for Adhyatma Ramayana",
                    "% Text title: Adhyatma Ramayana",
                    "\\documentclass{article}",
                    "\\begin{document}",
                    f"##shrI adhyAtmarAmAyaNa {kanda_title}##",
                    "shrIgaNeshAya namaH |",
                ]
            )
        for s in range(1, sargas + 1):
            if not omit_sarga_headers:
                if use_ordinal_sargas:
                    ord_word = ordinals[(s - 1) % len(ordinals)]
                    lines.append(f"atha {ord_word} sargaH |")
                else:
                    lines.append(f"sargaH {s}")
            for v in range(1, verses_per_sarga + 1):
                if use_sarga_dot_verse:
                    end_mark = f"|| {s}.{v} ||"
                elif use_devanagari_digits:
                    dev_v = str(v).translate(_DEV_DIGITS)
                    end_mark = f"॥ {dev_v} ॥"
                else:
                    end_mark = f"|| {v} ||"
                lines.append(
                    f"shrIrAmaH paramAtmA cha {topic_token} sarga{s} shloka{v} |"
                )
                lines.append(
                    f"mAyAtItaM paraM brahma bhaktyA jAnAti sAdhakaH {end_mark}"
                )
            if include_preamble_and_colophon:
                lines.append(
                    f"iti shrImadadhyAtmarAmAyaNe umAmaheshvarasaMvAde {kanda_title} "
                    f"{ordinals[(s - 1) % len(ordinals)]} sargaH samAptaH ||"
                )
        if include_preamble_and_colophon:
            lines.append("\\end{document}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def make_baij_nath_text(
        *,
        sargas: int = 2,
        verses_per_sarga: int = 3,
        coverage_fraction: float = 1.0,
        label_prefix: str = "Rama is the supreme Self beyond maya",
    ) -> str:
        """Build synthetic Lala Baij Nath (1913) English translation text."""
        lines: list[str] = []
        total = sargas * verses_per_sarga
        limit = round(total * coverage_fraction)
        emitted = 0
        for s in range(1, sargas + 1):
            lines.append(f"CANTO {s}")
            for v in range(1, verses_per_sarga + 1):
                if emitted >= limit:
                    break
                lines.append(f"{v}. {label_prefix} (canto {s}, verse {v}).")
                emitted += 1
        return "\n".join(lines) + "\n"

    @staticmethod
    def make_hanuman_chalisa_itx(*, total_units: int = 43) -> str:
        """Build valid 43-unit (or malformed N-unit) Hanuman Chalisa ITX."""
        lines = [
            "% Hanuman Chalisa synthetic ITX",
            "\\begin{document}",
            "shrI hanumAna chAlIsA",
            "dohA",
        ]
        for idx in range(1, total_units + 1):
            if idx == 3:
                lines.append("chaupAI")
            elif idx == 43:
                lines.append("dohA")
            if idx == 20:
                lines.append(
                    "yuga sahasra yojana para bhAnu | lIlyo tAhi madhura phala jAnu ||"
                )
            elif idx == 39:
                lines.append(
                    "jo shata bAra pATha kara koI | chhUTahi bandi mahAsukha hoI ||"
                )
            elif idx == 27:
                lines.append(
                    "nAsai roga harai saba pIrA | japata nirantara hanumata bIrA ||"
                )
            elif idx == 38:
                lines.append(
                    "saMkaTa kaTai miTai saba pIrA | jo sumirai hanumata balabIrA ||"
                )
            else:
                lines.append(
                    f"jaya hanumAna j~nAna guNa sAgara pada{idx} | "
                    f"rAma dUta atulita baladhAmA pada{idx} ||"
                )
        lines.append("\\end{document}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def make_vayu_stuti_text(*, as_html: bool = False, main_slokas: int = 41) -> str:
        """Build valid Vayu Stuti ITX or HTML (2 Nakha Stuti framing + 41 main slokas)."""
        body_lines = [
            "% Trivikrama Pandita Vayu Stuti",
            "shrI nakha stuti",
            "pAntvasmAn puruhUtavairibalavan mAta~NgamAdyadghaTA | nakha stuti frame one || 1 ||",
            "pAntvasmAn harinakha tejasi vishvaM virAjate | nakha stuti frame two || 2 ||",
            "vAyu stuti prArambha",
        ]
        for idx in range(1, main_slokas + 1):
            if idx == 1:
                body_lines.append(
                    "shrImadviShNva~NghriniShThAtiguNaguru tamaH mukhyaprANa vAyu | "
                    "prathamaM hanumAn dvitIyaM bhImaH tRRitIyaM madhvaH || 1 ||"
                )
            elif idx >= 39:
                body_lines.append(
                    f"phalashruti vAyustuti pAThAt haribhaktiM labhate sloka{idx} | "
                    f"trivikramapaNDita virachitA stutiH || {idx} ||"
                )
            else:
                body_lines.append(
                    f"namo vAyave mukhyaprANAya viShNubhaktAya sloka{idx} | "
                    f"hanumadbhImamadhvarUpAya mahAbalAya || {idx} ||"
                )
        text = "\n".join(body_lines) + "\n"
        if as_html:
            return f"<html><body><pre>{text}</pre></body></html>"
        return text

    @classmethod
    def populate_raw_data_dir(
        cls,
        data_dir: Path,
        *,
        include_sundara: bool = True,
        include_chalisa: bool = True,
        include_vayu_html: bool = True,
        include_vayu_itx: bool = False,
        adhyatma_kandas: list[tuple[int, str, str]] | None = None,
        adhyatma_with_txt: set[int] | None = None,
        adhyatma_sargas: int = 2,
        adhyatma_verses_per_sarga: int = 2,
    ) -> Path:
        """Populate `<data_dir>/01_raw/` with synthetic Phase 1a scripture sources."""
        raw_dir = data_dir / "01_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        if include_sundara:
            (raw_dir / "gretil_ramayana.txt").write_text(
                cls.make_gretil_sundara_text(n_verses=6), encoding="utf-8"
            )
        if include_chalisa:
            (raw_dir / "hanuman_chalisa.itx").write_text(
                cls.make_hanuman_chalisa_itx(total_units=43), encoding="utf-8"
            )
        if include_vayu_html:
            (raw_dir / "vayu_stuti.html").write_text(
                cls.make_vayu_stuti_text(as_html=True), encoding="utf-8"
            )
        if include_vayu_itx:
            (raw_dir / "vayu_stuti.itx").write_text(
                cls.make_vayu_stuti_text(as_html=False), encoding="utf-8"
            )
        if adhyatma_kandas is not None:
            ad_dir = raw_dir / "adhyatma_ramayana"
            ad_dir.mkdir(parents=True, exist_ok=True)
            txt_kandas = adhyatma_with_txt or set()
            for knum, kname, fname in adhyatma_kandas:
                slug = kname.lower().replace(" ", "")
                (ad_dir / fname).write_text(
                    cls.make_adhyatma_itx(
                        kanda_title=slug,
                        sargas=adhyatma_sargas,
                        verses_per_sarga=adhyatma_verses_per_sarga,
                        topic_token=f"kanda{knum}tattva",
                    ),
                    encoding="utf-8",
                )
                if knum in txt_kandas:
                    txt_name = Path(fname).with_suffix(".txt").name
                    (ad_dir / txt_name).write_text(
                        cls.make_baij_nath_text(
                            sargas=adhyatma_sargas,
                            verses_per_sarga=adhyatma_verses_per_sarga,
                            label_prefix=f"{kname} Rama supreme consciousness",
                        ),
                        encoding="utf-8",
                    )
        return raw_dir

    @staticmethod
    def make_run_dir(
        run_dir: Path,
        verses: list[VerseRecord],
        *,
        mark_repaired_qid: str | None = None,
        mark_dropped_qid: str | None = None,
        populate_all_p1_paraphrases: bool = True,
        labeled_uids: set[str] | None = None,
        partial_labeled_uids: set[str] | None = None,
        prod_view: str = "flash_p0_full",
        create_all_p1_checkpoint: bool = False,
    ) -> Path:
        """Create a realistic pipeline run directory with bank, corpus, and annotations."""
        run_dir.mkdir(parents=True, exist_ok=True)
        bank = build_seed_bank()
        bank.ensure_option_ids()
        if mark_repaired_qid:
            q = bank.by_id(mark_repaired_qid)
            q.status = "repaired"
            q.definition = f"[REPAIRED-M1] {q.definition}"
        if mark_dropped_qid:
            bank.by_id(mark_dropped_qid).status = "dropped"
        if populate_all_p1_paraphrases:
            for q in bank.questions:
                if q.status != "dropped":
                    q.paraphrases["p1"] = f"Paraphrased ({q.qid}): {q.prompt_question}"
        (run_dir / "bank.json").write_text(bank.model_dump_json(indent=2), encoding="utf-8")

        with (run_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
            for v in verses:
                f.write(v.model_dump_json() + "\n")

        active_p1 = [
            q for q in bank.questions if q.status in ("active", "repaired") and q.pass_num == 1
        ]
        ann_rows: list[AnnotationRow] = []
        for uid in sorted(labeled_uids or set()):
            for q in active_p1:
                ann_rows.append(
                    AnnotationRow(
                        uid=uid,
                        qid=q.qid,
                        view=prod_view,
                        answer=q.default_option,
                        raw_answer=q.default_option,
                        evidence=[],
                        evidence_valid=True,
                        status="ok",
                    )
                )
        for uid in sorted(partial_labeled_uids or set()):
            for q in active_p1[:-1]:
                ann_rows.append(
                    AnnotationRow(
                        uid=uid,
                        qid=q.qid,
                        view=prod_view,
                        answer=q.default_option,
                        raw_answer=q.default_option,
                        evidence=[],
                        evidence_valid=True,
                        status="ok",
                    )
                )
        if ann_rows:
            with (run_dir / "annotations.jsonl").open("w", encoding="utf-8") as af:
                for row in ann_rows:
                    af.write(row.model_dump_json() + "\n")

        if create_all_p1_checkpoint:
            jobs_dir = run_dir / "batch_jobs"
            jobs_dir.mkdir(exist_ok=True)
            req_path = jobs_dir / f"all_p1_{prod_view}_g0.jsonl"
            state_path = jobs_dir / f"all_p1_{prod_view}_g0.state.json"
            req_path.write_text('{"key":"existing"}\n', encoding="utf-8")
            state_path.write_text(
                json.dumps(
                    {
                        "job_name": "batches/m1-sundara-complete",
                        "state": "JOB_STATE_SUCCEEDED",
                        "ingested": True,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return run_dir

    @staticmethod
    def make_adk_events(
        *,
        hydrated_verses: list[dict[str, Any]],
        answer_payload: dict[str, Any],
        final_text: str | None = None,
        gate_routes: list[str] | None = None,
        terminal_node: str | None = None,
        active_picks: list[dict[str, Any]] | None = None,
        dropped_picks: list[str] | None = None,
        bm25_hit_count: int = 8,
        profile_hit_count: int = 6,
        thought_text: str = "Checking hydrated verses and sampradaya boundaries before answering.",
        include_answer_agent: bool = True,
        corrupt_answer_json: bool = False,
    ) -> list[dict[str, Any]]:
        """Build synthetic ADK 2.0 `/run` event dicts matching the runtime wire contract."""
        routes = gate_routes if gate_routes is not None else ["PASS"]
        term = terminal_node or ("emit_answer" if routes and routes[-1] == "PASS" else "abstain_or_prune")
        events: list[dict[str, Any]] = [
            {"author": "capture_query", "actions": {"stateDelta": {}}},
            {"author": "profile_group_1", "actions": {"stateDelta": {}}},
            {"author": "profile_group_2", "actions": {"stateDelta": {}}},
            {
                "author": "bm25_retrieve",
                "actions": {"stateDelta": {"temp:bm25_trace": {"hit_count": bm25_hit_count}}},
            },
            {"author": "join_profile", "actions": {"stateDelta": {}}},
            {
                "author": "profile_retrieve",
                "actions": {
                    "stateDelta": {
                        "temp:profile_trace": {
                            "active_picks": active_picks
                            if active_picks is not None
                            else [{"qid": "q_bhakti", "option": "high", "priority": "required"}],
                            "dropped_picks": dropped_picks or [],
                            "hit_count": profile_hit_count,
                        }
                    }
                },
            },
            {"author": "join_hits", "actions": {"stateDelta": {}}},
            {
                "author": "fuse_and_hydrate",
                "actions": {"stateDelta": {"temp:hydrated_verses": hydrated_verses}},
            },
        ]
        if include_answer_agent:
            for attempt_idx, route in enumerate(routes, start=1):
                raw_json = (
                    "{not valid json"
                    if corrupt_answer_json
                    else json.dumps(answer_payload, ensure_ascii=False)
                )
                parts: list[dict[str, Any]] = []
                if thought_text:
                    parts.append({"text": thought_text, "thought": True})
                parts.append({"text": raw_json, "thought": False})
                events.append({"author": "answer_agent", "content": {"parts": parts}})
                events.append(
                    {
                        "author": "citation_gate",
                        "actions": {
                            "stateDelta": {
                                "temp:citation_gate_trace": {
                                    "attempt": attempt_idx,
                                    "route": route,
                                }
                            }
                        },
                    }
                )
        emitted = final_text if final_text is not None else str(answer_payload.get("direct_answer", ""))
        if term:
            events.append(
                {
                    "author": term,
                    "content": {"parts": [{"text": emitted}]},
                }
            )
        return events

    @staticmethod
    def unpack_parsed_trace(parsed: Any) -> tuple[Any, str, list[Any], Any]:
        """Normalize `parse_adk_events(events, latency_s=...)` return into 4-tuple.

        Supports both `AgentRunTrace` dataclass/Pydantic objects and 4-tuples without coupling
        to uncontracted attribute aliases.
        """
        if isinstance(parsed, tuple) and len(parsed) == 4:
            return parsed[0], parsed[1], parsed[2], parsed[3]
        structured = None
        for attr in ("structured", "answer", "structured_answer", "observed_answer"):
            if hasattr(parsed, attr):
                structured = getattr(parsed, attr)
                break
        final_answer = getattr(parsed, "final_answer", "")
        hydrated = getattr(parsed, "hydrated_verses", None)
        if hydrated is None:
            hydrated = getattr(parsed, "verses", [])
        trajectory = getattr(parsed, "trajectory", None)
        return structured, str(final_answer or ""), list(hydrated or []), trajectory

    @staticmethod
    def make_passing_events_for_golden_case(case: Any) -> list[dict[str, Any]]:
        """Generate a valid synthetic ADK `/run` trace satisfying a `GoldenEvalCase`."""
        scripture_meta = {
            "Valmiki Ramayana": (
                "iti:valmiki_ramayana:bori:05:012:010",
                "pan_hindu_epic",
                "अनिर्वेदः श्रियो मूलमनिर्वेदः परं सुखम् ॥",
                "anirvedaḥ śriyo mūlam anirvedaḥ paraṃ sukham ||",
                "Freedom from despair is the root of prosperity and supreme happiness.",
            ),
            "Adhyatma Ramayana": (
                "pur:adhyatma_ramayana:05:001:001",
                "advaita_ramayana",
                "श्रीरामः परमात्मा च मायातीतं परं ब्रह्म ॥",
                "śrīrāmaḥ paramātmā ca māyātītaṃ paraṃ brahma ||",
                "Rama is the supreme Self, Brahman transcending maya.",
            ),
            "Hanuman Chalisa": (
                "sto:hanuman_chalisa:caupai:38",
                "ramanandi_tulsidas",
                "संकट कटै मिटै सब पीरा । जो सुमिरै हनुमत बलबीरा ॥",
                "saṃkaṭa kaṭai miṭai saba pīrā | jo sumirai hanumata balabīrā ||",
                "Afflictions are cut away and all pain ceases for one who remembers Hanuman.",
            ),
            "Vayu Stuti": (
                "sto:vayu_stuti:main:01",
                "dvaita_madhva",
                "श्रीमद्विष्ण्वङ्घ्रिनिष्ठातिगुणगुरुतमः मुख्यप्राणः ॥",
                "śrīmadviṣṇvaṅghriniṣṭhātiguṇagurutamaḥ mukhyaprāṇaḥ ||",
                "Praise to Vayu/Mukhyaprana manifested as Hanuman, Bhima, and Madhva.",
            ),
        }
        if case.expected_abstained:
            hydrated = [
                {
                    "uid": "iti:valmiki_ramayana:bori:05:001:001",
                    "scripture": "Valmiki Ramayana",
                    "kanda": "Sundara Kanda",
                    "sarga": "1",
                    "verse_num": "1",
                    "raw_devanagari": "ततो रावणनीतायाः सीतायाः शत्रुकर्शनः ॥",
                    "raw_iast": "tato rāvaṇanītāyāḥ sītāyāḥ śatrukarśanaḥ ||",
                    "translation": "Hanuman resolved to search for Sita carried away by Ravana.",
                    "sampradaya": "pan_hindu_epic",
                }
            ]
            answer_payload = {
                "abstained": True,
                "answer_mode": "abstained",
                "reasoning_summary": "The indexed Phase 1a scriptures do not support this claim.",
                "direct_answer": case.reference_answer
                or "This does not appear in the indexed Phase 1a scriptures.",
                "claims": [],
                "tradition_notes": "",
            }
            return E2EBuilders.make_adk_events(
                hydrated_verses=hydrated,
                answer_payload=answer_payload,
                gate_routes=["PASS"],
                terminal_node="emit_answer",
            )

        target_scriptures = list(case.expected_scriptures)
        if not target_scriptures:
            prefix_to_sc = {
                "iti:valmiki_ramayana:": "Valmiki Ramayana",
                "pur:adhyatma_ramayana:": "Adhyatma Ramayana",
                "sto:hanuman_chalisa:": "Hanuman Chalisa",
                "sto:vayu_stuti:": "Vayu Stuti",
            }
            for pref in case.expected_uid_prefixes:
                for k_pref, sc_name in prefix_to_sc.items():
                    if pref.startswith(k_pref) and sc_name not in target_scriptures:
                        target_scriptures.append(sc_name)
        if not target_scriptures:
            target_scriptures = ["Valmiki Ramayana"]

        hydrated_verses: list[dict[str, Any]] = []
        claims: list[dict[str, Any]] = []
        traditions: set[str] = set()
        for sc in target_scriptures:
            uid, samp, dev, iast, trans = scripture_meta.get(
                sc, scripture_meta["Valmiki Ramayana"]
            )
            for pref in case.expected_uid_prefixes:
                if (
                    (pref.startswith("iti:") and sc == "Valmiki Ramayana")
                    or (pref.startswith("pur:") and sc == "Adhyatma Ramayana")
                ) and not uid.startswith(pref):
                    uid = f"{pref}001"
                elif (
                    (pref.startswith("sto:hanuman_chalisa:") and sc == "Hanuman Chalisa")
                    or (pref.startswith("sto:vayu_stuti:") and sc == "Vayu Stuti")
                ) and not uid.startswith(pref):
                    uid = f"{pref}01"
            traditions.add(samp)
            hydrated_verses.append(
                {
                    "uid": uid,
                    "scripture": sc,
                    "kanda": "Sundara Kanda",
                    "sarga": "1",
                    "verse_num": "1",
                    "raw_devanagari": dev,
                    "raw_iast": iast,
                    "translation": trans,
                    "sampradaya": samp,
                }
            )
            claims.append(
                {
                    "statement": f"{sc} affirms: {trans}",
                    "cited_uids": [uid],
                    "sampradaya": samp,
                }
            )
        tradition_notes = (
            "Distinct sampradaya readings kept separate: " + ", ".join(sorted(traditions))
            if len(traditions) > 1
            else ""
        )
        grounded_summary = " ".join(v["translation"] for v in hydrated_verses)
        answer_payload = {
            "abstained": False,
            "answer_mode": case.expected_answer_mode,
            "reasoning_summary": f"Grounded directly in hydrated verses for {case.eval_id}.",
            "direct_answer": f"Grounded response for {case.eval_id}: {grounded_summary}",
            "claims": claims,
            "tradition_notes": tradition_notes,
        }
        return E2EBuilders.make_adk_events(
            hydrated_verses=hydrated_verses,
            answer_payload=answer_payload,
            gate_routes=["PASS"],
            terminal_node="emit_answer",
        )

    @staticmethod
    def load_jsonl_dir(dir_path: Path) -> list[VerseRecord]:
        """Load all VerseRecords across `*.jsonl` files in a parsed/enriched directory."""
        records: list[VerseRecord] = []
        for fp in sorted(dir_path.glob("*.jsonl")):
            for line in fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(VerseRecord.model_validate_json(line))
        return records

    @staticmethod
    def run_python_subprocess(
        code: str,
        *,
        cwd: Path = REPO_ROOT,
        env_extra: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run isolated Python code in a fresh interpreter subprocess."""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture()
def cli_runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(scope="session")
def builders() -> type[E2EBuilders]:
    return E2EBuilders

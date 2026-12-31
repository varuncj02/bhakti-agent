"""Deterministic citation_gate verification: UIDs, verbatim Devanagari/IAST, sampradaya separation,
and cloud-lightweight Gemini 3.1 Flash-Lite per-claim NLI entailment.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable

from pydantic import BaseModel, Field

from bhakti_agent.schemas import GroundedAnswer, HydratedVerse

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)*")
_IAST_DIACRITIC_RE = re.compile(
    r"[A-Za-z]*[āīūṛṝḷḹēōṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸĒŌṂḤṄÑṬḌṆŚṢ][A-Za-zāīūṛṝḷḹēōṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸĒŌṂḤṄÑṬḌṆŚṢ]*"
)

# Common proper-noun / domain-term allowlist in English prose (not scripture quotations)
_PROSE_IAST_ALLOWLIST = {
    "rāmāyaṇa", "rāma", "sītā", "lakṣmaṇa", "rāvaṇa", "sugrīva", "jāmbavān", "vibhīṣaṇa",
    "hanumān", "cālīsā", "vāyu", "bhīma", "śiva", "pārvatī", "viṣṇu", "nārāyaṇa", "brahmā",
    "kāṇḍa", "sundara", "adhyātma", "kiṣkindhā", "laṅkā", "aśoka", "ayodhyā", "parāśara",
    "saṃhitā", "sampradāya", "sampradāyas", "bhakti", "dāsya", "māyā", "mokṣa", "śloka",
    "ślokas", "phalaśruti", "jīva", "ātman", "prāṇa", "mukhyaprāṇa", "advaita", "dvaita",
    "viśiṣṭādvaita", "vālmīki", "tulsīdās",
}


class _NliVerdict(BaseModel):
    entailed: bool = Field(description="True only if the claim is directly entailed by the cited verse text.")
    reason: str = Field(description="Brief explanation if not entailed, or 'ok'.")


NliChecker = Callable[[str, list[HydratedVerse]], tuple[bool, str]]


def gemini_flash_lite_nli_check(claim: str, cited_verses: list[HydratedVerse]) -> tuple[bool, str]:
    """Per-claim NLI check via Gemini 3.1 Flash-Lite (~$0.0002/call, zero local ML weights)."""
    from profile_embed.llm_gemini import generate_structured_sync

    model = os.getenv("BHAKTI_NLI_MODEL", "gemini-3.1-flash-lite")
    premise = "\n\n".join(
        f"[{v.uid}] ({v.scripture})\nIAST: {v.raw_iast}\nEN: {v.translation}"
        for v in cited_verses
    )
    verdict = generate_structured_sync(
        model=model,
        system_instruction=(
            "You are a strict NLI entailment verifier for scripture citations. "
            "Mark entailed=true ONLY if every factual assertion in the claim is explicitly supported "
            "by the provided verse text. Do not rely on outside knowledge or folklore."
        ),
        user_prompt=f"PREMISE VERSES:\n{premise}\n\nCLAIM:\n{claim}",
        response_schema=_NliVerdict,
        thinking_level="LOW",
        stage="runtime_nli_gate",
    )
    return verdict.entailed, verdict.reason


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def check_verbatim_sanskrit(text: str, hydrated_verses: list[HydratedVerse]) -> list[str]:
    """Reject Devanagari or non-allowlisted IAST tokens in answer text that don't appear verbatim
    in the hydrated Postgres verses.
    """
    errors: list[str] = []
    corpus_dev = " ".join(_nfc(v.raw_devanagari) for v in hydrated_verses)
    corpus_iast = " ".join(_nfc(v.raw_iast).lower() for v in hydrated_verses)
    corpus_tr = " ".join(_nfc(v.translation).lower() for v in hydrated_verses)
    norm_text = _nfc(text)

    for match in _DEVANAGARI_RE.findall(norm_text):
        span = match.strip()
        if span and span not in corpus_dev:
            errors.append(f"Non-verbatim Devanagari span not found in hydrated verses: '{span}'")

    for tok in _IAST_DIACRITIC_RE.findall(norm_text):
        low = tok.lower()
        if low in _PROSE_IAST_ALLOWLIST:
            continue
        if low not in corpus_iast and low not in corpus_tr:
            errors.append(f"Non-verbatim IAST token not found in hydrated verses: '{tok}'")

    return errors


def verify_grounded_answer_detailed(
    draft: GroundedAnswer,
    hydrated_verses: list[HydratedVerse],
    *,
    run_nli: bool = True,
    nli_checker: NliChecker | None = None,
) -> tuple[list[str], list[dict[str, object]]]:
    """Run all deterministic citation_gate checks and return `(errors, claim_verdicts)`."""
    if draft.abstained:
        return [], []

    errors: list[str] = []
    verdicts: list[dict[str, object]] = []
    by_uid = {v.uid: v for v in hydrated_verses}

    if not hydrated_verses:
        errors.append("No hydrated verses available; must abstain when scripture provides no evidence.")
        return errors, verdicts

    if not draft.claims:
        errors.append("Non-abstained answer must include at least one cited claim.")

    # 1. Verbatim Sanskrit/IAST check across direct_answer and all claim statements
    errors.extend(check_verbatim_sanskrit(draft.direct_answer, hydrated_verses))
    cited_traditions: set[str] = set()

    checker = nli_checker or gemini_flash_lite_nli_check

    for idx, claim in enumerate(draft.claims):
        claim_verbatim_errs = check_verbatim_sanskrit(claim.statement, hydrated_verses)
        errors.extend(claim_verbatim_errs)
        verdict: dict[str, object] = {
            "claim_idx": idx,
            "cited_uids": list(claim.cited_uids),
            "verbatim_ok": not claim_verbatim_errs,
            "nli_checked": False,
            "nli_entailed": None,
            "nli_reason": "",
        }
        if not claim.cited_uids:
            errors.append(f"Claim #{idx} has no cited_uids: '{claim.statement[:80]}'")
            verdict["nli_reason"] = "missing_cited_uids"
            verdicts.append(verdict)
            continue
        missing = [u for u in claim.cited_uids if u not in by_uid]
        if missing:
            errors.append(f"Claim #{idx} cites unknown or unhydrated UIDs: {missing}")
            verdict["nli_reason"] = f"unknown_uids:{missing}"
            verdicts.append(verdict)
            continue
        cited_objs = [by_uid[u] for u in claim.cited_uids]
        for v in cited_objs:
            if v.sampradaya:
                cited_traditions.add(v.sampradaya)
        # 2. Per-claim NLI entailment check
        if run_nli:
            ok, reason = checker(claim.statement, cited_objs)
            verdict["nli_checked"] = True
            verdict["nli_entailed"] = ok
            verdict["nli_reason"] = reason
            if not ok:
                errors.append(f"Claim #{idx} failed NLI entailment ({reason}): '{claim.statement[:80]}'")
        verdicts.append(verdict)

    # 3. Sampradaya separation check
    if len(cited_traditions) > 1 and not draft.tradition_notes.strip():
        errors.append(
            f"Cited verses span multiple traditions ({sorted(cited_traditions)}) "
            "but `tradition_notes` is empty; keep sampradāya readings explicitly separate."
        )

    return errors, verdicts


def verify_grounded_answer(
    draft: GroundedAnswer,
    hydrated_verses: list[HydratedVerse],
    *,
    run_nli: bool = True,
    nli_checker: NliChecker | None = None,
) -> list[str]:
    """Run all deterministic citation_gate checks. Returns empty list on PASS."""
    errors, _ = verify_grounded_answer_detailed(
        draft,
        hydrated_verses,
        run_nli=run_nli,
        nli_checker=nli_checker,
    )
    return errors


def prune_or_abstain(draft: GroundedAnswer, hydrated_verses: list[HydratedVerse]) -> GroundedAnswer:
    """Deterministic fallback on 2nd failure: drop invalid claims or force a clean abstention."""
    by_uid = {v.uid: v for v in hydrated_verses}
    valid_claims = []
    for c in draft.claims:
        if (
            c.cited_uids
            and all(u in by_uid for u in c.cited_uids)
            and not check_verbatim_sanskrit(c.statement, hydrated_verses)
        ):
            valid_claims.append(c)

    if not valid_claims:
        return GroundedAnswer(
            abstained=True,
            answer_mode="abstained",
            reasoning_summary="Pruned after verification failed twice with no surviving verified claims.",
            direct_answer=(
                "The four indexed Hanuman scriptures in Phase 1a (Sundara Kāṇḍa, Adhyātma Rāmāyaṇa, "
                "Hanumān Cālīsā, and Vāyu Stuti) do not contain verified verse support for this claim."
            ),
            claims=[],
            tradition_notes="",
        )

    return GroundedAnswer(
        abstained=False,
        answer_mode=draft.answer_mode if draft.answer_mode != "abstained" else "direct",
        reasoning_summary=draft.reasoning_summary or "Kept verified claims after deterministic pruning.",
        direct_answer=" ".join(c.statement for c in valid_claims),
        claims=valid_claims,
        tradition_notes=draft.tradition_notes,
    )

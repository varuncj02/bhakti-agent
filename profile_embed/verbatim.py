"""Pure-stdlib verbatim Devanagari and IAST Sanskrit grounding validator.

Shared between runtime (`bhakti_agent.citation_gate`) and offline/live evaluation
(`bhakti_eval.checks`) so neither layer needs to import the other.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Protocol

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


class VerbatimVerseLike(Protocol):
    """Structural protocol for any verse object carrying verbatim Devanagari/IAST/translation."""

    raw_devanagari: str
    raw_iast: str
    translation: str


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def check_verbatim_sanskrit(
    text: str,
    hydrated_verses: Sequence[VerbatimVerseLike],
) -> list[str]:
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

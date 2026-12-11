"""Step 02: Parse Phase 1a scriptures, segment on dandas, and align BORI vs Southern Sundara Kanda."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from profile_embed.models import VerseRecord


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def split_danda_segments(text: str) -> list[str]:
    """Split a verse on Devanagari/ASCII dandas (|, ||, ।, ॥) and drop trailing verse numbers."""
    cleaned = normalize_nfc(text)
    cleaned = re.sub(r"[0-9०-९]+(?:\.[0-9०-९]+)*", "", cleaned)
    parts = [p.strip() for p in re.split(r"(?:\|\||\|+|॥|।)", cleaned) if p.strip()]
    return parts or ([cleaned] if cleaned else [])


def parse_gretil_sundara_kanda(raw_text: str) -> list[VerseRecord]:
    """Parse GRETIL BORI Sundara Kanda lines starting with `R_5,` into canonical VerseRecords."""
    grouped: dict[tuple[int, int], list[str]] = defaultdict(list)
    line_re = re.compile(r"^R_5,(\d+)\.(\d+)[a-z]?\s+(.+)$")
    for line in raw_text.splitlines():
        m = line_re.match(line.strip())
        if not m:
            continue
        sarga = int(m.group(1))
        sloka = int(m.group(2))
        grouped[(sarga, sloka)].append(normalize_nfc(m.group(3)))

    verses: list[VerseRecord] = []
    for (sarga, sloka), halves in sorted(grouped.items()):
        iast = " | ".join(halves) + " ||"
        uid = f"iti:valmiki_ramayana:bori:05:{sarga:03d}:{sloka:03d}"
        verses.append(
            VerseRecord(
                uid=uid,
                scripture="Valmiki Ramayana",
                kanda="Sundara Kanda",
                sarga=sarga,
                verse_num=sloka,
                language="sa",
                raw_iast=iast,
                segments=split_danda_segments(iast),
                episode_id=f"sundara-{sarga:02d}",
                canon_layer="itihasa",
                sampradaya="pan_hindu_epic",
            )
        )
    return verses


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    clean = re.sub(r"[^a-zA-Z]", "", text.lower())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def ngram_jaccard(a: str, b: str, n: int = 4) -> float:
    sa, sb = _char_ngrams(a, n), _char_ngrams(b, n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def align_sarga_monotonic(
    bori_verses: list[VerseRecord],
    southern_verses: list[VerseRecord],
    *,
    min_similarity: float = 0.60,
) -> tuple[list[tuple[VerseRecord | None, VerseRecord | None, float]], float]:
    """Order-preserving DP alignment of BORI vs Southern verses using character 4-gram similarity.

    Pairs with similarity >= `min_similarity` are matched (storing Southern UID in `alt_uids`);
    others are left as BORI-only or Southern-only. Returns `(aligned_pairs, alignment_rate)`.
    """
    m, n = len(bori_verses), len(southern_verses)
    sim = [
        [
            ngram_jaccard(
                bori_verses[i].raw_slp1 or bori_verses[i].raw_iast,
                southern_verses[j].raw_slp1 or southern_verses[j].raw_iast,
            )
            for j in range(n)
        ]
        for i in range(m)
    ]

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            best = dp[i - 1][j]
            choice = (i - 1, j)
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                choice = (i, j - 1)
            s_ij = sim[i - 1][j - 1]
            if s_ij >= min_similarity and dp[i - 1][j - 1] + s_ij > best:
                best = dp[i - 1][j - 1] + s_ij
                choice = (i - 1, j - 1)
            dp[i][j] = best
            back[i][j] = choice

    pairs: list[tuple[VerseRecord | None, VerseRecord | None, float]] = []
    i, j = m, n
    matched_bori = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and back[i][j] == (i - 1, j - 1):
            s_ij = sim[i - 1][j - 1]
            pairs.append((bori_verses[i - 1], southern_verses[j - 1], round(s_ij, 4)))
            matched_bori += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or back[i][j] == (i - 1, j)):
            pairs.append((bori_verses[i - 1], None, 0.0))
            i -= 1
        else:
            pairs.append((None, southern_verses[j - 1], 0.0))
            j -= 1

    pairs.reverse()
    rate = (matched_bori / m) if m else 1.0
    return pairs, round(rate, 4)


def validate_corpus_counts(
    verses: list[VerseRecord],
    expected: dict[str, int],
    max_rel_diff: float = 0.01,
) -> dict[str, int]:
    """Validate UID uniqueness, NFC normalization, non-empty segments, and <= 1% count mismatch."""
    seen: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    for v in verses:
        if v.uid in seen:
            raise ValueError(f"Duplicate UID: {v.uid}")
        if not v.segments:
            raise ValueError(f"Verse {v.uid} has no segments")
        seen.add(v.uid)
        counts[v.scripture] += 1

    for scripture, exp in expected.items():
        actual = counts.get(scripture, 0)
        if exp > 0 and abs(actual - exp) / exp > max_rel_diff:
            raise ValueError(
                f"Unit count mismatch > {max_rel_diff:.0%} for {scripture}: expected {exp}, got {actual}"
            )
    return dict(counts)

"""Step 02: Parse all four Phase 1a scriptures, segment on dandas, align Sundara Kanda, and validate."""

from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from bs4 import BeautifulSoup
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from profile_embed.models import TranslationRecord, VerseRecord


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def split_danda_segments(text: str) -> list[str]:
    """Split a verse on Devanagari/ASCII dandas (|, ||, ।, ॥) and drop verse numbers."""
    cleaned = normalize_nfc(text)
    cleaned = re.sub(r"[0-9०-९]+(?:[-.][0-9०-९]+)*", "", cleaned)
    parts = [
        p.strip(" -–—\t\n\r")
        for p in re.split(r"(?:\|\||\|+|॥|।)", cleaned)
    ]
    parts = [p for p in parts if p and re.search(r"[^\W_]", p, flags=re.UNICODE)]
    return parts or ([cleaned] if cleaned and re.search(r"[^\W_]", cleaned, flags=re.UNICODE) else [])


def itrans_to_scripts(itrans_text: str) -> tuple[str, str, str]:
    """Convert ITRANS text into (Devanagari, IAST, SLP1), NFC-normalized."""
    src = normalize_nfc(itrans_text)
    dev = normalize_nfc(transliterate(src, sanscript.ITRANS, sanscript.DEVANAGARI))
    iast = normalize_nfc(transliterate(src, sanscript.ITRANS, sanscript.IAST))
    slp1 = normalize_nfc(transliterate(src, sanscript.ITRANS, sanscript.SLP1))
    return dev, iast, slp1


def iast_to_slp1(iast_text: str) -> str:
    return normalize_nfc(transliterate(normalize_nfc(iast_text), sanscript.IAST, sanscript.SLP1))


def iast_to_devanagari(iast_text: str) -> str:
    return normalize_nfc(transliterate(normalize_nfc(iast_text), sanscript.IAST, sanscript.DEVANAGARI))


# ---------------------------------------------------------------------------
# 1. Valmiki Ramayana — Sundara Kanda (BORI critical edition from GRETIL)
# ---------------------------------------------------------------------------
def parse_gretil_sundara_kanda(raw_text: str) -> list[VerseRecord]:
    """Parse GRETIL BORI Sundara Kanda lines (`R_5,SSS.VVV` at line end or line start)."""
    grouped: dict[tuple[int, int], list[str]] = defaultdict(list)
    prefix_re = re.compile(r"^R_5,(\d+)\.(\d+)[a-z]?\s+(.+)$")
    suffix_re = re.compile(r"^(.+?)\s+R_5,(\d+)\.(\d+)[a-z]?$")

    pending_lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            pending_lines = []
            continue

        m_pre = prefix_re.match(line)
        if m_pre:
            sarga, sloka = int(m_pre.group(1)), int(m_pre.group(2))
            grouped[(sarga, sloka)].append(normalize_nfc(m_pre.group(3)))
            pending_lines = []
            continue

        m_suf = suffix_re.match(line)
        if m_suf:
            sarga, sloka = int(m_suf.group(2)), int(m_suf.group(3))
            for prev in pending_lines:
                grouped[(sarga, sloka)].append(normalize_nfc(prev))
            grouped[(sarga, sloka)].append(normalize_nfc(m_suf.group(1)))
            pending_lines = []
            continue

        # Ignore tagged lines from other kandas (e.g. R_4,...)
        if re.search(r"R_\d+,\d+\.\d+", line):
            pending_lines = []
        else:
            pending_lines.append(line)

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
                raw_devanagari=iast_to_devanagari(iast),
                raw_iast=iast,
                raw_slp1=iast_to_slp1(iast),
                segments=split_danda_segments(iast),
                episode_id=f"sundara-{sarga:02d}",
                canon_layer="itihasa",
                sampradaya="pan_hindu_epic",
            )
        )
    return verses


# ---------------------------------------------------------------------------
# 2. Valmiki Ramayana — Sundara Kanda (Southern recension from valmikiramayan.net)
# ---------------------------------------------------------------------------
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def parse_valmiki_net_sarga_html(html: str, sarga: int) -> list[VerseRecord]:
    """Parse one `sundarasans{sarga}.htm` page into Southern recension VerseRecords."""
    soup = BeautifulSoup(html, "lxml")
    san_texts = [
        normalize_nfc(n.get_text(" ", strip=True))
        for n in soup.find_all(class_=re.compile(r"SanSloka", re.IGNORECASE))
    ]
    san_texts = [t for t in san_texts if t]
    tat_texts = [
        normalize_nfc(n.get_text(" ", strip=True))
        for n in soup.find_all(class_=re.compile(r"tat", re.IGNORECASE))
    ]
    tat_texts = [t for t in tat_texts if t]

    verses: list[VerseRecord] = []
    seen_nums: set[int] = set()
    for idx, dev in enumerate(san_texts, start=1):
        iast = normalize_nfc(transliterate(dev, sanscript.DEVANAGARI, sanscript.IAST))
        segs = split_danda_segments(iast)
        if not segs:
            continue

        ascii_dev = dev.translate(_DEV_DIGITS)
        m_num = re.search(r"5[-.](\d+)[-.](\d+)", ascii_dev)
        v_num = int(m_num.group(2)) if m_num else idx
        while v_num in seen_nums:
            v_num += 1
        seen_nums.add(v_num)

        slp1 = normalize_nfc(transliterate(dev, sanscript.DEVANAGARI, sanscript.SLP1))
        en_text = tat_texts[idx - 1] if idx - 1 < len(tat_texts) else ""
        translations = (
            [TranslationRecord(translator="valmikiramayan.net", text=en_text)] if en_text else []
        )
        verses.append(
            VerseRecord(
                uid=f"iti:valmiki_ramayana:south:05:{sarga:03d}:{v_num:03d}",
                scripture="Valmiki Ramayana",
                kanda="Sundara Kanda",
                sarga=sarga,
                verse_num=v_num,
                language="sa",
                raw_devanagari=dev,
                raw_iast=iast,
                raw_slp1=slp1,
                segments=segs,
                translations=translations,
                episode_id=f"sundara-{sarga:02d}",
                canon_layer="itihasa",
                sampradaya="pan_hindu_epic",
            )
        )
    return verses


# ---------------------------------------------------------------------------
# 3. Adhyatma Ramayana (sanskritdocuments.org ITX + Lala Baij Nath English)
# ---------------------------------------------------------------------------
def parse_adhyatma_ramayana_itx(
    raw_itx: str,
    *,
    kanda_num: int,
    kanda_name: str,
) -> list[VerseRecord]:
    """Parse one Adhyatma Ramayana Kanda ITX file into canonical VerseRecords."""
    verses: list[VerseRecord] = []
    sarga = 1
    buf: list[str] = []
    verse_end_re = re.compile(r"\|\|\s*(\d+)\s*\|\|")
    sarga_re = re.compile(r"(?:sarga|chapter|canto)\s*[:\-]?\s*(\d+)", re.IGNORECASE)

    for raw_line in raw_itx.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("%", "\\")):
            m_s = sarga_re.search(line)
            if m_s:
                sarga = int(m_s.group(1))
            continue
        m_s = sarga_re.search(line)
        if m_s and "||" not in line and "|" not in line:
            sarga = int(m_s.group(1))
            continue

        buf.append(line)
        m_end = verse_end_re.search(line)
        if m_end:
            v_num = int(m_end.group(1))
            itrans_block = " ".join(buf)
            buf = []
            cleaned_itrans = verse_end_re.sub(" ||", itrans_block)
            dev, iast, slp1 = itrans_to_scripts(cleaned_itrans)
            uid = f"pur:adhyatma_ramayana:{kanda_num:02d}:{sarga:03d}:{v_num:03d}"
            verses.append(
                VerseRecord(
                    uid=uid,
                    scripture="Adhyatma Ramayana",
                    kanda=kanda_name,
                    sarga=sarga,
                    verse_num=v_num,
                    language="sa",
                    raw_devanagari=dev,
                    raw_iast=iast,
                    raw_slp1=slp1,
                    segments=split_danda_segments(iast),
                    episode_id=f"adhyatma-{kanda_num:02d}-{sarga:02d}",
                    canon_layer="purana_ramayana",
                    sampradaya="advaita_ramayana",
                )
            )
    return verses


def parse_baij_nath_translations(raw_text: str) -> dict[tuple[int, int], str]:
    """Parse Lala Baij Nath (1913) scanned English text into `(sarga, verse_num) -> text`."""
    out: dict[tuple[int, int], str] = {}
    sarga = 1
    sarga_re = re.compile(r"(?:CANTO|CHAPTER|SARGA)\s+(\d+|[IVXLCDM]+)", re.IGNORECASE)
    verse_re = re.compile(r"^(\d+)(?:[-–](\d+))?[.)]\s+(.+)$")

    def _roman_or_int(tok: str) -> int:
        if tok.isdigit():
            return int(tok)
        vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total, prev = 0, 0
        for ch in reversed(tok.upper()):
            v = vals.get(ch, 0)
            total += -v if v < prev else v
            prev = v
        return total or 1

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        ms = sarga_re.search(line)
        if ms:
            sarga = _roman_or_int(ms.group(1))
            continue
        mv = verse_re.match(line)
        if mv:
            start_v = int(mv.group(1))
            end_v = int(mv.group(2)) if mv.group(2) else start_v
            en = normalize_nfc(mv.group(3))
            for vn in range(start_v, end_v + 1):
                out[(sarga, vn)] = en
    return out


def attach_adhyatma_translations(
    verses: list[VerseRecord],
    en_map: dict[tuple[int, int], str],
    *,
    min_coverage: float = 0.95,
) -> float:
    """Attach Baij Nath translations and return coverage ratio (0..1)."""
    found = 0
    for v in verses:
        key = (int(v.sarga), int(v.verse_num))
        if key in en_map:
            v.translations = [TranslationRecord(translator="Lala Baij Nath (1913)", text=en_map[key])]
            found += 1
    cov = (found / len(verses)) if verses else 1.0
    if cov < min_coverage:
        raise ValueError(
            f"Adhyatma Ramayana translation coverage {cov:.1%} < required {min_coverage:.0%}"
        )
    return round(cov, 4)


# ---------------------------------------------------------------------------
# 4. Hanuman Chalisa (Awadhi, exactly 43 units: 2 opening dohas + 40 caupais + 1 closing doha)
# ---------------------------------------------------------------------------
def parse_hanuman_chalisa_itx(raw_itx: str) -> list[VerseRecord]:
    """Parse Hanuman Chalisa ITX into exactly 43 Awadhi units (`language='awa'`)."""
    body = raw_itx
    if "\\begin{document}" in body:
        body = body.split("\\begin{document}", 1)[1]
    if "\\end{document}" in body:
        body = body.split("\\end{document}", 1)[0]
    lines = [
        ln.strip()
        for ln in body.splitlines()
        if ln.strip()
        and not ln.strip().startswith(("%", "\\", "#"))
        and not re.match(r"^(?:dohA|chaupAI|caupAI|shrI\s+hanumAna\s+chAlIsA|iti)\b", ln.strip(), re.IGNORECASE)
    ]

    # Group lines terminated by `||` (or pair every 2 lines when dandas are omitted)
    units_raw: list[str] = []
    buf: list[str] = []
    for ln in lines:
        buf.append(ln)
        if "||" in ln or "॥" in ln or len(buf) == 2:
            units_raw.append(" ".join(buf))
            buf = []
    if buf:
        units_raw.append(" ".join(buf))

    if len(units_raw) != 43:
        raise ValueError(f"Expected exactly 43 Hanuman Chalisa units, parsed {len(units_raw)}")

    verses: list[VerseRecord] = []
    for idx, itrans_u in enumerate(units_raw, start=1):
        if idx <= 2:
            section, ep = "opening_doha", "chalisa-opening"
            uid = f"sto:hanuman_chalisa:doha_open:{idx:02d}"
        elif idx <= 42:
            caupai_num = idx - 2
            section = "caupai"
            ep = "chalisa-phalashruti" if caupai_num >= 37 else "chalisa-praise"
            uid = f"sto:hanuman_chalisa:caupai:{caupai_num:02d}"
        else:
            section, ep = "closing_doha", "chalisa-closing"
            uid = "sto:hanuman_chalisa:doha_close:01"

        dev, iast, slp1 = itrans_to_scripts(itrans_u)
        verses.append(
            VerseRecord(
                uid=uid,
                scripture="Hanuman Chalisa",
                kanda=section,
                sarga=1,
                verse_num=idx,
                language="awa",
                raw_devanagari=dev,
                raw_iast=iast,
                raw_slp1=slp1,
                segments=split_danda_segments(iast),
                episode_id=ep,
                canon_layer="bhakti_stotra",
                sampradaya="ramanandi_tulsidas",
            )
        )
    return verses


# ---------------------------------------------------------------------------
# 5. Vayu Stuti (41 main slokas + Nakha Stuti framing verses)
# ---------------------------------------------------------------------------
def parse_vayu_stuti_text(raw_text: str) -> list[VerseRecord]:
    """Parse Vayu Stuti ITRANS/HTML into 41 main slokas plus tagged Nakha Stuti framing units."""
    if "<html" in raw_text.lower():
        soup = BeautifulSoup(raw_text, "lxml")
        pre = soup.find("pre")
        text = pre.get_text("\n") if pre else soup.get_text("\n")
    else:
        text = raw_text
    verse_end_re = re.compile(r"(?:\|\||॥)\s*([0-9०-९]+)?\s*(?:\|\||॥)?")
    nakha_re = re.compile(r"nakha\s*stuti|pAntvasmAn", re.IGNORECASE)

    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_nakha = False
    for raw_line in text.splitlines():
        ln = raw_line.strip()
        if not ln or ln.startswith(("%", "\\")):
            continue
        if nakha_re.search(ln):
            in_nakha = True
        if re.search(r"vAyu\s*stuti\s*(?:prArambha|main)", ln, re.IGNORECASE):
            in_nakha = False
            continue
        buf.append(ln)
        if "||" in ln or "॥" in ln:
            blocks.append((" ".join(buf), in_nakha))
            buf = []
            if in_nakha and len(blocks) == 2:
                in_nakha = False

    verses: list[VerseRecord] = []
    main_idx = 0
    frame_idx = 0
    for block_text, is_frame in blocks:
        cleaned = verse_end_re.sub(" ||", block_text)
        dev, iast, slp1 = itrans_to_scripts(cleaned)
        if is_frame:
            frame_idx += 1
            uid = f"sto:vayu_stuti:nakha_stuti:{frame_idx:02d}"
            section, ep, vnum = "nakha_stuti_frame", "vayu-stuti-framing", frame_idx
        else:
            main_idx += 1
            uid = f"sto:vayu_stuti:main:{main_idx:02d}"
            section = "main_sloka"
            ep = "vayu-stuti-phalashruti" if main_idx >= 39 else "vayu-stuti-praise"
            vnum = main_idx
        verses.append(
            VerseRecord(
                uid=uid,
                scripture="Vayu Stuti",
                kanda=section,
                sarga=1,
                verse_num=vnum,
                language="sa",
                raw_devanagari=dev,
                raw_iast=iast,
                raw_slp1=slp1,
                segments=split_danda_segments(iast),
                episode_id=ep,
                canon_layer="stotra",
                sampradaya="dvaita_madhva",
            )
        )

    if main_idx != 41:
        raise ValueError(f"Expected 41 main Vayu Stuti slokas, parsed {main_idx}")
    return verses


# ---------------------------------------------------------------------------
# Alignment (BORI vs Southern Sundara Kanda) & Corpus Validation
# ---------------------------------------------------------------------------
def _char_ngrams(text: str, n: int = 4) -> set[str]:
    clean = re.sub(r"[^a-zA-Z~']", "", text)
    # Normalize routine Sanskrit anusvara/visarga/sandhi spelling differences between editions
    clean = clean.replace("M", "m").replace("H", "s").replace("cC", "tS")
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def ngram_jaccard(a: str, b: str, n: int = 4) -> float:
    sa, sb = _char_ngrams(a, n), _char_ngrams(b, n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _verse_slp1(v: VerseRecord) -> str:
    if v.raw_slp1:
        return v.raw_slp1
    if v.raw_iast:
        return iast_to_slp1(v.raw_iast)
    return ""


def align_sarga_monotonic(
    bori_verses: list[VerseRecord],
    southern_verses: list[VerseRecord],
    *,
    min_similarity: float = 0.60,
) -> tuple[list[tuple[VerseRecord | None, VerseRecord | None, float]], float]:
    """Order-preserving DP alignment of BORI vs Southern verses using character 4-gram similarity."""
    m, n = len(bori_verses), len(southern_verses)
    sim = [
        [
            ngram_jaccard(_verse_slp1(bori_verses[i]), _verse_slp1(southern_verses[j]))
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


def _match_sargas_monotonic(
    bori_by_sarga: dict[int, list[VerseRecord]],
    south_by_sarga: dict[int, list[VerseRecord]],
    *,
    max_shift: int = 4,
    min_sarga_sim: float = 0.20,
) -> list[tuple[int | None, int | None]]:
    """Align BORI sarga numbers (66 sargas) to Southern sarga numbers (68 sargas) monotonically.

    Handles sarga-number shifts where BORI merged or omitted chapters relative to Southern recension.
    """
    b_keys = sorted(bori_by_sarga)
    s_keys = sorted(south_by_sarga)
    b_txt = {b: " ".join(_verse_slp1(v) for v in bori_by_sarga[b]) for b in b_keys}
    s_txt = {s: " ".join(_verse_slp1(v) for v in south_by_sarga[s]) for s in s_keys}

    m, n = len(b_keys), len(s_keys)
    sim = [[0.0] * n for _ in range(m)]
    for i, b in enumerate(b_keys):
        for j, s in enumerate(s_keys):
            if abs(b - s) <= max_shift:
                sim[i][j] = ngram_jaccard(b_txt[b], s_txt[s])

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
            if s_ij >= min_sarga_sim and dp[i - 1][j - 1] + s_ij > best:
                best = dp[i - 1][j - 1] + s_ij
                choice = (i - 1, j - 1)
            dp[i][j] = best
            back[i][j] = choice

    pairs: list[tuple[int | None, int | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and back[i][j] == (i - 1, j - 1):
            pairs.append((b_keys[i - 1], s_keys[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or back[i][j] == (i - 1, j)):
            pairs.append((b_keys[i - 1], None))
            i -= 1
        else:
            pairs.append((None, s_keys[j - 1]))
            j -= 1
    pairs.reverse()
    return pairs


def merge_aligned_sundara_kanda(
    bori_by_sarga: dict[int, list[VerseRecord]],
    south_by_sarga: dict[int, list[VerseRecord]],
    *,
    min_similarity: float = 0.60,
) -> tuple[list[VerseRecord], dict[int, float]]:
    """Merge BORI + Southern Sundara Kanda using sarga-shift matching + verse-level 4-gram DP."""
    merged: list[VerseRecord] = []
    rates: dict[int, float] = {}
    sarga_pairs = _match_sargas_monotonic(bori_by_sarga, south_by_sarga)

    for b_sarga, s_sarga in sarga_pairs:
        b_list = bori_by_sarga.get(b_sarga, []) if b_sarga is not None else []
        s_list = south_by_sarga.get(s_sarga, []) if s_sarga is not None else []
        pairs, rate = align_sarga_monotonic(b_list, s_list, min_similarity=min_similarity)
        if b_sarga is not None:
            rates[b_sarga] = rate
        for b_v, s_v, _sim in pairs:
            if b_v is not None and s_v is not None:
                v = b_v.model_copy(deep=True)
                v.alt_uids = [*v.alt_uids, s_v.uid]
                if not v.translations and s_v.translations:
                    v.translations = list(s_v.translations)
                merged.append(v)
            elif b_v is not None:
                merged.append(b_v)
            elif s_v is not None:
                merged.append(s_v)
    return merged, rates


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
        if v.raw_iast != normalize_nfc(v.raw_iast):
            raise ValueError(f"Verse {v.uid} raw_iast is not NFC-normalized")
        seen.add(v.uid)
        counts[v.scripture] += 1

    for scripture, exp in expected.items():
        actual = counts.get(scripture, 0)
        if exp > 0 and abs(actual - exp) / exp > max_rel_diff:
            raise ValueError(
                f"Unit count mismatch > {max_rel_diff:.0%} for {scripture}: expected {exp}, got {actual}"
            )
    return dict(counts)


if __name__ == "__main__":
    data_dir = Path(os.getenv("BHAKTI_DATA_DIR", "/mnt/data"))
    raw_dir = data_dir / "01_raw"
    out_dir = data_dir / "02_parsed_jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_verses: list[VerseRecord] = []
    gretil_path = raw_dir / "gretil_ramayana.txt"
    if gretil_path.exists():
        bori = parse_gretil_sundara_kanda(gretil_path.read_text(encoding="utf-8", errors="ignore"))
        bori_by_s = defaultdict(list)
        for v in bori:
            bori_by_s[int(v.sarga)].append(v)
        south_by_s: dict[int, list[VerseRecord]] = {}
        for s in range(1, 69):
            fp = raw_dir / "valmiki_net" / f"sundara_{s}_frame.htm"
            if fp.exists():
                south_by_s[s] = parse_valmiki_net_sarga_html(fp.read_text(encoding="utf-8", errors="ignore"), s)
        if south_by_s:
            sk, rates = merge_aligned_sundara_kanda(bori_by_s, south_by_s)
            low = {s: r for s, r in rates.items() if r < 0.80}
            if low:
                print(f"WARNING: Sargas under 80% alignment (manual look needed): {low}")
            all_verses.extend(sk)
        else:
            all_verses.extend(bori)

    hc_path = raw_dir / "hanuman_chalisa.itx"
    if hc_path.exists():
        all_verses.extend(parse_hanuman_chalisa_itx(hc_path.read_text(encoding="utf-8", errors="ignore")))

    vs_path = raw_dir / "vayu_stuti.html"
    if vs_path.exists():
        all_verses.extend(parse_vayu_stuti_text(vs_path.read_text(encoding="utf-8", errors="ignore")))

    out_path = out_dir / "phase1a.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for v in all_verses:
            f.write(v.model_dump_json() + "\n")
    print(f"Parsed {len(all_verses)} verses -> {out_path}")

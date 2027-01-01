"""Step 01: Download Phase 1a digital scripture sources into data/01_raw/ with manifest.json."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import httpx

SANSKRITDOC_GITHUB_RAW = (
    "https://raw.githubusercontent.com/lalitaalaalitah/sanskrit-documents-dump/master/sanskritdocuments.org"
)

PHASE_1A_SOURCES: dict[str, str] = {
    "gretil_ramayana.txt": "https://gretil.sub.uni-goettingen.de/gretil/corpustei/transformations/plaintext/sa_rAmAyaNa.txt",
    "hanuman_chalisa.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_z_otherlang_hindi/hanuman40.html",
    "vayu_stuti.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_vishhnu/vAyu_stuti.html",
    "adhyatma_ramayana/01_bala_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamBal.html",
    "adhyatma_ramayana/02_ayodhya_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamAyo.html",
    "adhyatma_ramayana/03_aranya_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamAra.html",
    "adhyatma_ramayana/04_kishkindha_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamkiShkindhA.html",
    "adhyatma_ramayana/05_sundara_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamsundara.html",
    "adhyatma_ramayana/06_yuddha_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamyuddha.html",
    "adhyatma_ramayana/07_uttara_kanda.html": f"{SANSKRITDOC_GITHUB_RAW}/doc_raama/adhyaatmaRamuttara.html",
}

VALMIKI_NET_SUNDARA_TEMPLATE = (
    "https://www.valmikiramayan.net/utf8/sundara/sarga{sarga}/sundarasans{sarga}.htm"
)


def download_all(data_dir: Path, include_southern_sargas: bool = True) -> dict:
    """Download raw Phase 1a files untouched and record SHA-256 + metadata in manifest.json."""
    raw_dir = data_dir / "01_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    errors: dict[str, str] = {}

    urls = dict(PHASE_1A_SOURCES)
    if include_southern_sargas:
        for sarga in range(1, 69):
            urls[f"valmiki_net/sundarasans{sarga}.htm"] = VALMIKI_NET_SUNDARA_TEMPLATE.format(
                sarga=sarga
            )

    headers = {
        "User-Agent": "BhaktiAgentCorpusFetcher/0.1 (+https://github.com/varuncj02/bhakti-agent)"
    }
    with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
        for rel_name, url in urls.items():
            dest = raw_dir / rel_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if dest.exists() and dest.stat().st_size > 0:
                    raw_bytes = dest.read_bytes()
                else:
                    resp = client.get(url)
                    resp.raise_for_status()
                    raw_bytes = resp.content
                    if b"Attention Required! | Cloudflare" in raw_bytes:
                        errors[rel_name] = f"{url}: blocked by Cloudflare from cloud IP (upload manually to 01_raw/)"
                        print(f"WARNING: {rel_name} blocked by Cloudflare from cloud IP; skipped.")
                        continue
                    dest.write_bytes(raw_bytes)
                manifest[rel_name] = {
                    "url": url,
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "size_bytes": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                }
            except httpx.HTTPError as exc:
                errors[rel_name] = f"{url}: {exc}"
                print(f"WARNING: failed to fetch {rel_name}: {exc}")

    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"files": manifest, "errors": errors}, indent=2),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    base = Path(os.getenv("BHAKTI_DATA_DIR", "/mnt/data"))
    res = download_all(base)
    print(f"Downloaded {len(res)} files into {base / '01_raw'}")

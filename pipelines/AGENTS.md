# `pipelines/` — Corpus Ingestion, Alignment & Postgres Rules

## Real-World Source Quirks (Do Not Regress)
1. **GRETIL Critical Edition (`sa_rAmAyaNa.txt`):**
   - Verse identifiers `R_5,SSS.VVV` appear at the **end** of each verse's second half-line (suffix format), not only as prefixes.
   - BORI Sundara Kāṇḍa has **66 sargas** (2,487 verses), whereas the Southern recension has **68 sargas**.
2. **Southern Recension (`valmikiramayan.net`):**
   - Actual verse HTML lives at `sundarasans{1..68}.htm` (NOT `sundara_{s}_frame.htm`).
   - Strip trailing verse-number artifacts (e.g. `--`) from parsed segments and guarantee unique UIDs + non-empty `segments`.
3. **Monotonic Sarga-Shift + SLP1 Alignment (`parse_and_align.py`):**
   - Align BORI sargas to Southern sargas monotonically (handling the 66 vs 68 sarga offset) before running 4-gram character DP verse matching.
   - Normalize SLP1 sandhi differences (`M->m`, `H->s`, `cC->tS`) before 4-gram similarity scoring (`threshold >= 0.6`).
   - Merged canonical Sundara Kāṇḍa count is ~3,198 verses (not ~4,888 duplicates).
4. **Cloudflare-Blocked Sources (`sanskritdocuments.org`):**
   - GCP datacenter IPs receive Cloudflare challenges on `sanskritdocuments.org`. `download.py` detects and skips HTML challenge pages cleanly instead of saving garbage.
   - *Hanumān Cālīsā* (`hanuman_chalisa.itx`, exactly 43 Awadhi `awa` units — never run Sanskrit sandhi splitting on it) and *Vāyu Stuti* (`vayu_stuti.html`, 41 ślokas + Nakha Stuti framing) are uploaded manually to `gs://<PROJECT>-bhakti-data/01_raw/` when added.
5. **Neon Postgres Loader (`load_postgres.py`):**
   - Always batch upserts via `cur.executemany(..., batch_size=500)`—never row-by-row over WAN.
   - Default `reconcile_stale=True` runs `DELETE FROM verses WHERE NOT (uid = ANY(%s))` so re-parsing/deduplicating never leaves orphan rows in Neon Postgres.
6. **Optional GPU Morph Enrichment (`morph_enrich.py`):**
   - Skips `language == "awa"` (*Hanumān Cālīsā*).
   - `cloudbuild.gpu.yaml` requires `--no-gpu-zonal-redundancy` (note: new GCP projects start with `0` L4 quota until requested at `g.co/cloudrun/gpu-quota`). `parse` mirrors clean JSONL into `03_enriched_jsonl/` so CPU calibration runs unblocked without GPU quota.

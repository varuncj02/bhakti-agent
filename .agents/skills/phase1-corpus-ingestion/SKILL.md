---
name: phase1-corpus-ingestion
description: >-
  Acquire, parse, align, validate, and load Phase 1a Hanuman scriptures
  (Sundara Kanda, Adhyatma Ramayana, Hanuman Chalisa, Vayu Stuti) into GCS
  and Neon Postgres. Use this skill when adding new texts, uploading
  Cloudflare-blocked files from sanskritdocuments.org, diagnosing verse
  alignment rates, or verifying corpus counts.
---

# Phase 1a Corpus Ingestion & Alignment

## 1. Automated Downloads (GRETIL + `valmikiramayan.net`)

```bash
gcloud run jobs execute bhakti-pipeline --region=us-central1 --args="download" --wait
```

- Downloads GRETIL BORI `sa_rAmAyaNa.txt` (66 Sundara Kāṇḍa sargas, 2,487 verses) and `valmikiramayan.net` `sundarasans{1..68}.htm` (68 Southern sargas) into `gs://<PROJECT>-bhakti-data/01_raw/` with SHA-256 hashes in `manifest.json`.
- `sanskritdocuments.org` blocks GCP datacenter IPs via Cloudflare; `download` detects challenge pages and skips them cleanly.

## 2. Adding Cloudflare-Blocked Texts Manually

Download these clean text files in a normal browser and upload to GCS `01_raw/`:

| Text | Target GCS Path | Expected Units | Language |
|---|---|---|---|
| *Hanumān Cālīsā* | `gs://<PROJECT>-bhakti-data/01_raw/hanuman_chalisa.itx` | Exactly **43** (2 opening dohās, 40 caupāīs, 1 closing dohā) | `awa` (no sandhi split) |
| *Vāyu Stuti* | `gs://<PROJECT>-bhakti-data/01_raw/vayu_stuti.html` | **41** ślokas + Nakha Stuti framing units | `sa` |
| *Adhyātma Rāmāyaṇa* | `gs://<PROJECT>-bhakti-data/01_raw/adhyatma_ramayana/` | ~4,500 ślokas across 7 kāṇḍas | `sa` |

```bash
gcloud storage cp hanuman_chalisa.itx gs://${GOOGLE_CLOUD_PROJECT:-bhakti-agent-prod}-bhakti-data/01_raw/
gcloud storage cp vayu_stuti.html     gs://${GOOGLE_CLOUD_PROJECT:-bhakti-agent-prod}-bhakti-data/01_raw/
```

## 3. Re-Parse, Deduplicate, and Sync Neon Postgres

```bash
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="run-prep,--run,/mnt/data/runs/p1a,--calib-n,600,--min-per-text,45" --wait
```

## Validation Checklist
- Check deduplicated verse count:
  `gcloud storage cat gs://${GOOGLE_CLOUD_PROJECT:-bhakti-agent-prod}-bhakti-data/runs/p1a/corpus.jsonl | wc -l`
- Verify BORI + Southern Sundara Kāṇḍa alignment produces ~3,198 merged verses (not ~4,888 duplicates) and no `--` junk segments.
- Confirm `load-postgres` reports pruned stale rows when canonical UIDs shrink.
- Ensure *Hanumān Cālīsā* units have `language: "awa"` and bypass ByT5-Sanskrit lemmatization.

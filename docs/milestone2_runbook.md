# Milestone 2 Runbook — Full Phase 1a Corpus Ingestion & Before/After Evals

This runbook documents the exact, zero-relabeling steps to add the remaining three Phase 1a scriptures (**Hanumān Cālīsā**, **Vāyu Stuti**, and **all 7 kāṇḍas of Adhyātma Rāmāyaṇa**) onto `gs://bhakti-agent-prod-bhakti-data`, label **only** the new verses incrementally, re-index Qdrant once, and run the 48-case golden evaluation diffed against the pre-Milestone-2 baseline.

> **Cost Guardrail:** Estimated Gemini Batch cost for Pass-1 labeling of the ~4,385 new verses (*Hanumān Cālīsā* 43 + *Vāyu Stuti* 41–43 + *Adhyātma Rāmāyaṇa* ~4,300) on `flash_p0_full` is **~\$4.00–\$5.00 USD** (zero re-labeling of the 3,198 *Sundara Kāṇḍa* verses). Confirm cost before running Step 3.

---

## Step 1 — Upload Cloudflare-Blocked Source Files to GCS `01_raw/`

`sanskritdocuments.org` blocks datacenter IPs via Cloudflare. Download these clean text files from a normal browser and upload them to `gs://bhakti-agent-prod-bhakti-data/01_raw/`:

| Scripture | Source Page (`sanskritdocuments.org`) | Target GCS Path | Expected Units |
|---|---|---|---|
| *Hanumān Cālīsā* | `https://sanskritdocuments.org/doc_z_otherlang_hindi/hanumanchalisa.itx` | `gs://bhakti-agent-prod-bhakti-data/01_raw/hanuman_chalisa.itx` | Exactly **43** (`awa`) |
| *Vāyu Stuti* | `https://sanskritdocuments.org/doc_vishhnu/vAyu_stuti.html` (or `.itx`) | `gs://bhakti-agent-prod-bhakti-data/01_raw/vayu_stuti.html` (or `vayu_stuti.itx`) | **41** main ślokas + Nakha Stuti framing (`sa`) |
| *Adhyātma Rāmāyaṇa* (7 kāṇḍas) | `https://sanskritdocuments.org/doc_raama/` (ITX files for **Bala**, **Ayodhya**, **Aranya**, **Kishkindha**, **Sundara**, **Yuddha**, **Uttara** Kandas) | `gs://bhakti-agent-prod-bhakti-data/01_raw/adhyatma_ramayana/01_bala_kanda.itx`, `02_ayodhya_kanda.itx`, `03_aranya_kanda.itx`, `04_kishkindha_kanda.itx`, `05_sundara_kanda.itx`, `06_yuddha_kanda.itx`, `07_uttara_kanda.itx` | ~**4,300** ślokas (`sa`) |
| *(Optional)* Baij Nath English Translations | Archive.org / sacred-texts plain text per kāṇḍa | `gs://bhakti-agent-prod-bhakti-data/01_raw/adhyatma_ramayana/01_bala_kanda.txt` … `07_uttara_kanda.txt` | Attached automatically if present (warns if `< 95%`, Sanskrit-only otherwise) |

Upload from Cloud Shell (after uploading files into Cloud Shell or a staging folder):

```bash
BUCKET="gs://bhakti-agent-prod-bhakti-data"
gcloud storage cp hanuman_chalisa.itx "${BUCKET}/01_raw/hanuman_chalisa.itx"
gcloud storage cp vayu_stuti.html     "${BUCKET}/01_raw/vayu_stuti.html"
gcloud storage cp adhyatma_ramayana/*.itx "${BUCKET}/01_raw/adhyatma_ramayana/"
# Optional English translations:
# gcloud storage cp adhyatma_ramayana/*.txt "${BUCKET}/01_raw/adhyatma_ramayana/"
```

---

## Step 2 — Parse, Load Postgres & Safely Sync Corpus (Free, \$0 Gemini)

All commands run via the keyless GitHub Actions OIDC bridge (`.github/workflows/gcp_ops.yml`):

```bash
# 1. Parse all 4 scriptures (Sundara Kanda + Chalisa + Vayu Stuti + 7 Adhyatma kandas)
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="parse"

# 2. Upsert all canonical verses into Neon Serverless Postgres
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="load-postgres"

# 3. Atomically update corpus.jsonl while PRESERVING repaired bank.json & paraphrases
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="sync-corpus|--run|/mnt/data/runs/p1a"

# 4. Freeze a collision-safe incremental sample of ONLY the unlabeled Milestone 2 verses
gh workflow run gcp_ops.yml -f action=run-pipeline \
  -f pipeline_args="sample|--run|/mnt/data/runs/p1a|--name|milestone2|--n|0|--only-unlabeled|--pass|1|--prod-view|flash_p0_full"
```

---

## Step 3 — Incremental Pass-1 Labeling on Milestone 2 Only (~\$4–\$5 Gemini Batch)

Because `--sample milestone2` contains **only** the newly added verses (and uses `--batch-prefix milestone2` for `milestone2_p1_*` batch filenames), it **never collides with `all_p1_*` checkpoints** and **never re-labels the 3,198 *Sundara Kāṇḍa* verses**:

```bash
# Submit wave(s) (non-blocking, auto-sharded <= 700 verses/batch, Tier-1 429 safe)
gh workflow run gcp_ops.yml -f action=run-pipeline \
  -f pipeline_args="label|--run|/mnt/data/runs/p1a|--sample|milestone2|--batch-prefix|milestone2|--views|flash_p0_full|--pass|1|--submit-only"

# Collect completed chunks (repeat submit-only / collect waves until all chunks show COLLECTED)
gh workflow run gcp_ops.yml -f action=run-pipeline \
  -f pipeline_args="label|--run|/mnt/data/runs/p1a|--sample|milestone2|--batch-prefix|milestone2|--views|flash_p0_full|--pass|1|--collect"

# Verify cumulative Gemini spend
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="cost|--run|/mnt/data/runs/p1a"
```

---

## Step 4 — Rebuild Posteriors, Re-Index Qdrant Once & Run 48-Case Golden Eval

```bash
# 1. Recompute calibrated posteriors.jsonl + rarity weights_prior.json across all 4 scriptures
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="posteriors|--run|/mnt/data/runs/p1a"

# 2. Single Qdrant re-index (4-layer BM25 folding + Pass-1 profile sparse vectors for all ~7,580 verses)
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="index|--run|/mnt/data/runs/p1a"

# 3. Run full 48-case golden eval (auto-diffed against GCS latest_baseline.json, ~$0.45-$0.60 with judge)
gh workflow run gcp_ops.yml -f action=run-eval -f eval_scope=all -f eval_judge=false
```

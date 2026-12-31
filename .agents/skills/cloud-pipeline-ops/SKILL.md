---
name: cloud-pipeline-ops
description: >-
  Run, deploy, monitor, and debug the Bhakti Phase 1a/1b profile-embedding
  pipeline on Google Cloud Run Jobs, Cloud Build, GCS, Neon Postgres, and
  Qdrant Cloud. Use this skill when deploying pipeline changes, submitting or
  collecting Gemini Batch jobs, running Dawid-Skene calibration, inspecting
  Cloud Run Job failure logs, or indexing vectors into Qdrant.
---

# Cloud Pipeline Operations Runbook

All pipeline steps run inside the serverless `bhakti-pipeline` Cloud Run Job (`us-central1`, GCS bucket `gs://<PROJECT_ID>-bhakti-data` mounted at `/mnt/data`). Never run long jobs on a laptop.

> **Cost Guardrail:** Always state the estimated Gemini API cost and get explicit user approval before triggering any paid batch step (`label`, `repair`, `synth`, `target`, `pool`). Read-only checks (`inspect-gcs`, `cost`) are free.

## 0. Keyless OIDC Ops Bridge (Preferred — Runs Directly via `gh`)

```bash
gh workflow run gcp_ops.yml -f action=deploy-pipeline
gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="cost|--run|/mnt/data/runs/p1a"
gh workflow run gcp_ops.yml -f action=inspect-gcs -f gcs_path="runs/p1a/"
```

## 1. Fast Deploy (Pipeline Only vs Full Stack in Cloud Shell)

```bash
# Agent-only changes (~1m15s–3m, skips bhakti-pipeline Job)
gcloud builds submit --config cloudbuild.agent.yaml .

# Pipeline-only changes (~1m15s, skips bhakti-agent Cloud Run Service)
gcloud builds submit --config cloudbuild.pipeline.yaml .

# Full stack (builds & deploys bhakti-agent + bhakti-pipeline in parallel)
gcloud builds submit --config cloudbuild.yaml .
```

## 2. Single-Container Prep (`parse -> load-postgres -> init -> paraphrase -> sample`)

```bash
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="run-prep,--run,/mnt/data/runs/p1a,--calib-n,600,--min-per-text,45" --wait
```

To reconcile Neon Postgres alone (batched upsert + prune stale rows):
```bash
gcloud run jobs execute bhakti-pipeline --region=us-central1 --args="load-postgres" --wait
```

## 3. Async Gemini Batch Labeling (Never Block 1h Timeout)

Always submit first (`--submit-only`, ~30s) and collect later (`--collect`, idempotent):

```bash
# Calibration 7-view batch submit
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="label,--run,/mnt/data/runs/p1a,--sample,calib,--submit-only" --wait

# Poll & ingest completed batches (safe to re-run until all batches show COLLECTED)
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="label,--run,/mnt/data/runs/p1a,--sample,calib,--collect" --wait
```

## 4. Calibration, Repair, Posteriors, Synthetic Eval & Qdrant Index

```bash
# Dawid-Skene EM + 6 reliability checks
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="calibrate,--run,/mnt/data/runs/p1a,--apply" --wait
gcloud storage cat gs://${GOOGLE_CLOUD_PROJECT:-bhakti-agent-prod}-bhakti-data/runs/p1a/reliability.md

# Repair failing questions (max 2 loops)
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="repair,--run,/mnt/data/runs/p1a" --wait

# Build posteriors + rarity weights, then full-corpus production labeling
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="posteriors,--run,/mnt/data/runs/p1a" --wait
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="label,--run,/mnt/data/runs/p1a,--sample,all,--views,flash_p0_full,--submit-only" --wait

# Synthetic benchmark (`synth`, `target`, `pool` all support --submit-only / --collect)
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="learn,--run,/mnt/data/runs/p1a" --wait
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="eval,--run,/mnt/data/runs/p1a,--split,dev" --wait

# Index verse profiles + BM25 sparse vectors into Qdrant Cloud
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="index,--run,/mnt/data/runs/p1a" --wait

# Print Gemini Batch + sync spend ledger
gcloud run jobs execute bhakti-pipeline --region=us-central1 \
  --args="cost,--run,/mnt/data/runs/p1a" --wait
```

## 5. Debugging a Failed Cloud Run Job Execution

Replace `<EXECUTION_NAME>` with the failed execution ID (e.g. `bhakti-pipeline-xs5tj`):

```bash
gcloud logging read \
  'resource.labels.job_name="bhakti-pipeline" AND labels."run.googleapis.com/execution_name"="<EXECUTION_NAME>"' \
  --limit=60 --format="value(textPayload)"

# Inspect batch checkpoints on GCS
gcloud storage ls -l "gs://${GOOGLE_CLOUD_PROJECT:-bhakti-agent-prod}-bhakti-data/runs/p1a/batch_jobs/"
```

> **Tier-1 Quota & Escaping Notes:**
> - Gemini Paid Tier 1 caps active concurrent enqueued batch tokens at `3,000,000` per model. `label --submit-only` automatically shards large samples (`--max-verses-per-batch`, default `700`) into `_c0`, `_c1`, ... chunks and defers extra batches for a quota-full model (`429 RESOURCE_EXHAUSTED`) while still submitting other models. Once active batches finish and are collected (`--collect`), re-run `--submit-only` to launch the next wave.
> - Whenever a CLI option value contains commas (e.g. `--dims a,b,c`), use `gcloud`'s `^|^` delimiter: `--args="^|^label|--run|/mnt/data/runs/p1a|--dims|a,b,c|--submit-only"`.

## Validation Checklist
- `corpus.jsonl` line count matches expected canonical verses (~3,198 for Sundara Kāṇḍa alone; ~7,470 once all 4 Phase 1a texts are loaded).
- Every submitted batch has a `.state.json` checkpoint; collected batches have `"ingested": true` and a logged entry in `cost_ledger.jsonl`.

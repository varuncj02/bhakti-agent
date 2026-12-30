# Bhakti Agent (Google ADK 2.0 + Profile Embeddings)

Scripture-grounded Q&A agent for Hanuman texts using **Profile Embeddings** (calibrated multi-view Gemini structured annotations + Dawid–Skene + Qdrant sparse RRF) and **Google ADK 2.0 Graph Workflows**, designed for **100% serverless cloud execution** (\$0/mo idle, zero laptop footprint).

## Key Documentation
- **[`AGENTS.md`](AGENTS.md)** — AI coding agent instructions, hard invariants, and verification contract (plus scoped `AGENTS.md` in `bhakti_agent/`, `profile_embed/`, `pipelines/` and on-demand skills in `.agents/skills/`).
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Current implemented system architecture, cloud topology, and offline/online Mermaid diagrams.
- **[`CHANGELOG.md`](CHANGELOG.md)** — Chronological record of shipped features/fixes and current live cloud status.
- **[`docs/phase1_plan_adk.md`](docs/phase1_plan_adk.md)** — Original approved Phase 1 specification, seed question bank, calibration thresholds, and cost model.

## Package Layout

- **`profile_embed/`**: Seed question bank v0 (47 questions, 9 groups, 201 permanent option IDs), flat Pydantic + OpenAPI Batch schemas, `google-genai` async Batch API (`--submit-only`/`--collect`) & deduped cost ledger, Dawid–Skene EM calibration + 6 reliability checks (including Evidence Dependence Score), Qdrant sparse vector scoring + L-BFGS-B weight learning, question boosting, and the `profile-embed` CLI.
- **`bhakti_agent/`**: Google ADK 2.0 `Workflow` (`root_agent` + `app` with `ContextCacheConfig`) with parallel cached single-turn target-profile extractors, deterministic retrieval/fusion `FunctionNode`s + `JoinNode`s, Gemini 3.1 Pro grounded answering, and a deterministic `citation_gate` (UID + verbatim Sanskrit/IAST + sampradāya separation + Gemini 3.1 Flash-Lite per-claim NLI) with a bounded `"PASS"` / `"RETRY"` / `"ABSTAIN"` back-edge.
- **`pipelines/`**: Phase 1a data acquisition, BORI (66 sargas) + Southern (68 sargas) Sundara Kāṇḍa monotonic sarga-shift & SLP1 4-gram DP alignment, optional ByT5-Sanskrit L4 GPU enrichment (skipping Awadhi *Hanumān Cālīsā*), and batched Neon Postgres loading with stale-row reconciliation.
- **`infra/` + `Dockerfile*` + `cloudbuild*.yaml`**: Cloud-only deployment to **Google Cloud Run** (`min-instances=0`), **Cloud Run Jobs** (CPU + optional L4 GPU), **GCS**, **Secret Manager**, **Qdrant Cloud Free Tier** (+ 3-day Cloud Scheduler keep-alive), and **Neon Serverless Postgres**.

## Quick Cloud Deploy (Cloud Shell — No Local Docker Required)

```bash
# 1. One-time GCP bootstrap (GCS bucket, Secret Manager, Cloud Run Jobs, Qdrant keep-alive)
export GOOGLE_CLOUD_PROJECT=bhakti-agent-prod
export GOOGLE_CLOUD_LOCATION=us-central1
bash infra/setup_cloud.sh

# 2. Full parallel deploy (ADK 2.0 Service + CPU Pipeline Job)
gcloud builds submit --config cloudbuild.yaml .

# Or fast pipeline-only deploy (~1m15s, skips bhakti-agent service)
gcloud builds submit --config cloudbuild.pipeline.yaml .

# 3. Open authenticated ADK 2.0 Web UI via Cloud Shell Web Preview (port 8080)
gcloud run services proxy bhakti-agent --region=us-central1 --port=8080
```

## Local Verification

```bash
.venv/bin/ruff check profile_embed bhakti_agent pipelines tests
.venv/bin/pytest -v
```

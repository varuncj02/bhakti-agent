# Bhakti Agent (Google ADK 2.0 + Profile Embeddings)

Scripture-grounded Q&A agent for Hanuman texts using **Profile Embeddings** (calibrated multi-view Gemini structured annotations + Dawid–Skene + Qdrant sparse RRF) and **Google ADK 2.0 Graph Workflows**, designed for **100% serverless cloud execution** (zero laptop footprint).

See [docs/phase1_plan_adk.md](docs/phase1_plan_adk.md) for the complete Phase 1 plan, question bank specification, calibration checks, and cloud cost breakdown.

## Architecture

- **`profile_embed/`**: Seed question bank v0 (47 questions, 9 groups, 201 options), strict flat Pydantic schemas, `google-genai` Batch API & cost ledger, Dawid–Skene EM calibration + 6 reliability checks (including Evidence Dependence Score), Qdrant sparse vector scoring + weight learning, question boosting, and `profile-embed` CLI.
- **`bhakti_agent/`**: Google ADK 2.0 `Workflow` (`root_agent` + `app`) with parallel cached single-turn target-profile extractors, deterministic retrieval/fusion `FunctionNode`s + `JoinNode`s, Gemini 3.1 Pro grounded answering, and a deterministic `citation_gate` (UID + verbatim Sanskrit/IAST + Gemini 3.1 Flash-Lite per-claim NLI) with a bounded `"PASS"` / `"RETRY"` / `"ABSTAIN"` back-edge.
- **`pipelines/`**: Phase 1a data acquisition, BORI + Southern Sundara Kāṇḍa 4-gram DP alignment, ByT5-Sanskrit L4 GPU enrichment (skipping Awadhi *Hanumān Cālīsā*), and Postgres loading.
- **`infra/` + `Dockerfile*` + `cloudbuild.yaml`**: Cloud-only deployment to **Google Cloud Run** (`min-instances=0`), **Cloud Run Jobs** (CPU + L4 GPU), **GCS**, **Secret Manager**, **Qdrant Cloud Free Tier** (+ 3-day Cloud Scheduler keep-alive), and **Neon Serverless Postgres** (or Cloud SQL).

## Quick Cloud Deploy

```bash
# 1. Bootstrap GCP project, GCS bucket, Secret Manager, Cloud Run Jobs & Qdrant keep-alive
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=us-central1
bash infra/setup_cloud.sh

# 2. Build & deploy directly from GitHub via Cloud Build (no local Docker required)
gcloud builds submit --config cloudbuild.yaml .

# Or deploy the ADK 2.0 agent directly via ADK CLI:
adk deploy cloud_run \
  --project=$GOOGLE_CLOUD_PROJECT \
  --region=$GOOGLE_CLOUD_LOCATION \
  --service_name=bhakti-agent \
  --app_name=bhakti_agent \
  --with_ui \
  bhakti_agent/ \
  -- --min-instances=0 --max-instances=3 --memory=512Mi
```

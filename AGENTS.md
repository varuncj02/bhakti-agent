# Bhakti Agent — AI Coding Agent Instructions

This repository implements **Bhakti Profile Embeddings** and the **Bhakti ADK 2.0 Scripture Agent** for Hanuman texts (*Sundara Kāṇḍa*, *Adhyātma Rāmāyaṇa*, *Hanumān Cālīsā*, *Vāyu Stuti*).

Before making non-trivial changes, consult:
- Architecture overview: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Implemented changes & live cloud status: [`CHANGELOG.md`](CHANGELOG.md)
- Original approved Phase 1 spec: [`docs/phase1_plan_adk.md`](docs/phase1_plan_adk.md)
- On-demand operational skills: `.agents/skills/` (`cloud-pipeline-ops`, `adk-agent-eval`, `phase1-corpus-ingestion`)

## Non-Negotiable Invariants

1. **100% Cloud-Only, Zero Laptop Footprint, \$0/mo Idle:**
   - Never introduce steps that require local Docker, local Postgres/Qdrant, or long-running laptop processes.
   - All runtime workloads deploy to Google Cloud Run (`min-instances=0`), Cloud Run Jobs (`bhakti-pipeline`, `bhakti-gpu-enrich`), GCS (`gs://<PROJECT>-bhakti-data` mounted via GCS FUSE at `/mnt/data`), Neon Serverless Postgres, and Qdrant Cloud Free Tier (kept awake by Cloud Scheduler every 3 days).
   - Never add Kafka, Kubernetes, Redis, or always-on worker pools.
2. **Secrets Hygiene:**
   - Never commit, print, or hardcode API keys or database URLs. All runtime credentials live in GCP Secret Manager (`google-api-key`, `bhakti-db-url`, `qdrant-url`, `qdrant-api-key`).
3. **Google GenAI API Version (`v1beta`):**
   - `google-genai 3.9+` defaults to `v1`, which returns `404 NOT_FOUND` on `gemini-3-flash-preview` and `gemini-3.1-pro-preview`. Always preserve `GOOGLE_GENAI_API_VERSION=v1beta` in `profile_embed/llm_gemini.py` and Cloud Build configs.
4. **Google ADK 2.0 Graph API Only:**
   - Target `google-adk>=2.16`. Use `Workflow`, `JoinNode`, `Agent(mode="single_turn", static_instruction=..., output_schema=...)`, `Event(route=..., output=..., state=..., message=...)`, and `App(..., context_cache_config=ContextCacheConfig(...))`. Do **not** revert to legacy `LoopAgent`/`BaseAgent` patterns.
5. **Gemini Batch API Safety:**
   - Never pass raw Pydantic `model_json_schema()` into Batch JSONL `responseSchema` (it emits `$defs`/`$ref`/`additionalProperties` rejected by Gemini REST). Always convert schemas with `pydantic_to_gemini_schema()` in `profile_embed/llm_gemini.py`.
   - Always use non-blocking `--submit-only` followed by `--collect` for Cloud Run Jobs so multi-view Batch runs never hit Cloud Run's 3600s timeout or burn idle compute polling.
   - Never overwrite an existing batch request JSONL if its `.state.json` checkpoint already exists.
6. **Scriptural Grounding & Leakage Integrity:**
   - Never pass `sampradaya`, `canon_layer`, or unapproved `episode_title` into labeling prompts.
   - Never renumber permanent option IDs (`0..200`) in `profile_embed/seed.py`; dropped questions leave tombstones and new questions append new IDs.
   - Never blend readings from different traditions (*sampradāyas*) or fabricate verse text/citations.

## Repository Map

| Path | Role | Scoped Rules |
|---|---|---|
| `profile_embed/` | Seed bank v0, schemas, Gemini Batch client & cost ledger, Dawid–Skene calibration, sparse retrieval & weight learning, boosting, 26-step Typer CLI (`profile-embed`) | [`profile_embed/AGENTS.md`](profile_embed/AGENTS.md) |
| `bhakti_agent/` | Google ADK 2.0 `Workflow` (`root_agent` + `app`), cached target profilers, Qdrant+Neon retrieval/fusion nodes, Gemini 3.1 Pro answerer, deterministic + Flash-Lite NLI `citation_gate` | [`bhakti_agent/AGENTS.md`](bhakti_agent/AGENTS.md) |
| `pipelines/` | Phase 1a downloads, BORI/Southern Sundara Kāṇḍa aligner, Awadhi/Sanskrit parsers, optional ByT5 GPU morph enricher, batched Postgres loader | [`pipelines/AGENTS.md`](pipelines/AGENTS.md) |
| `infra/` & `cloudbuild*.yaml` | GCP bootstrap script and Cloud Build pipelines (`cloudbuild.pipeline.yaml` for fast pipeline-only deploys; `cloudbuild.yaml` for parallel agent+pipeline deploys; `cloudbuild.gpu.yaml` for L4 GPU job) | — |
| `evals/` | Golden ADK evalset (`hanuman_golden.evalset.json`) and thresholds (`test_config.json`) | — |
| `tests/` | Unit & end-to-end offline tests (no network/API calls required) | — |

## Verification & Deploy Contract

Always run both lint and tests before committing or pushing:

```bash
.venv/bin/ruff check profile_embed bhakti_agent pipelines tests
.venv/bin/pytest -v
```

Cloud deployments (run in Google Cloud Shell — never requires local Docker):
- **Pipeline-only change (~1 min):** `gcloud builds submit --config cloudbuild.pipeline.yaml .`
- **Agent + Pipeline change (parallel):** `gcloud builds submit --config cloudbuild.yaml .`
- **Update `CHANGELOG.md`** whenever shipping a meaningful feature, bug fix, or cloud state milestone.

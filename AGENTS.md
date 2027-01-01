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
7. **Strict Cost Guardrails & Non-Circular Execution:**
   - **Never run paid Gemini Batch jobs (`label`, `synth`, `target`, `pool`, `repair`) without stating the estimated USD cost and getting explicit user confirmation first.**
   - **Never run unbounded retry/probe loops** against live Cloud Run or Gemini APIs. Limit live `test-agent` probes to 1–3 targeted queries after an actual agent change, and always verify logic offline with `pytest` first.
   - **Never deploy on docs-only commits.** Use fast targeted builds (`deploy-agent` or `deploy-pipeline`) instead of `deploy-all` unless both changed.
   - **Avoid circular approaches:** Before modifying code or re-running a failed cloud step, diagnose the exact root cause from logs/traces once, fix it cleanly with a regression test, and verify once.

## Repository Map

| Path | Role | Scoped Rules |
|---|---|---|
| `profile_embed/` | Seed bank v0, schemas, shared `verbatim.py` Sanskrit guard, Gemini Batch client & cost ledger, Dawid–Skene calibration, 4-layer BM25/profile sparse retrieval & weight learning, boosting, Typer CLI (`profile-embed` incl. `sync-corpus` & incremental `sample`) | [`profile_embed/AGENTS.md`](profile_embed/AGENTS.md) |
| `bhakti_agent/` | Online Google ADK 2.0 `Workflow` (`root_agent` + `app`, lazy `__init__`), indexed-only cached target profilers, Qdrant+Neon retrieval/fusion nodes (`top_n=12`), Gemini 3.1 Pro answerer (`direct` / `exemplary_guidance` / `abstained`), deterministic + Flash-Lite NLI `citation_gate` — **NEVER imports `bhakti_eval`** | [`bhakti_agent/AGENTS.md`](bhakti_agent/AGENTS.md) |
| `bhakti_eval/` | Standalone Eval-Driven Development package (`bhakti-eval` CLI): ADK wire contracts, deterministic & trajectory checks, Gemini 3 Flash LLM-as-a-Judge autorater, GCS bundle persistence & baseline diffing — **NEVER imports `bhakti_agent` or `google.adk`** | [`bhakti_eval/AGENTS.md`](bhakti_eval/AGENTS.md) |
| `pipelines/` | Phase 1a downloads, BORI/Southern Sundara Kāṇḍa aligner, 7-kāṇḍa *Adhyātma Rāmāyaṇa* / *Hanumān Cālīsā* / *Vāyu Stuti* parsers, optional ByT5 GPU morph enricher, batched Postgres loader | [`pipelines/AGENTS.md`](pipelines/AGENTS.md) |
| `.github/workflows/` & `scripts/` | Automated CI (`ci.yml`), keyless OIDC GCP Ops & Deploy (`gcp_ops.yml`), zero-dep live ADK trace probe (`scripts/live_agent_probe.py`), thin `scripts/run_eval.py` wrapper | — |
| `infra/` & `cloudbuild*.yaml` | GCP bootstrap & keyless OIDC WIF setup (`setup_cloud.sh`, `setup_github_wif.sh`) and targeted Cloud Build pipelines (`cloudbuild.agent.yaml`, `cloudbuild.pipeline.yaml`, `cloudbuild.yaml`, `cloudbuild.gpu.yaml`) | — |
| `evals/` | Canonical 48-case golden benchset (`golden_v1.jsonl`: 15 `sundara_only` + 33 `full_phase1a`), synced ADK evalset (`hanuman_golden.evalset.json`), and judge thresholds (`test_config.json`) | — |
| `tests/` & `tests_e2e/` | Offline unit, workflow, parser, batch, eval, and architecture-boundary tests (`tests/`) + requirement-driven opaque-box E2E suite (`tests_e2e/`) | — |

## Verification & Deploy Contract

Always run both lint and tests before committing or pushing:

```bash
.venv/bin/ruff check profile_embed bhakti_agent bhakti_eval pipelines tests scripts
.venv/bin/pytest -v
```

### Live Cloud Endpoints & Keyless OIDC Ops (Zero Laptop / Zero Static Keys)
- **Live Cloud Run ADK Service:** `bhakti-agent` (`us-central1`, private authenticated IAM, `min-instances=0`, `512Mi`, ships zero `bhakti_eval` code).
- **Live Cloud Run Pipeline Job:** `bhakti-pipeline` (`us-central1`, `2 vCPU`, `4 GiB`, GCS FUSE `/mnt/data`).
- **Persistent Eval Run Store:** `gs://<PROJECT>-bhakti-data/eval_runs/<run_id>/{summary.json,cases.jsonl,report.md}` + `latest_baseline.json`.
- **Milestone 2 Ingestion Runbook:** [`docs/milestone2_runbook.md`](docs/milestone2_runbook.md).
- **Keyless GitHub Actions Bridge (`.github/workflows/gcp_ops.yml`):**
  - **Agent-only deploy:** `gh workflow run gcp_ops.yml -f action=deploy-agent`
  - **Pipeline-only deploy:** `gh workflow run gcp_ops.yml -f action=deploy-pipeline`
  - **Full parallel deploy:** `gh workflow run gcp_ops.yml -f action=deploy-all`
  - **Run pipeline job + stream logs:** `gh workflow run gcp_ops.yml -f action=run-pipeline -f pipeline_args="cost|--run|/mnt/data/runs/p1a"`
  - **Bounded live trace probe (1–3 queries):** `gh workflow run gcp_ops.yml -f action=test-agent -f queries="q1||q2"`
  - **First-class Golden Eval (det + trajectory + optional LLM judge + GCS store):** `gh workflow run gcp_ops.yml -f action=run-eval -f eval_scope=sundara_only -f eval_judge=false`
  - **Read-only GCS inspection:** `gh workflow run gcp_ops.yml -f action=inspect-gcs -f gcs_path="runs/p1a/"`
- **Update `CHANGELOG.md`** whenever shipping a meaningful feature, bug fix, or cloud state milestone.

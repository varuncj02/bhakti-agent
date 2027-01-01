# Bhakti Agent (Google ADK 2.0 + Profile Embeddings)

Scripture-grounded Q&A agent for Hanuman texts using **Profile Embeddings** (calibrated multi-view Gemini structured annotations + Dawid–Skene + Qdrant sparse RRF) and **Google ADK 2.0 Graph Workflows**, designed for **100% serverless cloud execution** (\$0/mo idle, zero laptop footprint).

## Key Documentation
- **[`AGENTS.md`](AGENTS.md)** — AI coding agent instructions, hard invariants, cost guardrails, and verification contract (plus scoped `AGENTS.md` in `bhakti_agent/`, `bhakti_eval/`, `profile_embed/`, `pipelines/` and on-demand skills in `.agents/skills/`).
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Current implemented system architecture, runtime-vs-eval boundary, cloud topology, and Mermaid diagrams.
- **[`docs/milestone2_runbook.md`](docs/milestone2_runbook.md)** — Exact raw upload, incremental zero-relabeling, and 48-case before/after eval runbook for Milestone 2 (*Hanumān Cālīsā*, *Vāyu Stuti*, 7-kāṇḍa *Adhyātma Rāmāyaṇa*).
- **[`CHANGELOG.md`](CHANGELOG.md)** — Chronological record of shipped features/fixes and current live cloud status.
- **[`docs/phase1_plan_adk.md`](docs/phase1_plan_adk.md)** — Original approved Phase 1 specification, seed question bank, calibration thresholds, and cost model.

## Package Layout

- **`profile_embed/`**: Seed question bank v0 (47 questions, 9 groups, 201 permanent option IDs), shared pure-stdlib `verbatim.py` Sanskrit guard, flat Pydantic + OpenAPI Batch schemas, `google-genai` async Batch API (`--submit-only`/`--collect`) & deduped cost ledger, Dawid–Skene EM calibration + 6 reliability checks, 4-layer Sanskrit/ASCII/phonetic BM25 + Qdrant sparse profile scoring, L-BFGS-B weight learning, question boosting, and the `profile-embed` CLI (including `sync-corpus` and incremental `--only-unlabeled` sampling).
- **`bhakti_agent/`**: Online Google ADK 2.0 `Workflow` (`root_agent` + `app` with lazy `__init__` and `ContextCacheConfig`), indexed-only cached single-turn target-profile extractors, deterministic retrieval/fusion `FunctionNode`s (`top_n=12`) + `JoinNode`s, Gemini 3.1 Pro grounded answering (`direct` / `exemplary_guidance` / `abstained`), and deterministic + Flash-Lite NLI `citation_gate`. Strictly isolated from `bhakti_eval/`.
- **`bhakti_eval/`**: Standalone Eval-Driven Development package (`bhakti-eval` CLI, zero imports of `bhakti_agent` or `google.adk`): ADK wire contracts, deterministic & trajectory checks, Gemini 3 Flash LLM-as-a-Judge autorater, persistent GCS `eval_runs/` bundles & baseline diffing across the 48-case `evals/golden_v1.jsonl` benchset.
- **`pipelines/`**: Phase 1a data acquisition, BORI (66 sargas) + Southern (68 sargas) Sundara Kāṇḍa alignment, hardened 7-kāṇḍa *Adhyātma Rāmāyaṇa* / *Hanumān Cālīsā* / *Vāyu Stuti* parsers, optional ByT5-Sanskrit L4 GPU enrichment, and batched Neon Postgres loading.
- **`infra/` + `Dockerfile*` + `cloudbuild*.yaml` + `.github/workflows/`**: Cloud-only deployment to **Google Cloud Run** (`min-instances=0`, zero `bhakti_eval` code in serving image), **Cloud Run Jobs**, **GCS**, **Secret Manager**, **Qdrant Cloud Free Tier**, **Neon Serverless Postgres**, and keyless OIDC GitHub Actions CI/CD (`ci.yml`, `gcp_ops.yml`).

## Quick Cloud Deploy (Keyless OIDC or Cloud Shell — No Local Docker Required)

```bash
# Keyless OIDC deploys & ops via GitHub Actions
gh workflow run gcp_ops.yml -f action=deploy-all
gh workflow run gcp_ops.yml -f action=run-eval -f eval_scope=sundara_only -f eval_judge=false

# Open authenticated ADK 2.0 Web UI via Cloud Shell Web Preview (port 8080)
gcloud run services proxy bhakti-agent --region=us-central1 --port=8080
```

## Local Verification

```bash
.venv/bin/ruff check profile_embed bhakti_agent bhakti_eval pipelines tests scripts
.venv/bin/pytest -v
```

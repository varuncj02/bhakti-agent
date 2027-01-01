# Bhakti Agent — System Architecture

> Current as of commit `415d93f` (December 2026). For the original design rationale, seed bank definitions, and math proofs, see [`docs/phase1_plan_adk.md`](phase1_plan_adk.md).

## 1. High-Level Cloud Topology (\$0/mo Idle, Zero Laptop Footprint)

Every workload runs serverlessly on Google Cloud + managed free-tier stores:

```mermaid
flowchart LR
    GH["GitHub (varuncj02/bhakti-agent)"] --> CB["Cloud Build<br/>cloudbuild.yaml / cloudbuild.pipeline.yaml"]
    CB --> AR["Artifact Registry<br/>agent & pipeline images"]
    AR --> CRSvc["Cloud Run Service<br/>bhakti-agent (ADK 2.0)<br/>min=0, 512Mi, v1beta"]
    AR --> CRJob["Cloud Run Job<br/>bhakti-pipeline (CPU)<br/>2 vCPU, 4Gi, 3600s"]
    GCS[("GCS Bucket<br/>gs://bhakti-agent-prod-bhakti-data<br/>mounted at /mnt/data")] <--> CRJob
    CRJob <--> GemBatch["Gemini Batch API (v1beta)<br/>Flash / Pro / Flash-Lite<br/>50% batch pricing"]
    CRJob --> Neon[("Neon Serverless Postgres<br/>Canonical verbatim verses")]
    CRJob --> Qdrant[("Qdrant Cloud Free Tier<br/>Sparse Profile + BM25 vectors")]
    Sched["Cloud Scheduler<br/>qdrant-keepalive (every 3d)"] --> Qdrant
    CRSvc <--> Qdrant
    CRSvc <--> Neon
    CRSvc <--> GemLive["Gemini Live API (v1beta)<br/>Context Caching + NLI"]
    SM["GCP Secret Manager<br/>API keys & DB URL"] -.-> CRSvc
    SM -.-> CRJob
```

## 2. Offline Phase 1a / 1b Profile Embedding Pipeline (`profile_embed/` + `pipelines/`)

All stages run via `profile-embed` subcommands inside `bhakti-pipeline` (`--args="..."`):

```mermaid
flowchart TD
    D["1. download<br/>GRETIL BORI + valmikiramayan.net<br/>(+ manual GCS upload for Cloudflare texts)"] --> P["2. parse<br/>Monotonic sarga-shift + SLP1 4-gram DP<br/>3,198 deduplicated Sundara Kanda verses"]
    P --> PG["3. load-postgres<br/>Batched executemany (500) +<br/>prune stale UIDs"]
    P --> I["4. init -> paraphrase -> sample<br/>47 seed questions (201 permanent IDs)<br/>8-worker concurrent p1 + 600-verse calib"]
    I --> LS["5a. label --submit-only<br/>7 views x 2 groups = 14 Gemini Batches<br/>OpenAPI schema, exits in ~30s"]
    LS --> LC["5b. label --collect<br/>Idempotent poll, fault-tolerant ingest,<br/>deduped batch CostLedger"]
    LC --> CAL["6. calibrate --apply<br/>Dawid-Skene EM + 6 reliability checks<br/>(acc, alpha, wording k, EDS, ptr, support)"]
    CAL -->|failing dims| REP["7. repair (max 2 loops)<br/>Gemini 3.1 Pro rewrite + clear old rows"]
    REP --> LS
    CAL -->|passing dims| POST["8. posteriors + full-corpus label<br/>Calibrated P(option | verse) + rarity weights"]
    POST --> SY["9. synth -> target -> pool -> learn -> eval<br/>L-BFGS-B weights + 5-system bootstrap eval"]
    SY -->|Phase 1b boosting| B["10. propose -> pilot-sample -> score-candidates"]
    SY --> IDX["11. index<br/>Upload sparse profile + BM25 vectors to Qdrant"]
```

### Key Offline Components
- **Seed Bank v0 ([`profile_embed/seed.py`](../profile_embed/seed.py)):** 47 questions across 9 groups, 201 permanent non-renumbering option IDs (`0..200`), strict doctrine thresholds (`>= 0.92` accuracy for `d_*`), and Pass 2 gating rules (`is_gate_open` auto-fills closed gates with 0 API calls).
- **7 Calibration Views ([`profile_embed/llm_gemini.py`](../profile_embed/llm_gemini.py)):**
  - *Voting (4):* `flash_p0_full` (`gemini-3-flash-preview`), `flash_p1_full` (paraphrase), `pro_p0_full` (`gemini-3.1-pro-preview`), `lite_p0_full` (`gemini-3.1-flash-lite`).
  - *Probes (3, never vote):* `flash_p0_sa` (Sanskrit only), `flash_p0_tr` (translation only), `flash_p0_ablated` (verse hidden, context kept for Evidence Dependence Score).
- **OpenAPI Batch Schema (`pydantic_to_gemini_schema`):** Converts Pydantic v2 models into flat inlined OpenAPI schemas (`OBJECT`/`STRING`/`ARRAY`/`INTEGER`, `propertyOrdering`, zero `$defs`/`$ref`/`additionalProperties`) accepted by Gemini Batch JSONL.
- **Resumable Async Checkpoints & Tier-1 Quota Waves:** Every batch writes `<job>.state.json` on GCS; `--submit-only` skips existing checkpoints, defers extra batches per model on `429 RESOURCE_EXHAUSTED` (Gemini Paid Tier 1 caps active concurrent enqueued tokens at `3M/model`) while continuing other models (`pro_p0_full`, `lite_p0_full`), `--collect` skips `"ingested": true` jobs, and `record_batch_results_cost` deduplicates spend by `job_id` in `cost_ledger.jsonl`.

## 3. Online Google ADK 2.0 Scripture Agent (`bhakti_agent/`)

`bhakti_agent/agent.py` wires an ADK 2.0 `Workflow` wrapped in `App(..., context_cache_config=ContextCacheConfig(...))`:

```mermaid
flowchart LR
    U["User Query"] --> Q1["profile_q1<br/>Gemini 3 Flash (cached)"]
    U --> Q2["profile_q2<br/>Gemini 3 Flash (cached)"]
    U --> Q3["profile_q3<br/>Gemini 3 Flash (cached)"]
    U --> BM["bm25_retrieve<br/>Qdrant BM25 sparse"]
    Q1 --> J1["JoinNode (target_join)"]
    Q2 --> J1
    Q3 --> J1
    J1 --> PR["profile_retrieve<br/>Qdrant sparse dot-product"]
    PR --> J2["JoinNode (retrieval_join)"]
    BM --> J2
    J2 --> FH["fuse_and_hydrate<br/>Weighted RRF + Neon Postgres verbatim text"]
    FH --> ANS["answer_agent<br/>Gemini 3.1 Pro (GroundedAnswerOutput)"]
    ANS --> GATE["citation_gate<br/>UID + verbatim Sanskrit/IAST +<br/>sampradaya check + Flash-Lite NLI"]
    GATE -->|PASS| OUT["Verified Answer"]
    GATE -->|RETRY max 1| ANS
    GATE -->|ABSTAIN| PRUNE["prune_or_abstain<br/>Safe refusal / pruned claims"]
```

## 4. Standalone Eval-Driven Development Subsystem (`bhakti_eval/` + `evals/`)

`bhakti_eval/` is strictly decoupled from the online ADK runtime (`bhakti_agent/`):
- **One-Way Wire Boundary:** `bhakti_eval/` never imports `bhakti_agent`, `google.adk`, or `scripts`. It observes live or recorded ADK `/run` JSON event streams through `bhakti_eval/contracts.py` (`ObservedVerse`, `ObservedClaim`, `ObservedAnswer`, `AgentRunTrace`), and shares only pure-stdlib `profile_embed/verbatim.py` with `bhakti_agent/citation_gate.py`.
- **Zero Eval Code in Serving Container:** `Dockerfile` never ships `bhakti_eval/` source code, keeping Cloud Run `bhakti-agent` minimal (`<= 512Mi` RAM).
- **48-Case Golden Benchset (`evals/golden_v1.jsonl` ↔ `evals/hanuman_golden.evalset.json`):** 15 `sundara_only` + 33 `full_phase1a` cases across 5 categories (`direct_fact`, `life_guidance`, `sampradaya_compare`, `sanskrit_phalashruti`, `folklore_abstention`), evaluated across deterministic checks, ADK graph trajectories, and optional Gemini 3 Flash LLM-as-a-Judge rubrics via `bhakti-eval` / `gcp_ops.yml`.

## 5. Storage & Schema Boundaries

| Store | What Lives There | Source of Truth For |
|---|---|---|
| **GCS (`gs://bhakti-agent-prod-bhakti-data`)** | `01_raw/`, `02_parsed_jsonl/`, `03_enriched_jsonl/`, `runs/p1a/` (`corpus.jsonl`, `bank.json`, `samples/`, `batch_jobs/`, `annotations.jsonl`, `posteriors.jsonl`, `reliability.md`, `cost_ledger.jsonl`), `eval_runs/<run_id>/` (`summary.json`, `cases.jsonl`, `report.md`, `latest_baseline.json`) | Pipeline artifacts, resumable checkpoints, persistent eval bundles & baselines |
| **Neon Serverless Postgres (`verses` table)** | Canonical deduplicated verses keyed by `uid` with `alt_uids`, Devanagari/IAST/SLP1, `segments`, `lemmas`, `translations`, `episode_id`, `sampradaya` | Verbatim verse hydration and citation verification |
| **Qdrant Cloud (`bhakti_verses_v1`)** | Named sparse vectors (`profile` using permanent option IDs + 4-layer folded `bm25`) and filterable metadata (`scripture`, `sampradaya`, `canon_layer`) | Online hybrid retrieval (sparse dot-product + BM25, `BHAKTI_RRF_TOP_N=12`) |
| **GCP Secret Manager** | `google-api-key`, `bhakti-db-url`, `qdrant-url`, `qdrant-api-key` | All runtime credentials |

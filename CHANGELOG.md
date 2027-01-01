# Changelog & Live Cloud Status

All notable architectural changes, bug fixes, and cloud deployment milestones for **Bhakti Agent**.

---

## Current Live Cloud Status (`bhakti-agent-prod`, `us-central1`)

| Component / Milestone | Status | Notes |
|---|---|---|
| GCP infra (`Secret Manager`, `Artifact Registry`, GCS bucket, `qdrant-keepalive` scheduler) | **Live** | `gs://bhakti-agent-prod-bhakti-data`, 3-day Qdrant keep-alive active |
| Cloud Run ADK 2.0 Service (`bhakti-agent`) | **Live (Upgraded)** | Private authenticated service, `min-instances=0`, `512Mi` RAM; Milestone 1 deployed via OIDC (`52924385368`) & verified on 3-query suite (`52924833290`) |
| Keyless GitHub Actions CI/CD + GCP Ops Bridge | **Live** | `ci.yml` (Ruff + 26 pytest + ADK smoke check) & `gcp_ops.yml` (OIDC WIF deploy/pipeline/probe/GCS) |
| Cloud Run CPU Pipeline Job (`bhakti-pipeline`) | **Deployed** | Fast pipeline-only deploy (`cloudbuild.pipeline.yaml`, ~1m14s) |
| Phase 1a Sundara Kāṇḍa download, parse & alignment | **Done** | **3,198** deduplicated verses in `runs/p1a/corpus.jsonl` |
| Neon Serverless Postgres sync (`verses` table) | **Done** | Synced & reconciled to exact 3,198 canonical verses (5.57s) |
| Seed bank `p1` paraphrases + 600-verse `calib` sample | **Done** | Saved in `runs/p1a/bank.json` and `runs/p1a/samples/calib.json` |
| Step 3: 600-verse 7-view Pass-1 Calibration Batch (`label`) | **Done** | **14/14 batches collected** (`142,800` annotations, `0` item errors); total spend **\$12.10** (`46.1%` Batch cache hit rate) |
| Step 4: Dawid–Skene Calibration (`calibrate --apply`) & Repair | **Done** | Pass-1 calibration + repair locked in (`flash_p0_full=0.974`) |
| Step 5: Full 3,198-verse Pass-1 labeling & calibrated posteriors | **Done** | **10/10 chunks collected** (`$3.92`), **`108,732` calibrated posterior rows** written (`$19.55` cumulative total!) |
| Step 6: Qdrant Cloud indexing (`index`) & Live ADK 2.0 Q&A | **Live!** | **3,198 verses indexed** into `bhakti_verses_v1` (`bhakti-pipeline-24wf2`); `qdrant-keepalive` updated to authenticated `:6333/collections` |
| Step 7: Add *Hanumān Cālīsā*, *Vāyu Stuti*, *Adhyātma Rāmāyaṇa* + Pass 2 + Synthetic Eval | **Next** | Upload remaining texts to `01_raw/`, run Pass 2 (`q_*`, `event`), and run `synth`/`learn`/`eval` |
| Optional ByT5-Sanskrit GPU Job (`bhakti-gpu-enrich`) | **Blocked on quota** | New project has `0` L4 quota (`g.co/cloudrun/gpu-quota`); CPU path unblocked |

---

## Implemented Changes (Chronological)

### 2027-01-01 — Milestone 2 Zero-Cloudflare Ingestion, Audited 93.3% Baseline & 100-Case Anti-Reward-Hacking Eval Suite
- **Audited Live Eval Baseline (`20270101_030047_df017ac62758`):** Live `sundara_only` eval jumped **76.9% → 93.3% (14/15, +16.4%)** with **100% trajectory (15/15)**, **100% `sanskrit_phalashruti` (3/3)**, **100% `life_guidance` (3/3)**, and **100% `folklore_abstention` (4/4)** after deploying 4-layer BM25 folding + `top_n=12`. Full trace audit confirmed zero reward hacking; added `promote-baseline` action to `.github/workflows/gcp_ops.yml` to promote audited runs at \$0 cost.
- **Zero-Cloudflare Milestone 2 Ingestion (`pipelines/download.py`, `pipelines/parse_and_align.py`, `profile_embed/cli.py`):** Wired public GitHub mirror (`lalitaalaalitah/sanskrit-documents-dump`) for *Hanumān Cālīsā* (`hanuman40.html`, 43 units), *Vāyu Stuti* (`vAyu_stuti.html`, 43 units = 2 Nakha Stuti + 41 main ślokas), and all 7 kāṇḍas of *Adhyātma Rāmāyaṇa* (4,242 ślokas across 65 sargas) — **4,328 new Milestone 2 verses** (**7,526** total Phase 1a verses), zero manual laptop uploads required.
- **100-Case Anti-Reward-Hacking Eval Suite (`evals/golden_v1.jsonl`, `bhakti_eval/`):** Expanded benchset from 48 → **100 cases** (**20 `sundara_only` + 80 `full_phase1a`**; **72 `dev` + 28 `holdout`**) with deterministic `forbidden_uid_prefixes` (31 cases), `min_distinct_sampradayas` (10 cases), `--split` CLI filter, and `by_split` Markdown anti-overfitting reporting; synced 1:1 to `evals/hanuman_golden.evalset.json`.

### 2026-12-31 — BM25 Sanskrit/ASCII Folding, Milestone 2 Incremental Pipeline, Clean `bhakti_eval/` Separation & 48-Case Golden Benchset
- **BM25 4-Layer Sanskrit/ASCII/Phonetic Folding & `top_n=12`:** Added shared `tokenize_bm25_terms()` (`profile_embed/retrieval.py` + `profile_embed/synth.py`) indexing raw Unicode tokens, NFD ASCII-folded tokens, visarga/anusvāra/case-stem folds, and `"ph:"` phonetic folds so ASCII queries (`anirveda`, `chudamani`, `lanka`) match diacritic/inflected IAST (`anirvedaḥ`, `cūḍāmaṇiṃ`, `laṅkā`); raised `BHAKTI_RRF_TOP_N` default `8 → 12`.
- **Milestone 2 Full Phase 1a Pipeline (`pipelines/parse_and_align.py`, `profile_embed/cli.py`, `docs/milestone2_runbook.md`):**
  - Hardened 7-kāṇḍa *Adhyātma Rāmāyaṇa* ITX parser (`ADHYATMA_KANDAS`, `resolve_adhyatma_kanda()`) and wired `01_raw/adhyatma_ramayana/*.itx` (+ optional Baij Nath `*.txt` + `vayu_stuti.itx` fallback) into `profile-embed parse`.
  - Added `sync-corpus` and `init`/`run-prep --keep-bank` to preserve repaired `bank.json` & paraphrases while atomically updating `corpus.jsonl`.
  - Added incremental `sample --only-unlabeled --scriptures --n 0` and `label --batch-prefix` + scripture/kāṇḍa-scoped `±2` context windows so Milestone 2 never re-labels or re-pays for the 3,198 *Sundara Kāṇḍa* verses.
- **Strict Runtime (`bhakti_agent/`) vs. Eval (`bhakti_eval/`) Architectural Separation:**
  - Extracted shared pure-stdlib `profile_embed/verbatim.py`; made `bhakti_agent/__init__.py` lazy (`__getattr__`); deleted `bhakti_agent/evals.py`.
  - Created standalone top-level `bhakti_eval/` package (`contracts`, `schemas`, `dataset`, `checks`, `judge`, `reporting`, `client`, `cli`, `bhakti-eval` CLI) with **zero imports from `bhakti_agent`, `google.adk`, or `scripts`** (enforced by `tests/test_architecture_boundaries.py`).
  - Excluded `bhakti_eval/` from the Cloud Run serving `Dockerfile`; updated `gcp_ops.yml` `run-eval` to install lightweight `bhakti-eval` deps without ADK runtime bloat.
- **48-Case Golden Benchset:** Expanded `evals/golden_v1.jsonl` (retaining all 24 existing `eval_id`s + 24 new cases → **15 `sundara_only` + 33 `full_phase1a`** across all 4 scriptures & 5 categories) and synced `evals/hanuman_golden.evalset.json`.
- **Pre-Milestone-2 Baseline Eval (`20261231_183956_6b8b354b08bc`):** Stored in `gs://bhakti-agent-prod-bhakti-data/eval_runs/` (`76.9%` overall, `100%` trajectory, `100%` `life_guidance` 3/3, `100%` `folklore_abstention` 4/4) — directly surfaced the BM25 ASCII/diacritic gap fixed above.

### `6b8b354` — First-Class Eval-Driven Development (EDD) System & 24-Case Golden Suite
- **Expanded Golden Dataset (`evals/golden_v1.jsonl` + synced `evals/hanuman_golden.evalset.json`):** 24 realistic test cases spanning 5 buckets (`direct_fact`, `life_guidance`, `sampradaya_compare`, `sanskrit_phalashruti`, `folklore_abstention`), tagged `sundara_only` (13) vs `full_phase1a` (11) for clean pre-/post-Milestone-2 benchmarking.
- **4-Layer Eval Engine (`bhakti_agent/evals.py` + `scripts/run_eval.py`):**
  1. **Deterministic checks:** `answer_mode`, abstention precision/recall, citation UID integrity, required scripture/UID prefix coverage, verbatim Devanagari/IAST, *sampradāya* separation, retrieval hygiene.
  2. **ADK 2.0 Graph Trajectory checks:** node execution path, `citation_gate` attempts/routes (first-pass vs retry recovery), terminal node, thought summary presence, latency p50/p95.
  3. **Golden-dependent LLM-as-a-Judge (`JudgeRubricScore`):** Gemini 3 Flash 1–5 structured rubrics (`helpfulness_and_directness`, `scriptural_faithfulness`, `sampradaya_separation`, `boundary_calibration`) with pass/fail rationale.
  4. **Persistent GCS Eval Run Store & Baseline Diffing:** wired `action=run-eval` into `.github/workflows/gcp_ops.yml` to persist immutable `gs://<PROJECT>-bhakti-data/eval_runs/<run_id>/{summary.json,cases.jsonl,report.md}` bundles, auto-diff against `latest_baseline.json`, and render directly to GitHub Step Summary.
- **Offline Tests:** Added `tests/test_eval_runner.py` verifying dataset integrity, ADK sync, Gemini judge schema safety, deterministic + trajectory failure detection, and baseline diff reports (**28/28** passing).

### `e76dbe6`..`92986f5` — Milestone 1 Live Verified: Indexed-Only Retrieval, Grounded Exemplary Guidance, ADK Thought Traces & Keyless OIDC CI/CD
- **Fixed unlabeled-dimension `-2.3026` phantom penalty:** Updated `initialize_rarity_weights` (`profile_embed/retrieval.py`) to track `indexed_qids` and zero-weight unlabeled dimensions (e.g., Pass-2 dims before Pass 2 runs), plus added `is_dimension_indexed` / `is_option_populated` guards (compatible with both new and legacy GCS `weights_prior.json` files).
- **Indexed-only ADK query profilers & rich trace observability:** Updated `_build_profile_agents`, `profile_retrieve`, `fuse_and_hydrate`, and `citation_gate` (`bhakti_agent/`) to pack only indexed dimensions (2 parallel calls for Pass-1-only corpora), enable `include_thoughts=True` on profile and answer agents, record `temp:profile_trace` / `temp:bm25_trace` / `temp:retrieval_summary` / `temp:citation_gate_trace` (per-claim NLI verdicts) in ADK state, and add `answer_mode` (`direct` | `exemplary_guidance` | `abstained`) + `reasoning_summary` to `GroundedAnswer`.
- **Grounded exemplary guidance for life/devotional questions:** Upgraded `ANSWER_SYSTEM_INSTRUCTION` (`bhakti_agent/agent.py`) and `TARGET_PROFILE_RULES` (`profile_embed/prompts.py`) so reflective/devotional questions (e.g., stress, fear, grief) synthesize grounded guidance from narrative examples/prayers/counsel (still 100% NLI-verified) while keeping hard abstention for unsupported factual/folklore claims.
- **Free GitHub Actions CI/CD + Keyless GCP Ops Bridge:** Added `.github/workflows/ci.yml` (`actions/checkout@v6` for SHA-256 repo + Ruff + pytest + ADK smoke check), `.github/workflows/gcp_ops.yml` (keyless OIDC deploys, Cloud Run Job execution with log streaming, live ADK trace probing via WIF ID token, GCS inspection), `scripts/live_agent_probe.py`, and one-time `infra/setup_github_wif.sh`.
- **Live Verification (`52924385368` + `52924833290`):**
  - Direct fact (*"Ashoka grove proof"*): `EVENTS=11` (2 indexed profile groups), `mode=direct`, `abstained=False`, `claims=2`, passed NLI first try.
  - Ambiguous life-guidance (*"stress and trouble"*): `mode=exemplary_guidance`, `abstained=False`, NLI `RETRY` refined 4→3 strictly entailed claims and `PASS`ed (previously abstained!).
  - Unsupported folklore (*"sindoor story"*): `mode=abstained`, `abstained=True`, `claims=0` (12.27s).
- **AI-Readiness & Cost Guardrails:** Added Invariant #7 (strict cost confirmation & non-circular execution) and live OIDC endpoint docs across `AGENTS.md` and `.agents/skills/`.

### `91e1580` — Live ADK `response_schema` Fix (`additionalProperties`), `DEFAULT_ROUTE` & Fast Agent Build
- Removed `ConfigDict(extra="forbid")` from `build_label_group_schema` and `build_target_profile_schema` (`profile_embed/schemas.py`) so Gemini Developer API (`v1beta`) accepts `profile_group_1/2/3` structured outputs without `400 INVALID_ARGUMENT: Unknown name "additional_properties"`.
- Added `DEFAULT_ROUTE: abstain_or_prune` fallback to `citation_gate` in `bhakti_agent/agent.py` (clears ADK 2.17 Web UI `[NO DEFAULT]` warning).
- Added fast agent-only [`cloudbuild.agent.yaml`](cloudbuild.agent.yaml) and mounted GCS read-only at `/mnt/data` on `bhakti-agent` so live queries load the repaired `bank.json` and calibrated `weights_prior.json`.

### `87281f5` & `e673beb` — Qdrant Cloud Upsert Resilience & Compact Payloads
- Hardened `index_verses_to_qdrant` (`profile_embed/retrieval.py`): compacts stored posterior dicts (omitting `< 0.02` entries to shrink HTTP payloads ~5×), reduces `batch_size` to `64`, creates keyword payload indexes (`scripture`, `kanda`, `sampradaya`, `canon_layer`), and adds 4× exponential-backoff retry on transient `ConnectionResetError` / timeouts.
- Set `timeout=60` on `QdrantClient` in `profile_embed/cli.py` and `timeout=30` in `bhakti_agent/retrieval_nodes.py`.
- **Live Milestone:** Completed all 10/10 full-corpus Pass-1 chunks (`$3.92`) and wrote all **108,732 calibrated posterior rows** (`3,198 × 34`) for **\$19.55 cumulative total**.

### `6a0b332` — Automatic Batch Verse Sharding (`--max-verses-per-batch 700`)
- Added deterministic `--max-verses-per-batch` sharding (`_c0`, `_c1`, ...) to `label` in `profile_embed/cli.py` so full-corpus (`3,198`-verse) batches stay safely under Gemini Paid Tier 1's `3,000,000` single-batch/concurrent token cap.
- Documented `gcloud` `^|^` comma escaping and chunking in `.agents/skills/cloud-pipeline-ops/SKILL.md`, and expanded offline tests to **23/23 passing**.
- **Production Model Decision:** `calibrate` confirmed `flash_p0_full=0.974`, `flash_p1_full=0.972`, `pro_p0_full=0.876`, `lite_p0_full=0.859` -> selected **`flash_p0_full`** for full-corpus production labeling.

### `2d43ddd` — Calibration Edge-Case Fixes & `--dims` Batch Namespacing
- **Calibration Rules (`profile_embed/calibration.py`):**
  - Unlabeled questions (e.g. Pass-2 dims before Pass 2 runs) now report `action="pending"` instead of `repair`.
  - Rare / other-scripture questions with `support < 5` immediately report `action="hold_enrich"` instead of triggering `repair` on degenerate `alpha`/`EDS` metrics.
  - Context-scope questions (`speaker`, `addressee`, `location`, `event`) allow empty intra-verse pointers when carried over from `±2` surrounding context (still validating any provided indices).
  - Verse-scope continuous-scene questions with `0.10 <= EDS < 0.40` pass when all other 5 checks (including `pointer_validity >= 0.85`) pass, while `EDS < 0.10` still hard-fails context guessing.
- **CLI Improvements (`profile_embed/cli.py`):**
  - Namespaced `--dims` batch filenames (`_d<N>_<hash>`) so post-repair recalibration batches never collide with full-pass `.state.json` checkpoints.
  - Added `--pass` filter, full action-count breakdown, and per-view mean Dawid–Skene accuracy comparison (`flash` vs `lite` vs `pro`) to `calibrate`.
- **Live Milestone:** Completed all 14/14 Pass-1 calibration batches (`142,800` annotations, `0` item errors) for **\$12.10** total (`46.1%` cache hit rate).

### `5bb4ecb` & `415d93f` — Per-Model 429 Batch Quota Deferral (Tier-1 3M Concurrent Token Cap)
- Updated `label --submit-only` in `profile_embed/cli.py` to catch `429 RESOURCE_EXHAUSTED` (Paid Tier 1's `3,000,000` active concurrent enqueued batch tokens per model), defer remaining batches for that model cleanly without wasted uploads, and continue submitting other models (`pro_p0_full`, `lite_p0_full`) in the same run.
- Added offline test coverage (`test_cli_label_defers_quota_full_model_and_submits_other_models`, **21/21** passing) and fixed `gcloud storage ls -l` in `.agents/skills/cloud-pipeline-ops/SKILL.md`.
- Verified live in Cloud Run Job `bhakti-pipeline-j5v8v` (completed in 36.34s).

### `66e47bd` — AI-Ready Repository Pack
- Added canonical root [`AGENTS.md`](AGENTS.md) + `CLAUDE.md` pointer and package-scoped rules (`bhakti_agent/AGENTS.md`, `profile_embed/AGENTS.md`, `pipelines/AGENTS.md`).
- Added 3 progressive-disclosure workspace skills under `.agents/skills/`: `cloud-pipeline-ops`, `adk-agent-eval`, and `phase1-corpus-ingestion`.
- Added living [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and this [`CHANGELOG.md`](CHANGELOG.md), and refreshed [`README.md`](README.md).

### `f8421e0` — Async Gemini Batch Submit/Collect, OpenAPI Schema Fix, Cost Tracking, Postgres Reconciliation & Fast Pipeline Build
- **Async Batch Orchestration (`profile_embed/llm_gemini.py`, `profile_embed/cli.py`):** Added `submit_batch_async()`, `poll_batch_once()`, `mark_batch_ingested()`, and `--submit-only` / `--collect` flags across `label`, `synth`, `target`, and `pool` so multi-view batches run in parallel on Google's Batch servers without hitting Cloud Run's 1h job timeout or paying idle polling compute.
- **Gemini Batch OpenAPI Schema Fix (`pydantic_to_gemini_schema`):** Inlines Pydantic `$defs`/`$ref`, uppercases OpenAPI types, emits `propertyOrdering`, and strips `additionalProperties` for REST Batch JSONL compatibility.
- **Fault-Tolerant Collection & Batch Cost Ledger:** Tolerates individual malformed/errored batch response lines during ingestion and logs exact deduped batch token usage (including `thoughtsTokenCount`) via `record_batch_results_cost()`.
- **GCS FUSE Write Safety:** Thread-locked `CostLedger` and refactored `paraphrase` so worker threads return usage metadata for sequential main-thread ledger writes.
- **Neon Postgres Batching & Stale Cleanup (`pipelines/load_postgres.py`):** Switched to 500-row `executemany` chunks and automatic `DELETE FROM verses WHERE NOT (uid = ANY(%s))` reconciliation (pruned ~1,690 stale rows in 5.57s).
- **Cloud Build Speedups:** Added `cloudbuild.pipeline.yaml` (reduced pipeline deploys from ~5m19s to **1m14s**) and parallelized `agent`/`pipeline` steps in `cloudbuild.yaml` via `waitFor`.
- **Tests:** Expanded offline test suite to **20/20 passing** (`tests/test_batch_and_postgres.py`).

### `0aa4271` — BORI–Southern Sarga-Shift & SLP1 Sandhi Alignment, `run-prep`, Docker Layer Caching
- Implemented monotonic sarga-shift matching (66 BORI sargas vs 68 Southern sargas) + SLP1 normalization (`M->m`, `H->s`, `cC->tS`) and stripped stray `--` segments, deduplicating Sundara Kāṇḍa cleanly from `4,888` down to **`3,198`** verses.
- Added single-container `profile-embed run-prep` (`parse -> load-postgres -> init -> paraphrase -> sample`), 8-worker concurrent `paraphrase`, and `--cache-from` Docker layer caching.

### `ac19211` — Strict UID Uniqueness & Non-Empty Segment Guards
- Guaranteed strictly unique verse UIDs and filtered empty segments in `pipelines/parse_and_align.py` and `profile_embed/cli.py`.

### `eddaeb2` — Gemini `v1beta`, GRETIL Suffix Parser & `valmikiramayan.net` `sundarasans` Fix
- Set `GOOGLE_GENAI_API_VERSION=v1beta` to fix `404 NOT_FOUND` on `gemini-3-flash-preview` / `gemini-3.1-pro-preview` under `google-genai 3.9+`.
- Fixed GRETIL parser for suffix `R_5,SSS.VVV` markers and switched Southern parser/downloader to `sundarasans{1..68}.htm` with Cloudflare challenge detection on `sanskritdocuments.org`.

### `352e5ef` — Cloud Run Job Native CLI Subcommands
- Exposed `download`, `parse`, and `load-postgres` directly on the `profile-embed` Typer CLI so every stage runs via `gcloud run jobs execute --args=...` (no `--command` flag required).

### `88f1254`, `6f7ea63`, `82ed26e` — Cloud Build & Cloud Run GPU Config Fixes
- Added `--no-gpu-zonal-redundancy` to `cloudbuild.gpu.yaml`, replaced `${SHORT_SHA}` with `${BUILD_ID}`, and removed nested bucket substitutions in Cloud Build configs.

### `008c458` & `4266d2a` — Initial Full Implementation of Phase 1a/1b & Google ADK 2.0 Agent
- Built complete `profile_embed/` package (47-question / 201-option seed bank v0, flat schemas, 7 Gemini views, Dawid–Skene EM + 6 reliability checks, Qdrant sparse scoring + L-BFGS-B weight learning, 5-system bootstrap eval, question boosting, 26-step CLI).
- Built Google ADK 2.0 `Workflow` agent (`bhakti_agent/`) with cached parallel target profilers, Qdrant+Neon retrieval/hydration nodes, Gemini 3.1 Pro answerer, and deterministic + Flash-Lite NLI `citation_gate` with bounded retry/abstain routing.
- Added all Phase 1a parsers, ByT5-Sanskrit GPU enricher, GCP bootstrap script (`infra/setup_cloud.sh`), Dockerfiles, golden ADK evalset, and 16 core offline tests.

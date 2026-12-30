# `profile_embed/` — Profile Embeddings & Calibration Rules

## Question Bank & Schema Invariants
- **Permanent Option IDs (`seed.py`):** Seed bank v0 has **47 questions, 9 groups, 201 options** (`option_id` `0..200`). Never renumber existing option IDs—Qdrant sparse vector indices depend on them permanently. Dropped questions stay tombstoned; boosted questions append new IDs.
- **No `anyOf` or `$defs` in Batch JSONL (`schemas.py`, `llm_gemini.py`):** `write_batch_jsonl()` MUST serialize schemas through `pydantic_to_gemini_schema()` (inlined OpenAPI types, `propertyOrdering`, no `$defs`/`$ref`/`additionalProperties`).
- **Anti-Leakage (`prompts.py`):** Labeling prompts MUST NOT include `sampradaya`, `canon_layer`, or unapproved `episode_title` (`episode_title_approved == False`).
- **Evidence Pointers:** Every non-default, non-`"unclear"` answer requires valid 0-indexed segment indices (`validate_evidence()`).

## Calibration & Reliability (`calibration.py`)
- **7 Views (`llm_gemini.py`):**
  - Voting (4): `flash_p0_full`, `flash_p1_full`, `pro_p0_full`, `lite_p0_full`.
  - Diagnostic probes (3, never vote): `flash_p0_sa`, `flash_p0_tr`, `flash_p0_ablated`.
- **Dawid–Skene EM:** Full `K×K` confusion matrices for questions with `<= 4` options; scalar accuracy model for `> 4` options.
- **6 Reliability Checks:** Production accuracy (`>= 0.85`, or `>= 0.92` for strict doctrine `d_*`), Krippendorff's `alpha >= 0.60`, wording stability `kappa >= 0.60`, Evidence Dependence Score `EDS` (exempt for `scope == "context"`; hard fail `< 0.10`; continuous epic scenes `0.10..0.40` pass when all other 5 checks including `pointer_validity >= 0.85` pass), pointer validity (`>= 0.85`; `scope == "context"` validates provided pointers without penalizing context-carried `[]`), non-default support `>= 5` (`< 5` immediately yields `hold_enrich`; unlabeled Pass-2 dims yield `pending`).

## Cloud Run Job & GCS FUSE Safety (`cli.py`, `llm_gemini.py`)
- **GCS FUSE single-writer rule:** Never append to files on `/mnt/data` concurrently from worker threads (e.g., `paraphrase` collects usage dicts from `ThreadPoolExecutor` workers and writes `CostLedger` sequentially on the main thread).
- **Async Batch Pattern & Tier-1 Quota Waves:** Cloud Run Jobs have a 3600s timeout and Gemini Paid Tier 1 caps active concurrent enqueued batch tokens at `3,000,000` per model (`429 RESOURCE_EXHAUSTED`). Always use `--submit-only` (writes `.state.json` checkpoints, namespaces `--dims` filenames to avoid collisions with full-pass runs, gracefully defers quota-full models while continuing other models, and exits in ~35s) followed by `--collect` (polls once, ingests completed results with per-line error tolerance, logs deduped batch token costs via `record_batch_results_cost()`, and marks `"ingested": true`). Re-run `--submit-only` after each wave finishes to enqueue deferred batches.
- **Cloud Run CLI Arguments:** Because `gcloud run jobs execute` does not support `--command`, every operational step must be a Typer subcommand on the `profile-embed` entrypoint (`--args="..."`).

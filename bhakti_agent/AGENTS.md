# `bhakti_agent/` — ADK 2.0 Runtime Agent Rules

## Graph Architecture
`bhakti_agent/agent.py` defines an ADK 2.0 `Workflow` (`root_agent`) wrapped in `App(name="bhakti_agent", root_agent=root_agent, context_cache_config=ContextCacheConfig(...))`:
- **Fan-out:** 3 cached single-turn Gemini 3 Flash profile agents (`profile_q1`, `profile_q2`, `profile_q3`, using `static_instruction` for Gemini Context Caching) run in parallel with deterministic `bm25_retrieve`.
- **Join & Hydrate:** `JoinNode`s merge the 3 target profile shards -> `profile_retrieve` (Qdrant sparse dot product) -> `fuse_and_hydrate` (weighted RRF + verbatim verse hydration from Neon Postgres).
- **Grounded Answer & Gate:** `answer_agent` (Gemini 3.1 Pro, structured `GroundedAnswerOutput`) -> `citation_gate` returning `Event(route=...)`:
  - `"PASS"` -> terminal output.
  - `"RETRY"` -> loops back to `answer_agent` once (`max_retries=1`) with exact failure diagnostics in state.
  - `"ABSTAIN"` -> second failure invokes `prune_or_abstain` so unsupported claims never leak.

## Strict Invariants
1. **No local ML weights in the serving image (`Dockerfile`):** Keep `bhakti-agent` under `512Mi` RAM. Per-claim NLI in `citation_gate.py` uses `gemini-3.1-flash-lite` via API—never bundle PyTorch, Transformers, or local NLI models into `bhakti_agent/`.
2. **ADK 2.0 imports:** `ContextCacheConfig` lives in `google.adk.agents.context_cache_config`. Verify all graph edits with `tests/test_adk_workflow.py`.
3. **Citation Gate checks must stay intact:**
   - Every cited UID must exist in the hydrated evidence pool.
   - Quoted Devanagari/IAST strings must match verbatim text from Postgres.
   - Distinct *sampradāya* readings must stay separated (never silently blended).
   - Every substantive claim must be supported by its cited verse(s).
4. **Structured Schemas:** Keep `bhakti_agent/schemas.py` and `profile_embed/schemas.py` flat, free of `anyOf` unions, and **never** use `ConfigDict(extra="forbid")` (Gemini Developer API rejects `additionalProperties` inside `generation_config.response_schema`).
5. **Fast Deploy & GCS Mount:** Deploy agent-only edits in ~1m15s with `gcloud builds submit --config cloudbuild.agent.yaml .` (mounts `gs://<PROJECT>-bhakti-data` read-only at `/mnt/data` for `bank.json` + calibrated weights).
6. **Strict Runtime vs. Eval Boundary:** `bhakti_agent/` MUST NEVER import `bhakti_eval`. Keep `bhakti_agent/__init__.py` lazy (`__getattr__`), share verbatim Sanskrit checks via `profile_embed.verbatim`, and keep `bhakti_eval/` out of the Cloud Run serving `Dockerfile`.

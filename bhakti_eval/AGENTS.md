# `bhakti_eval/` — Standalone Evaluation Subsystem Rules

`bhakti_eval/` is the first-class Eval-Driven Development (EDD) package for the Bhakti ADK 2.0 Scripture Agent.

## Strict Architectural Boundary (Enforced by `tests/test_architecture_boundaries.py`)
1. **Zero Runtime Coupling:** `bhakti_eval/` MUST NEVER import `bhakti_agent`, `google.adk`, or `scripts`.
2. **Explicit Wire Contract (`contracts.py`):** All agent outputs are observed solely as ADK `/run` JSON event streams parsed into `ObservedVerse`, `ObservedClaim`, `ObservedAnswer`, and `AgentRunTrace`.
3. **Shared Verbatim Validator:** Reuse `profile_embed.verbatim.check_verbatim_sanskrit` (pure stdlib) so runtime `citation_gate` and offline `bhakti_eval.checks` share one source of truth without importing each other.
4. **Never Shipped in Serving Container:** `Dockerfile` (Cloud Run `bhakti-agent`) must NOT ship `bhakti_eval/` source code.
5. **CLI Entrypoint:** Registered as `bhakti-eval = "bhakti_eval.cli:main"` in `pyproject.toml`; `scripts/run_eval.py` is a thin wrapper delegating to `bhakti_eval.cli:main`.
6. **Dataset Separation:** Benchmark data lives exclusively under `evals/` (`golden_v1.jsonl`, synced `hanuman_golden.evalset.json`, `test_config.json`). Always run `bhakti-eval --sync-adk-evalset` after editing `evals/golden_v1.jsonl`.

---
name: adk-agent-eval
description: >-
  Test, evaluate, deploy, and preview the Bhakti Google ADK 2.0 scripture
  Q&A agent (`bhakti_agent/`). Use this skill when modifying the ADK 2.0
  workflow graph, citation gate, retrieval nodes, or golden evalset, or when
  deploying and testing the live Cloud Run service.
---

# ADK 2.0 Agent Testing, Evaluation & Preview

## 1. Local Offline Verification (No Cloud Credentials Required)

Always run lint and the full offline test suite before committing:

```bash
.venv/bin/ruff check profile_embed bhakti_agent pipelines tests scripts
.venv/bin/pytest -v
```

Confirm specifically that `tests/test_adk_workflow.py` passes:
- `test_adk2_workflow_and_app_construct_cleanly` (verifies `Workflow`, `JoinNode`, `ContextCacheConfig`, and edges).
- `test_citation_gate_uid_verbatim_sanskrit_sampradaya_and_nli` (verifies UID validation, verbatim Devanagari/IAST guard, sampradāya separation, and Flash-Lite NLI routing).
- `test_indexed_only_profile_agents_and_thought_traces` (verifies unlabeled Pass-2 dims are excluded, `include_thoughts=True` is set, and `exemplary_guidance` + NLI verdicts work).
- `test_golden_evalset_is_valid_json` (verifies `evals/hanuman_golden.evalset.json`).

## 2. First-Class Eval-Driven Development (`evals/golden_v1.jsonl` + `bhakti_agent/evals.py`)

Golden cases live in `evals/golden_v1.jsonl` (24 cases across `direct_fact`, `life_guidance`, `sampradaya_compare`, `sanskrit_phalashruti`, `folklore_abstention`, tagged `sundara_only` vs `full_phase1a`). Whenever editing `golden_v1.jsonl`, sync ADK's native `.evalset.json`:

```bash
PYTHONPATH=. .venv/bin/python scripts/run_eval.py --sync-adk-evalset
```

Run the live 4-layer evaluation suite (Deterministic + ADK Graph Trajectory + optional Gemini 3 Flash LLM-as-a-Judge + persistent GCS store `gs://<PROJECT>-bhakti-data/eval_runs/`):

```bash
# Pre-Milestone-2 baseline (13 sundara_only cases, deterministic + trajectory, ~$0.13 agent cost)
gh workflow run gcp_ops.yml -f action=run-eval -f eval_scope=sundara_only -f eval_judge=false -f promote_baseline=true

# Full 24-case post-Milestone-2 eval with LLM-as-a-Judge (~$0.30 total)
gh workflow run gcp_ops.yml -f action=run-eval -f eval_scope=all -f eval_judge=true
```

Check all three answer modes:
- `direct`: Supported factual/textual queries cite exact valid UIDs and verbatim Sanskrit/IAST.
- `exemplary_guidance`: Life/devotional guidance queries synthesize strictly grounded narrative/prayer/counsel citations without hallucinating rules.
- `abstained`: Unsupported/popular folklore queries (e.g. sindoor story) abstain cleanly with `claims=[]`.

## 3. Cloud Deploy, Bounded Live Trace Probe & Private Web UI Preview

Prefer the keyless OIDC GitHub Actions bridge (zero static keys, zero laptop setup):

```bash
# Fast agent-only deploy (~1m15s–3m via cloudbuild.agent.yaml)
gh workflow run gcp_ops.yml -f action=deploy-agent

# Bounded live trace probe (1–3 targeted queries, ~$0.01/query; prints THOUGHT, mode, reasoning, citations)
gh workflow run gcp_ops.yml -f action=test-agent -f queries="q1||q2"

# Open authenticated ADK 2.0 Web UI interactively in Cloud Shell (Web Preview -> port 8080)
gcloud run services proxy bhakti-agent --region=us-central1 --port=8080
```

## Guardrails
- Keep `Dockerfile` free of PyTorch/Transformers so `bhakti-agent` stays within `512Mi` RAM and cold-starts fast at `min-instances=0`.
- Keep `GOOGLE_GENAI_API_VERSION=v1beta` set on the Cloud Run service environment.
- **Cost guardrail:** Never run unbounded live probe/eval loops; verify eval logic offline with `tests/test_eval_runner.py` first, state estimated USD cost before running full live eval suites, and never redeploy on docs-only commits.

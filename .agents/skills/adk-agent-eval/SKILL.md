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
.venv/bin/ruff check profile_embed bhakti_agent pipelines tests
.venv/bin/pytest -v
```

Confirm specifically that `tests/test_adk_workflow.py` passes:
- `test_adk2_workflow_and_app_construct_cleanly` (verifies `Workflow`, `JoinNode`, `ContextCacheConfig`, and edges).
- `test_citation_gate_uid_verbatim_sanskrit_sampradaya_and_nli` (verifies UID validation, verbatim Devanagari/IAST guard, sampradāya separation, and Flash-Lite NLI routing).
- `test_golden_evalset_is_valid_json` (verifies `evals/hanuman_golden.evalset.json`).

## 2. ADK Golden Evaluation

Once Qdrant Cloud and Neon Postgres are populated and `GOOGLE_API_KEY` is configured:

```bash
adk eval bhakti_agent evals/hanuman_golden.evalset.json \
  --config_file_path=evals/test_config.json \
  --print_detailed_results
```

Check both:
- Supported scripture queries cite exact valid UIDs and verbatim Sanskrit/IAST.
- Unsupported/popular folklore queries trigger `"ABSTAIN"` cleanly without hallucinated citations.

## 3. Cloud Deploy & Private Web UI Preview

```bash
# Deploy updated ADK 2.0 service + pipeline in parallel
gcloud builds submit --config cloudbuild.yaml .

# Open authenticated ADK 2.0 Web UI via Cloud Shell Web Preview on port 8080
gcloud run services proxy bhakti-agent --region=us-central1 --port=8080
```

## Guardrails
- Keep `Dockerfile` free of PyTorch/Transformers so `bhakti-agent` stays within `512Mi` RAM and cold-starts fast at `min-instances=0`.
- Keep `GOOGLE_GENAI_API_VERSION=v1beta` set on the Cloud Run service environment.

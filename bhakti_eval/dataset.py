"""Golden dataset loading and ADK native `.evalset.json` synchronization."""

from __future__ import annotations

import json
from pathlib import Path

from bhakti_eval.schemas import GoldenEvalCase


def load_golden_cases(
    path: Path,
    *,
    scope: str = "all",
    category: str = "",
    split: str = "all",
    limit: int = 0,
) -> list[GoldenEvalCase]:
    """Load golden cases from JSONL with optional scope, category, split, and limit filters."""
    cases: list[GoldenEvalCase] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        case = GoldenEvalCase.model_validate_json(line)
        if scope != "all" and case.corpus_scope != scope:
            continue
        if category and case.category != category:
            continue
        if split != "all" and case.split != split:
            continue
        cases.append(case)
        if limit > 0 and len(cases) >= limit:
            break
    return cases


def export_adk_evalset_json(
    cases: list[GoldenEvalCase],
    out_path: Path,
    eval_set_id: str = "hanuman_golden_v1",
) -> None:
    """Sync the canonical JSONL golden suite into Google ADK's native `.evalset.json` format."""
    eval_cases = []
    for idx, c in enumerate(cases, start=1):
        eval_cases.append(
            {
                "eval_id": c.eval_id,
                "conversation": [
                    {
                        "invocation_id": f"inv_{idx:03d}",
                        "user_content": {"parts": [{"text": c.query}], "role": "user"},
                        "final_response": {
                            "parts": [{"text": c.reference_answer}],
                            "role": "model",
                        },
                    }
                ],
                "session_input": {
                    "app_name": "bhakti_agent",
                    "user_id": "eval_user",
                    "state": {},
                },
            }
        )
    payload = {
        "eval_set_id": eval_set_id,
        "name": "Hanuman Scripture Golden EvalSet (v1)",
        "description": (
            "Auto-synced from evals/golden_v1.jsonl covering direct facts, ambiguous life guidance, "
            "multi-sampradaya comparisons, Sanskrit/phalashruti queries, and folklore abstention traps."
        ),
        "eval_cases": eval_cases,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

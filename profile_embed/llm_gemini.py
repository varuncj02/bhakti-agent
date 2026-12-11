"""Google GenAI (Gemini) client wrapper, 7 calibration views, Batch API jobs, and cost ledger."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from profile_embed.prompts import InputMode

# December 2026 Gemini API list rates per 1M tokens (USD)
GEMINI_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3-flash-preview": {
        "input": 0.50,
        "output": 3.00,
        "cached_input": 0.05,
        "batch_discount": 0.50,
    },
    "gemini-3.1-pro-preview": {
        "input": 2.00,
        "output": 12.00,
        "cached_input": 0.20,
        "batch_discount": 0.50,
    },
    "gemini-3.1-flash-lite": {
        "input": 0.25,
        "output": 1.50,
        "cached_input": 0.025,
        "batch_discount": 0.50,
    },
}


@dataclass(frozen=True)
class ViewSpec:
    """One annotator view = fixed (model, wording, input mode, voting role)."""

    name: str
    model: str
    wording: str
    input_mode: InputMode
    votes: bool
    role: str


DEFAULT_VIEWS: dict[str, ViewSpec] = {
    "flash_p0_full": ViewSpec(
        name="flash_p0_full",
        model="gemini-3-flash-preview",
        wording="p0",
        input_mode="full",
        votes=True,
        role="Default production view for the whole corpus",
    ),
    "flash_p1_full": ViewSpec(
        name="flash_p1_full",
        model="gemini-3-flash-preview",
        wording="p1",
        input_mode="full",
        votes=True,
        role="Tests wording stability (paraphrase 1)",
    ),
    "pro_p0_full": ViewSpec(
        name="pro_p0_full",
        model="gemini-3.1-pro-preview",
        wording="p0",
        input_mode="full",
        votes=True,
        role="Strongest reader",
    ),
    "lite_p0_full": ViewSpec(
        name="lite_p0_full",
        model="gemini-3.1-flash-lite",
        wording="p0",
        input_mode="full",
        votes=True,
        role="Cheap production candidate if calibration passes",
    ),
    "flash_p0_sa": ViewSpec(
        name="flash_p0_sa",
        model="gemini-3-flash-preview",
        wording="p0",
        input_mode="sa",
        votes=False,
        role="Probe: is Sanskrit alone enough?",
    ),
    "flash_p0_tr": ViewSpec(
        name="flash_p0_tr",
        model="gemini-3-flash-preview",
        wording="p0",
        input_mode="tr",
        votes=False,
        role="Probe: does the translation add meaning Sanskrit lacks?",
    ),
    "flash_p0_ablated": ViewSpec(
        name="flash_p0_ablated",
        model="gemini-3-flash-preview",
        wording="p0",
        input_mode="ablated",
        votes=False,
        role="Probe: verse hidden, context kept (Evidence Dependence Score). Never votes",
    ),
}

VOTING_VIEWS = [v.name for v in DEFAULT_VIEWS.values() if v.votes]


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    is_batch: bool = True,
) -> float:
    """Compute estimated USD cost for a Gemini call or batch job."""
    rates = GEMINI_PRICING_PER_1M.get(model, GEMINI_PRICING_PER_1M["gemini-3-flash-preview"])
    mult = rates["batch_discount"] if is_batch else 1.0
    uncached_in = max(0, input_tokens - cached_tokens)
    in_cost = (uncached_in / 1_000_000) * rates["input"] * mult
    cache_cost = (cached_tokens / 1_000_000) * rates["cached_input"] * mult
    out_cost = (output_tokens / 1_000_000) * rates["output"] * mult
    return round(in_cost + cache_cost + out_cost, 6)


class CostLedger:
    """Append-only JSONL ledger tracking Gemini token spend across pipeline stages."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        stage: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        is_batch: bool = True,
        job_id: str = "",
    ) -> float:
        usd = estimate_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            is_batch=is_batch,
        )
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "stage": stage,
            "model": model,
            "is_batch": is_batch,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "cost_usd": usd,
            "job_id": job_id,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return usd

    def summarize(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"total_usd": 0.0, "by_stage": {}, "cache_hit_rate": 0.0}
        by_stage: dict[str, float] = {}
        total_in = 0
        total_cached = 0
        total_usd = 0.0
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                stage = row["stage"]
                by_stage[stage] = round(by_stage.get(stage, 0.0) + row["cost_usd"], 4)
                total_usd += row["cost_usd"]
                total_in += row.get("input_tokens", 0)
                total_cached += row.get("cached_tokens", 0)
        return {
            "total_usd": round(total_usd, 4),
            "by_stage": by_stage,
            "cache_hit_rate": round(total_cached / total_in, 4) if total_in else 0.0,
        }


def make_genai_client():
    """Construct a `google.genai.Client` supporting AI Studio API key or Vertex/Enterprise."""
    from google import genai
    from google.genai import types

    api_version = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta")
    http_opts = types.HttpOptions(api_version=api_version)

    use_enterprise = os.getenv("GOOGLE_GENAI_USE_ENTERPRISE", "").lower() in ("1", "true", "yes")
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
    if use_enterprise or use_vertex:
        return genai.Client(
            vertexai=True,
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
            http_options=http_opts,
        )
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GOOGLE_API_KEY (AI Studio) or GOOGLE_GENAI_USE_ENTERPRISE=TRUE with GOOGLE_CLOUD_PROJECT."
        )
    return genai.Client(api_key=api_key, http_options=http_opts)


def generate_structured_sync(
    *,
    model: str,
    system_instruction: str,
    user_prompt: str,
    response_schema: type[BaseModel],
    thinking_level: str = "LOW",
    ledger: CostLedger | None = None,
    stage: str = "sync",
) -> BaseModel:
    """Single synchronous structured call via `google-genai` with low thinking level."""
    from google.genai import types

    client = make_genai_client()
    level = getattr(types.ThinkingLevel, thinking_level.upper(), types.ThinkingLevel.LOW)
    resp = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=response_schema,
            thinking_config=types.ThinkingConfig(thinking_level=level),
        ),
    )
    if ledger and getattr(resp, "usage_metadata", None):
        um = resp.usage_metadata
        ledger.record(
            stage=stage,
            model=model,
            input_tokens=getattr(um, "prompt_token_count", 0) or 0,
            cached_tokens=getattr(um, "cached_content_token_count", 0) or 0,
            output_tokens=getattr(um, "candidates_token_count", 0) or 0,
            is_batch=False,
        )
    return response_schema.model_validate_json(resp.text)


def write_batch_jsonl(
    *,
    requests_path: Path,
    items: list[tuple[str, str]],
    system_instruction: str,
    response_schema: type[BaseModel],
    thinking_level: str = "LOW",
    cached_content: str | None = None,
) -> Path:
    """Write a resumable Gemini Batch API JSONL file on disk (or GCS FUSE mount).

    Each item is `(custom_key, user_prompt)`.
    """
    requests_path.parent.mkdir(parents=True, exist_ok=True)
    json_schema = response_schema.model_json_schema()
    with requests_path.open("w", encoding="utf-8") as f:
        for key, prompt in items:
            req_body: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": json_schema,
                    "thinkingConfig": {"thinkingLevel": thinking_level.upper()},
                },
            }
            if cached_content:
                req_body["cachedContent"] = cached_content
            else:
                req_body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
            f.write(json.dumps({"key": key, "request": req_body}, ensure_ascii=False) + "\n")
    return requests_path


def submit_and_wait_batch(
    *,
    model: str,
    requests_path: Path,
    state_path: Path,
    poll_interval_s: int = 30,
) -> Path:
    """Submit a JSONL file to the Gemini Batch API with crash-safe disk checkpointing.

    If `state_path` already contains a batch job name, resumes polling instead of
    resubmitting—guaranteeing paid work is never duplicated on Cloud Run Job restart.
    """
    client = make_genai_client()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    results_path = requests_path.with_suffix(".results.jsonl")
    if results_path.exists():
        return results_path

    if state_path.exists():
        job_name = json.loads(state_path.read_text(encoding="utf-8"))["job_name"]
    else:
        uploaded = client.files.upload(
            file=str(requests_path),
            config={"mime_type": "jsonl"},
        )
        job = client.batches.create(
            model=model,
            src=uploaded.name,
            config={"display_name": requests_path.stem},
        )
        job_name = job.name
        state_path.write_text(
            json.dumps({"job_name": job_name, "model": model, "src": str(requests_path)}, indent=2),
            encoding="utf-8",
        )

    terminal_ok = {"JOB_STATE_SUCCEEDED", "SUCCEEDED"}
    terminal_bad = {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED", "FAILED", "CANCELLED"}
    while True:
        job = client.batches.get(name=job_name)
        state_str = str(getattr(job, "state", ""))
        if any(s in state_str for s in terminal_ok):
            break
        if any(s in state_str for s in terminal_bad):
            raise RuntimeError(f"Gemini Batch job {job_name} ended with state {state_str}")
        time.sleep(poll_interval_s)

    dest = getattr(job, "dest", None)
    dest_file = getattr(dest, "file_name", None) if dest else None
    if dest_file:
        raw_bytes = client.files.download(file=dest_file)
        results_path.write_bytes(raw_bytes)
    else:
        # Inline responses fallback
        inlined = getattr(dest, "inlined_responses", None) or []
        with results_path.open("w", encoding="utf-8") as f:
            for item in inlined:
                f.write(json.dumps(item.model_dump() if hasattr(item, "model_dump") else item) + "\n")
    return results_path

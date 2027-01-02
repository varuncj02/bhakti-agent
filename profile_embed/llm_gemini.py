"""Google GenAI (Gemini) client wrapper, 7 calibration views, Batch API jobs, and cost ledger."""

from __future__ import annotations

import json
import os
import threading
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
    """Thread-safe append-only JSONL ledger tracking Gemini token spend across pipeline stages."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def recorded_job_ids(self) -> set[str]:
        """Return all non-empty `job_id` values already recorded in the ledger."""
        if not self.path.exists():
            return set()
        seen: set[str] = set()
        with self._lock, self.path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                jid = row.get("job_id", "")
                if jid:
                    seen.add(jid)
        return seen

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
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return usd

    def summarize(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"total_usd": 0.0, "by_stage": {}, "cache_hit_rate": 0.0}
        by_stage: dict[str, float] = {}
        total_in = 0
        total_cached = 0
        total_usd = 0.0
        with self._lock, self.path.open("r", encoding="utf-8") as f:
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


def record_batch_results_cost(
    *,
    results_path: Path,
    ledger: CostLedger,
    stage: str,
    model: str,
    job_id: str,
) -> float:
    """Sum `usageMetadata` across a Gemini Batch results JSONL and record once in `CostLedger`."""
    if job_id and job_id in ledger.recorded_job_ids():
        return 0.0
    total_in = 0
    total_cached = 0
    total_out = 0
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            resp = rec.get("response") or {}
            um = resp.get("usageMetadata") or resp.get("usage_metadata") or {}
            total_in += int(um.get("promptTokenCount") or um.get("prompt_token_count") or 0)
            total_cached += int(um.get("cachedContentTokenCount") or um.get("cached_content_token_count") or 0)
            cand_out = int(um.get("candidatesTokenCount") or um.get("candidates_token_count") or 0)
            thought_out = int(um.get("thoughtsTokenCount") or um.get("thoughts_token_count") or 0)
            total_out += cand_out + thought_out
    if total_in == 0 and total_out == 0:
        return 0.0
    return ledger.record(
        stage=stage,
        model=model,
        input_tokens=total_in,
        output_tokens=total_out,
        cached_tokens=total_cached,
        is_batch=True,
        job_id=job_id,
    )


def pydantic_to_gemini_schema(response_schema: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic v2 model into an inlined Gemini OpenAPI `responseSchema` dict.

    Inlines all `$defs`/`$ref` pointers, uppercases OpenAPI types (`OBJECT`, `STRING`,
    `ARRAY`, `INTEGER`, `NUMBER`, `BOOLEAN`), strips `additionalProperties`, and emits
    `propertyOrdering` for deterministic structured output in Gemini Batch JSONL files.
    """
    raw = response_schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def _convert(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            ref_name = node["$ref"].split("defs/")[-1]
            resolved = _convert(dict(defs[ref_name]))
            if "description" in node and "description" not in resolved:
                resolved["description"] = node["description"]
            return resolved

        out: dict[str, Any] = {}
        t = node.get("type")
        if isinstance(t, str):
            out["type"] = t.upper()
        if "description" in node:
            out["description"] = node["description"]
        if "enum" in node:
            out["enum"] = list(node["enum"])
        elif "const" in node:
            out["enum"] = [node["const"]]
        if out.get("type") == "OBJECT" and "properties" in node:
            props = {k: _convert(dict(v)) for k, v in node["properties"].items()}
            out["properties"] = props
            if "required" in node:
                out["required"] = list(node["required"])
            if len(props) > 1:
                out["propertyOrdering"] = list(props.keys())
        elif out.get("type") == "ARRAY" and "items" in node:
            out["items"] = _convert(dict(node["items"]))
        return out

    return _convert(raw)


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
    usage_out: dict[str, int] | None = None,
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
    um = getattr(resp, "usage_metadata", None)
    if um is not None:
        in_tok = getattr(um, "prompt_token_count", 0) or 0
        cached_tok = getattr(um, "cached_content_token_count", 0) or 0
        cand_tok = getattr(um, "candidates_token_count", 0) or 0
        thought_tok = getattr(um, "thoughts_token_count", 0) or 0
        out_tok = cand_tok + thought_tok
        if usage_out is not None:
            usage_out["input_tokens"] = in_tok
            usage_out["cached_tokens"] = cached_tok
            usage_out["output_tokens"] = out_tok
        if ledger:
            ledger.record(
                stage=stage,
                model=model,
                input_tokens=in_tok,
                cached_tokens=cached_tok,
                output_tokens=out_tok,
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
    openapi_schema = pydantic_to_gemini_schema(response_schema)
    with requests_path.open("w", encoding="utf-8") as f:
        for key, prompt in items:
            req_body: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": openapi_schema,
                    "thinkingConfig": {"thinkingLevel": thinking_level.upper()},
                },
            }
            if cached_content:
                req_body["cachedContent"] = cached_content
            else:
                req_body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
            f.write(json.dumps({"key": key, "request": req_body}, ensure_ascii=False) + "\n")
    return requests_path


_TERMINAL_OK = {"JOB_STATE_SUCCEEDED", "SUCCEEDED"}
_TERMINAL_BAD = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "FAILED",
    "CANCELLED",
    "EXPIRED",
}


def is_terminal_bad_state(state_str: str) -> bool:
    """Return True if a batch state string represents a failed, cancelled, or expired job."""
    return any(s in str(state_str) for s in _TERMINAL_BAD)


def cancel_batch_job(
    *,
    state_path: Path,
    client: Any | None = None,
) -> dict[str, Any]:
    """Cancel a stuck Gemini Batch job and record `JOB_STATE_CANCELLED` in its checkpoint."""
    state = json.loads(state_path.read_text(encoding="utf-8"))
    job_name = state.get("job_name", "")
    api_client = client or make_genai_client()
    if job_name and hasattr(api_client, "batches") and hasattr(api_client.batches, "cancel"):
        try:
            api_client.batches.cancel(name=job_name)
        except Exception:  # noqa: BLE001, S110 - job may already be cancelled/expired server-side
            pass
    state["state"] = "JOB_STATE_CANCELLED"
    state["cancelled_at"] = datetime.now(UTC).isoformat()
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def submit_batch_async(
    *,
    model: str,
    requests_path: Path,
    state_path: Path,
    client: Any | None = None,
) -> dict[str, Any]:
    """Upload a JSONL file and create a Gemini Batch job without blocking/polling.

    Idempotent: if `state_path` already exists, returns the saved checkpoint instead
    of resubmitting, guaranteeing paid batch work is never duplicated.
    """
    state_path.parent.mkdir(parents=True, exist_ok=True)
    results_path = requests_path.with_suffix(".results.jsonl")
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if results_path.exists():
            state.setdefault("state", "SUCCEEDED")
        return state

    api_client = client or make_genai_client()
    uploaded = api_client.files.upload(
        file=str(requests_path),
        config={"mime_type": "jsonl"},
    )
    job = api_client.batches.create(
        model=model,
        src=uploaded.name,
        config={"display_name": requests_path.stem},
    )
    state = {
        "job_name": job.name,
        "model": model,
        "src": str(requests_path),
        "submitted_at": datetime.now(UTC).isoformat(),
        "state": str(getattr(job, "state", "SUBMITTED")),
        "ingested": False,
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def poll_batch_once(
    *,
    requests_path: Path,
    state_path: Path,
    client: Any | None = None,
) -> tuple[str, Path | None, dict[str, Any]]:
    """Perform a single non-blocking status check on a submitted Gemini Batch job.

    Returns `(status, results_path_or_none, state_dict)` where `status` is one of:
    - `"succeeded"`: results are downloaded to `<requests_path>.results.jsonl`
    - `"running"`: job is still queued or running on Google's servers
    - `"failed"`: job ended in failed/cancelled/expired state
    - `"missing"`: `state_path` does not exist yet
    """
    results_path = requests_path.with_suffix(".results.jsonl")
    if not state_path.exists():
        if results_path.exists():
            return "succeeded", results_path, {"job_name": "", "state": "SUCCEEDED"}
        return "missing", None, {}

    state = json.loads(state_path.read_text(encoding="utf-8"))
    if results_path.exists():
        return "succeeded", results_path, state

    api_client = client or make_genai_client()
    job_name = state["job_name"]
    job = api_client.batches.get(name=job_name)
    state_str = str(getattr(job, "state", ""))
    state["state"] = state_str

    if any(s in state_str for s in _TERMINAL_BAD):
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return "failed", None, state

    if not any(s in state_str for s in _TERMINAL_OK):
        return "running", None, state

    dest = getattr(job, "dest", None)
    dest_file = getattr(dest, "file_name", None) if dest else None
    if dest_file:
        raw_bytes = api_client.files.download(file=dest_file)
        results_path.write_bytes(raw_bytes)
    else:
        inlined = getattr(dest, "inlined_responses", None) or []
        with results_path.open("w", encoding="utf-8") as f:
            for item in inlined:
                f.write(json.dumps(item.model_dump() if hasattr(item, "model_dump") else item) + "\n")

    state["completed_at"] = datetime.now(UTC).isoformat()
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return "succeeded", results_path, state


def mark_batch_ingested(state_path: Path) -> None:
    """Mark a batch job checkpoint as fully ingested so repeated `--collect` runs skip it."""
    if not state_path.exists():
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["ingested"] = True
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def submit_and_wait_batch(
    *,
    model: str,
    requests_path: Path,
    state_path: Path,
    poll_interval_s: int = 30,
) -> Path:
    """Submit a JSONL file to the Gemini Batch API and block until completion (crash-safe)."""
    client = make_genai_client()
    submit_batch_async(model=model, requests_path=requests_path, state_path=state_path, client=client)
    while True:
        status, results_path, state = poll_batch_once(
            requests_path=requests_path,
            state_path=state_path,
            client=client,
        )
        if status == "succeeded" and results_path is not None:
            return results_path
        if status == "failed":
            raise RuntimeError(f"Gemini Batch job {state.get('job_name')} ended with state {state.get('state')}")
        time.sleep(poll_interval_s)

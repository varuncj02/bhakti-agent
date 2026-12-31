#!/usr/bin/env python3
"""Zero-dependency live probe for the deployed Cloud Run ADK 2.0 `bhakti-agent` service.

Creates an ADK session, calls POST /run with a Cloud Run Identity Token, and prints a
clean node-by-node trace: active/dropped profile picks, channel hit counts, model thought
summaries, answer_mode, reasoning_summary, citation_gate NLI verdicts, and final answer.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


def _http_json(url: str, payload: dict[str, Any], token: str, timeout: int = 180) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:1000]}") from exc


def run_probe(service_url: str, token: str, query: str, app_name: str = "bhakti_agent") -> dict[str, Any]:
    base = service_url.rstrip("/")
    user_id = "ci_probe"
    session_id = f"probe-{uuid.uuid4().hex[:10]}"

    _http_json(f"{base}/apps/{app_name}/users/{user_id}/sessions/{session_id}", {}, token, timeout=30)

    t0 = time.monotonic()
    events = _http_json(
        f"{base}/run",
        {
            "app_name": app_name,
            "user_id": user_id,
            "session_id": session_id,
            "new_message": {"role": "user", "parts": [{"text": query}]},
        },
        token,
        timeout=180,
    )
    elapsed_s = round(time.monotonic() - t0, 2)
    return {"query": query, "session_id": session_id, "elapsed_s": elapsed_s, "events": events}


def _print_trace(result: dict[str, Any]) -> None:
    print("=" * 80)
    print(f"QUERY:   {result['query']}")
    print(f"SESSION: {result['session_id']} | LATENCY: {result['elapsed_s']}s | EVENTS: {len(result['events'])}")
    print("=" * 80)

    final_message = ""
    for idx, ev in enumerate(result["events"], start=1):
        author = ev.get("author", "unknown")
        actions = ev.get("actions") or {}
        state_delta = actions.get("stateDelta") or actions.get("state_delta") or {}

        # Print key trace diagnostics persisted by deterministic nodes
        for key in ("temp:profile_trace", "temp:bm25_trace", "temp:retrieval_summary", "temp:citation_gate_trace"):
            if key in state_delta:
                val = state_delta[key]
                rendered = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                print(f"[{idx:02d} {author}] {key}: {rendered}")

        content = ev.get("content") or {}
        parts = content.get("parts") or []
        for part in parts:
            if not isinstance(part, dict):
                continue
            text = part.get("text") or ""
            if not text:
                continue
            if part.get("thought"):
                snippet = " ".join(text.split())
                if len(snippet) > 400:
                    snippet = snippet[:397] + "..."
                print(f"[{idx:02d} {author}] THOUGHT: {snippet}")
            elif author == "answer_agent":
                try:
                    parsed = json.loads(text)
                    print(
                        f"[{idx:02d} {author}] STRUCTURED: "
                        f"mode={parsed.get('answer_mode')} abstained={parsed.get('abstained')} "
                        f"claims={len(parsed.get('claims', []))}"
                    )
                    if parsed.get("reasoning_summary"):
                        print(f"[{idx:02d} {author}] REASONING: {parsed['reasoning_summary']}")
                    if parsed.get("direct_answer"):
                        final_message = parsed["direct_answer"]
                except json.JSONDecodeError:
                    print(f"[{idx:02d} {author}] RAW: {text[:300]}")
            elif not text.lstrip().startswith("{"):
                final_message = text

    print("-" * 80)
    print("FINAL RESPONSE:")
    print(final_message or "(no final message emitted)")
    print("-" * 80)


def main() -> int:
    service_url = os.environ.get("BHAKTI_SERVICE_URL", "").strip()
    token = os.environ.get("CLOUD_RUN_ID_TOKEN", "").strip()
    if not service_url or not token:
        print("Error: set BHAKTI_SERVICE_URL and CLOUD_RUN_ID_TOKEN.", file=sys.stderr)
        return 2

    queries = [arg for arg in sys.argv[1:] if arg.strip()]
    if not queries:
        raw = os.environ.get("BHAKTI_PROBE_QUERIES", "").strip()
        queries = [q.strip() for q in raw.split("||") if q.strip()]
    if not queries:
        queries = [
            "How did Hanuman prove to Sita in the Ashoka grove that he was truly Rama's messenger?",
            "what should one do when they are under so much stress and trouble",
            "Why did Hanuman apply vermilion sindoor all over his body?",
        ]

    for q in queries:
        res = run_probe(service_url, token, q)
        _print_trace(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

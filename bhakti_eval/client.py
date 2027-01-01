"""Pure-stdlib HTTP client for invoking the deployed Cloud Run ADK 2.0 `/run` endpoint."""

from __future__ import annotations

import json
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


def invoke_adk_agent(
    service_url: str,
    token: str,
    query: str,
    *,
    app_name: str = "bhakti_agent",
    user_id: str = "eval_runner",
    timeout: int = 180,
) -> dict[str, Any]:
    """Create an ADK session and invoke `POST /run`, returning `{query, session_id, elapsed_s, events}`."""
    base = service_url.rstrip("/")
    session_id = f"eval-{uuid.uuid4().hex[:10]}"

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
        timeout=timeout,
    )
    elapsed_s = round(time.monotonic() - t0, 2)
    return {"query": query, "session_id": session_id, "elapsed_s": elapsed_s, "events": events}

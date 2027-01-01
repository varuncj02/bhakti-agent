"""Google ADK 2.0 Bhakti Agent package (lazy exports so submodules never construct the Workflow on import)."""

from __future__ import annotations

from typing import Any

__all__ = ["app", "root_agent"]


def __getattr__(name: str) -> Any:
    if name in ("app", "root_agent"):
        from bhakti_agent import agent

        return getattr(agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

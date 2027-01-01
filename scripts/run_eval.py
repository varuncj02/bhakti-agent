#!/usr/bin/env python3
"""Thin CLI wrapper delegating to the standalone `bhakti_eval.cli:main` entry point."""

from __future__ import annotations

from bhakti_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

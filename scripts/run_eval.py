#!/usr/bin/env python3
"""First-class CLI runner for Bhakti Agent Eval-Driven Development (EDD).

Runs golden cases from `evals/golden_v1.jsonl` against the live Cloud Run ADK 2.0
service (using keyless OIDC ID token), evaluates deterministic checks + ADK graph
trajectories + optional Gemini LLM-as-a-Judge autorater, writes an immutable run bundle
(`summary.json`, `cases.jsonl`, `report.md`), and diffs against a baseline if provided.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from bhakti_agent.evals import (
    EvalCaseResult,
    EvalRunSummary,
    evaluate_case_from_events,
    export_adk_evalset_json,
    load_golden_cases,
    render_eval_markdown_report,
    summarize_eval_run,
    write_eval_run_bundle,
)
from scripts.live_agent_probe import run_probe


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Bhakti Agent golden evaluation suite.")
    p.add_argument("--golden", type=Path, default=Path("evals/golden_v1.jsonl"))
    p.add_argument("--scope", choices=["all", "sundara_only", "full_phase1a"], default="sundara_only")
    p.add_argument("--category", default="", help="Optional single category filter.")
    p.add_argument("--limit", type=int, default=0, help="Max number of cases (0 = all matching).")
    p.add_argument("--judge", action="store_true", help="Enable Gemini LLM-as-a-Judge autorater.")
    p.add_argument("--judge-model", default=os.getenv("BHAKTI_EVAL_JUDGE_MODEL", "gemini-3-flash-preview"))
    p.add_argument("--out-dir", type=Path, default=Path("eval_runs"))
    p.add_argument("--run-id", default="", help="Custom run ID (default: YYYYMMDD_HHMMSS_<sha>).")
    p.add_argument("--baseline", type=Path, default=None, help="Optional baseline summary.json for diffing.")
    p.add_argument(
        "--sync-adk-evalset",
        action="store_true",
        help="Only regenerate evals/hanuman_golden.evalset.json from golden_v1.jsonl and exit.",
    )
    p.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.0,
        help="Exit non-zero if overall_pass_rate falls below this threshold (0.0 = advisory only).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.sync_adk_evalset:
        all_cases = load_golden_cases(args.golden, scope="all")
        out_path = args.golden.parent / "hanuman_golden.evalset.json"
        export_adk_evalset_json(all_cases, out_path)
        print(f"Synced {len(all_cases)} cases -> {out_path}")
        return 0

    service_url = os.environ.get("BHAKTI_SERVICE_URL", "").strip()
    token = os.environ.get("CLOUD_RUN_ID_TOKEN", "").strip()
    if not service_url or not token:
        print("ERROR: Set BHAKTI_SERVICE_URL and CLOUD_RUN_ID_TOKEN.", file=sys.stderr)
        return 2

    cases = load_golden_cases(args.golden, scope=args.scope, category=args.category, limit=args.limit)
    if not cases:
        print(f"No golden cases matched scope={args.scope!r} category={args.category!r}.", file=sys.stderr)
        return 2

    git_sha = os.environ.get("GITHUB_SHA", "").strip()[:12]
    run_id = args.run_id or f"{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{git_sha or 'local'}"
    if args.judge:
        os.environ["BHAKTI_EVAL_JUDGE_MODEL"] = args.judge_model

    baseline: EvalRunSummary | None = None
    if args.baseline and args.baseline.exists():
        baseline = EvalRunSummary.model_validate_json(args.baseline.read_text(encoding="utf-8"))

    print(
        f"Running Bhakti Golden Eval [{run_id}]: {len(cases)} cases "
        f"(scope={args.scope}, judge={'on:' + args.judge_model if args.judge else 'off'})..."
    )

    results: list[EvalCaseResult] = []
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx:02d}/{len(cases):02d}] {case.eval_id} ({case.category}) ...", flush=True)
        try:
            probe = run_probe(service_url, token, case.query)
            res = evaluate_case_from_events(
                case,
                probe["events"],
                session_id=probe["session_id"],
                elapsed_s=float(probe["elapsed_s"]),
                run_judge=args.judge,
            )
        except Exception as exc:  # noqa: BLE001
            from bhakti_agent.evals import DeterministicCheckReport, TrajectoryReport

            res = EvalCaseResult(
                eval_id=case.eval_id,
                category=case.category,
                corpus_scope=case.corpus_scope,
                query=case.query,
                trajectory=TrajectoryReport(trajectory_passed=False, trajectory_failures=[str(exc)]),
                deterministic=DeterministicCheckReport(passed=False, failures=[f"probe_error: {exc}"]),
                overall_passed=False,
                error=str(exc),
            )
        status = "PASS" if res.overall_passed else "FAIL"
        print(
            f"    -> {status} | mode={res.answer_mode} | det={res.deterministic.passed} | "
            f"traj={res.trajectory.trajectory_passed} | judge={res.judge.overall_pass if res.judge else 'n/a'} | "
            f"{res.elapsed_s:.1f}s",
            flush=True,
        )
        results.append(res)

    summary = summarize_eval_run(
        results,
        run_id=run_id,
        git_sha=git_sha,
        service_url=service_url,
        corpus_scope=args.scope,
        judge_enabled=args.judge,
        judge_model=args.judge_model if args.judge else "",
    )
    run_dir = write_eval_run_bundle(args.out_dir, summary, results, baseline=baseline)
    report_md = render_eval_markdown_report(summary, results, baseline=baseline)

    print("\n" + report_md)
    print(f"Saved eval run bundle -> {run_dir}")

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if step_summary:
        with Path(step_summary).open("a", encoding="utf-8") as sf:
            sf.write(report_md + "\n")

    # Emit compact machine-readable run_id path for CI GCS upload step
    gh_out = os.environ.get("GITHUB_OUTPUT", "")
    if gh_out:
        with Path(gh_out).open("a", encoding="utf-8") as of:
            of.write(f"run_id={run_id}\n")
            of.write(f"run_dir={run_dir}\n")
            of.write(f"summary_json={json.dumps(summary.model_dump())}\n")

    if args.min_pass_rate > 0.0 and summary.overall_pass_rate < args.min_pass_rate:
        print(
            f"FAIL: overall_pass_rate {summary.overall_pass_rate:.1%} < threshold {args.min_pass_rate:.1%}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

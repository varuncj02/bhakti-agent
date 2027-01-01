"""Aggregate eval summaries, baseline regression diffs, Markdown reporting, and bundle persistence."""

from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from bhakti_eval.schemas import EvalCaseResult, EvalRunSummary


def summarize_eval_run(
    results: list[EvalCaseResult],
    *,
    run_id: str,
    git_sha: str = "",
    service_url: str = "",
    corpus_scope: str = "all",
    judge_enabled: bool = False,
    judge_model: str = "",
) -> EvalRunSummary:
    """Aggregate case-level results into a persistent `EvalRunSummary`."""
    n = len(results)
    if n == 0:
        return EvalRunSummary(
            run_id=run_id,
            created_at=datetime.now(UTC).isoformat(),
            git_sha=git_sha,
            service_url=service_url,
            corpus_scope=corpus_scope,
            judge_enabled=judge_enabled,
            judge_model=judge_model,
        )

    overall_passed = sum(1 for r in results if r.overall_passed)
    det_passed = sum(1 for r in results if r.deterministic.passed)
    traj_passed = sum(1 for r in results if r.trajectory.trajectory_passed)

    judged = [r.judge for r in results if r.judge is not None]
    judge_pass_rate = round(sum(1 for j in judged if j.overall_pass) / len(judged), 4) if judged else None
    mean_judge: dict[str, float] = {}
    if judged:
        for field_name in (
            "helpfulness_and_directness",
            "scriptural_faithfulness",
            "sampradaya_separation",
            "boundary_calibration",
        ):
            mean_judge[field_name] = round(
                statistics.mean(getattr(j, field_name) for j in judged), 3
            )

    tp = sum(1 for r in results if r.abstained is True and r.deterministic.abstention_match)
    fp = sum(1 for r in results if r.abstained is True and not r.deterministic.abstention_match)
    fn = sum(1 for r in results if r.abstained is False and not r.deterministic.abstention_match)
    abs_prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0
    abs_rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0

    first_pass = sum(
        1 for r in results if r.trajectory.citation_gate_attempts <= 1 and r.trajectory.terminal_node == "emit_answer"
    )
    retried = [r for r in results if r.trajectory.citation_gate_attempts >= 2]
    retry_recovered = sum(1 for r in retried if r.trajectory.terminal_node == "emit_answer")
    retry_rec_rate = round(retry_recovered / len(retried), 4) if retried else 1.0

    latencies = sorted(r.elapsed_s for r in results)
    p50 = round(statistics.median(latencies), 2)
    p95_idx = min(len(latencies) - 1, max(0, int(0.95 * (len(latencies) - 1))))
    p95 = round(latencies[p95_idx], 2)

    by_cat_buckets: dict[str, list[EvalCaseResult]] = defaultdict(list)
    for r in results:
        by_cat_buckets[r.category].append(r)
    by_category: dict[str, dict[str, float]] = {}
    for cat, bucket in sorted(by_cat_buckets.items()):
        by_category[cat] = {
            "count": float(len(bucket)),
            "overall_pass_rate": round(sum(1 for r in bucket if r.overall_passed) / len(bucket), 4),
            "det_pass_rate": round(sum(1 for r in bucket if r.deterministic.passed) / len(bucket), 4),
            "traj_pass_rate": round(sum(1 for r in bucket if r.trajectory.trajectory_passed) / len(bucket), 4),
        }

    by_split_buckets: dict[str, list[EvalCaseResult]] = defaultdict(list)
    for r in results:
        by_split_buckets[r.split].append(r)
    by_split: dict[str, dict[str, float]] = {}
    for sp, bucket in sorted(by_split_buckets.items()):
        by_split[sp] = {
            "count": float(len(bucket)),
            "overall_pass_rate": round(sum(1 for r in bucket if r.overall_passed) / len(bucket), 4),
            "det_pass_rate": round(sum(1 for r in bucket if r.deterministic.passed) / len(bucket), 4),
            "traj_pass_rate": round(sum(1 for r in bucket if r.trajectory.trajectory_passed) / len(bucket), 4),
        }

    return EvalRunSummary(
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(),
        git_sha=git_sha,
        service_url=service_url,
        corpus_scope=corpus_scope,
        judge_enabled=judge_enabled,
        judge_model=judge_model,
        total_cases=n,
        overall_passed=overall_passed,
        overall_pass_rate=round(overall_passed / n, 4),
        deterministic_pass_rate=round(det_passed / n, 4),
        trajectory_pass_rate=round(traj_passed / n, 4),
        judge_pass_rate=judge_pass_rate,
        abstention_precision=abs_prec,
        abstention_recall=abs_rec,
        first_pass_gate_rate=round(first_pass / n, 4),
        retry_recovery_rate=retry_rec_rate,
        latency_p50_s=p50,
        latency_p95_s=p95,
        mean_judge_scores=mean_judge,
        by_category=by_category,
        by_split=by_split,
    )


def diff_eval_summaries(current: EvalRunSummary, baseline: EvalRunSummary) -> dict[str, float]:
    """Compute signed metric deltas (`current - baseline`) for regression tracking."""
    deltas: dict[str, float] = {
        "overall_pass_rate": round(current.overall_pass_rate - baseline.overall_pass_rate, 4),
        "deterministic_pass_rate": round(current.deterministic_pass_rate - baseline.deterministic_pass_rate, 4),
        "trajectory_pass_rate": round(current.trajectory_pass_rate - baseline.trajectory_pass_rate, 4),
        "abstention_precision": round(current.abstention_precision - baseline.abstention_precision, 4),
        "abstention_recall": round(current.abstention_recall - baseline.abstention_recall, 4),
        "first_pass_gate_rate": round(current.first_pass_gate_rate - baseline.first_pass_gate_rate, 4),
        "latency_p50_s": round(current.latency_p50_s - baseline.latency_p50_s, 2),
    }
    if current.judge_pass_rate is not None and baseline.judge_pass_rate is not None:
        deltas["judge_pass_rate"] = round(current.judge_pass_rate - baseline.judge_pass_rate, 4)
    return deltas


def render_eval_markdown_report(
    summary: EvalRunSummary,
    results: list[EvalCaseResult],
    baseline: EvalRunSummary | None = None,
) -> str:
    """Render a concise, decision-ready Markdown report with baseline deltas and per-case answers."""
    lines = [
        f"# Bhakti Agent Eval Report (`{summary.run_id}`)",
        "",
        f"- **Git SHA:** `{summary.git_sha or 'local'}` | **Scope:** `{summary.corpus_scope}` | **Cases:** {summary.total_cases} | **Judge:** `{summary.judge_model if summary.judge_enabled else 'disabled'}`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value | Delta vs Baseline |",
        "|---|---:|---:|",
    ]
    deltas = diff_eval_summaries(summary, baseline) if baseline else {}

    def _fmt_delta(key: str, pct: bool = True) -> str:
        if key not in deltas:
            return "—"
        v = deltas[key]
        if pct:
            return f"{v:+.1%}"
        return f"{v:+.2f}s"

    lines.extend(
        [
            f"| Overall Pass Rate | **{summary.overall_pass_rate:.1%}** ({summary.overall_passed}/{summary.total_cases}) | {_fmt_delta('overall_pass_rate')} |",
            f"| Deterministic Checks | {summary.deterministic_pass_rate:.1%} | {_fmt_delta('deterministic_pass_rate')} |",
            f"| Trajectory Checks | {summary.trajectory_pass_rate:.1%} | {_fmt_delta('trajectory_pass_rate')} |",
            f"| LLM Judge Pass Rate | {f'{summary.judge_pass_rate:.1%}' if summary.judge_pass_rate is not None else '—'} | {_fmt_delta('judge_pass_rate')} |",
            f"| Abstention Precision / Recall | {summary.abstention_precision:.1%} / {summary.abstention_recall:.1%} | {_fmt_delta('abstention_precision')} / {_fmt_delta('abstention_recall')} |",
            f"| Citation Gate First-Pass Rate | {summary.first_pass_gate_rate:.1%} | {_fmt_delta('first_pass_gate_rate')} |",
            f"| Latency p50 / p95 | {summary.latency_p50_s:.2f}s / {summary.latency_p95_s:.2f}s | {_fmt_delta('latency_p50_s', pct=False)} |",
        ]
    )

    if summary.mean_judge_scores:
        lines.extend(["", "## LLM-as-a-Judge Mean Rubrics (1–5)", ""])
        for k, v in summary.mean_judge_scores.items():
            lines.append(f"- `{k}`: **{v:.2f} / 5.0**")

    if summary.by_category:
        lines.extend(
            [
                "",
                "## Breakdown by Category",
                "",
                "| Category | Cases | Overall | Deterministic | Trajectory |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cat, m in summary.by_category.items():
            lines.append(
                f"| `{cat}` | {int(m['count'])} | {m['overall_pass_rate']:.1%} | "
                f"{m['det_pass_rate']:.1%} | {m['traj_pass_rate']:.1%} |"
            )

    if summary.by_split:
        lines.extend(
            [
                "",
                "## Breakdown by Split (Anti-Overfitting Check)",
                "",
                "| Split | Cases | Overall | Deterministic | Trajectory |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for sp, m in summary.by_split.items():
            lines.append(
                f"| `{sp}` | {int(m['count'])} | {m['overall_pass_rate']:.1%} | "
                f"{m['det_pass_rate']:.1%} | {m['traj_pass_rate']:.1%} |"
            )

    lines.extend(
        [
            "",
            "## Per-Case Results",
            "",
            "| Eval ID | Category | Mode | Det | Traj | Judge | Latency | Notes / Answer Snippet |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in results:
        det_icon = "PASS" if r.deterministic.passed else "FAIL"
        traj_icon = "PASS" if r.trajectory.trajectory_passed else "FAIL"
        judge_icon = "—" if r.judge is None else ("PASS" if r.judge.overall_pass else "FAIL")
        note = "; ".join(r.deterministic.failures + r.trajectory.trajectory_failures)
        if not note:
            snippet = " ".join(r.final_answer.split())[:110]
            note = snippet + ("..." if len(r.final_answer) > 110 else "")
        note = note.replace("|", "\\|")
        lines.append(
            f"| `{r.eval_id}` | `{r.category}` | `{r.answer_mode}` | {det_icon} | {traj_icon} | "
            f"{judge_icon} | {r.elapsed_s:.1f}s | {note} |"
        )

    return "\n".join(lines) + "\n"


def write_eval_run_bundle(
    out_dir: Path,
    summary: EvalRunSummary,
    results: list[EvalCaseResult],
    baseline: EvalRunSummary | None = None,
) -> Path:
    """Persist immutable eval run bundle (`summary.json`, `cases.jsonl`, `report.md`)."""
    run_dir = out_dir / summary.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    with (run_dir / "cases.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")
    report_md = render_eval_markdown_report(summary, results, baseline=baseline)
    (run_dir / "report.md").write_text(report_md, encoding="utf-8")
    return run_dir

"""CLI for the Phase 1 profile-embed pipeline (runs inside Cloud Run Jobs against GCS `/mnt/data`)."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from profile_embed.calibration import (
    build_posteriors_for_corpus,
    evaluate_question_reliability,
    fit_dawid_skene,
    render_reliability_markdown,
)
from profile_embed.llm_gemini import (
    DEFAULT_VIEWS,
    VOTING_VIEWS,
    CostLedger,
    submit_and_wait_batch,
    write_batch_jsonl,
)
from profile_embed.models import AnnotationRow, PosteriorRow, QuestionBank, VerseRecord
from profile_embed.prompts import build_labeling_system_instruction, render_verse_prompt
from profile_embed.retrieval import (
    index_verses_to_qdrant,
    initialize_rarity_weights,
)
from profile_embed.schemas import build_label_group_schema, normalize_answer, validate_evidence
from profile_embed.seed import build_seed_bank

app = typer.Typer(help="Bhakti profile embeddings pipeline (Google ADK 2.0 + Gemini Batch).")
console = Console()


def _load_bank(run_dir: Path) -> QuestionBank:
    return QuestionBank.model_validate_json((run_dir / "bank.json").read_text(encoding="utf-8"))


def _save_bank(run_dir: Path, bank: QuestionBank) -> None:
    (run_dir / "bank.json").write_text(bank.model_dump_json(indent=2), encoding="utf-8")


def _load_verses(run_dir: Path) -> list[VerseRecord]:
    verses: list[VerseRecord] = []
    with (run_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                verses.append(VerseRecord.model_validate_json(line))
    return verses


def _load_annotations(run_dir: Path) -> list[AnnotationRow]:
    ann_path = run_dir / "annotations.jsonl"
    if not ann_path.exists():
        return []
    rows: list[AnnotationRow] = []
    with ann_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(AnnotationRow.model_validate_json(line))
    return rows


@app.command()
def init(
    run: Annotated[Path, typer.Option("--run", help="Run directory (e.g. /mnt/data/runs/p1a)")],
    corpus: Annotated[str, typer.Option("--corpus", help="Glob pattern for enriched JSONL files")],
) -> None:
    """Initialize a run directory with seed bank v0 and validated corpus JSONL."""
    run.mkdir(parents=True, exist_ok=True)
    bank = build_seed_bank()
    _save_bank(run, bank)

    files = sorted(glob.glob(corpus))
    if not files:
        raise typer.BadParameter(f"No files matched glob: {corpus}")

    seen_uids: set[str] = set()
    verses: list[VerseRecord] = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                v = VerseRecord.model_validate_json(line)
                if v.uid in seen_uids:
                    raise ValueError(f"Duplicate UID: {v.uid}")
                if not v.segments:
                    raise ValueError(f"Verse {v.uid} has zero segments")
                seen_uids.add(v.uid)
                verses.append(v)

    with (run / "corpus.jsonl").open("w", encoding="utf-8") as out:
        for v in verses:
            out.write(v.model_dump_json() + "\n")

    console.print(
        f"[green]Initialized {run}[/green]: {len(verses)} verses, "
        f"{len(bank.questions)} seed questions ({bank.total_options()} options)."
    )


@app.command()
def sample(
    run: Annotated[Path, typer.Option("--run")],
    name: Annotated[str, typer.Option("--name")] = "calib",
    n: Annotated[int, typer.Option("--n")] = 600,
    min_per_text: Annotated[int, typer.Option("--min-per-text")] = 45,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Draw a stratified calibration sample across scriptures."""
    verses = _load_verses(run)
    by_text: dict[str, list[VerseRecord]] = defaultdict(list)
    for v in verses:
        by_text[v.scripture].append(v)

    rng = random.Random(seed)
    chosen: list[str] = []
    remaining: list[VerseRecord] = []
    for scripture, items in sorted(by_text.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        take = min(len(shuffled), min_per_text)
        chosen.extend(v.uid for v in shuffled[:take])
        remaining.extend(shuffled[take:])

    rng.shuffle(remaining)
    need = max(0, n - len(chosen))
    chosen.extend(v.uid for v in remaining[:need])

    samples_dir = run / "samples"
    samples_dir.mkdir(exist_ok=True)
    (samples_dir / f"{name}.json").write_text(json.dumps(sorted(chosen), indent=2), encoding="utf-8")
    console.print(f"[green]Saved sample '{name}'[/green] with {len(chosen)} verses.")


@app.command()
def label(
    run: Annotated[Path, typer.Option("--run")],
    sample_name: Annotated[str, typer.Option("--sample")] = "calib",
    views: Annotated[str, typer.Option("--views")] = "",
    pass_num: Annotated[int, typer.Option("--pass")] = 1,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Prepare and submit resumable Gemini Batch API jobs for labeling."""
    bank = _load_bank(run)
    verses = _load_verses(run)
    if sample_name == "all":
        target_uids = {v.uid for v in verses}
    else:
        target_uids = set(json.loads((run / "samples" / f"{sample_name}.json").read_text(encoding="utf-8")))

    view_names = [v.strip() for v in views.split(",") if v.strip()] if views else list(DEFAULT_VIEWS.keys())
    existing = {(r.uid, r.qid, r.view) for r in _load_annotations(run)}

    by_idx = {v.uid: i for i, v in enumerate(verses)}
    selected_verses = [v for v in verses if v.uid in target_uids]
    call_groups = bank.pack_into_call_groups(max_per_call=20, pass_num=pass_num)

    jobs_dir = run / "batch_jobs"
    jobs_dir.mkdir(exist_ok=True)
    ann_path = run / "annotations.jsonl"

    for vname in view_names:
        vspec = DEFAULT_VIEWS[vname]
        for g_idx, grp in enumerate(call_groups):
            schema = build_label_group_schema(grp, model_name=f"LblP{pass_num}G{g_idx}")
            sys_inst = build_labeling_system_instruction(grp, wording=vspec.wording)
            items: list[tuple[str, str]] = []
            for v in selected_verses:
                if all((v.uid, q.qid, vname) in existing for q in grp):
                    continue
                pos = by_idx[v.uid]
                prev_v = verses[max(0, pos - 2) : pos]
                next_v = verses[pos + 1 : pos + 3]
                prompt = render_verse_prompt(v, mode=vspec.input_mode, prev_verses=prev_v, next_verses=next_v)
                items.append((v.uid, prompt))

            if not items:
                console.print(f"[dim]Skip {vname} group {g_idx}: already complete.[/dim]")
                continue

            req_path = jobs_dir / f"{sample_name}_p{pass_num}_{vname}_g{g_idx}.jsonl"
            write_batch_jsonl(
                requests_path=req_path,
                items=items,
                system_instruction=sys_inst,
                response_schema=schema,
                thinking_level="LOW",
            )
            console.print(f"Prepared {req_path.name}: {len(items)} requests ({vspec.model})")
            if dry_run:
                continue

            state_path = req_path.with_suffix(".state.json")
            res_path = submit_and_wait_batch(
                model=vspec.model,
                requests_path=req_path,
                state_path=state_path,
            )
            # Parse batch output back into annotations.jsonl
            verse_lookup = {v.uid: v for v in selected_verses}
            with res_path.open("r", encoding="utf-8") as rf, ann_path.open("a", encoding="utf-8") as af:
                for line in rf:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    uid = rec.get("key", "")
                    text = (
                        rec.get("response", {})
                        .get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "{}")
                    )
                    parsed = schema.model_validate_json(text)
                    n_seg = len(verse_lookup[uid].segments) if uid in verse_lookup else 0
                    for q in grp:
                        item = getattr(parsed, q.qid)
                        norm_ans, status = normalize_answer(item.answer, q)
                        ev_ok = validate_evidence(norm_ans, item.evidence, n_seg, q)
                        row = AnnotationRow(
                            uid=uid,
                            qid=q.qid,
                            view=vname,
                            answer=norm_ans,
                            raw_answer=item.answer,
                            evidence=item.evidence,
                            evidence_valid=ev_ok,
                            status=status,  # type: ignore[arg-type]
                        )
                        af.write(row.model_dump_json() + "\n")


@app.command()
def calibrate(
    run: Annotated[Path, typer.Option("--run")],
    prod_view: Annotated[str, typer.Option("--prod-view")] = "flash_p0_full",
    apply: Annotated[bool, typer.Option("--apply")] = False,
) -> None:
    """Run Dawid-Skene calibration and all 6 reliability checks; write reliability.md."""
    bank = _load_bank(run)
    rows = _load_annotations(run)
    reports = []
    models_out: dict[str, dict] = {}
    for q in bank.active_questions():
        ds = fit_dawid_skene(q.qid, q.options, rows, VOTING_VIEWS)
        rep = evaluate_question_reliability(q, ds, rows, voting_views=VOTING_VIEWS, prod_view=prod_view)
        reports.append(rep)
        models_out[q.qid] = {
            "options": ds.options,
            "priors": ds.priors.tolist(),
            "confusion": {v: m.tolist() for v, m in ds.confusion.items()},
            "full_matrix": ds.full_matrix,
        }
        if apply and rep.action == "drop":
            q.status = "dropped"

    if apply:
        _save_bank(run, bank)
    (run / "ds_models.json").write_text(json.dumps(models_out, indent=2), encoding="utf-8")
    md = render_reliability_markdown(reports)
    (run / "reliability.md").write_text(md, encoding="utf-8")
    passed = sum(1 for r in reports if r.passed)
    console.print(f"[green]Calibrated {len(reports)} questions[/green]: {passed} passed. Report -> {run / 'reliability.md'}")


@app.command()
def posteriors(
    run: Annotated[Path, typer.Option("--run")],
    prod_view: Annotated[str, typer.Option("--prod-view")] = "flash_p0_full",
) -> None:
    """Build calibrated verse posterior probabilities across the full corpus."""
    bank = _load_bank(run)
    rows = _load_annotations(run)
    out_path = run / "posteriors.jsonl"
    all_post: list[PosteriorRow] = []
    with out_path.open("w", encoding="utf-8") as f:
        for q in bank.active_questions():
            ds = fit_dawid_skene(q.qid, q.options, rows, VOTING_VIEWS)
            q_posts = build_posteriors_for_corpus(q, ds, rows, prod_view=prod_view)
            for p in q_posts:
                f.write(p.model_dump_json() + "\n")
                all_post.append(p)
    prior_w = initialize_rarity_weights(bank, all_post)
    (run / "weights_prior.json").write_text(json.dumps(prior_w.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[green]Wrote {len(all_post)} posterior rows[/green] and rarity prior weights.")


@app.command()
def index(
    run: Annotated[Path, typer.Option("--run")],
    url: Annotated[str, typer.Option("--url")] = "",
    collection: Annotated[str, typer.Option("--collection")] = "bhakti_verses_v1",
) -> None:
    """Index verse profile & BM25 sparse vectors into Qdrant Cloud."""
    from qdrant_client import QdrantClient

    q_url = url or os.environ["QDRANT_URL"]
    q_key = os.getenv("QDRANT_API_KEY")
    client = QdrantClient(url=q_url, api_key=q_key)
    bank = _load_bank(run)
    verses = _load_verses(run)
    post_by_uid: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with (run / "posteriors.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pr = PosteriorRow.model_validate_json(line)
                post_by_uid[pr.uid][pr.qid] = pr.probs
    n = index_verses_to_qdrant(
        client=client,
        collection_name=collection,
        bank=bank,
        verses=verses,
        posteriors_by_uid=post_by_uid,
    )
    console.print(f"[green]Indexed {n} verses[/green] into Qdrant collection `{collection}`.")


@app.command()
def cost(
    run: Annotated[Path, typer.Option("--run")],
) -> None:
    """Print spend report from the Gemini cost ledger."""
    ledger = CostLedger(run / "cost_ledger.jsonl")
    summary = ledger.summarize()
    tbl = Table(title=f"Gemini Spend Report ({run})")
    tbl.add_column("Stage")
    tbl.add_column("Cost (USD)", justify="right")
    for stage, usd in summary["by_stage"].items():
        tbl.add_row(stage, f"${usd:.4f}")
    tbl.add_row("[bold]TOTAL[/bold]", f"[bold]${summary['total_usd']:.4f}[/bold]")
    console.print(tbl)
    console.print(f"Cache hit rate: {summary['cache_hit_rate']:.1%}")


def episode_split(episode_id: str) -> str:
    """Deterministic 60/20/20 train/dev/test split by hash of episode_id (zero leakage)."""
    bucket = int(hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "dev"
    return "test"


if __name__ == "__main__":
    app()

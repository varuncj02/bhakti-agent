"""Complete CLI for the 26-step Phase 1a/1b profile-embed pipeline (Cloud Run Jobs + GCS)."""

from __future__ import annotations

import glob
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, Field, ValidationError
from rich.console import Console
from rich.table import Table

from profile_embed.boosting import (
    MistakeCase,
    filter_duplicate_candidates,
    score_candidate_pair_flip,
)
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
    cancel_batch_job,
    generate_structured_sync,
    is_terminal_bad_state,
    make_genai_client,
    mark_batch_ingested,
    poll_batch_once,
    record_batch_results_cost,
    submit_batch_async,
    write_batch_jsonl,
)
from profile_embed.models import (
    AnnotationRow,
    PosteriorRow,
    QuestionBank,
    QuestionSpec,
    TargetPick,
    TargetProfile,
    VerseRecord,
)
from profile_embed.prompts import (
    build_labeling_system_instruction,
    build_target_profile_system_instruction,
    render_verse_prompt,
)
from profile_embed.retrieval import (
    ProfileWeights,
    TrainingQuery,
    index_verses_to_qdrant,
    initialize_rarity_weights,
    learn_profile_weights,
)
from profile_embed.schemas import (
    build_label_group_schema,
    build_target_profile_schema,
    normalize_answer,
    validate_evidence,
)
from profile_embed.seed import build_seed_bank
from profile_embed.synth import (
    InMemoryBM25,
    PoolJudgeVerdict,
    SynthBatchOutput,
    SyntheticQuestion,
    episode_split,
    evaluate_five_systems,
    filter_synthetic_question,
    rank_profile_in_memory,
    render_eval_markdown,
    sample_verses_evenly_by_episode,
)

app = typer.Typer(help="Bhakti profile embeddings pipeline (Google ADK 2.0 + Gemini Batch).")
console = Console()


# ---------------------------------------------------------------------------
# Run directory I/O helpers
# ---------------------------------------------------------------------------
def _load_bank(run_dir: Path) -> QuestionBank:
    return QuestionBank.model_validate_json((run_dir / "bank.json").read_text(encoding="utf-8"))


def _save_bank(run_dir: Path, bank: QuestionBank) -> None:
    bank.ensure_option_ids()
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


def _load_posteriors_by_uid(run_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    p_path = run_dir / "posteriors.jsonl"
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    if not p_path.exists():
        return out
    with p_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pr = PosteriorRow.model_validate_json(line)
                out[pr.uid][pr.qid] = pr.probs
    return out


def _load_synth_questions(run_dir: Path) -> list[SyntheticQuestion]:
    sq_path = run_dir / "synth_questions.jsonl"
    if not sq_path.exists():
        return []
    return [
        SyntheticQuestion.model_validate_json(line)
        for line in sq_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_targets(run_dir: Path) -> dict[str, TargetProfile]:
    t_path = run_dir / "targets.jsonl"
    if not t_path.exists():
        return {}
    out: dict[str, TargetProfile] = {}
    with t_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["query_id"]] = TargetProfile.model_validate(rec["target"])
    return out


def _extract_batch_text(rec: dict) -> str:
    return (
        rec.get("response", {})
        .get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )


def is_gate_open(
    q: QuestionSpec,
    verse: VerseRecord,
    verse_posteriors: dict[str, dict[str, float]],
    bank: QuestionBank,
) -> bool:
    """Evaluate Pass-2 GateCondition against Pass-1 posteriors or scripture metadata."""
    gate = q.gate
    if gate.kind == "always":
        return True
    if gate.kind == "scripture_in":
        allowed = {s.lower() for s in gate.scriptures}
        return verse.scripture.lower() in allowed
    if gate.kind == "dim_not_default":
        src_q = bank.by_id(gate.source_dim)
        probs = verse_posteriors.get(gate.source_dim, {})
        if not probs:
            return False
        non_def_prob = 1.0 - float(probs.get(src_q.default_option, 1.0))
        return non_def_prob >= gate.min_prob
    if gate.kind == "dim_in_options":
        probs = verse_posteriors.get(gate.source_dim, {})
        if not probs:
            return False
        mass = sum(float(probs.get(o, 0.0)) for o in gate.allowed_options)
        return mass >= gate.min_prob
    return True


# ---------------------------------------------------------------------------
# Phase 1a Ingestion Commands (work directly with `gcloud run jobs execute --args=...`)
# ---------------------------------------------------------------------------
def _resolve_data_dir(data_dir: Path | None) -> Path:
    return data_dir if data_dir is not None else Path(os.getenv("BHAKTI_DATA_DIR", "/mnt/data"))


@app.command()
def download(
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
    southern: Annotated[bool, typer.Option("--southern/--no-southern")] = True,
) -> None:
    """Step 1a: Download Phase 1a raw scriptures into `<data-dir>/01_raw/` with manifest.json."""
    from pipelines.download import download_all

    base = _resolve_data_dir(data_dir)
    res = download_all(base, include_southern_sargas=southern)
    console.print(f"[green]Downloaded {len(res)} files[/green] into {base / '01_raw'}")


@app.command()
def parse(
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
) -> None:
    """Step 1b: Parse & align downloaded Phase 1a texts into `<data-dir>/02_parsed_jsonl/`."""
    from pipelines.parse_and_align import (
        attach_adhyatma_translations,
        find_adhyatma_translation_file,
        merge_aligned_sundara_kanda,
        parse_adhyatma_ramayana_itx,
        parse_baij_nath_translations,
        parse_gretil_sundara_kanda,
        parse_hanuman_chalisa_itx,
        parse_valmiki_net_sarga_html,
        parse_vayu_stuti_text,
        resolve_adhyatma_kanda,
    )

    base = _resolve_data_dir(data_dir)
    raw_dir = base / "01_raw"
    out_dir = base / "02_parsed_jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_verses: list[VerseRecord] = []

    gretil_path = raw_dir / "gretil_ramayana.txt"
    if gretil_path.exists():
        bori = parse_gretil_sundara_kanda(gretil_path.read_text(encoding="utf-8", errors="ignore"))
        bori_by_s: dict[int, list[VerseRecord]] = defaultdict(list)
        for v in bori:
            bori_by_s[int(v.sarga)].append(v)
        south_by_s: dict[int, list[VerseRecord]] = {}
        for s in range(1, 69):
            fp = raw_dir / "valmiki_net" / f"sundarasans{s}.htm"
            if not fp.exists():
                fp = raw_dir / "valmiki_net" / f"sundara_{s}_frame.htm"
            if fp.exists():
                parsed_s = parse_valmiki_net_sarga_html(fp.read_text(encoding="utf-8", errors="ignore"), s)
                if parsed_s:
                    south_by_s[s] = parsed_s
        if south_by_s:
            sk, rates = merge_aligned_sundara_kanda(bori_by_s, south_by_s)
            low = {s: r for s, r in rates.items() if r < 0.80}
            if low:
                console.print(f"[yellow]Sargas <80% aligned:[/yellow] {low}")
            all_verses.extend(sk)
        else:
            all_verses.extend(bori)
        console.print(f"Parsed Sundara Kanda: {len(all_verses)} verses")

    hc_path = raw_dir / "hanuman_chalisa.itx"
    if not hc_path.exists():
        hc_path = raw_dir / "hanuman_chalisa.html"
    if hc_path.exists():
        try:
            hc = parse_hanuman_chalisa_itx(hc_path.read_text(encoding="utf-8", errors="ignore"))
            all_verses.extend(hc)
            console.print(f"Parsed Hanuman Chalisa ({hc_path.name}): {len(hc)} units")
        except ValueError as exc:
            console.print(f"[yellow]WARNING: Hanuman Chalisa parse skipped:[/yellow] {exc}")

    vs_path = raw_dir / "vayu_stuti.html"
    if not vs_path.exists():
        vs_path = raw_dir / "vayu_stuti.itx"
    if vs_path.exists():
        try:
            vs = parse_vayu_stuti_text(vs_path.read_text(encoding="utf-8", errors="ignore"))
            all_verses.extend(vs)
            console.print(f"Parsed Vayu Stuti ({vs_path.name}): {len(vs)} units")
        except ValueError as exc:
            console.print(f"[yellow]WARNING: Vayu Stuti parse skipped:[/yellow] {exc}")

    adhyatma_verses: list[VerseRecord] = []
    adhyatma_dir = raw_dir / "adhyatma_ramayana"
    if adhyatma_dir.is_dir():
        chosen_by_kanda: dict[int, tuple[int, str, Path]] = {}
        for pattern in ("*.itx", "*.html", "*.htm"):
            for src_path in sorted(adhyatma_dir.glob(pattern)):
                resolved = resolve_adhyatma_kanda(src_path.name)
                if resolved is None:
                    console.print(
                        f"[yellow]WARNING: Unresolved Adhyatma Ramayana file skipped:[/yellow] {src_path.name}"
                    )
                    continue
                if resolved[0] not in chosen_by_kanda:
                    chosen_by_kanda[resolved[0]] = (resolved[0], resolved[1], src_path)
        resolved_files = [chosen_by_kanda[k] for k in sorted(chosen_by_kanda)]

        for k_num, k_name, src_path in resolved_files:
            k_verses = parse_adhyatma_ramayana_itx(
                src_path.read_text(encoding="utf-8", errors="ignore"),
                kanda_num=k_num,
                kanda_name=k_name,
            )
            tr_path = find_adhyatma_translation_file(src_path, k_num, adhyatma_dir)
            if tr_path is not None:
                en_map = parse_baij_nath_translations(
                    tr_path.read_text(encoding="utf-8", errors="ignore")
                )
                cov = attach_adhyatma_translations(k_verses, en_map, min_coverage=0.0)
                console.print(
                    f"Parsed Adhyatma Ramayana {k_name} ({src_path.name}): {len(k_verses)} verses "
                    f"(Baij Nath EN coverage {cov:.1%} from {tr_path.name})"
                )
                if cov < 0.95:
                    console.print(
                        f"[bold yellow]WARNING:[/bold yellow] Adhyatma Ramayana {k_name} "
                        f"Baij Nath translation coverage {cov:.1%} < 95% (continuing without abort)."
                    )
            else:
                console.print(
                    f"Parsed Adhyatma Ramayana {k_name} ({src_path.name}): {len(k_verses)} verses "
                    "(Sanskrit-only; no Baij Nath .txt found)"
                )
            adhyatma_verses.extend(k_verses)
        if resolved_files:
            console.print(
                f"Parsed Adhyatma Ramayana total: {len(adhyatma_verses)} verses "
                f"across {len(resolved_files)} file(s)"
            )

    # Final safety guard: unique UIDs and non-empty segments across all outputs
    def _dedupe(items: list[VerseRecord], seen_uids: set[str]) -> list[VerseRecord]:
        out: list[VerseRecord] = []
        for v in items:
            if not v.segments:
                continue
            if v.uid in seen_uids:
                suffix = 2
                while f"{v.uid}_{suffix}" in seen_uids:
                    suffix += 1
                v = v.model_copy(update={"uid": f"{v.uid}_{suffix}"})
            seen_uids.add(v.uid)
            out.append(v)
        return out

    seen_uids: set[str] = set()
    deduped = _dedupe(all_verses, seen_uids)
    deduped_adhyatma = _dedupe(adhyatma_verses, seen_uids)

    enriched_dir = base / "03_enriched_jsonl"
    enriched_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "phase1a.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for v in deduped:
            f.write(v.model_dump_json() + "\n")
    enriched_path = enriched_dir / "phase1a.jsonl"
    enriched_path.write_text(out_path.read_text(encoding="utf-8"), encoding="utf-8")
    console.print(f"[green]Wrote {len(deduped)} verses[/green] -> {out_path}")

    if deduped_adhyatma:
        adh_out = out_dir / "adhyatma_ramayana.jsonl"
        with adh_out.open("w", encoding="utf-8") as f:
            for v in deduped_adhyatma:
                f.write(v.model_dump_json() + "\n")
        adh_enriched = enriched_dir / "adhyatma_ramayana.jsonl"
        adh_enriched.write_text(adh_out.read_text(encoding="utf-8"), encoding="utf-8")
        console.print(f"[green]Wrote {len(deduped_adhyatma)} verses[/green] -> {adh_out}")


@app.command(name="load-postgres")
def load_postgres(
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
) -> None:
    """Step 1d: Load canonical enriched verses into Cloud Postgres (`DATABASE_URL`)."""
    from pipelines.load_postgres import load_verses_to_postgres

    base = _resolve_data_dir(data_dir)
    paths = sorted((base / "03_enriched_jsonl").glob("*.jsonl"))
    if not paths:
        paths = sorted((base / "02_parsed_jsonl").glob("*.jsonl"))
    n = load_verses_to_postgres(paths)
    console.print(f"[green]Loaded {n} canonical verses[/green] into Postgres.")


# ---------------------------------------------------------------------------
# Phase 1a Commands: init, paraphrase, sample, label, calibrate, repair, posteriors
# ---------------------------------------------------------------------------
def _validate_and_write_corpus(run: Path, corpus_glob: str) -> list[VerseRecord]:
    """Load, validate (non-empty, unique UIDs, non-empty segments), and atomically write corpus.jsonl."""
    files = sorted(glob.glob(corpus_glob))
    if not files:
        raise typer.BadParameter(f"No files matched glob: {corpus_glob}")

    seen_uids: set[str] = set()
    verses: list[VerseRecord] = []
    for fp in files:
        with open(fp, encoding="utf-8") as f:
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

    if not verses:
        raise ValueError(f"Corpus matched by {corpus_glob!r} is empty (0 verses).")

    run.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=run,
            prefix=".corpus.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            for v in verses:
                tf.write(v.model_dump_json() + "\n")
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, run / "corpus.jsonl")
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return verses


@app.command()
def init(
    run: Annotated[Path, typer.Option("--run", help="Run directory (e.g. /mnt/data/runs/p1a)")],
    corpus: Annotated[str, typer.Option("--corpus", help="Glob pattern for enriched JSONL files")],
    keep_bank: Annotated[
        bool,
        typer.Option("--keep-bank", help="Preserve existing bank.json (repaired definitions & paraphrases) if present"),
    ] = False,
) -> None:
    """Step 3: Initialize a run directory with seed bank v0 and validated corpus JSONL."""
    run.mkdir(parents=True, exist_ok=True)
    bank_path = run / "bank.json"
    if keep_bank and bank_path.exists():
        bank = _load_bank(run)
        bank_msg = f"preserved existing bank.json ({len(bank.questions)} questions, {bank.total_options()} options)"
    else:
        bank = build_seed_bank()
        _save_bank(run, bank)
        bank_msg = f"{len(bank.questions)} seed questions ({bank.total_options()} options)"

    verses = _validate_and_write_corpus(run, corpus)

    console.print(f"[green]Initialized {run}[/green]: {len(verses)} verses, {bank_msg}.")


@app.command(name="sync-corpus")
def sync_corpus(
    run: Annotated[Path, typer.Option("--run", help="Existing run directory (e.g. /mnt/data/runs/p1a)")],
    corpus: Annotated[
        str | None,
        typer.Option(
            "--corpus",
            help="Glob pattern for enriched JSONL files (defaults to <data-dir>/03_enriched_jsonl/*.jsonl)",
        ),
    ] = None,
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
) -> None:
    """Safely update `<run>/corpus.jsonl` without overwriting repaired `bank.json` or checkpoints."""
    bank_path = run / "bank.json"
    if not bank_path.exists():
        console.print(
            f"[red]ERROR:[/red] Missing {bank_path}. "
            f"Run `profile-embed init --run {run} --corpus ...` to initialize a new run first."
        )
        raise typer.Exit(code=1)

    corpus_glob = corpus
    if corpus_glob is None:
        base = _resolve_data_dir(data_dir)
        corpus_glob = str(base / "03_enriched_jsonl" / "*.jsonl")

    old_by_uid: dict[str, VerseRecord] = (
        {v.uid: v for v in _load_verses(run)} if (run / "corpus.jsonl").exists() else {}
    )
    annotated_uids = {r.uid for r in _load_annotations(run)}

    new_verses = _validate_and_write_corpus(run, corpus_glob)
    new_by_uid = {v.uid: v for v in new_verses}

    old_uids = set(old_by_uid)
    new_uids = set(new_by_uid)
    added_uids = new_uids - old_uids
    removed_uids = old_uids - new_uids
    unchanged_uids = old_uids & new_uids

    all_scriptures = sorted(
        {v.scripture for v in old_by_uid.values()} | {v.scripture for v in new_by_uid.values()}
    )
    console.print(
        f"[green]Synced corpus in {run}[/green]: +{len(added_uids)} added, "
        f"-{len(removed_uids)} removed, {len(unchanged_uids)} unchanged "
        f"(total {len(new_verses)} verses). Preserved bank.json and existing artifacts."
    )
    for sc in all_scriptures:
        s_old = {u for u, v in old_by_uid.items() if v.scripture == sc}
        s_new = {u for u, v in new_by_uid.items() if v.scripture == sc}
        console.print(
            f"  {sc}: +{len(s_new - s_old)} added, -{len(s_old - s_new)} removed, "
            f"{len(s_old & s_new)} unchanged (total {len(s_new)})"
        )

    removed_annotated = sorted(removed_uids & annotated_uids)
    if removed_annotated:
        sample_uids = ", ".join(removed_annotated[:5])
        console.print(
            f"[bold yellow]WARNING:[/bold yellow] {len(removed_annotated)} previously annotated UID(s) "
            f"were removed from corpus.jsonl! Sample UIDs: {sample_uids}"
        )


class _ParaphraseOut(BaseModel):
    paraphrase_p1: str = Field(description="Natural alternative wording preserving exact meaning.")


@app.command()
def paraphrase(
    run: Annotated[Path, typer.Option("--run")],
    dims: Annotated[str, typer.Option("--dims")] = "",
    model: Annotated[str, typer.Option("--model")] = "gemini-3-flash-preview",
    workers: Annotated[int, typer.Option("--workers")] = 8,
) -> None:
    """Step 4: Generate `p1` paraphrases concurrently for the 47 questions (testing wording stability)."""
    from concurrent.futures import ThreadPoolExecutor

    bank = _load_bank(run)
    ledger = CostLedger(run / "cost_ledger.jsonl")
    target_dims = {d.strip() for d in dims.split(",") if d.strip()} if dims else None

    todo = [
        q
        for q in bank.questions
        if q.status != "dropped"
        and (target_dims is None or q.qid in target_dims)
        and (target_dims is not None or "p1" not in q.paraphrases)
    ]

    def _one(q: QuestionSpec) -> tuple[str, str, dict[str, int]]:
        usage: dict[str, int] = {}
        res = generate_structured_sync(
            model=model,
            system_instruction="Rewrite this annotation question with different wording while preserving its exact meaning and scope.",
            user_prompt=f"Question: {q.prompt_question}\nDefinition: {q.definition}",
            response_schema=_ParaphraseOut,
            thinking_level="LOW",
            ledger=None,
            stage="paraphrase",
            usage_out=usage,
        )
        return q.qid, res.paraphrase_p1.strip(), usage

    if todo:
        with ThreadPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            results = list(ex.map(_one, todo))
        for qid, p1, usage in results:
            bank.by_id(qid).paraphrases["p1"] = p1
            if usage:
                ledger.record(
                    stage="paraphrase",
                    model=model,
                    input_tokens=usage.get("input_tokens", 0),
                    cached_tokens=usage.get("cached_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    is_batch=False,
                )

    _save_bank(run, bank)
    console.print(f"[green]Generated p1 paraphrases[/green] for {len(todo)} questions.")


@app.command(name="run-prep")
def run_prep(
    run: Annotated[Path, typer.Option("--run")],
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
    calib_n: Annotated[int, typer.Option("--calib-n")] = 600,
    min_per_text: Annotated[int, typer.Option("--min-per-text")] = 45,
    skip_postgres: Annotated[bool, typer.Option("--skip-postgres")] = False,
    keep_bank: Annotated[
        bool,
        typer.Option("--keep-bank", help="Preserve existing bank.json and samples/calib.json if present"),
    ] = False,
) -> None:
    """Combined single-container prep: parse -> load-postgres -> init -> paraphrase -> sample."""
    base = _resolve_data_dir(data_dir)
    parse(data_dir=base)
    if not skip_postgres:
        load_postgres(data_dir=base)
    init(run=run, corpus=str(base / "03_enriched_jsonl" / "*.jsonl"), keep_bank=keep_bank)
    paraphrase(run=run)
    calib_path = run / "samples" / "calib.json"
    if keep_bank and calib_path.exists():
        console.print(f"[cyan]Preserved existing[/cyan] {calib_path}")
    else:
        sample(run=run, name="calib", n=calib_n, min_per_text=min_per_text)
    console.print(f"[bold green]run-prep complete[/bold green] for {run}")


@app.command()
def sample(
    run: Annotated[Path, typer.Option("--run")],
    name: Annotated[str, typer.Option("--name")] = "calib",
    n: Annotated[int, typer.Option("--n")] = 600,
    min_per_text: Annotated[int, typer.Option("--min-per-text")] = 45,
    enrich_dim: Annotated[str, typer.Option("--enrich-dim")] = "",
    prod_view: Annotated[str, typer.Option("--prod-view")] = "flash_p0_full",
    seed: Annotated[int, typer.Option("--seed")] = 42,
    scriptures: Annotated[
        str | None,
        typer.Option("--scriptures", help="Comma-separated case-insensitive scripture filter"),
    ] = None,
    only_unlabeled: Annotated[
        bool,
        typer.Option(
            "--only-unlabeled",
            help="Exclude verses already labeled for every target question in --pass under --prod-view",
        ),
    ] = False,
    pass_num: Annotated[
        int,
        typer.Option("--pass", help="Question pass number used with --only-unlabeled"),
    ] = 1,
    statuses: Annotated[
        str,
        typer.Option("--statuses", help="Comma-separated question statuses used with --only-unlabeled"),
    ] = "active,repaired",
) -> None:
    """Steps 5 & 14: Draw stratified calibration sample, rare-question enriched sample, or incremental sample."""
    if n < 0:
        raise typer.BadParameter("--n must be >= 0 (use 0 to select all matching verses).")

    verses = _load_verses(run)
    if scriptures:
        allowed_scriptures = {s.strip().lower() for s in scriptures.split(",") if s.strip()}
        verses = [v for v in verses if v.scripture.lower() in allowed_scriptures]
        if not verses:
            console.print(f"[red]ERROR:[/red] No verses matched --scriptures={scriptures!r}.")
            raise typer.Exit(code=1)

    samples_dir = run / "samples"
    samples_dir.mkdir(exist_ok=True)

    if only_unlabeled:
        bank = _load_bank(run)
        status_set = {s.strip() for s in statuses.split(",") if s.strip()}
        target_qids = {
            q.qid for q in bank.questions if q.pass_num == pass_num and q.status in status_set
        }
        if not target_qids:
            console.print(
                f"[red]ERROR:[/red] No questions in bank.json match --pass={pass_num} "
                f"and --statuses={statuses!r}."
            )
            raise typer.Exit(code=1)
        labeled_qids_by_uid: dict[str, set[str]] = defaultdict(set)
        for r in _load_annotations(run):
            if r.view == prod_view:
                labeled_qids_by_uid[r.uid].add(r.qid)
        verses = [
            v for v in verses if not target_qids.issubset(labeled_qids_by_uid.get(v.uid, set()))
        ]
        if not verses:
            (samples_dir / f"{name}.json").write_text("[]", encoding="utf-8")
            console.print(
                f"[cyan]0 unlabeled verses remain[/cyan] for pass {pass_num} ({prod_view}); "
                f"saved empty sample '{name}'."
            )
            return

    rng = random.Random(seed)
    chosen: list[str] = []

    if enrich_dim:
        bank = _load_bank(run)
        q = bank.by_id(enrich_dim)
        allowed_uids = {v.uid for v in verses}
        rows = _load_annotations(run)
        pos_uids = [
            r.uid
            for r in rows
            if r.uid in allowed_uids
            and r.qid == enrich_dim
            and r.view == prod_view
            and r.status == "ok"
            and r.answer != q.default_option
        ]
        neg_uids = [
            r.uid
            for r in rows
            if r.uid in allowed_uids
            and r.qid == enrich_dim
            and r.view == prod_view
            and r.status == "ok"
            and r.answer == q.default_option
        ]
        rng.shuffle(pos_uids)
        rng.shuffle(neg_uids)
        if n == 0:
            chosen = sorted(set(pos_uids + neg_uids))
        else:
            half = n // 2
            chosen = sorted(set(pos_uids[:half] + neg_uids[: n - min(half, len(pos_uids))]))
    elif n == 0:
        chosen = sorted({v.uid for v in verses})
    else:
        by_text: dict[str, list[VerseRecord]] = defaultdict(list)
        for v in verses:
            by_text[v.scripture].append(v)
        remaining: list[VerseRecord] = []
        for _scripture, items in sorted(by_text.items()):
            shuffled = list(items)
            rng.shuffle(shuffled)
            take = min(len(shuffled), min_per_text)
            chosen.extend(v.uid for v in shuffled[:take])
            remaining.extend(shuffled[take:])
        rng.shuffle(remaining)
        chosen.extend(v.uid for v in remaining[: max(0, n - len(chosen))])
        chosen = sorted(set(chosen))

    (samples_dir / f"{name}.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    console.print(f"[green]Saved sample '{name}'[/green] with {len(chosen)} verses.")


_MULTI_KANDA_SCRIPTURES = {"Valmiki Ramayana", "Adhyatma Ramayana"}
_MULTI_KANDA_CANON_LAYERS = {"itihasa", "purana_ramayana"}


def _same_context_scope(target: VerseRecord, neighbor: VerseRecord) -> bool:
    if neighbor.scripture != target.scripture:
        return False
    if (
        target.scripture in _MULTI_KANDA_SCRIPTURES
        or target.canon_layer in _MULTI_KANDA_CANON_LAYERS
    ):
        return neighbor.kanda == target.kanda
    return True


def _scoped_context_neighbors(
    verses: list[VerseRecord],
    pos: int,
    window: int = 2,
) -> tuple[list[VerseRecord], list[VerseRecord]]:
    """Return ±window neighbors strictly bounded by scripture (and kanda for multi-kanda epics)."""
    target = verses[pos]
    prev_verses: list[VerseRecord] = []
    for idx in range(pos - 1, max(-1, pos - 1 - window), -1):
        nb = verses[idx]
        if not _same_context_scope(target, nb):
            break
        prev_verses.append(nb)
    prev_verses.reverse()

    next_verses: list[VerseRecord] = []
    for idx in range(pos + 1, min(len(verses), pos + 1 + window)):
        nb = verses[idx]
        if not _same_context_scope(target, nb):
            break
        next_verses.append(nb)
    return prev_verses, next_verses


@app.command()
def label(
    run: Annotated[Path, typer.Option("--run")],
    sample_name: Annotated[str, typer.Option("--sample")] = "calib",
    views: Annotated[str, typer.Option("--views")] = "",
    pass_num: Annotated[int, typer.Option("--pass")] = 1,
    dims: Annotated[str, typer.Option("--dims")] = "",
    statuses: Annotated[str, typer.Option("--statuses")] = "active,repaired",
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    submit_only: Annotated[bool, typer.Option("--submit-only")] = False,
    collect: Annotated[bool, typer.Option("--collect")] = False,
    poll_interval: Annotated[int, typer.Option("--poll-interval")] = 30,
    max_verses_per_batch: Annotated[int, typer.Option("--max-verses-per-batch")] = 700,
    batch_prefix: Annotated[
        str | None,
        typer.Option("--batch-prefix", help="Override batch job filename prefix (defaults to --sample)"),
    ] = None,
    cancel_stale_hours: Annotated[
        float,
        typer.Option("--cancel-stale-hours", help="During --collect, cancel RUNNING jobs older than N hours (0=off)."),
    ] = 0.0,
    retry_failed: Annotated[
        bool,
        typer.Option("--retry-failed", help="During submit, replace FAILED/CANCELLED/EXPIRED checkpoints cleanly."),
    ] = False,
    max_concurrent_per_model: Annotated[
        int,
        typer.Option("--max-concurrent-per-model", help="Cap active submitted batches per model (0=unlimited)."),
    ] = 0,
) -> None:
    """Steps 6, 10, 12, 14, 20: Prepare, submit, and collect resumable Gemini Batch labeling jobs.

    Use `--submit-only` to submit all batches in ~20s and exit ($0 idle Cloud Run time),
    then run `--collect` to download completed batches, ingest annotations, and log costs.
    Large samples (> `--max-verses-per-batch`, default 700) are deterministically sharded
    into `_c0`, `_c1`, ... chunks so each batch stays safely under Gemini Tier-1's 3M token cap.
    """
    import time

    prefix = batch_prefix.strip() if (batch_prefix and batch_prefix.strip()) else sample_name

    bank = _load_bank(run)
    verses = _load_verses(run)
    target_uids = (
        {v.uid for v in verses}
        if sample_name == "all"
        else set(json.loads((run / "samples" / f"{sample_name}.json").read_text(encoding="utf-8")))
    )
    view_names = [v.strip() for v in views.split(",") if v.strip()] if views else list(DEFAULT_VIEWS.keys())
    status_tuple = tuple(s.strip() for s in statuses.split(",") if s.strip())
    dim_filter = {d.strip() for d in dims.split(",") if d.strip()} if dims else None

    existing = {(r.uid, r.qid, r.view) for r in _load_annotations(run)}
    post_by_uid = _load_posteriors_by_uid(run) if pass_num == 2 else {}
    by_idx = {v.uid: i for i, v in enumerate(verses)}
    selected_verses = [v for v in verses if v.uid in target_uids]
    verse_lookup = {v.uid: v for v in selected_verses}

    selected_qs = [
        q
        for q in bank.questions
        if q.status in status_tuple
        and (dim_filter is not None or q.pass_num == pass_num)
        and (dim_filter is None or q.qid in dim_filter)
    ]
    call_groups = [selected_qs[i : i + 20] for i in range(0, len(selected_qs), 20)]

    jobs_dir = run / "batch_jobs"
    jobs_dir.mkdir(exist_ok=True)
    ann_path = run / "annotations.jsonl"
    ledger = CostLedger(run / "cost_ledger.jsonl")

    # For Pass 2, automatically close gates without API calls (unless we are only collecting)
    closed_defaults = 0
    if pass_num == 2 and not collect:
        with ann_path.open("a", encoding="utf-8") as af:
            for v in selected_verses:
                vp = post_by_uid.get(v.uid, {})
                for q in selected_qs:
                    if not is_gate_open(q, v, vp, bank):
                        for vname in view_names:
                            if (v.uid, q.qid, vname) not in existing:
                                row = AnnotationRow(
                                    uid=v.uid,
                                    qid=q.qid,
                                    view=vname,
                                    answer=q.default_option,
                                    raw_answer=q.default_option,
                                    evidence=[],
                                    evidence_valid=True,
                                    status="ok",
                                )
                                af.write(row.model_dump_json() + "\n")
                                existing.add((v.uid, q.qid, vname))
                                closed_defaults += 1
        if closed_defaults:
            console.print(f"[cyan]Pass 2 gating[/cyan]: auto-filled {closed_defaults} closed-gate defaults (0 API calls).")

    def _ingest_results(
        *,
        res_path: Path,
        state_path: Path,
        state: dict,
        vname: str,
        model_name: str,
        grp: list[QuestionSpec],
        schema: type[BaseModel],
    ) -> tuple[int, int]:
        written = 0
        parse_errors = 0
        with res_path.open("r", encoding="utf-8") as rf, ann_path.open("a", encoding="utf-8") as af:
            for line in rf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = rec.get("key", "")
                if rec.get("error") or not rec.get("response"):
                    parse_errors += 1
                    continue
                try:
                    parsed = schema.model_validate_json(_extract_batch_text(rec))
                except (ValidationError, ValueError, KeyError, IndexError):
                    parse_errors += 1
                    continue
                n_seg = len(verse_lookup[uid].segments) if uid in verse_lookup else 0
                for q in grp:
                    if (uid, q.qid, vname) in existing:
                        continue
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
                    existing.add((uid, q.qid, vname))
                    written += 1
        usd = record_batch_results_cost(
            results_path=res_path,
            ledger=ledger,
            stage=f"label_{prefix}_p{pass_num}",
            model=model_name,
            job_id=state.get("job_name") or res_path.stem,
        )
        mark_batch_ingested(state_path)
        if usd > 0:
            console.print(f"  Logged batch cost: ${usd:.4f} ({model_name})")
        return written, parse_errors

    # Build deterministic list of (vname, vspec, g_idx, grp, schema, req_path, state_path, v_chunk) tasks
    import hashlib

    dim_tag = ""
    if dim_filter is not None:
        digest = hashlib.sha256(",".join(sorted(dim_filter)).encode("utf-8")).hexdigest()[:6]
        dim_tag = f"_d{len(dim_filter)}_{digest}"

    chunk_size = max(1, max_verses_per_batch)
    verse_chunks = [
        selected_verses[i : i + chunk_size] for i in range(0, len(selected_verses), chunk_size)
    ] or [[]]

    batch_specs = []
    for vname in view_names:
        vspec = DEFAULT_VIEWS[vname]
        for g_idx, grp in enumerate(call_groups):
            schema = build_label_group_schema(grp, model_name=f"LblP{pass_num}G{g_idx}")
            for c_idx, v_chunk in enumerate(verse_chunks):
                chunk_tag = f"_c{c_idx}" if len(verse_chunks) > 1 else ""
                req_path = jobs_dir / f"{prefix}_p{pass_num}{dim_tag}_{vname}_g{g_idx}{chunk_tag}.jsonl"
                state_path = req_path.with_suffix(".state.json")
                batch_specs.append((vname, vspec, g_idx, grp, schema, req_path, state_path, v_chunk))

    # Collect-only mode: poll every submitted batch once and ingest completed ones
    if collect:
        client = make_genai_client()
        collected_jobs = 0
        running_jobs = 0
        failed_jobs = 0
        missing_jobs = 0
        total_rows = 0
        total_errors = 0

        for vname, vspec, _g_idx, grp, schema, req_path, state_path, v_chunk in batch_specs:
            if state_path.exists():
                prev_state = json.loads(state_path.read_text(encoding="utf-8"))
                if prev_state.get("ingested"):
                    collected_jobs += 1
                    continue

            status, res_path, state = poll_batch_once(
                requests_path=req_path,
                state_path=state_path,
                client=client,
            )
            if status == "missing":
                if v_chunk and all((v.uid, q.qid, vname) in existing for v in v_chunk for q in grp):
                    collected_jobs += 1
                    continue
                missing_jobs += 1
                console.print(f"[dim]MISSING[/dim] {req_path.name} (not submitted)")
            elif status == "running":
                cancelled_stale = False
                if cancel_stale_hours > 0.0 and state_path.exists() and state.get("submitted_at"):
                    try:
                        from datetime import UTC, datetime

                        sub_dt = datetime.fromisoformat(str(state["submitted_at"]))
                        age_h = (datetime.now(UTC) - sub_dt).total_seconds() / 3600.0
                        if age_h >= cancel_stale_hours:
                            cancel_batch_job(state_path=state_path, client=client)
                            failed_jobs += 1
                            cancelled_stale = True
                            console.print(
                                f"[red]CANCELLED STALE[/red] {req_path.name} "
                                f"({state.get('job_name', '')}, age={age_h:.1f}h >= {cancel_stale_hours}h)"
                            )
                    except Exception:  # noqa: BLE001, S110
                        pass
                if not cancelled_stale:
                    running_jobs += 1
                    console.print(
                        f"[yellow]RUNNING[/yellow] {req_path.name} ({state.get('job_name', '')}: {state.get('state', '')})"
                    )
            elif status == "failed":
                failed_jobs += 1
                console.print(f"[red]FAILED[/red]  {req_path.name} ({state.get('job_name', '')}: {state.get('state', '')})")
            elif status == "succeeded" and res_path is not None:
                written, errs = _ingest_results(
                    res_path=res_path,
                    state_path=state_path,
                    state=state,
                    vname=vname,
                    model_name=vspec.model,
                    grp=grp,
                    schema=schema,
                )
                collected_jobs += 1
                total_rows += written
                total_errors += errs
                console.print(
                    f"[green]COLLECTED[/green] {req_path.name}: +{written} annotations"
                    + (f" ({errs} item errors)" if errs else "")
                )

        console.print(
            f"[bold]Collect summary[/bold]: {collected_jobs}/{len(batch_specs)} collected "
            f"(+{total_rows} rows, {total_errors} item errors), "
            f"{running_jobs} running, {failed_jobs} failed, {missing_jobs} missing."
        )
        can_retry = retry_failed and failed_jobs > 0
        if not submit_only or (missing_jobs == 0 and not can_retry):
            return
        existing = {(r.uid, r.qid, r.view) for r in _load_annotations(run)}

    # Prepare (and submit) all batches BEFORE polling so all jobs run in parallel on Gemini Batch
    client = None if dry_run else make_genai_client()
    pending_jobs = []
    quota_full_models: set[str] = set()
    active_per_model: dict[str, int] = defaultdict(int)
    deferred_jobs: list[str] = []
    for vname, vspec, _g_idx, grp, schema, req_path, state_path, v_chunk in batch_specs:
        res_path = req_path.with_suffix(".results.jsonl")
        if state_path.exists() and not res_path.exists() and retry_failed:
            try:
                prev_state = json.loads(state_path.read_text(encoding="utf-8"))
                if not prev_state.get("ingested") and is_terminal_bad_state(prev_state.get("state", "")):
                    console.print(
                        f"[yellow]RETRYING FAILED[/yellow] {req_path.name} "
                        f"(previous state={prev_state.get('state')}); clearing failed checkpoint."
                    )
                    state_path.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001, S110
                pass

        if state_path.exists() or res_path.exists():
            is_still_active = False
            if state_path.exists() and not res_path.exists():
                try:
                    ps = json.loads(state_path.read_text(encoding="utf-8"))
                    is_still_active = not ps.get("ingested") and not is_terminal_bad_state(ps.get("state", ""))
                except Exception:  # noqa: BLE001
                    is_still_active = False
            if is_still_active:
                active_per_model[vspec.model] += 1
            missing_pairs = sum(
                1
                for v in v_chunk
                for q in grp
                if (v.uid, q.qid, vname) not in existing
            )
            if missing_pairs > 0:
                console.print(
                    f"[bold yellow]WARNING:[/bold yellow] Existing checkpoint {state_path.name} "
                    f"is skipping {req_path.name}, which still has {missing_pairs} unlabeled "
                    f"(uid, qid, view) pair(s). Use a fresh --sample (e.g. `sample --only-unlabeled`) "
                    f"or a distinct --batch-prefix to label new verses without checkpoint collisions."
                )
            console.print(f"[cyan]Checkpoint exists[/cyan] for {req_path.name}; skipping rewrite/resubmit.")
            pending_jobs.append((vname, vspec, grp, schema, req_path, state_path))
            continue

        if not dry_run and (
            vspec.model in quota_full_models
            or (max_concurrent_per_model > 0 and active_per_model[vspec.model] >= max_concurrent_per_model)
        ):
            deferred_jobs.append(req_path.name)
            console.print(f"[yellow]DEFERRED (quota)[/yellow] {req_path.name} ({vspec.model})")
            continue

        sys_inst = build_labeling_system_instruction(grp, wording=vspec.wording)
        items: list[tuple[str, str]] = []
        for v in v_chunk:
            if all((v.uid, q.qid, vname) in existing for q in grp):
                continue
            pos = by_idx[v.uid]
            prev_verses, next_verses = _scoped_context_neighbors(verses, pos, window=2)
            prompt = render_verse_prompt(
                v,
                mode=vspec.input_mode,
                prev_verses=prev_verses,
                next_verses=next_verses,
            )
            items.append((v.uid, prompt))

        if not items:
            continue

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

        try:
            state = submit_batch_async(
                model=vspec.model,
                requests_path=req_path,
                state_path=state_path,
                client=client,
            )
        except Exception as exc:
            err_msg = str(exc)
            code = getattr(exc, "code", None)
            is_billing_402 = code == 402 or "402 " in err_msg or "'code': 402" in err_msg
            if not is_billing_402 and (code == 429 or "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg):
                quota_full_models.add(vspec.model)
                deferred_jobs.append(req_path.name)
                console.print(
                    f"[yellow]QUOTA FULL (429)[/yellow] on {vspec.model} while submitting {req_path.name}: "
                    f"{err_msg[:300]}"
                )
                continue
            raise
        active_per_model[vspec.model] += 1
        console.print(f"  Submitted -> {state['job_name']}")
        pending_jobs.append((vname, vspec, grp, schema, req_path, state_path))

    if dry_run:
        return
    if submit_only:
        msg = f"[bold green]Submitted/active: {len(pending_jobs)} batch jobs.[/bold green]"
        if deferred_jobs:
            msg += (
                f" [yellow]Deferred {len(deferred_jobs)} batches due to per-model concurrent token quota.[/yellow] "
                "Wait for active batches to finish, run `--collect`, then re-run `--submit-only` for the next wave."
            )
        else:
            msg += " Run `label --collect` later to ingest results ($0 idle compute while waiting)."
        console.print(msg)
        return

    # Blocking wait mode: poll all submitted jobs together in parallel
    remaining = list(pending_jobs)
    while remaining:
        still_running = []
        for vname, vspec, grp, schema, req_path, state_path in remaining:
            status, res_path, state = poll_batch_once(
                requests_path=req_path,
                state_path=state_path,
                client=client,
            )
            if status == "succeeded" and res_path is not None:
                if not state.get("ingested"):
                    written, errs = _ingest_results(
                        res_path=res_path,
                        state_path=state_path,
                        state=state,
                        vname=vname,
                        model_name=vspec.model,
                        grp=grp,
                        schema=schema,
                    )
                    console.print(
                        f"[green]COLLECTED[/green] {req_path.name}: +{written} annotations"
                        + (f" ({errs} item errors)" if errs else "")
                    )
            elif status == "failed":
                raise RuntimeError(f"Gemini Batch job {state.get('job_name')} ended with state {state.get('state')}")
            else:
                still_running.append((vname, vspec, grp, schema, req_path, state_path))
        remaining = still_running
        if remaining:
            console.print(f"Waiting for {len(remaining)} Gemini Batch jobs...")
            time.sleep(poll_interval)


@app.command()
def calibrate(
    run: Annotated[Path, typer.Option("--run")],
    prod_view: Annotated[str, typer.Option("--prod-view")] = "flash_p0_full",
    statuses: Annotated[str, typer.Option("--statuses")] = "active,repaired",
    pass_num: Annotated[int | None, typer.Option("--pass")] = None,
    apply: Annotated[bool, typer.Option("--apply")] = False,
) -> None:
    """Steps 7 & 13: Run Dawid-Skene calibration and all 6 reliability checks; write reliability.md."""
    import numpy as np

    bank = _load_bank(run)
    rows = _load_annotations(run)
    status_set = {s.strip() for s in statuses.split(",") if s.strip()}

    reports = []
    models_out: dict[str, dict] = {}
    rel_json: dict[str, dict] = {}
    view_accs: dict[str, list[float]] = defaultdict(list)

    for q in bank.questions:
        if q.status not in status_set:
            continue
        if pass_num is not None and q.pass_num != pass_num:
            continue
        ds = fit_dawid_skene(q.qid, q.options, rows, VOTING_VIEWS)
        rep = evaluate_question_reliability(q, ds, rows, voting_views=VOTING_VIEWS, prod_view=prod_view)
        reports.append(rep)
        rel_json[q.qid] = {
            "passed": rep.passed,
            "action": rep.action,
            "failed_checks": rep.failed_checks,
            "prod_accuracy": rep.prod_accuracy,
            "alpha": rep.alpha,
            "wording_kappa": rep.wording_kappa,
            "eds": rep.eds,
            "pointer_validity": rep.pointer_validity,
            "support": rep.support,
        }
        models_out[q.qid] = {
            "options": ds.options,
            "priors": ds.priors.tolist(),
            "confusion": {v: m.tolist() for v, m in ds.confusion.items()},
            "full_matrix": ds.full_matrix,
        }
        if ds.posteriors and rep.support >= 5:
            for v in VOTING_VIEWS:
                if v in ds.confusion:
                    view_accs[v].append(float(np.sum(ds.priors * np.diag(ds.confusion[v]))))
        if apply and rep.action == "drop":
            q.status = "dropped"

    if apply:
        _save_bank(run, bank)
    (run / "ds_models.json").write_text(json.dumps(models_out, indent=2), encoding="utf-8")
    (run / "reliability.json").write_text(json.dumps(rel_json, indent=2), encoding="utf-8")
    (run / "reliability.md").write_text(render_reliability_markdown(reports), encoding="utf-8")

    counts_by_action: dict[str, int] = defaultdict(int)
    for r in reports:
        counts_by_action[r.action] += 1
    console.print(
        f"[green]Calibrated {len(reports)} questions[/green]: "
        f"{counts_by_action['pass']} pass, {counts_by_action['repair']} repair, "
        f"{counts_by_action['hold_enrich']} hold_enrich, {counts_by_action['drop']} drop, "
        f"{counts_by_action['pending']} pending."
    )
    if view_accs:
        acc_str = ", ".join(f"{v}={float(np.mean(vals)):.3f}" for v, vals in sorted(view_accs.items()))
        console.print(f"[cyan]Mean DS accuracy (support>=5)[/cyan]: {acc_str}")


@app.command()
def repair(
    run: Annotated[Path, typer.Option("--run")],
    max_repairs: Annotated[int, typer.Option("--max-repairs")] = 2,
    model: Annotated[str, typer.Option("--model")] = "gemini-3.1-pro-preview",
) -> None:
    """Step 8: Rewrite failing questions with Gemini 3.1 Pro, clear their old answers, max 2 loops."""
    from bhakti_agent.repair_workflow import RepairedQuestionDraft

    bank = _load_bank(run)
    rel = json.loads((run / "reliability.json").read_text(encoding="utf-8"))
    verses = {v.uid: v for v in _load_verses(run)}
    rows = _load_annotations(run)
    ledger = CostLedger(run / "cost_ledger.jsonl")

    counts_path = run / "repair_counts.json"
    repair_counts: dict[str, int] = (
        json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.exists() else {}
    )

    repaired_qids: set[str] = set()
    for q in bank.questions:
        info = rel.get(q.qid)
        if not info or info["action"] != "repair":
            continue
        used = repair_counts.get(q.qid, 0)
        if used >= max_repairs:
            q.status = "dropped"
            continue

        # Collect up to 8 disagreement verses
        by_uid: dict[str, dict[str, str]] = defaultdict(dict)
        for r in rows:
            if r.qid == q.qid and r.view in VOTING_VIEWS and r.status == "ok":
                by_uid[r.uid][r.view] = r.answer
        disagree = [
            (uid, vm) for uid, vm in by_uid.items() if len(set(vm.values())) > 1
        ][:8]
        ex_text = "\n".join(
            f"- {uid}: {verses[uid].raw_iast} | EN: {verses[uid].primary_translation} | votes={vm}"
            for uid, vm in disagree
            if uid in verses
        )
        draft = generate_structured_sync(
            model=model,
            system_instruction=(
                "Rewrite this failing annotation question and definition with explicit include/exclude "
                "rules to resolve the disagreement verses without importing sectarian commentary."
            ),
            user_prompt=(
                f"QID: {q.qid}\nQuestion: {q.prompt_question}\nDefinition: {q.definition}\n"
                f"Failed checks: {info['failed_checks']}\nDisagreement examples:\n{ex_text}"
            ),
            response_schema=RepairedQuestionDraft,
            thinking_level="LOW",
            ledger=ledger,
            stage="repair",
        )
        q.prompt_question = draft.revised_question.strip()
        q.definition = draft.revised_definition.strip()
        q.paraphrases["p1"] = draft.paraphrase_p1.strip()
        q.status = "repaired"
        repair_counts[q.qid] = used + 1
        repaired_qids.add(q.qid)

    _save_bank(run, bank)
    counts_path.write_text(json.dumps(repair_counts, indent=2), encoding="utf-8")

    # Delete stale annotations for repaired questions so recalibration runs fresh
    if repaired_qids:
        kept_rows = [r for r in rows if r.qid not in repaired_qids]
        with (run / "annotations.jsonl").open("w", encoding="utf-8") as f:
            for r in kept_rows:
                f.write(r.model_dump_json() + "\n")
    console.print(f"[green]Repaired {len(repaired_qids)} questions[/green]: {sorted(repaired_qids)}")


@app.command()
def posteriors(
    run: Annotated[Path, typer.Option("--run")],
    prod_view: Annotated[str, typer.Option("--prod-view")] = "flash_p0_full",
) -> None:
    """Steps 11 & 13: Build calibrated verse posterior probabilities and rarity prior weights."""
    bank = _load_bank(run)
    rows = _load_annotations(run)
    all_post: list[PosteriorRow] = []
    with (run / "posteriors.jsonl").open("w", encoding="utf-8") as f:
        for q in bank.active_questions():
            ds = fit_dawid_skene(q.qid, q.options, rows, VOTING_VIEWS)
            for p in build_posteriors_for_corpus(q, ds, rows, prod_view=prod_view):
                f.write(p.model_dump_json() + "\n")
                all_post.append(p)
    prior_w = initialize_rarity_weights(bank, all_post)
    (run / "weights_prior.json").write_text(json.dumps(prior_w.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[green]Wrote {len(all_post)} posterior rows[/green] and rarity prior weights.")


# ---------------------------------------------------------------------------
# Synthetic Task, Learning, and 5-System Eval (Steps 15-19, 23)
# ---------------------------------------------------------------------------
def _run_or_collect_single_batch(
    *,
    model: str,
    req_path: Path,
    submit_only: bool,
    collect: bool,
    poll_interval: int = 30,
) -> tuple[Path | None, dict]:
    """Shared async/wait batch driver for single-batch stages (`synth`, `pool`)."""
    import time

    state_path = req_path.with_suffix(".state.json")
    client = make_genai_client()
    if not collect:
        state = submit_batch_async(model=model, requests_path=req_path, state_path=state_path, client=client)
        console.print(f"Submitted {req_path.name} -> {state['job_name']}")
        if submit_only:
            return None, state
    while True:
        status, res_path, state = poll_batch_once(requests_path=req_path, state_path=state_path, client=client)
        if status == "succeeded" and res_path is not None:
            return res_path, state
        if status == "failed":
            raise RuntimeError(f"Gemini Batch job {state.get('job_name')} ended with state {state.get('state')}")
        if collect:
            console.print(f"[yellow]{status.upper()}[/yellow] {req_path.name} ({state.get('job_name', '')})")
            return None, state
        time.sleep(poll_interval)


@app.command()
def synth(
    run: Annotated[Path, typer.Option("--run")],
    n: Annotated[int, typer.Option("--n")] = 1500,
    per: Annotated[int, typer.Option("--per")] = 3,
    model: Annotated[str, typer.Option("--model")] = "gemini-3.1-pro-preview",
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    submit_only: Annotated[bool, typer.Option("--submit-only")] = False,
    collect: Annotated[bool, typer.Option("--collect")] = False,
) -> None:
    """Step 15: Generate filtered synthetic questions across 7 styles via Gemini 3.1 Pro Batch."""
    if submit_only and collect:
        raise typer.BadParameter("Pass at most one of --submit-only or --collect.")

    verses = _load_verses(run)
    sampled = sample_verses_evenly_by_episode(verses, n=n, max_per_episode=6)
    req_path = run / "batch_jobs" / "synth_questions.jsonl"
    state_path = req_path.with_suffix(".state.json")

    if not collect and not state_path.exists() and not req_path.with_suffix(".results.jsonl").exists():
        sys_inst = (
            f"Write exactly {per} realistic scripture search questions answered by the given verse, using "
            "distinct styles from: devotee_plain, conceptual_no_names, narrative_why, scholar_precise, "
            "practice_benefit, scoped, comparative. Never copy 3+ consecutive words from the English translation, "
            "never quote Sanskrit/Devanagari or verse numbers, and only name the scripture in 'scoped' questions."
        )
        items = [
            (v.uid, f"Scripture: {v.scripture}\nIAST: {v.raw_iast}\nTranslation: {v.primary_translation}")
            for v in sampled
        ]
        write_batch_jsonl(
            requests_path=req_path,
            items=items,
            system_instruction=sys_inst,
            response_schema=SynthBatchOutput,
            thinking_level="LOW",
        )
        if dry_run:
            console.print(f"Dry-run prepared {len(items)} synthetic question requests -> {req_path}")
            return
    elif dry_run:
        console.print(f"Dry-run checkpoint already exists -> {req_path}")
        return

    res_path, state = _run_or_collect_single_batch(
        model=model,
        req_path=req_path,
        submit_only=submit_only,
        collect=collect,
    )
    if res_path is None:
        return

    ledger = CostLedger(run / "cost_ledger.jsonl")
    record_batch_results_cost(
        results_path=res_path,
        ledger=ledger,
        stage="synth",
        model=model,
        job_id=state.get("job_name") or res_path.stem,
    )
    v_map = {v.uid: v for v in verses}
    seen_texts: set[str] = set()
    kept: list[SyntheticQuestion] = []
    parse_errors = 0
    with res_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            uid = rec.get("key", "")
            v = v_map.get(uid)
            if not v or rec.get("error") or not rec.get("response"):
                continue
            try:
                parsed = SynthBatchOutput.model_validate_json(_extract_batch_text(rec))
            except (ValidationError, ValueError, KeyError, IndexError):
                parse_errors += 1
                continue
            for item in parsed.questions:
                ok, _reason = filter_synthetic_question(item.question, item.style, v.primary_translation)
                norm_q = item.question.strip().lower()
                if not ok or norm_q in seen_texts:
                    continue
                seen_texts.add(norm_q)
                kept.append(
                    SyntheticQuestion(
                        query_id=f"sq_{len(kept):05d}",
                        source_uid=v.uid,
                        episode_id=v.episode_id,
                        split=episode_split(v.episode_id or v.uid),
                        style=item.style,
                        text=item.question.strip(),
                        relevant_uids=[v.uid],
                    )
                )

    with (run / "synth_questions.jsonl").open("w", encoding="utf-8") as out:
        for sq in kept:
            out.write(sq.model_dump_json() + "\n")
    mark_batch_ingested(state_path)
    console.print(f"[green]Saved {len(kept)} filtered synthetic questions.[/green]")


@app.command()
def target(
    run: Annotated[Path, typer.Option("--run")],
    qids: Annotated[Path | None, typer.Option("--qids")] = None,
    statuses: Annotated[str, typer.Option("--statuses")] = "active,repaired",
    model: Annotated[str, typer.Option("--model")] = "gemini-3-flash-preview",
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    submit_only: Annotated[bool, typer.Option("--submit-only")] = False,
    collect: Annotated[bool, typer.Option("--collect")] = False,
    poll_interval: Annotated[int, typer.Option("--poll-interval")] = 30,
) -> None:
    """Step 16: Batch-predict conservative TargetProfiles for synthetic questions via Gemini 3 Flash."""
    import time

    if submit_only and collect:
        raise typer.BadParameter("Pass at most one of --submit-only or --collect.")

    bank = _load_bank(run)
    questions = _load_synth_questions(run)
    if qids and qids.exists():
        wanted = set(json.loads(qids.read_text(encoding="utf-8")))
        questions = [q for q in questions if q.query_id in wanted]

    status_tuple = tuple(s.strip() for s in statuses.split(",") if s.strip())
    groups = bank.pack_into_call_groups(max_per_call=20, statuses=status_tuple)
    ledger = CostLedger(run / "cost_ledger.jsonl")

    specs = []
    for g_idx, grp in enumerate(groups):
        schema = build_target_profile_schema(grp, model_name=f"BatchTgtG{g_idx}")
        req_path = run / "batch_jobs" / f"target_{statuses.replace(',', '_')}_g{g_idx}.jsonl"
        state_path = req_path.with_suffix(".state.json")
        specs.append((g_idx, grp, schema, req_path, state_path))

    client = None if dry_run else make_genai_client()
    if not collect:
        for _g_idx, grp, schema, req_path, state_path in specs:
            if not state_path.exists() and not req_path.with_suffix(".results.jsonl").exists():
                sys_inst = build_target_profile_system_instruction(grp)
                items = [(q.query_id, f"User question: {q.text}") for q in questions]
                write_batch_jsonl(
                    requests_path=req_path,
                    items=items,
                    system_instruction=sys_inst,
                    response_schema=schema,
                    thinking_level="LOW",
                )
            if dry_run:
                continue
            state = submit_batch_async(model=model, requests_path=req_path, state_path=state_path, client=client)
            console.print(f"Submitted {req_path.name} -> {state['job_name']}")

        if dry_run:
            console.print(f"Dry-run prepared target profile batches for {len(questions)} questions.")
            return
        if submit_only:
            console.print(f"[bold green]Submitted {len(specs)} target batches.[/bold green] Run `target --collect` later.")
            return

    # Collect (or wait for all groups)
    ready_paths: list[tuple[list[QuestionSpec], type[BaseModel], Path, Path, dict]] = []
    remaining = list(specs)
    while remaining:
        still_running = []
        for g_idx, grp, schema, req_path, state_path in remaining:
            status, res_path, state = poll_batch_once(requests_path=req_path, state_path=state_path, client=client)
            if status == "succeeded" and res_path is not None:
                ready_paths.append((grp, schema, res_path, state_path, state))
            elif status == "failed":
                raise RuntimeError(f"Gemini Batch job {state.get('job_name')} ended with state {state.get('state')}")
            else:
                still_running.append((g_idx, grp, schema, req_path, state_path))
                if collect:
                    console.print(f"[yellow]{status.upper()}[/yellow] {req_path.name} ({state.get('job_name', '')})")
        if collect:
            if still_running:
                console.print(
                    f"[yellow]{len(still_running)}/{len(specs)} target batches still running[/yellow]; "
                    "re-run `target --collect` when complete."
                )
                return
            break
        remaining = still_running
        if remaining:
            time.sleep(poll_interval)

    picks_by_q: dict[str, list[TargetPick]] = defaultdict(list)
    for grp, schema, res_path, state_path, state in ready_paths:
        record_batch_results_cost(
            results_path=res_path,
            ledger=ledger,
            stage="target",
            model=model,
            job_id=state.get("job_name") or res_path.stem,
        )
        parse_errors = 0
        with res_path.open("r", encoding="utf-8") as rf:
            for line in rf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("error") or not rec.get("response"):
                    parse_errors += 1
                    continue
                qid_key = rec.get("key", "")
                try:
                    parsed = schema.model_validate_json(_extract_batch_text(rec))
                except (ValidationError, ValueError, KeyError, IndexError):
                    parse_errors += 1
                    continue
                for qspec in grp:
                    it = getattr(parsed, qspec.qid)
                    if it.option != "unspecified" and it.priority != "none":
                        picks_by_q[qid_key].append(
                            TargetPick(
                                qid=qspec.qid,
                                option=it.option,
                                strength=1.0 if it.priority == "required" else 0.5,
                                priority=it.priority,
                            )
                        )
        mark_batch_ingested(state_path)

    existing = _load_targets(run)
    for q in questions:
        merged_picks = list(existing[q.query_id].picks) if q.query_id in existing else []
        merged_picks.extend(picks_by_q.get(q.query_id, []))
        existing[q.query_id] = TargetProfile(query=q.text, picks=merged_picks)

    with (run / "targets.jsonl").open("w", encoding="utf-8") as out:
        for qk, tp in sorted(existing.items()):
            out.write(json.dumps({"query_id": qk, "target": tp.model_dump()}) + "\n")
    console.print(f"[green]Saved target profiles[/green] for {len(existing)} questions.")


@app.command()
def pool(
    run: Annotated[Path, typer.Option("--run")],
    model: Annotated[str, typer.Option("--model")] = "gemini-3-flash-preview",
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    submit_only: Annotated[bool, typer.Option("--submit-only")] = False,
    collect: Annotated[bool, typer.Option("--collect")] = False,
) -> None:
    """Step 17: Pooled judging (top 10 BM25 + top 10 profile + +/-2 neighbors) via Gemini 3 Flash."""
    if submit_only and collect:
        raise typer.BadParameter("Pass at most one of --submit-only or --collect.")

    verses = _load_verses(run)
    v_idx = {v.uid: i for i, v in enumerate(verses)}
    v_map = {v.uid: v for v in verses}
    questions = _load_synth_questions(run)
    req_path = run / "batch_jobs" / "pool_judging.jsonl"
    state_path = req_path.with_suffix(".state.json")

    if not collect and not state_path.exists() and not req_path.with_suffix(".results.jsonl").exists():
        targets = _load_targets(run)
        post_by_uid = _load_posteriors_by_uid(run)
        prior_w = ProfileWeights.from_dict(json.loads((run / "weights_prior.json").read_text(encoding="utf-8")))
        bm25 = InMemoryBM25(verses)

        items: list[tuple[str, str]] = []
        for q in questions:
            cands: set[str] = set()
            for h in bm25.search(q.text, top_k=10):
                cands.add(h.uid)
            tgt = targets.get(q.query_id, TargetProfile(query=q.text))
            for h in rank_profile_in_memory(tgt, post_by_uid, prior_w, top_k=10):
                cands.add(h.uid)
            if q.source_uid in v_idx:
                pos = v_idx[q.source_uid]
                for nb in verses[max(0, pos - 2) : pos + 3]:
                    cands.add(nb.uid)
            cands.discard(q.source_uid)
            for cuid in sorted(cands):
                v = v_map[cuid]
                items.append(
                    (
                        f"{q.query_id}::{cuid}",
                        f"Question: {q.text}\nVerse ({v.scripture}): {v.raw_iast}\nEN: {v.primary_translation}",
                    )
                )

        write_batch_jsonl(
            requests_path=req_path,
            items=items,
            system_instruction="Judge whether this verse fully answers ('full'), partially relates to ('partial'), or does not answer ('no') the question.",
            response_schema=PoolJudgeVerdict,
            thinking_level="LOW",
        )
        if dry_run:
            console.print(f"Dry-run prepared {len(items)} pooled judging pairs -> {req_path}")
            return
    elif dry_run:
        console.print(f"Dry-run checkpoint already exists -> {req_path}")
        return

    res_path, state = _run_or_collect_single_batch(
        model=model,
        req_path=req_path,
        submit_only=submit_only,
        collect=collect,
    )
    if res_path is None:
        return

    ledger = CostLedger(run / "cost_ledger.jsonl")
    record_batch_results_cost(
        results_path=res_path,
        ledger=ledger,
        stage="pool",
        model=model,
        job_id=state.get("job_name") or res_path.stem,
    )
    extra_rel: dict[str, set[str]] = defaultdict(set)
    parse_errors = 0
    with res_path.open("r", encoding="utf-8") as rf:
        for line in rf:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error") or not rec.get("response"):
                parse_errors += 1
                continue
            qk, cuid = rec.get("key", "::").split("::", 1)
            try:
                verdict = PoolJudgeVerdict.model_validate_json(_extract_batch_text(rec))
            except (ValidationError, ValueError, KeyError, IndexError):
                parse_errors += 1
                continue
            if verdict.verdict == "full":
                extra_rel[qk].add(cuid)

    with (run / "synth_questions.jsonl").open("w", encoding="utf-8") as out:
        for q in questions:
            q.relevant_uids = sorted(set(q.relevant_uids) | {q.source_uid} | extra_rel.get(q.query_id, set()))
            out.write(q.model_dump_json() + "\n")
    mark_batch_ingested(state_path)
    console.print("[green]Updated relevant verse pools from pooled judging.[/green]")


@app.command()
def learn(
    run: Annotated[Path, typer.Option("--run")],
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Step 18: Learn non-negative profile weights w_{d,o} and lambda_d on train split."""
    bank = _load_bank(run)
    verses = _load_verses(run)
    all_uids = [v.uid for v in verses]
    post_by_uid = _load_posteriors_by_uid(run)
    prior_w = ProfileWeights.from_dict(json.loads((run / "weights_prior.json").read_text(encoding="utf-8")))
    questions = [q for q in _load_synth_questions(run) if q.split == "train"]
    targets = _load_targets(run)
    bm25 = InMemoryBM25(verses)
    rng = random.Random(seed)

    tqs: list[TrainingQuery] = []
    for q in questions:
        tgt = targets.get(q.query_id)
        if not tgt or not tgt.picks:
            continue
        rel = set(q.relevant_uids) | {q.source_uid}
        cand_set = set(rel)
        cand_set.update(h.uid for h in bm25.search(q.text, top_k=50))
        cand_set.update(h.uid for h in rank_profile_in_memory(tgt, post_by_uid, prior_w, top_k=50))
        if len(all_uids) > 20:
            cand_set.update(rng.sample(all_uids, 20))
        else:
            cand_set.update(all_uids)
        tqs.append(
            TrainingQuery(
                query_id=q.query_id,
                target=tgt,
                candidate_uids=sorted(cand_set),
                relevant_uids=rel,
            )
        )

    learned = learn_profile_weights(bank, prior_w, tqs, post_by_uid)
    (run / "weights_learned.json").write_text(json.dumps(learned.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[green]Learned weights[/green] from {len(tqs)} train queries -> {run / 'weights_learned.json'}")


@app.command(name="eval")
def eval_split(
    run: Annotated[Path, typer.Option("--run")],
    split: Annotated[str, typer.Option("--split")] = "dev",
) -> None:
    """Steps 19 & 23: Evaluate all 5 systems with paired bootstrap 95% CIs vs BM25."""
    bank = _load_bank(run)
    verses = _load_verses(run)
    post_by_uid = _load_posteriors_by_uid(run)
    prior_w = ProfileWeights.from_dict(json.loads((run / "weights_prior.json").read_text(encoding="utf-8")))
    learned_path = run / "weights_learned.json"
    learned_w = (
        ProfileWeights.from_dict(json.loads(learned_path.read_text(encoding="utf-8")))
        if learned_path.exists()
        else prior_w
    )
    questions = [q for q in _load_synth_questions(run) if q.split == split]
    targets = _load_targets(run)

    summary = evaluate_five_systems(
        questions=questions,
        targets_by_qid=targets,
        verses=verses,
        posteriors_by_uid=post_by_uid,
        prior_weights=prior_w,
        learned_weights=learned_w,
        bank=bank,
    )
    (run / f"eval_{split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = render_eval_markdown(split, summary)
    (run / f"eval_{split}.md").write_text(md, encoding="utf-8")
    console.print(md)


# ---------------------------------------------------------------------------
# Phase 1b Question Boosting (Steps 20-21)
# ---------------------------------------------------------------------------
class _CandidateProposalList(BaseModel):
    questions: list[str] = Field(description="Up to 4 concise yes/no candidate search questions.")


@app.command()
def propose(
    run: Annotated[Path, typer.Option("--run")],
    source: Annotated[str, typer.Option("--source")] = "residual",
    model: Annotated[str, typer.Option("--model")] = "gemini-3.1-pro-preview",
) -> None:
    """Step 20/21: Propose candidate yes/no boosting questions from clusters or train search mistakes."""
    bank = _load_bank(run)
    verses = _load_verses(run)
    v_map = {v.uid: v for v in verses}
    ledger = CostLedger(run / "cost_ledger.jsonl")
    raw_cands: list[QuestionSpec] = []

    if source == "clusters":
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = [f"{v.primary_translation} {v.lemmas}" for v in verses]
        k_clusters = min(40, max(2, len(verses) // 16))
        vec = TfidfVectorizer(max_features=4000, stop_words="english")
        X = vec.fit_transform(docs)
        km = MiniBatchKMeans(n_clusters=k_clusters, random_state=42, n_init="auto").fit(X)
        by_c: dict[int, list[VerseRecord]] = defaultdict(list)
        for v, lbl in zip(verses, km.labels_, strict=True):
            by_c[int(lbl)].append(v)

        for c_id, members in sorted(by_c.items()):
            others = [v for oc, vs in by_c.items() if oc != c_id for v in vs[:3]][:8]
            prompt = (
                "MEMBER VERSES:\n"
                + "\n".join(f"- {v.primary_translation or v.raw_iast}" for v in members[:8])
                + "\n\nNEIGHBOR VERSES:\n"
                + "\n".join(f"- {v.primary_translation or v.raw_iast}" for v in others)
            )
            prop = generate_structured_sync(
                model=model,
                system_instruction="Propose up to 4 yes/no verse questions true for most MEMBER verses and false for NEIGHBOR verses that a scripture reader might search for.",
                user_prompt=prompt,
                response_schema=_CandidateProposalList,
                thinking_level="LOW",
                ledger=ledger,
                stage="boost_propose_clusters",
            )
            for idx, qtxt in enumerate(prop.questions):
                raw_cands.append(
                    QuestionSpec(
                        qid=f"boost_c{c_id}_{idx}",
                        group="Boosted",
                        prompt_question=qtxt.strip(),
                        definition=f"Cluster-contrast boosted question: {qtxt.strip()}",
                        options=["no", "yes"],
                        default_option="no",
                        status="candidate",
                    )
                )
    else:
        post_by_uid = _load_posteriors_by_uid(run)
        learned_path = run / "weights_learned.json"
        w = ProfileWeights.from_dict(
            json.loads(
                (learned_path if learned_path.exists() else run / "weights_prior.json").read_text(encoding="utf-8")
            )
        )
        targets = _load_targets(run)
        train_qs = [q for q in _load_synth_questions(run) if q.split == "train"]
        mistakes: list[dict] = []
        for q in train_qs:
            rel = set(q.relevant_uids) | {q.source_uid}
            tgt = targets.get(q.query_id, TargetProfile(query=q.text))
            hits = rank_profile_in_memory(tgt, post_by_uid, w, top_k=5)
            if hits and hits[0].uid not in rel:
                mistakes.append(
                    {"query_id": q.query_id, "question": q.text, "a_uid": q.source_uid, "b_uid": hits[0].uid}
                )
        (run / "mistakes.json").write_text(json.dumps(mistakes, indent=2), encoding="utf-8")

        for b_i in range(0, min(len(mistakes), 60), 6):
            chunk = mistakes[b_i : b_i + 6]
            prompt = "\n\n".join(
                f"Q: {m['question']}\nRELEVANT A: {v_map[m['a_uid']].primary_translation}\n"
                f"WRONG TOP B: {v_map[m['b_uid']].primary_translation}"
                for m in chunk
                if m["a_uid"] in v_map and m["b_uid"] in v_map
            )
            prop = generate_structured_sync(
                model=model,
                system_instruction="Propose up to 4 yes/no verse questions that separate RELEVANT A verses from WRONG B verses for these search queries.",
                user_prompt=prompt,
                response_schema=_CandidateProposalList,
                thinking_level="LOW",
                ledger=ledger,
                stage="boost_propose_residual",
            )
            for idx, qtxt in enumerate(prop.questions):
                raw_cands.append(
                    QuestionSpec(
                        qid=f"boost_r{b_i}_{idx}",
                        group="Boosted",
                        prompt_question=qtxt.strip(),
                        definition=f"Residual-mistake boosted question: {qtxt.strip()}",
                        options=["no", "yes"],
                        default_option="no",
                        status="candidate",
                    )
                )

    kept = filter_duplicate_candidates(raw_cands, bank.questions, max_overlap=0.50)
    bank.questions.extend(kept)
    _save_bank(run, bank)
    console.print(f"[green]Added {len(kept)} deduplicated candidate questions[/green] (from {len(raw_cands)} proposed).")


@app.command(name="pilot-sample")
def pilot_sample(
    run: Annotated[Path, typer.Option("--run")],
    calib_extra: Annotated[int, typer.Option("--calib-extra")] = 200,
) -> None:
    """Build boosting pilot sample (all mistake A/B verses + 200 calibration verses)."""
    mistakes_path = run / "mistakes.json"
    mistakes = json.loads(mistakes_path.read_text(encoding="utf-8")) if mistakes_path.exists() else []
    pilot_uids = {m["a_uid"] for m in mistakes} | {m["b_uid"] for m in mistakes}
    calib_path = run / "samples" / "calib.json"
    if calib_path.exists():
        pilot_uids.update(json.loads(calib_path.read_text(encoding="utf-8"))[:calib_extra])
    (run / "samples" / "pilot.json").write_text(json.dumps(sorted(pilot_uids), indent=2), encoding="utf-8")
    pilot_qids = sorted({m["query_id"] for m in mistakes})
    (run / "pilot_qids.json").write_text(json.dumps(pilot_qids, indent=2), encoding="utf-8")
    console.print(f"[green]Saved pilot sample[/green]: {len(pilot_uids)} verses, {len(pilot_qids)} mistake queries.")


@app.command(name="score-candidates")
def score_candidates(
    run: Annotated[Path, typer.Option("--run")],
    accept: Annotated[bool, typer.Option("--accept")] = False,
    revert: Annotated[bool, typer.Option("--revert")] = False,
    max_accept: Annotated[int, typer.Option("--max-accept")] = 15,
) -> None:
    """Score candidate boosting questions by pair-flip; accept top <=15 passing candidates or revert."""
    bank = _load_bank(run)
    if revert:
        reverted = 0
        for q in bank.questions:
            if q.group == "Boosted" and q.status in ("active", "candidate"):
                q.status = "dropped"
                reverted += 1
        _save_bank(run, bank)
        console.print(f"[yellow]Reverted {reverted} boosted questions.[/yellow]")
        return

    rel = json.loads((run / "reliability.json").read_text(encoding="utf-8"))
    mistakes = json.loads((run / "mistakes.json").read_text(encoding="utf-8"))
    targets = _load_targets(run)
    post_by_uid = _load_posteriors_by_uid(run)
    cases = [
        MistakeCase(
            query_id=m["query_id"],
            relevant_uid=m["a_uid"],
            wrong_uid=m["b_uid"],
            target=targets.get(m["query_id"], TargetProfile(query=m["question"])),
        )
        for m in mistakes
    ]

    scored = []
    for q in bank.questions:
        if q.status != "candidate":
            continue
        passed_rel = bool(rel.get(q.qid, {}).get("passed", False))
        scored.append(score_candidate_pair_flip(q.qid, cases, post_by_uid, reliability_passed=passed_rel))

    scored.sort(key=lambda c: c.pair_flip, reverse=True)
    accepted_ids = [c.qid for c in scored if c.accepted][:max_accept]

    if accept:
        for q in bank.questions:
            if q.status == "candidate":
                q.status = "active" if q.qid in accepted_ids else "dropped"
        _save_bank(run, bank)
    console.print(f"[green]Accepted {len(accepted_ids)} boosting candidates[/green]: {accepted_ids}")


# ---------------------------------------------------------------------------
# Indexing & Cost Report (Steps 24-25)
# ---------------------------------------------------------------------------
@app.command()
def index(
    run: Annotated[Path, typer.Option("--run")],
    url: Annotated[str, typer.Option("--url")] = "",
    collection: Annotated[str, typer.Option("--collection")] = "bhakti_verses_v1",
    sample_name: Annotated[
        str,
        typer.Option("--sample", help="Optional frozen sample name (e.g. milestone2) to upsert only those verses."),
    ] = "",
    incremental: Annotated[
        bool,
        typer.Option(
            "--incremental/--full",
            help="Skip unchanged verses using index_manifest.json content hashes (use --full to force re-upsert).",
        ),
    ] = True,
) -> None:
    """Step 24: Index verse profile & BM25 sparse vectors into Qdrant Cloud (incremental by default)."""
    from qdrant_client import QdrantClient

    only_uids: set[str] | None = None
    if sample_name:
        only_uids = set(json.loads((run / "samples" / f"{sample_name}.json").read_text(encoding="utf-8")))
    client = QdrantClient(
        url=url or os.environ["QDRANT_URL"],
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=60,
    )
    verses = _load_verses(run)
    manifest_path = run / "index_manifest.json"
    n = index_verses_to_qdrant(
        client=client,
        collection_name=collection,
        bank=_load_bank(run),
        verses=verses,
        posteriors_by_uid=_load_posteriors_by_uid(run),
        manifest_path=manifest_path,
        incremental=incremental,
        only_uids=only_uids,
    )
    total_considered = len(only_uids) if only_uids is not None else len(verses)
    skipped = max(0, total_considered - n)
    console.print(
        f"[green]Indexed {n} verses[/green] (skipped {skipped} unchanged) into Qdrant collection `{collection}`."
    )


@app.command()
def cost(
    run: Annotated[Path, typer.Option("--run")],
) -> None:
    """Step 25: Print spend report from the Gemini cost ledger."""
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


@app.command()
def batches(
    cancel_active: Annotated[
        bool,
        typer.Option("--cancel-active", help="Cancel all currently PENDING/RUNNING Gemini Batch jobs."),
    ] = False,
    limit: Annotated[int, typer.Option("--limit")] = 20,
) -> None:
    """Inspect recent server-side Gemini Batch jobs (and optionally cancel stuck active jobs)."""
    client = make_genai_client()
    shown = 0
    for job in client.batches.list():
        state_str = str(getattr(job, "state", ""))
        name = getattr(job, "name", "")
        disp = getattr(job, "display_name", "")
        created = getattr(job, "create_time", "")
        console.print(f"{name} | {state_str} | display={disp} | created={created}")
        if cancel_active and any(s in state_str for s in ("PENDING", "RUNNING", "QUEUED")):
            try:
                client.batches.cancel(name=name)
                console.print(f"  [red]CANCELLED[/red] {name}")
            except Exception as exc:  # noqa: BLE001
                console.print(f"  [yellow]CANCEL ERROR[/yellow] {name}: {exc}")
        shown += 1
        if shown >= limit:
            break
    console.print(f"Listed {shown} recent Gemini Batch job(s).")


if __name__ == "__main__":
    app()

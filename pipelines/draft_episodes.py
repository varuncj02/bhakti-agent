"""Step 02b: Draft ~140 episode titles with Gemini 3 Flash and apply approved titles from CSV."""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from profile_embed.llm_gemini import generate_structured_sync
from profile_embed.models import VerseRecord


class _EpisodeTitleDraft(BaseModel):
    title: str = Field(description="Concise 3-7 word factual title for this scripture episode.")


def draft_episode_titles_csv(
    corpus_jsonl: Path,
    review_csv: Path,
    model: str = "gemini-3-flash-preview",
) -> int:
    """Draft one title per unique episode_id and write a CSV sheet for human approval."""
    by_ep: dict[str, list[VerseRecord]] = defaultdict(list)
    for line in corpus_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            v = VerseRecord.model_validate_json(line)
            by_ep[v.episode_id].append(v)

    review_csv.parent.mkdir(parents=True, exist_ok=True)
    with review_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["episode_id", "scripture", "verse_count", "draft_title", "approved_title", "approved"],
        )
        writer.writeheader()
        for ep_id, verses in sorted(by_ep.items()):
            sample = verses[:3] + verses[-2:] if len(verses) > 5 else verses
            snippet = "\n".join(
                f"- ({v.sarga}.{v.verse_num}) {v.primary_translation or v.raw_iast}" for v in sample
            )
            draft = generate_structured_sync(
                model=model,
                system_instruction="Write a neutral, factual 3-7 word episode title from these verses.",
                user_prompt=f"Scripture: {verses[0].scripture} | Episode: {ep_id}\n{snippet}",
                response_schema=_EpisodeTitleDraft,
                thinking_level="LOW",
                stage="draft_episode_titles",
            )
            writer.writerow(
                {
                    "episode_id": ep_id,
                    "scripture": verses[0].scripture,
                    "verse_count": len(verses),
                    "draft_title": draft.title,
                    "approved_title": draft.title,
                    "approved": "no",
                }
            )
    return len(by_ep)


def apply_approved_episode_titles(corpus_jsonl: Path, review_csv: Path, output_jsonl: Path) -> int:
    """Apply rows marked `approved=yes` in `review_csv` onto canonical VerseRecords."""
    approved: dict[str, str] = {}
    with review_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("approved", "").strip().lower() in ("yes", "true", "1", "y"):
                title = (row.get("approved_title") or row.get("draft_title") or "").strip()
                if title:
                    approved[row["episode_id"]] = title

    updated = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with corpus_jsonl.open("r", encoding="utf-8") as inp, output_jsonl.open("w", encoding="utf-8") as out:
        for line in inp:
            if not line.strip():
                continue
            v = VerseRecord.model_validate_json(line)
            if v.episode_id in approved:
                v.episode_title = approved[v.episode_id]
                v.episode_title_approved = True
                updated += 1
            out.write(v.model_dump_json() + "\n")
    return updated


if __name__ == "__main__":
    data_dir = Path(os.getenv("BHAKTI_DATA_DIR", "/mnt/data"))
    mode = os.getenv("EPISODE_MODE", "draft")
    if mode == "apply":
        n = apply_approved_episode_titles(
            data_dir / "03_enriched_jsonl" / "phase1a.jsonl",
            data_dir / "episode_titles_review.csv",
            data_dir / "03_enriched_jsonl" / "phase1a_titled.jsonl",
        )
        print(f"Applied approved titles to {n} verses.")
    else:
        n = draft_episode_titles_csv(
            data_dir / "03_enriched_jsonl" / "phase1a.jsonl",
            data_dir / "episode_titles_review.csv",
        )
        print(f"Drafted {n} episode titles -> {data_dir / 'episode_titles_review.csv'}")

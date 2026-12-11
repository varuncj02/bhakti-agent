"""Step 05: Sanskrit sandhi splitting and lemmatization with ByT5-Sanskrit (Cloud Run L4 GPU Job).

- Runs ONLY on Sanskrit (`language == "sa"`). Awadhi texts (Hanuman Chalisa, `language == "awa"`)
  skip the Sanskrit sandhi splitter completely.
- Enriches deterministic fields ONLY (`lemmas`). Never generates LLM themes or entities.
"""

from __future__ import annotations

import os
from pathlib import Path

from profile_embed.models import VerseRecord


def enrich_corpus_with_byt5(
    input_jsonl: Path,
    output_jsonl: Path,
    model_name: str = "chronbmm/sanskrit5-multitask",
    batch_size: int = 32,
) -> int:
    """Run ByT5-Sanskrit lemmatization on Sanskrit verses; pass Awadhi verses through unchanged."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()

    verses = [
        VerseRecord.model_validate_json(line)
        for line in input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    sa_indices = [i for i, v in enumerate(verses) if v.language == "sa" and not v.lemmas]
    with torch.no_grad():
        for start in range(0, len(sa_indices), batch_size):
            batch_idxs = sa_indices[start : start + batch_size]
            prompts = [f"L {verses[i].raw_iast}" for i in batch_idxs]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
            gen = model.generate(**enc, max_new_tokens=256)
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for idx, lemmas in zip(batch_idxs, decoded, strict=True):
                verses[idx].lemmas = lemmas.strip()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for v in verses:
            f.write(v.model_dump_json() + "\n")
    return len(sa_indices)


if __name__ == "__main__":
    data_dir = Path(os.getenv("BHAKTI_DATA_DIR", "/mnt/data"))
    inp = data_dir / "02_parsed_jsonl" / "phase1a.jsonl"
    out = data_dir / "03_enriched_jsonl" / "phase1a.jsonl"
    count = enrich_corpus_with_byt5(inp, out)
    print(f"Enriched {count} Sanskrit verses with ByT5-Sanskrit -> {out}")

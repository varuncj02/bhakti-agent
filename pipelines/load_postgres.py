"""Step 06: Load canonical enriched verses into Cloud Postgres (Neon Serverless or Cloud SQL)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from profile_embed.models import VerseRecord

DDL = """
CREATE TABLE IF NOT EXISTS verses (
    uid TEXT PRIMARY KEY,
    alt_uids JSONB NOT NULL DEFAULT '[]'::jsonb,
    scripture TEXT NOT NULL,
    kanda TEXT NOT NULL DEFAULT '',
    sarga TEXT NOT NULL DEFAULT '',
    verse_num TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL,
    raw_devanagari TEXT NOT NULL DEFAULT '',
    raw_iast TEXT NOT NULL DEFAULT '',
    raw_slp1 TEXT NOT NULL DEFAULT '',
    segments JSONB NOT NULL DEFAULT '[]'::jsonb,
    lemmas TEXT NOT NULL DEFAULT '',
    translations JSONB NOT NULL DEFAULT '[]'::jsonb,
    episode_id TEXT NOT NULL DEFAULT '',
    episode_title TEXT NOT NULL DEFAULT '',
    canon_layer TEXT NOT NULL DEFAULT '',
    sampradaya TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_verses_scripture ON verses (scripture);
CREATE INDEX IF NOT EXISTS idx_verses_sampradaya ON verses (sampradaya);
"""


UPSERT_SQL = """
INSERT INTO verses (
    uid, alt_uids, scripture, kanda, sarga, verse_num, language,
    raw_devanagari, raw_iast, raw_slp1, segments, lemmas,
    translations, episode_id, episode_title, canon_layer, sampradaya
) VALUES (
    %s, %s::jsonb, %s, %s, %s, %s, %s,
    %s, %s, %s, %s::jsonb, %s,
    %s::jsonb, %s, %s, %s, %s
)
ON CONFLICT (uid) DO UPDATE SET
    alt_uids = EXCLUDED.alt_uids,
    scripture = EXCLUDED.scripture,
    kanda = EXCLUDED.kanda,
    sarga = EXCLUDED.sarga,
    verse_num = EXCLUDED.verse_num,
    raw_devanagari = EXCLUDED.raw_devanagari,
    raw_iast = EXCLUDED.raw_iast,
    raw_slp1 = EXCLUDED.raw_slp1,
    segments = EXCLUDED.segments,
    lemmas = EXCLUDED.lemmas,
    translations = EXCLUDED.translations,
    episode_id = EXCLUDED.episode_id,
    episode_title = EXCLUDED.episode_title,
    canon_layer = EXCLUDED.canon_layer,
    sampradaya = EXCLUDED.sampradaya
"""


def _read_verse_tuples(jsonl_paths: list[Path]) -> tuple[list[tuple], list[str]]:
    """Parse JSONL files into DB row tuples and the ordered list of canonical UIDs."""
    rows: list[tuple] = []
    uids: list[str] = []
    for path in jsonl_paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                v = VerseRecord.model_validate_json(line)
                uids.append(v.uid)
                rows.append(
                    (
                        v.uid,
                        json.dumps(v.alt_uids),
                        v.scripture,
                        v.kanda,
                        str(v.sarga),
                        str(v.verse_num),
                        v.language,
                        v.raw_devanagari,
                        v.raw_iast,
                        v.raw_slp1,
                        json.dumps(v.segments),
                        v.lemmas,
                        json.dumps([t.model_dump() for t in v.translations]),
                        v.episode_id,
                        v.episode_title,
                        v.canon_layer,
                        v.sampradaya,
                    )
                )
    return rows, uids


def load_verses_to_postgres(
    jsonl_paths: list[Path],
    database_url: str | None = None,
    *,
    reconcile_stale: bool = True,
    batch_size: int = 500,
) -> int:
    """Batch-upsert canonical verse JSONL files into Postgres and optionally prune stale rows."""
    import psycopg

    db_url = database_url or os.environ["DATABASE_URL"]
    rows, uids = _read_verse_tuples(jsonl_paths)
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
            for start in range(0, len(rows), batch_size):
                cur.executemany(UPSERT_SQL, rows[start : start + batch_size])
            deleted = 0
            if reconcile_stale and uids:
                cur.execute("DELETE FROM verses WHERE NOT (uid = ANY(%s))", (uids,))
                deleted = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
        conn.commit()
    if deleted:
        print(f"Reconciled Postgres: pruned {deleted} stale verse rows.")
    return len(rows)


if __name__ == "__main__":
    data_dir = Path(os.getenv("BHAKTI_DATA_DIR", "/mnt/data"))
    paths = sorted((data_dir / "03_enriched_jsonl").glob("*.jsonl"))
    n = load_verses_to_postgres(paths)
    print(f"Loaded {n} canonical verses into Postgres.")

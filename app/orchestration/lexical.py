"""Bounded lexical recovery on the existing legacy PostgreSQL index."""

import hashlib

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.config import Settings, get_settings
from app.rag.injection import detect_injection


def search_lexical(question: str, settings: Settings | None = None) -> list[dict]:
    settings = settings or get_settings()
    with settings.pdf_path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()

    query = sql.SQL("""
        WITH scoped AS MATERIALIZED (
            SELECT node_id, text, metadata_, text_search_tsv
            FROM {}
            WHERE metadata_->>'pdf_sha256' = %s
              AND metadata_->>'page' ~ '^[1-9][0-9]{{0,8}}$'
        ), terms AS (
            SELECT quote_literal(word)::tsquery AS term
            FROM unnest(tsvector_to_array(to_tsvector(%s::regconfig, %s))) AS word
        ), frequencies AS (
            SELECT term, count(*) AS hits
            FROM terms JOIN scoped ON text_search_tsv @@ term
            GROUP BY term
        ), ranked AS (
            SELECT node_id, sum(ln(1 + (SELECT count(*) FROM scoped)::float / hits)) AS score
            FROM scoped JOIN frequencies ON text_search_tsv @@ term
            GROUP BY node_id
        )
        SELECT scoped.node_id AS element_id, left(text, 1500) AS text,
               (metadata_->>'page')::integer AS page,
               metadata_->>'content_type' AS content_type,
               metadata_->>'image_id' AS image_id
        FROM scoped JOIN ranked USING (node_id)
        ORDER BY score DESC, scoped.node_id
        LIMIT 6
    """).format(sql.Identifier("public", f"data_{settings.pgvector_text_table}"))
    with psycopg.connect(settings.database_url, connect_timeout=3, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '2500ms'")
        rows = conn.execute(
            query, (fingerprint, settings.pgvector_text_search_config, question)
        ).fetchall()
    return [
        {"document_id": fingerprint, **row} for row in rows if not detect_injection(row["text"])
    ][:3]

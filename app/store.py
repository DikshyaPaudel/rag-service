"""Save and search chunks in PostgreSQL + pgvector, separated by collection."""
import hashlib
import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from . import llm, loaders

DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:dev@localhost:5433/postgres")


def connect():
    return psycopg.connect(DB_URL, row_factory=dict_row)


def setup():
    with connect() as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(
            "CREATE TABLE IF NOT EXISTS kb_chunks ("
            "id bigserial PRIMARY KEY, collection text NOT NULL, source text NOT NULL, "
            "file_hash text NOT NULL, section text, page int, content text NOT NULL, "
            "embedding vector(768) NOT NULL)"
        )


def add_file(path, collection, source=None):
    """Add or replace a file. Returns the number of new chunks (0 if unchanged)."""
    path = Path(path)
    source = source or path.name
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with connect() as db:
        same = db.execute(
            "SELECT 1 FROM kb_chunks WHERE collection=%s AND source=%s AND file_hash=%s",
            (collection, source, file_hash),
        ).fetchone()
    if same:
        return 0
    chunks = loaders.load(path)
    if not chunks:
        raise ValueError("No text found. Scanned files are not supported yet.")
    vectors = llm.embed([c["content"] for c in chunks], "RETRIEVAL_DOCUMENT")
    with connect() as db:  # one transaction: old version is replaced all at once
        db.execute("DELETE FROM kb_chunks WHERE collection=%s AND source=%s",
                   (collection, source))
        for c, vector in zip(chunks, vectors):
            db.execute(
                "INSERT INTO kb_chunks (collection, source, file_hash, section, page, "
                "content, embedding) VALUES (%s,%s,%s,%s,%s,%s,%s::vector)",
                (collection, source, file_hash, c["section"], c["page"], c["content"], vector),
            )
    return len(chunks)


def search(question, collection, top_k=3):
    vector = llm.embed([question], "RETRIEVAL_QUERY")[0]
    with connect() as db:
        return db.execute(
            "SELECT source, section, page, content, "
            "1 - (embedding <=> %s::vector) AS score FROM kb_chunks "
            "WHERE collection=%s ORDER BY embedding <=> %s::vector LIMIT %s",
            (vector, collection, vector, top_k),
        ).fetchall()

"""Where chunks and vectors live.

FileStore     An index file built into the Docker image. Exact search in memory, nothing
              else to run. Right for a small, read-only set of documents.
PgVectorStore PostgreSQL with pgvector. Right when documents change or grow.

Both give the same results; tests/test_store.py checks that.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from app.chunking import Chunk
from app.models import Embedder


class Store(Protocol):
    def sync(self, chunks: Sequence[Chunk], embedder: Embedder) -> dict[str, int]: ...
    def load(self) -> list[Chunk]: ...
    def search(self, vector: np.ndarray, limit: int) -> list[tuple[str, float]]: ...


class FileStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.ids: list[str] = []
        self.vectors = np.empty((0, 0), dtype=np.float32)

    def sync(self, chunks: Sequence[Chunk], embedder: Embedder) -> dict[str, int]:
        vectors = embedder.embed_documents([c.search_text for c in chunks])
        self.directory.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(c), ensure_ascii=False) for c in chunks]
        (self.directory / "chunks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        np.save(self.directory / "vectors.npy", vectors)
        return {"embedded": len(chunks), "unchanged": 0, "deleted": 0}

    def load(self) -> list[Chunk]:
        path = self.directory / "chunks.jsonl"
        if not path.exists():
            raise RuntimeError("The index is missing. Run: python -m app.ingest")
        chunks = [Chunk(**json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines()]
        self.ids = [c.id for c in chunks]
        self.vectors = np.load(self.directory / "vectors.npy")
        return chunks

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[str, float]]:
        scores = self.vectors @ vector  # vectors have length 1, so this is cosine similarity
        best = np.argsort(-scores, kind="stable")[:limit]
        return [(self.ids[i], float(scores[i])) for i in best]


class PgVectorStore:
    COLUMNS = ("id", "doc_id", "title", "heading", "text", "doc_type", "updated")

    def __init__(self, url: str, dimensions: int = 384):
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""CREATE TABLE IF NOT EXISTS chunks (
                    id text PRIMARY KEY, doc_id text NOT NULL, title text NOT NULL,
                    heading text NOT NULL, text text NOT NULL, doc_type text NOT NULL,
                    updated text NOT NULL, content_hash text NOT NULL,
                    embedding vector({int(dimensions)}) NOT NULL)"""
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks "
                "USING hnsw (embedding vector_cosine_ops)"
            )
        self.pool = ConnectionPool(
            url, min_size=1, max_size=4, configure=register_vector, open=True, timeout=10
        )

    def sync(self, chunks: Sequence[Chunk], embedder: Embedder) -> dict[str, int]:
        """Embed new or changed chunks, or all if the model changed. Delete removed ones."""
        # The model name is part of the hash: vectors from two models cannot be compared.
        hashes = {
            c.id: hashlib.sha256(repr((embedder.name, asdict(c))).encode()).hexdigest()
            for c in chunks
        }
        with self.pool.connection() as conn:
            stored = dict(conn.execute("SELECT id, content_hash FROM chunks").fetchall())
            changed = [c for c in chunks if stored.get(c.id) != hashes[c.id]]
            removed = [i for i in stored if i not in hashes]
            if changed:
                vectors = embedder.embed_documents([c.search_text for c in changed])
                with conn.cursor() as cur:
                    cur.executemany(
                        """INSERT INTO chunks (id, doc_id, title, heading, text, doc_type,
                               updated, content_hash, embedding)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (id) DO UPDATE SET doc_id = EXCLUDED.doc_id,
                               title = EXCLUDED.title, heading = EXCLUDED.heading,
                               text = EXCLUDED.text, doc_type = EXCLUDED.doc_type,
                               updated = EXCLUDED.updated,
                               content_hash = EXCLUDED.content_hash,
                               embedding = EXCLUDED.embedding""",
                        [
                            (*(getattr(c, name) for name in self.COLUMNS), hashes[c.id], vector)
                            for c, vector in zip(changed, vectors, strict=True)
                        ],
                    )
            if removed:
                conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (removed,))
        return {
            "embedded": len(changed),
            "unchanged": len(chunks) - len(changed),
            "deleted": len(removed),
        }

    def load(self) -> list[Chunk]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(self.COLUMNS)} FROM chunks ORDER BY id"
            ).fetchall()
        if not rows:
            raise RuntimeError("The database has no chunks. Run: python -m app.ingest")
        return [Chunk(*row) for row in rows]

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[str, float]]:
        with self.pool.connection() as conn:
            # HNSW returns at most ef_search rows, so it must not be below the limit.
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(limit, 40)),))
            rows = conn.execute(
                "SELECT id, 1 - (embedding <=> %s) FROM chunks ORDER BY embedding <=> %s LIMIT %s",
                (vector, vector, limit),
            ).fetchall()
        return [(row[0], float(row[1])) for row in rows]


def open_store(database_url: str, index_dir: Path, dimensions: int) -> Store:
    return PgVectorStore(database_url, dimensions) if database_url else FileStore(index_dir)

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

from bhrag.config import AppSettings
from bhrag.models import ChunkRecord, RetrievedChunk, StoredPage

try:
    from pysqlcipher3 import dbapi2 as sqlcipher
except ImportError:  # pragma: no cover - depends on local machine setup
    sqlcipher = None


def _isoformat(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _escape_sqlite_pragma(value: str) -> str:
    return value.replace("'", "''")


class StorageError(RuntimeError):
    pass


class EncryptedSQLiteStore:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.sqlcipher_enabled = sqlcipher is not None

    @contextmanager
    def connection(self, passphrase: str | None) -> Iterator[sqlite3.Connection]:
        module = sqlcipher if self.sqlcipher_enabled else sqlite3
        if passphrase is None:
            raise StorageError("Passphrase is required.")
        if not self.sqlcipher_enabled and not self.settings.allow_plain_sqlite:
            raise StorageError(
                "SQLCipher is not available. Install pysqlcipher3 or set BHRAG_ALLOW_PLAIN_SQLITE=1 for local development."
            )

        conn = module.connect(str(self.settings.db_path))
        conn.row_factory = sqlite3.Row
        if self.sqlcipher_enabled:
            escaped = _escape_sqlite_pragma(passphrase)
            conn.execute(f"PRAGMA key = '{escaped}'")
            conn.execute("PRAGMA cipher_compatibility = 4")
        self._init_schema(conn)

        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pages (
              id TEXT PRIMARY KEY,
              url TEXT NOT NULL,
              title TEXT NOT NULL,
              content TEXT NOT NULL,
              timestamp TEXT NOT NULL,
              retrieved_at TEXT NOT NULL,
              domain TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              page_embedding_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
              id TEXT PRIMARY KEY,
              page_id TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
              chunk_index INTEGER NOT NULL,
              text TEXT NOT NULL,
              token_count INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pages_timestamp ON pages(timestamp);
            CREATE INDEX IF NOT EXISTS idx_pages_domain ON pages(domain);
            CREATE INDEX IF NOT EXISTS idx_pages_url_hash ON pages(url, content_hash);
            CREATE INDEX IF NOT EXISTS idx_chunks_page_id ON chunks(page_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
              chunk_id UNINDEXED,
              text,
              title,
              url,
              domain
            );
            """
        )

    def find_page_by_url_hash(self, passphrase: str, *, url: str, content_hash: str) -> str | None:
        with self.connection(passphrase) as conn:
            row = conn.execute(
                """
                SELECT id
                FROM pages
                WHERE url = ? AND content_hash = ?
                ORDER BY retrieved_at DESC
                LIMIT 1
                """,
                (url, content_hash),
            ).fetchone()
        return str(row["id"]) if row else None

    def validate_passphrase(self, passphrase: str) -> None:
        with self.connection(passphrase) as conn:
            conn.execute("SELECT count(*) FROM sqlite_master").fetchone()

    def store_page(
        self,
        passphrase: str,
        *,
        url: str,
        title: str,
        content: str,
        timestamp: datetime,
        content_hash: str,
        page_embedding: list[float],
        chunks: list[ChunkRecord],
    ) -> str:
        page_id = chunks[0].page_id if chunks else str(uuid.uuid4())
        retrieved_at = datetime.now(UTC)
        domain = urlparse(url).netloc
        with self.connection(passphrase) as conn:
            conn.execute(
                """
                INSERT INTO pages (id, url, title, content, timestamp, retrieved_at, domain, content_hash, page_embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    page_id,
                    url,
                    title,
                    content,
                    _isoformat(timestamp),
                    _isoformat(retrieved_at),
                    domain,
                    content_hash,
                    json.dumps(page_embedding),
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (id, page_id, chunk_index, text, token_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(chunk.id, chunk.page_id, index, chunk.text, chunk.token_count) for index, chunk in enumerate(chunks)],
            )
            conn.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, text, title, url, domain)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(chunk.id, chunk.text, title, url, domain) for chunk in chunks],
            )
        return page_id

    def bm25_search(self, passphrase: str, query: str, limit: int) -> list[tuple[str, float]]:
        terms = re.findall(r"[A-Za-z0-9]{2,}", query.lower())
        if not terms:
            return []

        match_query = " ".join(terms)
        with self.connection(passphrase) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, bm25(chunks_fts) AS score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
        return [(row["chunk_id"], float(-row["score"])) for row in rows]

    def fetch_chunks(self, passphrase: str, chunk_ids: list[str]) -> list[RetrievedChunk]:
        if not chunk_ids:
            return []

        placeholders = ",".join("?" for _ in chunk_ids)
        with self.connection(passphrase) as conn:
            rows = conn.execute(
                f"""
                SELECT c.id,
                       c.page_id,
                       c.text,
                       p.url,
                       p.title,
                       p.retrieved_at
                FROM chunks c
                JOIN pages p ON p.id = c.page_id
                WHERE c.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()

        rows_by_id = {row["id"]: row for row in rows}
        ordered: list[RetrievedChunk] = []
        for chunk_id in chunk_ids:
            row = rows_by_id.get(chunk_id)
            if row is None:
                continue
            text = row["text"]
            ordered.append(
                RetrievedChunk(
                    id=row["id"],
                    page_id=row["page_id"],
                    url=row["url"],
                    title=row["title"],
                    text=text,
                    snippet=text[:280],
                    retrieved_at=_parse_datetime(row["retrieved_at"]),
                )
            )
        return ordered

    def load_pages_for_timeline(self, passphrase: str, weeks: int) -> list[StoredPage]:
        cutoff = datetime.now(UTC) - timedelta(weeks=weeks)
        with self.connection(passphrase) as conn:
            rows = conn.execute(
                """
                SELECT id, url, title, content, timestamp, retrieved_at, page_embedding_json
                FROM pages
                WHERE retrieved_at >= ?
                ORDER BY retrieved_at DESC
                """,
                (_isoformat(cutoff),),
            ).fetchall()

        return [
            StoredPage(
                id=row["id"],
                url=row["url"],
                title=row["title"],
                content=row["content"],
                timestamp=_parse_datetime(row["timestamp"]),
                retrieved_at=_parse_datetime(row["retrieved_at"]),
                embedding=json.loads(row["page_embedding_json"]),
            )
            for row in rows
        ]

    def stats(self, passphrase: str | None) -> dict[str, object]:
        if passphrase is None and not self.settings.db_path.exists():
            return {"pages": 0, "chunks": 0, "top_domains": []}

        with self.connection(passphrase or "") as conn:
            pages = int(conn.execute("SELECT count(*) FROM pages").fetchone()[0])
            chunks = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
            top_domains = conn.execute(
                """
                SELECT domain, count(*) AS total
                FROM pages
                GROUP BY domain
                ORDER BY total DESC, domain ASC
                LIMIT 5
                """
            ).fetchall()
        return {
            "pages": pages,
            "chunks": chunks,
            "top_domains": [{"domain": row["domain"], "count": int(row["total"])} for row in top_domains],
        }

    def wipe(self, passphrase: str) -> None:
        with self.connection(passphrase) as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM pages")

    def db_exists(self) -> bool:
        return Path(self.settings.db_path).exists()

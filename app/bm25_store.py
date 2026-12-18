"""
SQLite FTS5 BM25 Lexical Search Store for AST Code Chunks.

Uses identifier-expanded fields (splitting camelCase, PascalCase, snake_case) and
column-weighted FTS5 bm25() so exact symbol names and signatures rank cleanly above
incidental mentions in code bodies.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from app.ast_engine import expand_identifiers_for_bm25, split_identifier

STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "how", "does",
    "what", "where", "when", "why", "are", "was", "were", "can", "could", "would",
    "should", "about", "explain", "show", "tell", "me", "in", "on", "of", "to",
    "is", "it", "be", "as", "by", "at", "an", "or", "do", "work", "works", "used",
    "use", "using", "langgraph", "codebase", "code", "repo", "repository",
})


def _extract_bm25_terms(query: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", query)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if len(low) >= 2 and low not in seen:
            seen.add(low)
            terms.append(low)
        for sub in split_identifier(tok):
            if len(sub) >= 2 and sub not in seen:
                seen.add(sub)
                terms.append(sub)

    meaningful = [t for t in terms if t not in STOP_WORDS]
    return meaningful if meaningful else terms


class BM25Store:
    def __init__(self, db_path: Path):
        self.db_path = db_path

    def build(self, chunks: list[dict]) -> int:
        """Build a fresh SQLite FTS5 BM25 index for all AST chunks."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()

        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE chunk_meta (
                    chunk_id TEXT PRIMARY KEY,
                    name TEXT,
                    kind TEXT,
                    file TEXT,
                    start_line INT,
                    end_line INT,
                    kv_page_id INT,
                    priority_boost REAL,
                    community_label TEXT,
                    degree INT,
                    is_test INT,
                    signature TEXT
                )
                """
            )
            cur.execute(
                """
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    name_expanded,
                    signature_expanded,
                    docstring,
                    nlp_text,
                    code_text,
                    tokenize='porter unicode61'
                )
                """
            )
            for c in chunks:
                cur.execute(
                    "INSERT OR REPLACE INTO chunk_meta VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        c["chunk_id"], c["name"], c["kind"], c["file"],
                        c["start_line"], c["end_line"], c["kv_page_id"],
                        c["priority_boost"], c["community_label"], c["degree"],
                        1 if c.get("is_test") else 0, c["signature"],
                    ),
                )
                cur.execute(
                    "INSERT INTO chunks_fts VALUES (?,?,?,?,?,?)",
                    (
                        c["chunk_id"],
                        expand_identifiers_for_bm25(c["name"]),
                        expand_identifiers_for_bm25(c["signature"]),
                        c.get("docstring", ""),
                        expand_identifiers_for_bm25(c.get("nlp_text", "")),
                        c.get("code_text", ""),
                    ),
                )
            conn.commit()
            return len(chunks)
        finally:
            conn.close()

    def search(self, query: str, top_k: int = 12, include_tests: bool = False) -> list[dict]:
        """Execute weighted FTS5 BM25 search with priority-path boost."""
        if not self.db_path.exists():
            return []
        terms = _extract_bm25_terms(query)
        if not terms:
            return []

        fts_expr = " OR ".join(f'"{t}"' for t in terms[:24])
        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.cursor()
            test_clause = "" if include_tests else "AND m.is_test = 0"
            rows = cur.execute(
                f"""
                SELECT m.chunk_id,
                       m.degree,
                       m.priority_boost,
                       (-bm25(chunks_fts, 10.0, 6.0, 4.0, 3.0, 1.5)) * m.priority_boost AS boosted_bm25
                FROM chunks_fts
                JOIN chunk_meta m ON chunks_fts.chunk_id = m.chunk_id
                WHERE chunks_fts MATCH ? {test_clause}
                ORDER BY boosted_bm25 DESC
                LIMIT ?
                """,
                (fts_expr, top_k),
            ).fetchall()
            return [
                {
                    "chunk_id": r[0],
                    "degree": int(r[1]),
                    "priority_boost": float(r[2]),
                    "bm25_score": round(max(0.0, float(r[3])), 4),
                }
                for r in rows
            ]
        finally:
            conn.close()

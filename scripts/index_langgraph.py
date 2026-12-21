#!/usr/bin/env python3
"""
CLI utility to ephemerally clone and index LangGraph (or any GitHub URL) into
Qdrant Vector DB + SQLite FTS5 BM25 + AST Knowledge Graph.

The temporary cloned repository is deleted automatically right after indexing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.repository_manager import RepositoryManager
from app.vector_store import QdrantVectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ephemerally clone & build Hybrid AST + BM25 + Qdrant RAG index")
    parser.add_argument("--repo", default=settings.default_repo_url, help="GitHub URL or local repository path")
    parser.add_argument("--name", default="", help="Optional repository slug override")
    parser.add_argument("--priority-paths", default="", help="Comma-separated directory prefixes to boost")
    parser.add_argument("--exclude-dirs", default=",".join(settings.default_exclude_dirs), help="Comma-separated dirs to skip")
    parser.add_argument(
        "--embedding-provider",
        choices=["tfidf", "sentence-transformers", "openai", "ollama"],
        default=settings.embedding_provider,
    )
    parser.add_argument("--embedding-dim", type=int, default=settings.embedding_dim)
    parser.add_argument("--include-tests", action="store_true", help="Also index test files (slower; off by default)")
    args = parser.parse_args()

    priority = [p.strip() for p in args.priority_paths.split(",") if p.strip()] or None
    excludes = [d.strip() for d in args.exclude_dirs.split(",") if d.strip()]

    vstore = QdrantVectorStore(
        local_path=settings.qdrant_local_path,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )
    try:
        mgr = RepositoryManager(settings=settings, vector_store=vstore)
        summary = mgr.index_repository(
            repo_url=args.repo,
            repo_name=args.name or None,
            priority_paths=priority,
            exclude_dirs=excludes,
            embedding_provider=args.embedding_provider,
            embedding_dim=args.embedding_dim,
            include_tests=args.include_tests,
            progress_cb=lambda msg: print(f"  [index] {msg}", flush=True),
        )
        print(
            f"\nSUCCESS: Indexed '{summary.name}' ({summary.commit_sha or 'local'})\n"
            f"  Files scanned:   {summary.files_scanned}\n"
            f"  AST chunks:      {summary.chunk_count}\n"
            f"  Qdrant vectors:  {summary.vector_count} ({summary.qdrant_backend})\n"
            f"  AST graph edges: {summary.graph_edges} ({summary.communities} communities)\n"
            f"  KV pages:        {summary.kv_pages}\n"
            f"  Raw git clone:   Deleted (not retained on disk)\n"
        )
    finally:
        vstore.close()


if __name__ == "__main__":
    main()

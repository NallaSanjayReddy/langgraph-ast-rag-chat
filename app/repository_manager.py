"""
Ephemeral Git Repository Manager & AST RAG Indexer.

Key guarantees:
  1. Accepts any Git URL (including directly inside a chat message) or local path.
  2. Shallow-clones remote Git repositories into an ephemeral temporary directory,
     builds the AST + Knowledge Graph + BM25 FTS5 + Qdrant Dual-Vector RAG index,
     and unconditionally deletes the temporary clone in `finally:`.
  3. Never retains cloned git repositories on disk or inside LLM prompt context.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.ast_engine import build_full_rag_index, write_index_artifacts
from app.bm25_store import BM25Store
from app.config import Settings
from app.schemas import GodNode, IndexingJobStatus, RepoSummary
from app.vector_store import QdrantVectorStore

GIT_URL_RE = re.compile(
    r"(https?://(?:github\.com|gitlab\.com|bitbucket\.org)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[^\s)\"'>]*)?|https?://[^\s)\"'>]+\.git|git@[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?)",
    re.IGNORECASE,
)


def _handle_remove_readonly(func, path, exc_info):
    """Ensure Windows read-only `.git/objects/*` files are always cleaned up cleanly."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def normalize_git_url(raw_url: str) -> tuple[str, str]:
    """Normalize a GitHub/GitLab/Bitbucket URL (stripping /tree/..., /blob/..., trailing punctuation) and derive a clean slug."""
    cleaned = raw_url.strip().rstrip(".,;:!?)\"'`>")
    if cleaned.startswith("git@"):
        repo_part = cleaned.split(":")[-1].removesuffix(".git").strip("/")
        slug = repo_part.split("/")[-1].lower()
        slug = re.sub(r"[^a-z0-9_-]+", "-", slug).strip("-") or "repo"
        return cleaned, slug

    m = re.match(
        r"^(https?://(?:github\.com|gitlab\.com|bitbucket\.org)/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?))(?:\.git)?(?:/.*)?$",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        base_url = m.group(1).removesuffix(".git")
        repo_name = m.group(3).removesuffix(".git").lower()
        slug = re.sub(r"[^a-z0-9_-]+", "-", repo_name).strip("-") or "repo"
        return base_url, slug

    slug = cleaned.rstrip("/").split("/")[-1].removesuffix(".git").lower()
    slug = re.sub(r"[^a-z0-9_-]+", "-", slug).strip("-") or "repo"
    return cleaned, slug


def extract_git_url_and_question(message: str) -> tuple[str | None, str | None, str]:
    """
    Detect a Git repository URL embedded anywhere in a chat message.
    Returns (normalized_clone_url, repo_slug, cleaned_question_without_url).
    """
    m = GIT_URL_RE.search(message)
    if not m:
        return None, None, message.strip()

    raw_match = m.group(1)
    clone_url, slug = normalize_git_url(raw_match)

    # Remove the URL and any leftover filler connector words right next to it
    remainder = (message[: m.start()] + " " + message[m.end() :]).strip()
    remainder = re.sub(r"\s{2,}", " ", remainder)
    remainder = re.sub(
        r"^(?:clone|index|load|use|repo|repository|codebase|from|for|on|in|check|analyze)\s*[:,-]?\s*$",
        "",
        remainder,
        flags=re.IGNORECASE,
    ).strip()
    remainder = remainder.strip(" ,;:-")
    return clone_url, slug, remainder


def _infer_priority_paths(repo_path: Path, explicit: list[str] | None) -> list[str]:
    if explicit:
        return explicit
    # Auto-detect common monorepo / Python package layouts (e.g., LangGraph libs/*)
    detected: list[str] = []
    for candidate in (
        "libs/langgraph/langgraph",
        "libs/checkpoint/langgraph",
        "libs/prebuilt/langgraph",
        "src",
    ):
        if (repo_path / candidate).is_dir():
            detected.append(candidate)
    return detected


class RepositoryManager:
    def __init__(self, settings: Settings, vector_store: QdrantVectorStore):
        self.settings = settings
        self.vector_store = vector_store
        self._jobs: dict[str, IndexingJobStatus] = {}
        self._jobs_lock = threading.RLock()
        self._index_lock = threading.RLock()
        self._on_repo_indexed: list[Callable[[str], None]] = []

    def add_index_listener(self, fn: Callable[[str], None]) -> None:
        self._on_repo_indexed.append(fn)

    def repo_index_dir(self, repo_name: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", repo_name.strip().lower()).strip("-") or "repo"
        return self.settings.indexes_dir / safe

    def is_indexed(self, repo_name: str) -> bool:
        idx = self.repo_index_dir(repo_name)
        return (idx / "chunks.jsonl").exists() and (idx / "repo_meta.json").exists()

    def find_by_url(self, repo_url: str) -> RepoSummary | None:
        norm_target, slug = normalize_git_url(repo_url)
        for summary in self.list_repos():
            if summary.repo_url:
                norm_existing, _ = normalize_git_url(summary.repo_url)
                if norm_existing.lower() == norm_target.lower():
                    return summary
            if summary.name == slug:
                return summary
        return None

    def get_repo_summary(self, repo_name: str) -> RepoSummary | None:
        meta_path = self.repo_index_dir(repo_name) / "repo_meta.json"
        if not meta_path.exists():
            return None
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return RepoSummary(
            name=raw["name"],
            repo_url=raw.get("repo_url", ""),
            commit_sha=raw.get("commit_sha", ""),
            files_scanned=int(raw.get("files_scanned", 0)),
            chunk_count=int(raw.get("chunk_count", 0)),
            vector_count=int(raw.get("vector_count", 0)),
            graph_edges=int(raw.get("graph_edges", 0)),
            communities=int(raw.get("communities", 0)),
            kv_pages=int(raw.get("kv_pages", 0)),
            embedding_provider=raw.get("embedding_provider", "tfidf"),
            embedding_dim=int(raw.get("embedding_dim", 256)),
            qdrant_backend=self.vector_store.backend,
            indexed_at=raw.get("indexed_at", ""),
            god_nodes=[GodNode(**g) for g in raw.get("god_nodes", [])],
        )

    def list_repos(self) -> list[RepoSummary]:
        results: list[RepoSummary] = []
        if not self.settings.indexes_dir.exists():
            return results
        for sub in sorted(self.settings.indexes_dir.iterdir()):
            if sub.is_dir() and (sub / "repo_meta.json").exists():
                summary = self.get_repo_summary(sub.name)
                if summary:
                    results.append(summary)
        return results

    def delete_repo(self, repo_name: str) -> bool:
        idx = self.repo_index_dir(repo_name)
        existed = idx.exists()
        if existed:
            shutil.rmtree(idx, onerror=_handle_remove_readonly)
        # Also remove Qdrant collection if present
        from app.vector_store import _collection_name

        cname = _collection_name(repo_name)
        with self.vector_store._lock:
            if self.vector_store.client.collection_exists(cname):
                self.vector_store.client.delete_collection(cname)
                existed = True
        for fn in self._on_repo_indexed:
            fn(repo_name)
        return existed

    def index_repository(
        self,
        repo_url: str,
        repo_name: str | None = None,
        priority_paths: list[str] | None = None,
        exclude_dirs: list[str] | None = None,
        embedding_provider: str | None = None,
        embedding_dim: int | None = None,
        chunk_strategy: str = "hybrid",
        incremental: bool = True,
        progress_cb: Callable[[str], None] | None = None,
    ) -> RepoSummary:
        """
        Clone (ephemerally if remote) -> Parse AST & Knowledge Graph -> Upsert Qdrant Vector DB
        -> Build SQLite FTS5 BM25 -> Delete temporary git clone unconditionally.
        """
        def report(stage: str) -> None:
            if progress_cb:
                progress_cb(stage)

        is_remote = repo_url.startswith(("http://", "https://", "git@"))
        if is_remote:
            clone_url, inferred_slug = normalize_git_url(repo_url)
        else:
            local_p = Path(repo_url).resolve()
            if not local_p.exists():
                raise FileNotFoundError(f"Local repository path not found: {repo_url}")
            clone_url = str(local_p)
            inferred_slug = re.sub(r"[^a-z0-9_-]+", "-", local_p.name.lower()).strip("-") or "repo"

        slug = re.sub(r"[^a-z0-9_-]+", "-", (repo_name or inferred_slug).strip().lower()).strip("-") or "repo"
        idx_dir = self.repo_index_dir(slug)
        emb_provider = embedding_provider or self.settings.embedding_provider
        emb_dim = embedding_dim or self.settings.embedding_dim
        excl = set(exclude_dirs if exclude_dirs is not None else self.settings.default_exclude_dirs)

        prev_manifest = None
        manifest_path = idx_dir / "file_manifest.json"
        if incremental and manifest_path.exists():
            try:
                prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                prev_manifest = None

        temp_clone: Path | None = None
        with self._index_lock:
            try:
                if is_remote:
                    report(f"Cloning {clone_url} into ephemeral temp directory...")
                    temp_clone = Path(tempfile.mkdtemp(prefix="ast_rag_ephemeral_"))
                    proc = subprocess.run(
                        ["git", "clone", "--depth", "1", "--single-branch", clone_url, str(temp_clone)],
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    if proc.returncode != 0:
                        err_msg = (proc.stderr or proc.stdout or "git clone failed").strip()
                        raise RuntimeError(f"Failed to clone {clone_url}: {err_msg}")
                    scan_path = temp_clone
                else:
                    scan_path = Path(clone_url)

                commit_sha = ""
                try:
                    rev = subprocess.run(
                        ["git", "-C", str(scan_path), "rev-parse", "--short", "HEAD"],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if rev.returncode == 0:
                        commit_sha = rev.stdout.strip()
                except Exception:
                    pass

                resolved_priority = _infer_priority_paths(scan_path, priority_paths)

                report("Parsing AST symbols, call/type graph & computing dual NLP+Code embeddings...")
                bundle = build_full_rag_index(
                    repo_path=scan_path,
                    repo_name=slug,
                    page_size=512,
                    chunk_strategy=chunk_strategy,
                    embedding_provider=emb_provider,
                    embedding_dim=emb_dim,
                    embedding_model=self.settings.embedding_model,
                    priority_paths=resolved_priority,
                    exclude_dirs=excl,
                    prev_manifest=prev_manifest,
                )

                if not bundle["chunks"]:
                    raise RuntimeError(f"No supported source code files found in {clone_url}")

                report(f"Writing AST index & Knowledge Graph ({len(bundle['chunks'])} chunks)...")
                write_index_artifacts(bundle, idx_dir, repo_url=clone_url, commit_sha=commit_sha)

                report(f"Building SQLite FTS5 BM25 lexical index ({len(bundle['chunks'])} chunks)...")
                bm25 = BM25Store(idx_dir / "bm25.sqlite")
                bm25.build(bundle["chunks"])

                vbundle = bundle["vectors"]
                upserted = 0
                if vbundle.get("enabled"):
                    report(f"Storing {len(vbundle['records'])} dual vectors in Qdrant ({self.vector_store.backend})...")
                    upserted = self.vector_store.upsert_repository(slug, vbundle["records"], vbundle["dim"])

                indexed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                meta_path = idx_dir / "repo_meta.json"
                meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
                meta_raw["vector_count"] = upserted
                meta_raw["indexed_at"] = indexed_at
                meta_path.write_text(json.dumps(meta_raw, indent=2), encoding="utf-8")

            finally:
                # Guarantee zero raw git repository retention on disk
                if temp_clone is not None and temp_clone.exists():
                    report("Deleting temporary git clone from disk...")
                    shutil.rmtree(temp_clone, onerror=_handle_remove_readonly)

            for fn in self._on_repo_indexed:
                fn(slug)

            summary = self.get_repo_summary(slug)
            assert summary is not None
            report("AST RAG index ready.")
            return summary

    def start_background_index(
        self,
        repo_url: str,
        repo_name: str | None = None,
        priority_paths: list[str] | None = None,
        exclude_dirs: list[str] | None = None,
        embedding_provider: str | None = None,
        embedding_dim: int | None = None,
        chunk_strategy: str = "hybrid",
        incremental: bool = True,
    ) -> IndexingJobStatus:
        _, inferred = normalize_git_url(repo_url)
        slug = (repo_name or inferred).strip().lower()
        job_id = uuid.uuid4().hex[:12]
        job = IndexingJobStatus(
            job_id=job_id,
            repo_name=slug,
            repo_url=repo_url,
            status="queued",
            stage="Queued for ephemeral clone and AST RAG indexing...",
        )
        with self._jobs_lock:
            self._jobs[job_id] = job

        def _worker():
            def on_stage(stage: str):
                with self._jobs_lock:
                    self._jobs[job_id].status = "running"
                    self._jobs[job_id].stage = stage

            try:
                summary = self.index_repository(
                    repo_url=repo_url,
                    repo_name=repo_name,
                    priority_paths=priority_paths,
                    exclude_dirs=exclude_dirs,
                    embedding_provider=embedding_provider,
                    embedding_dim=embedding_dim,
                    chunk_strategy=chunk_strategy,
                    incremental=incremental,
                    progress_cb=on_stage,
                )
                with self._jobs_lock:
                    self._jobs[job_id].status = "completed"
                    self._jobs[job_id].stage = "Completed (ephemeral clone deleted)"
                    self._jobs[job_id].summary = summary
            except Exception as exc:
                with self._jobs_lock:
                    self._jobs[job_id].status = "failed"
                    self._jobs[job_id].error = str(exc)
                    self._jobs[job_id].stage = "Indexing failed"

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return job

    def get_job(self, job_id: str) -> IndexingJobStatus | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

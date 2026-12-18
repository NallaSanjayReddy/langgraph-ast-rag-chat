"""
Qdrant Vector Database Store with dual named vectors (`nlp` + `code`).

Architecture:
  - Remote / Production (`QDRANT_URL` set): connects directly to a Qdrant server via
    `QdrantClient(url=...)` using batched `models.Batch` upserts.
  - Local / Zero-Docker (`QDRANT_URL` empty): uses Qdrant's vectorized in-memory engine
    (`QdrantClient(":memory:")`) paired with compact float32 NumPy `.npz` + JSON snapshots
    on disk. This avoids `qdrant-client`'s local SQLite persistence bug that executes an
    individual NTFS fsync commit per point (~30s for 3,000 points), bringing local upsert
    down to ~0.3s while preserving full persistence across restarts and zero file-lock crashes.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


def _collection_name(repo_name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", repo_name.strip().lower()).strip("_") or "default"
    return f"ast_rag_{safe}"


class QdrantVectorStore:
    def __init__(self, local_path: Path, url: str = "", api_key: str = ""):
        self._lock = threading.RLock()
        self.url = url.strip()
        self.local_path = local_path
        self._loaded_collections: set[str] = set()

        if self.url:
            self.is_remote = True
            self.backend = f"qdrant-server ({self.url})"
            self.client = QdrantClient(url=self.url, api_key=api_key or None, timeout=30.0)
        else:
            self.is_remote = False
            self.local_path.mkdir(parents=True, exist_ok=True)
            self.backend = f"qdrant-local-fast ({self.local_path.name})"
            self.client = QdrantClient(":memory:")

    def _snapshot_paths(self, cname: str) -> tuple[Path, Path]:
        return self.local_path / f"{cname}.npz", self.local_path / f"{cname}.meta.json"

    def close(self) -> None:
        with self._lock:
            try:
                self.client.close()
            except Exception:
                pass

    def _ensure_loaded(self, cname: str) -> bool:
        """Lazy-load a persisted local collection snapshot into Qdrant memory if needed."""
        if self.is_remote:
            return self.client.collection_exists(cname)
        if cname in self._loaded_collections and self.client.collection_exists(cname):
            return True

        npz_path, meta_path = self._snapshot_paths(cname)
        if not npz_path.exists() or not meta_path.exists():
            return False

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dim = int(meta["dim"])
        payloads: list[dict] = meta["payloads"]
        if not payloads:
            return False

        with np.load(npz_path) as data:
            nlp_arr = data["nlp"]
            code_arr = data["code"]

        if self.client.collection_exists(cname):
            self.client.delete_collection(cname)
        self.client.create_collection(
            collection_name=cname,
            vectors_config={
                "nlp": models.VectorParams(size=dim, distance=models.Distance.COSINE),
                "code": models.VectorParams(size=dim, distance=models.Distance.COSINE),
            },
        )
        batch_size = 2048
        total = len(payloads)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            self.client.upsert(
                collection_name=cname,
                points=models.Batch(
                    ids=list(range(start + 1, end + 1)),
                    vectors={
                        "nlp": nlp_arr[start:end].tolist(),
                        "code": code_arr[start:end].tolist(),
                    },
                    payloads=payloads[start:end],
                ),
                wait=True,
            )
        self._loaded_collections.add(cname)
        return True

    def delete_repository(self, repo_name: str) -> bool:
        cname = _collection_name(repo_name)
        existed = False
        with self._lock:
            if self.client.collection_exists(cname):
                self.client.delete_collection(cname)
                existed = True
            self._loaded_collections.discard(cname)
            if not self.is_remote:
                npz_path, meta_path = self._snapshot_paths(cname)
                for p in (npz_path, meta_path):
                    if p.exists():
                        p.unlink()
                        existed = True
        return existed

    def upsert_repository(self, repo_name: str, vector_records: list[dict], dim: int) -> int:
        """Recreate the repo's Qdrant collection and bulk-upsert dual `nlp` + `code` vectors."""
        cname = _collection_name(repo_name)
        payloads = [
            {
                "chunk_id": rec["chunk_id"],
                "name": rec["name"],
                "file": rec["file"],
                "kind": rec["kind"],
                "start_line": rec["start_line"],
                "end_line": rec["end_line"],
                "community_label": rec["community_label"],
                "degree": rec["degree"],
                "kv_page_id": rec["kv_page_id"],
                "priority_boost": rec["priority_boost"],
                "is_test": bool(rec.get("is_test", False)),
            }
            for rec in vector_records
        ]
        nlp_vecs = [rec["nlp_vector"] for rec in vector_records]
        code_vecs = [rec["code_vector"] for rec in vector_records]

        with self._lock:
            if self.client.collection_exists(cname):
                self.client.delete_collection(cname)
            self.client.create_collection(
                collection_name=cname,
                vectors_config={
                    "nlp": models.VectorParams(size=dim, distance=models.Distance.COSINE),
                    "code": models.VectorParams(size=dim, distance=models.Distance.COSINE),
                },
            )
            batch_size = 2048 if not self.is_remote else 512
            total = len(vector_records)
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                self.client.upsert(
                    collection_name=cname,
                    points=models.Batch(
                        ids=list(range(start + 1, end + 1)),
                        vectors={
                            "nlp": nlp_vecs[start:end],
                            "code": code_vecs[start:end],
                        },
                        payloads=payloads[start:end],
                    ),
                    wait=True,
                )

            if not self.is_remote:
                npz_path, meta_path = self._snapshot_paths(cname)
                np.savez(
                    npz_path,
                    nlp=np.asarray(nlp_vecs, dtype=np.float32),
                    code=np.asarray(code_vecs, dtype=np.float32),
                )
                meta_path.write_text(
                    json.dumps({"dim": dim, "payloads": payloads}),
                    encoding="utf-8",
                )
                self._loaded_collections.add(cname)

            return total

    def count(self, repo_name: str) -> int:
        cname = _collection_name(repo_name)
        with self._lock:
            if not self._ensure_loaded(cname):
                return 0
            info = self.client.get_collection(cname)
            return int(info.points_count or 0)

    def search(
        self,
        repo_name: str,
        nlp_query_vec: list[float],
        code_query_vec: list[float],
        top_k: int = 12,
        include_tests: bool = False,
    ) -> list[dict]:
        """Dual-vector cosine search in Qdrant blending 0.6*nlp + 0.4*code with priority boost."""
        cname = _collection_name(repo_name)
        with self._lock:
            if not self._ensure_loaded(cname):
                return []

            query_filter = None
            if not include_tests:
                query_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="is_test",
                            match=models.MatchValue(value=False),
                        )
                    ]
                )

            candidate_limit = max(top_k * 3, 24)
            nlp_resp = self.client.query_points(
                collection_name=cname,
                query=nlp_query_vec,
                using="nlp",
                query_filter=query_filter,
                limit=candidate_limit,
                with_payload=True,
            )
            code_resp = self.client.query_points(
                collection_name=cname,
                query=code_query_vec,
                using="code",
                query_filter=query_filter,
                limit=candidate_limit,
                with_payload=True,
            )

        merged: dict[str, dict] = {}
        for pt in nlp_resp.points:
            p = pt.payload or {}
            cid = p.get("chunk_id")
            if not cid:
                continue
            merged[cid] = {
                "chunk_id": cid,
                "payload": p,
                "nlp_cosine": max(0.0, float(pt.score)),
                "code_cosine": 0.0,
            }
        for pt in code_resp.points:
            p = pt.payload or {}
            cid = p.get("chunk_id")
            if not cid:
                continue
            entry = merged.setdefault(
                cid,
                {"chunk_id": cid, "payload": p, "nlp_cosine": 0.0, "code_cosine": 0.0},
            )
            entry["code_cosine"] = max(0.0, float(pt.score))

        scored = []
        for cid, entry in merged.items():
            p = entry["payload"]
            nlp_s = entry["nlp_cosine"]
            code_s = entry["code_cosine"]
            boost = float(p.get("priority_boost", 1.0))
            blended = (0.6 * nlp_s + 0.4 * code_s) * boost
            if blended > 0:
                scored.append({
                    "chunk_id": cid,
                    "nlp_cosine": round(nlp_s, 4),
                    "code_cosine": round(code_s, 4),
                    "vector_score": round(blended, 4),
                    "degree": int(p.get("degree", 0)),
                    "priority_boost": boost,
                })

        scored.sort(key=lambda x: x["vector_score"], reverse=True)
        return scored[:top_k]

"""
Qdrant Vector Database Store with dual named vectors (`nlp` + `code`).

Runs in persistent local embedded mode (`QdrantClient(path=...)`) with zero Docker
required by default, and seamlessly switches to a remote/Docker Qdrant server whenever
`QDRANT_URL` is configured.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from qdrant_client import QdrantClient, models


def _collection_name(repo_name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", repo_name.strip().lower()).strip("_") or "default"
    return f"ast_rag_{safe}"


class QdrantVectorStore:
    def __init__(self, local_path: Path, url: str = "", api_key: str = ""):
        self._lock = threading.RLock()
        self.url = url.strip()
        self.local_path = local_path
        if self.url:
            self.backend = f"qdrant-server ({self.url})"
            self.client = QdrantClient(url=self.url, api_key=api_key or None, timeout=30.0)
        else:
            self.local_path.mkdir(parents=True, exist_ok=True)
            self.backend = f"qdrant-local ({self.local_path.name})"
            self.client = QdrantClient(path=str(self.local_path))

    def close(self) -> None:
        with self._lock:
            try:
                self.client.close()
            except Exception:
                pass

    def upsert_repository(self, repo_name: str, vector_records: list[dict], dim: int) -> int:
        """Recreate the repo's Qdrant collection and batch-upsert dual `nlp` + `code` vectors."""
        cname = _collection_name(repo_name)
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
            batch_size = 256
            total = 0
            for start in range(0, len(vector_records), batch_size):
                batch = vector_records[start : start + batch_size]
                points = [
                    models.PointStruct(
                        id=start + offset + 1,
                        vector={"nlp": rec["nlp_vector"], "code": rec["code_vector"]},
                        payload={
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
                        },
                    )
                    for offset, rec in enumerate(batch)
                ]
                self.client.upsert(collection_name=cname, points=points, wait=True)
                total += len(points)
            return total

    def count(self, repo_name: str) -> int:
        cname = _collection_name(repo_name)
        with self._lock:
            if not self.client.collection_exists(cname):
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
            if not self.client.collection_exists(cname):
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

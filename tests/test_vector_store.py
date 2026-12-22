"""Unit tests for app.vector_store QdrantVectorStore."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.vector_store import QdrantVectorStore, _collection_name


def _make_record(chunk_id: str, dim: int = 8) -> dict:
    vec = [1.0] + [0.0] * (dim - 1)
    return {
        "chunk_id": chunk_id,
        "name": chunk_id.split(".")[-1],
        "file": "pkg/a.py",
        "kind": "function",
        "start_line": 1,
        "end_line": 5,
        "community_label": "pkg",
        "degree": 1,
        "kv_page_id": 0,
        "priority_boost": 1.0,
        "is_test": False,
        "nlp_vector": vec,
        "code_vector": vec,
    }


def test_init_remoteQdrantUrl_configuresRemoteClientAndBackend(tmp_path: Path, monkeypatch):
    # Given
    captured: dict = {}

    class FakeRemoteClient:
        def __init__(self, url: str, api_key, timeout: float):
            captured["url"] = url
            captured["api_key"] = api_key
            captured["timeout"] = timeout

        def collection_exists(self, cname: str) -> bool:
            captured["checked"] = cname
            return False

        def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr("app.vector_store.QdrantClient", FakeRemoteClient)

    # When
    store = QdrantVectorStore(local_path=tmp_path / "q", url="http://qdrant:6333", api_key="secret-k")
    actual_count = store.count("demo")
    store.close()

    # Then
    assert store.is_remote is True
    assert store.backend == "qdrant-server (http://qdrant:6333)"
    assert captured["url"] == "http://qdrant:6333"
    assert captured["api_key"] == "secret-k"
    assert actual_count == 0
    assert captured["closed"] is True


def test_close_clientRaisesError_suppressesExceptionCleanly(tmp_path: Path):
    # Given
    store = QdrantVectorStore(local_path=tmp_path / "q")
    orig_close = store.client.close

    def boom():
        raise RuntimeError("close failure")

    store.client.close = boom  # type: ignore[method-assign]

    # When / Then (no exception propagates)
    try:
        store.close()
    finally:
        store.client.close = orig_close  # type: ignore[method-assign]
        orig_close()


def test_countAndSearch_unindexedRepository_returnZeroAndEmptyList(tmp_path: Path):
    # Given
    store = QdrantVectorStore(local_path=tmp_path / "q")
    try:
        # When
        actual_count = store.count("missing-repo")
        actual_hits = store.search("missing-repo", [1.0] * 8, [1.0] * 8, top_k=5)

        # Then
        assert actual_count == 0
        assert actual_hits == []
    finally:
        store.close()


def test_ensureLoaded_emptyPayloadsSnapshot_returnsFalse(tmp_path: Path):
    # Given
    store = QdrantVectorStore(local_path=tmp_path / "q")
    cname = _collection_name("empty-snap")
    npz_path, meta_path = store._snapshot_paths(cname)
    np.savez(npz_path, nlp=np.zeros((0, 8), dtype=np.float32), code=np.zeros((0, 8), dtype=np.float32))
    meta_path.write_text(json.dumps({"dim": 8, "payloads": []}), encoding="utf-8")

    try:
        # When
        actual_loaded = store._ensure_loaded(cname)

        # Then
        assert actual_loaded is False
    finally:
        store.close()


def test_ensureLoaded_existingInMemoryCollectionNotTracked_recreatesFromSnapshot(tmp_path: Path):
    # Given
    store = QdrantVectorStore(local_path=tmp_path / "q")
    try:
        store.upsert_repository("recreate", [_make_record("pkg.a.fn1")], dim=8)
        cname = _collection_name("recreate")
        # Simulate untracked collection still existing in Qdrant memory
        store._loaded_collections.discard(cname)

        # When
        actual_loaded = store._ensure_loaded(cname)

        # Then
        assert actual_loaded is True
        assert store.count("recreate") == 1
    finally:
        store.close()


def test_upsertAndDeleteRepository_existingLocalCollection_replacesAndDeletesCleanly(tmp_path: Path):
    # Given
    store = QdrantVectorStore(local_path=tmp_path / "q")
    try:
        store.upsert_repository("swap", [_make_record("pkg.a.first")], dim=8)

        # When: re-upsert replaces existing collection
        actual_total = store.upsert_repository("swap", [_make_record("pkg.a.second"), _make_record("pkg.a.third")], dim=8)
        actual_count_after_replace = store.count("swap")
        actual_deleted = store.delete_repository("swap")
        actual_deleted_again = store.delete_repository("swap")

        # Then
        assert actual_total == 2
        assert actual_count_after_replace == 2
        assert actual_deleted is True
        assert actual_deleted_again is False
        assert store.count("swap") == 0
    finally:
        store.close()


def test_search_pointsMissingChunkId_skipsMalformedPoints(tmp_path: Path, monkeypatch):
    # Given
    store = QdrantVectorStore(local_path=tmp_path / "q")
    try:
        store.upsert_repository("malformed", [_make_record("pkg.a.good")], dim=8)

        def fake_query_points(*, using: str, **kwargs):
            good_pt = SimpleNamespace(
                score=0.9,
                payload={"chunk_id": "pkg.a.good", "degree": 2, "priority_boost": 1.0},
            )
            bad_pt = SimpleNamespace(score=0.99, payload={})
            return SimpleNamespace(points=[bad_pt, good_pt])

        monkeypatch.setattr(store.client, "query_points", fake_query_points)

        # When
        actual_hits = store.search("malformed", [1.0] * 8, [1.0] * 8, top_k=5)

        # Then
        assert len(actual_hits) == 1
        assert actual_hits[0]["chunk_id"] == "pkg.a.good"
    finally:
        store.close()

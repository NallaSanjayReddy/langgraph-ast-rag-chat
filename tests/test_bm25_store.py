"""Unit tests for app.bm25_store BM25Store."""
from __future__ import annotations

from pathlib import Path

from app.bm25_store import BM25Store


def _sample_chunk(chunk_id: str, name: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "name": name,
        "kind": "function",
        "file": "pkg/mod.py",
        "start_line": 1,
        "end_line": 5,
        "kv_page_id": 0,
        "priority_boost": 1.0,
        "community_label": "pkg",
        "degree": 2,
        "is_test": False,
        "signature": f"def {name}():",
        "docstring": "Sample doc",
        "nlp_text": f"Function {name}",
        "code_text": f"def {name}(): return 1",
    }


def test_build_existingSqliteDb_replacesPreviousIndex(tmp_path: Path):
    # Given
    db_path = tmp_path / "bm25.sqlite"
    store = BM25Store(db_path)
    store.build([_sample_chunk("pkg.mod.alpha_legacy", "alpha_legacy")])

    # When
    actual_count = store.build([_sample_chunk("pkg.mod.zeta_modern", "zeta_modern")])
    actual_old_hits = store.search("alpha_legacy")
    actual_new_hits = store.search("zeta_modern")

    # Then
    assert actual_count == 1
    assert actual_old_hits == []
    assert len(actual_new_hits) == 1
    assert actual_new_hits[0]["chunk_id"] == "pkg.mod.zeta_modern"


def test_search_missingDbFile_returnsEmptyList(tmp_path: Path):
    # Given
    store = BM25Store(tmp_path / "nonexistent.sqlite")

    # When
    actual_hits = store.search("StateGraph")

    # Then
    assert actual_hits == []


def test_search_punctuationOnlyQuery_returnsEmptyList(tmp_path: Path):
    # Given
    store = BM25Store(tmp_path / "bm25.sqlite")
    store.build([_sample_chunk("pkg.mod.run", "run")])

    # When
    actual_hits = store.search("!!! ??? () []")

    # Then
    assert actual_hits == []

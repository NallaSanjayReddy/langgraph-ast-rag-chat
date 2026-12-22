"""Unit tests for app.ast_engine embeddings, multi-language parsing, cycles, and strategies."""
from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ast_engine import (
    _ST_MODEL_CACHE,
    _clean_docstring,
    build_full_rag_index,
    embed_query_dual,
    embed_texts,
    find_import_cycles,
    parse_generic_file,
    parse_python_file,
)


def test_embedTexts_noneAndUnsupportedAndAllProviders_returnExpectedVectors(monkeypatch):
    # 1. Empty / none provider
    assert embed_texts([], provider="tfidf") == ([], 0, {})
    assert embed_texts(["hello"], provider="none") == ([], 0, {})

    # 2. Unsupported provider raises ValueError
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        embed_texts(["hello"], provider="unknown")

    # 3. sentence-transformers (mocked module + model cache)
    _ST_MODEL_CACHE.clear()
    init_calls = []

    class FakeST:
        def __init__(self, model_name: str):
            init_calls.append(model_name)

        def encode(self, texts, normalize_embeddings=True):
            return [[0.5, 0.5] for _ in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeST))
    vecs_st, dim_st, meta_st = embed_texts(["hello"], provider="sentence-transformers")
    assert dim_st == 2 and meta_st["model"] == "all-MiniLM-L6-v2" and len(vecs_st) == 1
    # Second call hits _ST_MODEL_CACHE
    q_nlp, q_code = embed_query_dual("hello", {"provider": "sentence-transformers", "dim": 2, "model": "all-MiniLM-L6-v2"})
    assert q_nlp == q_code == [0.5, 0.5]
    assert len(init_calls) == 1

    # 4. OpenAI missing API key raises RuntimeError
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embed_texts(["hello"], provider="openai")

    # 5. OpenAI with key mocked via urllib.request.urlopen
    monkeypatch.setenv("OPENAI_API_KEY", "sk-embed")

    class FakeResp:
        def __init__(self, body: dict):
            self._bytes = json.dumps(body).encode("utf-8")

        def read(self):
            return self._bytes

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "app.ast_engine.urllib.request.urlopen",
        lambda req, timeout=60: FakeResp({"data": [{"embedding": [0.1, 0.2, 0.3]}]}),
    )
    vecs_oa, dim_oa, meta_oa = embed_texts(["hello"], provider="openai")
    assert dim_oa == 3 and vecs_oa == [[0.1, 0.2, 0.3]] and meta_oa["model"] == "text-embedding-3-small"

    # 6. Ollama mocked via urllib.request.urlopen
    monkeypatch.setattr(
        "app.ast_engine.urllib.request.urlopen",
        lambda req, timeout=60: FakeResp({"embedding": [0.4, 0.6]}),
    )
    vecs_ol, dim_ol, meta_ol = embed_texts(["hello"], provider="ollama")
    assert dim_ol == 2 and vecs_ol == [[0.4, 0.6]] and meta_ol["model"] == "nomic-embed-text"


def test_cleanDocstring_longText_truncatesOnWordBoundary():
    raw = "word " * 50
    actual = _clean_docstring(raw, max_chars=25)
    assert actual.endswith("...")
    assert len(actual) <= 28


def test_parsePythonFile_syntaxErrorPlainImportVarargsAndUnparseErrors_handlesAllBranches(monkeypatch):
    # 1. Syntax error returns empty tuples
    assert parse_python_file("broken.py", "def bad(:", False) == ([], [], [])

    # 2. Plain `import os`, `*args`, `**kwargs`, plus ast.unparse raising on annotation & args
    src = """import os
def fn(a: int, *args: str, **kwargs: bool) -> dict:
    return {}
"""
    real_unparse = ast.unparse

    def flaky_unparse(node):
        if isinstance(node, ast.arguments):
            raise ValueError("forced args unparse failure")
        if isinstance(node, ast.Name) and node.id == "int":
            raise ValueError("forced ann unparse failure")
        return real_unparse(node)

    monkeypatch.setattr("app.ast_engine.ast.unparse", flaky_unparse)
    syms, calls, imps = parse_python_file("mod.py", src, False)
    assert ("os", 1) in imps
    assert len(syms) == 1
    assert syms[0]["signature"].startswith("def fn(a, args, kwargs)")


def test_parseGenericFile_javaAndTypeScriptClassesMethodsControlsAndUnclosedBlock():
    java_src = """import com.example.BaseService;

public class OrderService extends BaseService implements Auditable, Runnable {
    public Order createOrder(String id, int qty) {
        if (qty > 0) {
            return saveOrder(id);
        }
        return null;
    }

    public Order saveOrder(String id) {
        return new Order();
    }
}

public class UnclosedHelper {
    public void orphan() {
        // missing closing braces triggers fallback block end
"""
    syms, calls, imps = parse_generic_file("src/OrderService.java", java_src, ".java", False)
    names = [s["name"] for s in syms]
    assert ("com.example.BaseService", 1) in imps
    assert "OrderService" in names
    assert "createOrder" in names
    assert "saveOrder" in names
    assert "if" not in names  # control-flow keywords skipped
    assert "UnclosedHelper" in names
    assert any(c[1] == "saveOrder" for c in calls)


def test_findImportCycles_threeNodeCycle_detectsCycleOnce():
    cycles = find_import_cycles({"a": {"b"}, "b": {"c"}, "c": {"a"}})
    assert len(cycles) == 1
    assert cycles[0] == ["a", "b", "c", "a"]


def test_buildFullRagIndex_strategiesCyclesDuplicatesReadErrorAndExternalBases(tmp_path: Path, monkeypatch):
    # Given: a multi-language repo exercising all remaining branches of build_full_rag_index
    (tmp_path / "README.md").write_text("# skipped non-code file", encoding="utf-8")
    (tmp_path / "root_mod.py").write_text(
        """import pkg_a
from typing import Optional

class ExternalChild(ExternalUnknownBase):
    pass

def duplicate_fn(x: Optional[int], y: ExternalChild):
    return helper_only_in_java()

def duplicate_fn(x: int):
    return x

def SelfRef(arg: SelfRef):
    return arg
""",
        encoding="utf-8",
    )
    (tmp_path / "pkg_a.py").write_text("import pkg_b\ndef fa():\n    return 1\n", encoding="utf-8")
    (tmp_path / "pkg_b.py").write_text("import pkg_c\ndef fb():\n    return 2\n", encoding="utf-8")
    (tmp_path / "pkg_c.py").write_text("import pkg_a\ndef fc():\n    return 3\n", encoding="utf-8")
    (tmp_path / "sub" / "nested").mkdir(parents=True)
    (tmp_path / "sub" / "nested" / "deep.py").write_text("def deep_fn():\n    return 4\n", encoding="utf-8")
    (tmp_path / "sub" / "mid.py").write_text("def mid_fn():\n    return 5\n", encoding="utf-8")
    (tmp_path / "sub" / "Helper.java").write_text(
        "public class Helper {\n    public void helper_only_in_java() {}\n}\n",
        encoding="utf-8",
    )
    (tmp_path / "test_root.py").write_text("def test_skipped_by_default():\n    assert True\n", encoding="utf-8")
    unreadable = tmp_path / "unreadable.py"
    unreadable.write_text("def x(): pass\n", encoding="utf-8")

    # Simulate read_text raising on unreadable.py
    real_read_text = Path.read_text

    def guarded_read_text(self: Path, *args, **kwargs):
        if self.name == "unreadable.py":
            raise PermissionError("cannot read")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)

    # 1. Hybrid strategy (default include_tests=False skips test_root.py & README.md)
    b_hybrid = build_full_rag_index(tmp_path, "multi", embedding_dim=64, include_tests=False)
    ids = {c["chunk_id"] for c in b_hybrid["chunks"]}
    assert any("#L" in cid for cid in ids)  # duplicate_fn disambiguated
    assert len(b_hybrid["graph"]["import_cycles"]) == 1
    assert "ExternalUnknownBase" in b_hybrid["type_hierarchy"]["root_mod.ExternalChild"]["super_types"]
    assert all("test_root" not in c["file"] for c in b_hybrid["chunks"])

    # 2. File chunk strategy
    b_file = build_full_rag_index(tmp_path, "multi", chunk_strategy="file", embedding_provider="none")
    assert b_file["chunks"] and all(c["kind"] == "file" for c in b_file["chunks"])

    # 3. Function chunk strategy
    b_fn = build_full_rag_index(tmp_path, "multi", chunk_strategy="function", embedding_provider="none")
    assert b_fn["chunks"] and all(c["kind"] in ("function", "method") for c in b_fn["chunks"])

    # 4. Class chunk strategy
    b_cls = build_full_rag_index(tmp_path, "multi", chunk_strategy="class", embedding_provider="none")
    assert b_cls["chunks"] and all(c["kind"] == "class" for c in b_cls["chunks"])

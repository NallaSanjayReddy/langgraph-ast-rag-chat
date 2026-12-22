"""Unit tests for app.hybrid_rag HybridRAGEngine and helper functions."""
from __future__ import annotations

from pathlib import Path
import pytest

from app.config import Settings
from app.hybrid_rag import HybridRAGEngine, _build_github_url
from app.repository_manager import RepositoryManager
from app.vector_store import QdrantVectorStore
from tests.test_ast_and_hybrid_rag import _make_sample_langgraph_like_repo


def test_buildGithubUrl_githubGitlabLocalAndOther_returnsExpectedLinks():
    assert (
        _build_github_url("https://github.com/org/repo.git", "abc123", "a.py", 1, 10)
        == "https://github.com/org/repo/blob/abc123/a.py#L1-L10"
    )
    assert (
        _build_github_url("https://gitlab.com/org/repo", "", "a.py", 2, 8)
        == "https://gitlab.com/org/repo/-/blob/main/a.py#L2-8"
    )
    assert _build_github_url("https://bitbucket.org/org/repo", "abc", "a.py", 1, 2) is None
    assert _build_github_url("C:/local/repo", "abc", "a.py", 1, 2) is None


def test_retrieve_unindexedRepo_raisesFileNotFoundError(tmp_path: Path):
    # Given
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_dirs()
    vstore = QdrantVectorStore(local_path=settings.qdrant_local_path)
    try:
        mgr = RepositoryManager(settings, vstore)
        engine = HybridRAGEngine(mgr, vstore)

        # When / Then
        with pytest.raises(FileNotFoundError, match="not indexed"):
            engine.retrieve("missing", "StateGraph")
    finally:
        vstore.close()


def test_retrieve_astModeAndEdgeFilteringAndExpansion_coversAllBranches(tmp_path: Path, monkeypatch):
    # Given: index sample repo INCLUDING tests so test-filtering branches run at query time
    sample_repo = _make_sample_langgraph_like_repo(tmp_path / "repo")
    settings = Settings(data_dir=tmp_path / "data", embedding_dim=64)
    settings.ensure_dirs()
    vstore = QdrantVectorStore(local_path=settings.qdrant_local_path)
    try:
        mgr = RepositoryManager(settings, vstore)
        mgr.index_repository(str(sample_repo), repo_name="demo", include_tests=True)
        engine = HybridRAGEngine(mgr, vstore)
        loaded = engine._load("demo")

        # 1. Punctuation-only query -> empty AST terms branch
        chunks_empty, _, _, _, _ = engine.retrieve("demo", "!!! ???", mode="ast", top_k=3)
        assert chunks_empty == []

        # 2. Pure AST mode matching filename extension token (`py`) hits file_low branch (L168) + skips tests (L146)
        chunks_file, _, _, _, _ = engine.retrieve("demo", "py", mode="ast", top_k=3, include_tests=False)
        assert chunks_file and all(not c.is_test for c in chunks_file)

        # 3. Stale/unknown chunk_id returned by vector, bm25, and ast are skipped safely
        monkeypatch.setattr(
            vstore,
            "search",
            lambda **kwargs: [{"chunk_id": "stale.vec.id", "vector_score": 0.9, "nlp_cosine": 0.9, "code_cosine": 0.9}],
        )
        monkeypatch.setattr(
            loaded.bm25,
            "search",
            lambda **kwargs: [{"chunk_id": "stale.bm25.id", "bm25_score": 9.0}],
        )
        orig_ast = engine._ast_structural_search

        def ast_with_stale(ld, q, top_k, include_tests):
            hits = orig_ast(ld, q, top_k, include_tests)
            return [{"chunk_id": "stale.ast.id", "ast_score": 99.0}, *hits]

        monkeypatch.setattr(engine, "_ast_structural_search", ast_with_stale)

        # Use an isolated seed (`unrelated_billing_tax_calculator`) so ONLY 1 chunk matches the query
        # while top_k=5 (> len(selected_ids)), deterministically exercising:
        #   skip missing node (L386), skip test neighbor (L293, L388), added>=1 cap (L302), append (L310).
        seed_id = "libs.langgraph.langgraph.unused_module.unrelated_billing_tax_calculator"
        test_id = "tests.test_state_graph.test_compile_state_graph"
        prod_nbr_1 = "libs.langgraph.langgraph.checkpoint.base.BaseCheckpointSaver.put"
        prod_nbr_2 = "libs.langgraph.langgraph.checkpoint.base.BaseCheckpointSaver.get_tuple"
        loaded.edges_by_node[seed_id].extend([
            {"source": seed_id, "target": "ghost.missing.node", "relation": "calls", "confidence": "EXTRACTED", "line": 1},
            {"source": seed_id, "target": test_id, "relation": "calls", "confidence": "EXTRACTED", "line": 2},
            {"source": seed_id, "target": prod_nbr_1, "relation": "inherits", "confidence": "EXTRACTED", "line": 3},
            {"source": seed_id, "target": prod_nbr_2, "relation": "calls", "confidence": "EXTRACTED", "line": 4},
        ])

        chunks_exp, subgraph, _, _, _ = engine.retrieve(
            "demo", "unrelated_billing_tax_calculator", mode="hybrid", top_k=5, expand_graph=True, include_tests=False
        )
        assert any(c.scores.expanded_from == seed_id for c in chunks_exp)
        assert all(n.id != "ghost.missing.node" for n in subgraph.nodes)
        assert all(n.id != test_id for n in subgraph.nodes)

        # 4. get_symbol_card substring fallback & missing symbol -> None
        actual_sub = engine.get_symbol_card("demo", "CheckpointSav")
        assert actual_sub is not None and actual_sub["name"] == "BaseCheckpointSaver"
        assert engine.get_symbol_card("demo", "CompletelyMissingSymbolXYZ") is None
    finally:
        vstore.close()

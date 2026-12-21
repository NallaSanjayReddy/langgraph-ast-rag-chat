"""Unit & integration tests for AST parsing, Qdrant dual vectors, BM25 FTS5, and Hybrid RRF."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.config import Settings
from app.hybrid_rag import HybridRAGEngine
from app.repository_manager import RepositoryManager, extract_git_url_and_question, normalize_git_url
from app.vector_store import QdrantVectorStore


def _make_sample_langgraph_like_repo(root: Path) -> Path:
    """Create a realistic mini Python repository modeling StateGraph -> Pregel + Checkpointer."""
    pkg = root / "libs" / "langgraph" / "langgraph"
    (pkg / "graph").mkdir(parents=True, exist_ok=True)
    (pkg / "pregel").mkdir(parents=True, exist_ok=True)
    (pkg / "checkpoint").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    (pkg / "pregel" / "main.py").write_text(
        '''"""Core Pregel runtime engine."""

class BaseRuntime:
    """Abstract graph execution engine."""

    def invoke(self, state: dict) -> dict:
        raise NotImplementedError


class Pregel(BaseRuntime):
    """Pregel manages superstep execution across channels and nodes."""

    def __init__(self, nodes: dict, channels: dict, checkpointer=None):
        self.nodes = nodes
        self.channels = channels
        self.checkpointer = checkpointer

    def invoke(self, state: dict) -> dict:
        # WHY: Supersteps synchronize channel writes atomically between rounds
        return self._run_superstep(state)

    def _run_superstep(self, state: dict) -> dict:
        if self.checkpointer is not None:
            self.checkpointer.put(state)
        return state
''',
        encoding="utf-8",
    )

    (pkg / "graph" / "state.py").write_text(
        '''"""StateGraph builder compiling user nodes into CompiledStateGraph."""
from libs.langgraph.langgraph.pregel.main import Pregel


class CompiledStateGraph(Pregel):
    """Executable graph produced by StateGraph.compile()."""

    def get_graph_summary(self) -> str:
        return f"CompiledStateGraph({len(self.nodes)} nodes)"


class StateGraph:
    """Declarative graph whose nodes communicate by reading and writing shared state."""

    def __init__(self, state_schema: type):
        self.state_schema = state_schema
        self.nodes = {}
        self.edges = []

    def add_node(self, name: str, action) -> "StateGraph":
        """Register a runnable node in the StateGraph."""
        self.nodes[name] = action
        return self

    def add_conditional_edges(self, source: str, path_fn) -> "StateGraph":
        """Route dynamically from source node using a routing function or Command."""
        self.edges.append((source, path_fn))
        return self

    def compile(self, checkpointer=None, *, interrupt_before=None, debug: bool = False) -> CompiledStateGraph:
        """Compile the StateGraph into an executable CompiledStateGraph backed by Pregel."""
        return CompiledStateGraph(nodes=self.nodes, channels={}, checkpointer=checkpointer)
''',
        encoding="utf-8",
    )

    (pkg / "checkpoint" / "base.py").write_text(
        '''"""Checkpoint persistence interfaces."""

class BaseCheckpointSaver:
    """Base interface for saving and loading Pregel state snapshots."""

    def put(self, checkpoint: dict) -> str:
        """Persist a state checkpoint and return its checkpoint id."""
        return "ckpt-1"

    def get_tuple(self, thread_id: str) -> dict | None:
        """Fetch the latest checkpoint tuple for a conversation thread."""
        return {"thread_id": thread_id}
''',
        encoding="utf-8",
    )

    (pkg / "unused_module.py").write_text(
        '''"""Completely unrelated utility that must NOT leak into prompt context for StateGraph queries."""

def unrelated_billing_tax_calculator(amount: float) -> float:
    return amount * 0.18
''',
        encoding="utf-8",
    )

    (root / "tests" / "test_state_graph.py").write_text(
        '''from libs.langgraph.langgraph.graph.state import StateGraph

def test_compile_state_graph():
    g = StateGraph(dict)
    g.add_node("agent", lambda s: s)
    app = g.compile()
    assert app is not None
''',
        encoding="utf-8",
    )
    return root


def test_git_url_extraction_strips_url_from_question():
    url, slug, question = extract_git_url_and_question(
        "https://github.com/langchain-ai/langgraph/tree/main How does StateGraph compile into Pregel?"
    )
    assert url == "https://github.com/langchain-ai/langgraph"
    assert slug == "langgraph"
    assert question == "How does StateGraph compile into Pregel?"
    assert "github.com" not in question

    url2, slug2, q2 = extract_git_url_and_question("https://github.com/langchain-ai/langgraph.git")
    assert url2 == "https://github.com/langchain-ai/langgraph"
    assert slug2 == "langgraph"
    assert q2 == ""

    url3, slug3, q3 = extract_git_url_and_question("How does BaseCheckpointSaver work?")
    assert url3 is None and slug3 is None
    assert q3 == "How does BaseCheckpointSaver work?"

    norm, norm_slug = normalize_git_url("https://github.com/encode/httpx/")
    assert norm == "https://github.com/encode/httpx"
    assert norm_slug == "httpx"


def test_hybrid_ast_bm25_qdrant_pipeline_and_prompt_isolation(tmp_path: Path):
    sample_repo = _make_sample_langgraph_like_repo(tmp_path / "sample_src")
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, qdrant_url="", embedding_provider="tfidf", embedding_dim=128)
    settings.ensure_dirs()

    vstore = QdrantVectorStore(local_path=settings.qdrant_local_path)
    try:
        mgr = RepositoryManager(settings=settings, vector_store=vstore)
        engine = HybridRAGEngine(repo_manager=mgr, vector_store=vstore)

        # Default production-first indexing skips tests/ for speed
        summary = mgr.index_repository(str(sample_repo), repo_name="mini-langgraph")
        assert summary.files_scanned == 4
        assert summary.chunk_count >= 10
        assert summary.vector_count == summary.chunk_count
        assert summary.graph_edges > 0
        assert vstore.count("mini-langgraph") == summary.chunk_count

        # Opt-in include_tests=True scans test files and maps test traceability
        summary_with_tests = mgr.index_repository(
            str(sample_repo), repo_name="mini-langgraph-with-tests", include_tests=True
        )
        assert summary_with_tests.files_scanned == 5
        assert summary_with_tests.chunk_count > summary.chunk_count

        # 1. Hybrid RRF retrieval (Vector + BM25 + AST + 1-hop graph)
        chunks, subgraph, kv_packet, ctx_stats, timings = engine.retrieve(
            repo_name="mini-langgraph",
            query="How does StateGraph.compile() build a CompiledStateGraph?",
            mode="hybrid",
            top_k=3,
            expand_graph=True,
            include_tests=False,
        )
        assert len(chunks) == 3
        top_names = [c.name for c in chunks]
        assert "compile" in top_names or "StateGraph" in top_names
        assert any(c.scores.vector_rank is not None for c in chunks)
        assert any(c.scores.bm25_rank is not None for c in chunks)
        assert len(subgraph.nodes) >= 3
        assert "vector_ms" in timings and "bm25_ms" in timings and "ast_ms" in timings

        # 2. Verify prompt context contains ONLY retrieved chunks, NOT unrelated repository files
        assert "unrelated_billing_tax_calculator" not in kv_packet
        assert ctx_stats.retrieved_chunks == 3
        assert ctx_stats.total_repo_chunks == summary.chunk_count
        assert ctx_stats.repo_clone_retained is False
        assert ctx_stats.repo_coverage_pct < 50.0

        # 3. Verify pure BM25 mode handles punctuation safely
        bm25_chunks, _, _, _, _ = engine.retrieve(
            repo_name="mini-langgraph",
            query="BaseCheckpointSaver.get_tuple(thread_id) & put()?",
            mode="bm25",
            top_k=3,
        )
        assert bm25_chunks
        assert any("checkpoint" in c.file for c in bm25_chunks)

        # 4. Verify pure Qdrant Vector mode
        vec_chunks, _, _, _, _ = engine.retrieve(
            repo_name="mini-langgraph",
            query="superstep channel execution pregel",
            mode="vector",
            top_k=3,
        )
        assert vec_chunks
        assert any(c.scores.vector_score > 0 for c in vec_chunks)

        # 5. Verify AST symbol card contains inheritance + full kwonly signature
        card = engine.get_symbol_card("mini-langgraph", "CompiledStateGraph")
        assert card is not None
        assert any("Pregel" in s for s in card["super_types"])

        compile_card = engine.get_symbol_card("mini-langgraph", "compile")
        assert compile_card is not None
        assert "interrupt_before" in compile_card["signature"]
        assert "debug: bool=False" in compile_card["signature"]
        assert "CompiledStateGraph(nodes=self.nodes" in compile_card["code"]
    finally:
        vstore.close()

    # 6. Verify fast Qdrant .npz snapshot persists across restarts cleanly
    vstore_reloaded = QdrantVectorStore(local_path=settings.qdrant_local_path)
    try:
        assert vstore_reloaded.count("mini-langgraph") == summary.chunk_count
        mgr2 = RepositoryManager(settings=settings, vector_store=vstore_reloaded)
        eng2 = HybridRAGEngine(repo_manager=mgr2, vector_store=vstore_reloaded)
        reloaded_chunks, _, _, _, _ = eng2.retrieve(
            repo_name="mini-langgraph",
            query="StateGraph compile Pregel",
            mode="vector",
            top_k=3,
        )
        assert reloaded_chunks and reloaded_chunks[0].scores.vector_score > 0
    finally:
        vstore_reloaded.close()


def test_ephemeral_git_clone_is_deleted_immediately(tmp_path: Path, monkeypatch):
    """Prove that remote-style git cloning deletes its temporary directory right after indexing."""
    origin = _make_sample_langgraph_like_repo(tmp_path / "origin_repo")
    subprocess.run(["git", "init", "-b", "main"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=origin, check=True, capture_output=True)

    created_temp_dirs: list[Path] = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def tracking_mkdtemp(*args, **kwargs):
        p = real_mkdtemp(*args, **kwargs)
        created_temp_dirs.append(Path(p))
        return p

    monkeypatch.setattr("app.repository_manager.tempfile.mkdtemp", tracking_mkdtemp)

    # Allow local file:// cloning via monkeypatching subprocess clone URL conversion
    real_run = subprocess.run

    def fake_clone(cmd, *args, **kwargs):
        if len(cmd) >= 2 and cmd[0] == "git" and cmd[1] == "clone":
            cmd = [c if not c.startswith("https://github.com/example/mini-lg") else str(origin) for c in cmd]
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("app.repository_manager.subprocess.run", fake_clone)

    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, qdrant_url="", embedding_provider="tfidf", embedding_dim=128)
    settings.ensure_dirs()
    vstore = QdrantVectorStore(local_path=settings.qdrant_local_path)
    try:
        mgr = RepositoryManager(settings=settings, vector_store=vstore)
        summary = mgr.index_repository("https://github.com/example/mini-lg")
        assert summary.name == "mini-lg"
        assert summary.chunk_count >= 10
        assert len(created_temp_dirs) == 1
        # Critical guarantee: temporary git clone directory was completely removed!
        assert not created_temp_dirs[0].exists()
        assert not (data_dir / "repos").exists()
    finally:
        vstore.close()

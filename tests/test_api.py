"""End-to-end FastAPI TestClient tests for chat, SSE streaming, search, repos, and settings."""
from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.test_ast_and_hybrid_rag import _make_sample_langgraph_like_repo


def _create_test_client(tmp_path: Path):
    sample_repo = _make_sample_langgraph_like_repo(tmp_path / "langgraph")
    settings = Settings(
        data_dir=tmp_path / "data",
        qdrant_url="",
        embedding_provider="tfidf",
        embedding_dim=128,
        llm_provider="grounded",
    )
    app = create_app(custom_settings=settings)
    app.state.repo_manager.index_repository(str(sample_repo), repo_name="langgraph")
    return TestClient(app), app


def test_health_ui_and_repo_endpoints(tmp_path: Path):
    client, _ = _create_test_client(tmp_path)
    with client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "AST RAG Code Atlas" in r_html.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert "langgraph" in health["indexed_repos"]

        r_repos = client.get("/api/repos")
        assert r_repos.status_code == 200
        repos = r_repos.json()
        assert len(repos) == 1
        assert repos[0]["name"] == "langgraph"
        assert repos[0]["vector_count"] > 0


def test_chat_and_sse_stream_endpoints(tmp_path: Path):
    client, _ = _create_test_client(tmp_path)
    with client:
        r_chat = client.post(
            "/api/chat",
            json={
                "question": "How does StateGraph compile into Pregel?",
                "repo": "langgraph",
                "mode": "hybrid",
                "top_k": 4,
            },
        )
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["provider_used"] == "grounded"
        assert len(body["chunks"]) == 4
        assert "[1]" in body["answer"]
        assert body["context_stats"]["repo_clone_retained"] is False
        assert "unrelated_billing_tax_calculator" not in body["kv_packet_preview"]

        # Verify SSE streaming endpoint emits retrieval, tokens, and done
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "question": "How does BaseCheckpointSaver persist state?",
                "repo": "langgraph",
                "mode": "hybrid",
                "top_k": 3,
            },
        ) as resp:
            assert resp.status_code == 200
            raw = "".join(resp.iter_text())
            assert "event: retrieval" in raw
            assert "event: token" in raw
            assert "event: done" in raw


def test_search_symbol_and_settings_endpoints(tmp_path: Path):
    client, _ = _create_test_client(tmp_path)
    with client:
        r_search = client.post(
            "/api/search",
            json={"query": "add_conditional_edges", "repo": "langgraph", "mode": "bm25", "top_k": 3},
        )
        assert r_search.status_code == 200
        assert r_search.json()["chunks"][0]["name"] == "add_conditional_edges"

        r_sym = client.get("/api/repos/langgraph/symbol", params={"q": "Pregel"})
        assert r_sym.status_code == 200
        assert r_sym.json()["name"] == "Pregel"

        r_set = client.post(
            "/api/settings",
            json={"llm_provider": "grounded", "llm_model": "custom-test"},
        )
        assert r_set.status_code == 200
        assert r_set.json()["resolved_provider"] == "grounded"
        assert "api_key" not in r_set.json()


def test_chat_with_inline_git_url_clones_ephemerally_and_excludes_repo_from_prompt(tmp_path: Path, monkeypatch):
    """Pasting a GitHub URL directly in chat clones ephemerally, deletes clone, and puts only top-K chunks in context."""
    import subprocess
    import tempfile

    origin = _make_sample_langgraph_like_repo(tmp_path / "remote_origin")
    subprocess.run(["git", "init", "-b", "main"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=origin, check=True, capture_output=True)

    created_temps: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp
    real_run = subprocess.run

    def track_mkdtemp(*args, **kwargs):
        p = real_mkdtemp(*args, **kwargs)
        created_temps.append(Path(p))
        return p

    def intercept_clone(cmd, *args, **kwargs):
        if len(cmd) >= 2 and cmd[0] == "git" and cmd[1] == "clone":
            cmd = [c if not c.startswith("https://github.com/demo/inline-lg") else str(origin) for c in cmd]
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("app.repository_manager.tempfile.mkdtemp", track_mkdtemp)
    monkeypatch.setattr("app.repository_manager.subprocess.run", intercept_clone)

    settings = Settings(
        data_dir=tmp_path / "data_inline",
        qdrant_url="",
        embedding_provider="tfidf",
        embedding_dim=128,
        llm_provider="grounded",
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        # 1. Paste GitHub URL + question in a single chat message with zero pre-indexed repos
        resp = client.post(
            "/api/chat",
            json={
                "question": "https://github.com/demo/inline-lg How does StateGraph compile into Pregel?",
                "mode": "hybrid",
                "top_k": 3,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["repo"] == "inline-lg"
        assert body["indexed_from_url"] == "https://github.com/demo/inline-lg"
        assert len(body["chunks"]) == 3
        assert body["context_stats"]["repo_clone_retained"] is False
        # Ephemeral git clone deleted
        assert len(created_temps) == 1 and not created_temps[0].exists()
        # Git URL stripped from prompt context & unrelated file NOT in prompt context
        assert "github.com/demo/inline-lg" not in body["kv_packet_preview"]
        assert "unrelated_billing_tax_calculator" not in body["kv_packet_preview"]

        # 2. Follow-up URL-only message reuses existing AST RAG index cleanly without stuffing repo in context
        resp2 = client.post(
            "/api/chat",
            json={"question": "https://github.com/demo/inline-lg"},
        )
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["repo"] == "inline-lg"
        assert body2["kv_packet_preview"] == ""
        assert body2["chunks"] == []


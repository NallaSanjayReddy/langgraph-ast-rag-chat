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
        if cmd and cmd[0] == "git" and "clone" in cmd:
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

        # 3. SSE stream with URL-only (reuses existing repo with progress_cb)
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"question": "https://github.com/demo/inline-lg"},
        ) as s_url_only:
            assert s_url_only.status_code == 200
            raw_url = "".join(s_url_only.iter_text())
            assert "event: status" in raw_url
            assert "event: repo_indexed" in raw_url
            assert "event: done" in raw_url

        # 4. SSE stream with force_reindex + question emits index_ms and retrieval
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "question": "https://github.com/demo/inline-lg How does StateGraph compile?",
                "force_reindex": True,
                "top_k": 3,
            },
        ) as s_reindex:
            assert s_reindex.status_code == 200
            raw_re = "".join(s_reindex.iter_text())
            assert "index_ms" in raw_re
            assert "event: retrieval" in raw_re


def test_api_error_paths_crud_jobs_settings_and_stream_edge_cases(tmp_path: Path, monkeypatch):
    """Cover 404/400 error paths, repo CRUD, background jobs, all settings fields, SSE errors, and lazy app."""
    import queue
    import time
    import app.main as main_mod

    # 1. Empty server (zero indexed repos)
    empty_settings = Settings(data_dir=tmp_path / "empty_data", embedding_dim=64, llm_provider="grounded")
    empty_app = create_app(custom_settings=empty_settings)
    with TestClient(empty_app) as client:
        # Chat with no repo indexed -> 400
        r_no_repo = client.post("/api/chat", json={"question": "How does Pregel work?"})
        assert r_no_repo.status_code == 400

        # SSE stream with no repo indexed -> emits error event
        with client.stream("POST", "/api/chat/stream", json={"question": "How does Pregel work?"}) as s_err:
            assert s_err.status_code == 200
            assert "event: error" in "".join(s_err.iter_text())

        # Missing repo / job / search / symbol -> 404
        assert client.get("/api/repos/nope").status_code == 404
        assert client.delete("/api/repos/nope").status_code == 404
        assert client.get("/api/jobs/missing-job").status_code == 404
        assert client.post("/api/search", json={"query": "x", "repo": "nope"}).status_code == 404
        assert client.get("/api/repos/nope/symbol", params={"q": "x"}).status_code == 404

        # Start background index via API and poll job endpoint
        sample_repo = _make_sample_langgraph_like_repo(tmp_path / "api_bg_src")
        r_start = client.post(
            "/api/repos/index",
            json={"repo_url": str(sample_repo), "repo_name": "bg-api", "embedding_dim": 64},
        )
        assert r_start.status_code == 200
        job_id = r_start.json()["job_id"]
        for _ in range(100):
            r_job = client.get(f"/api/jobs/{job_id}")
            assert r_job.status_code == 200
            if r_job.json()["status"] == "completed":
                break
            time.sleep(0.05)
        assert r_job.json()["status"] == "completed"

        # Get repo 200, symbol missing 404, unknown repo in chat falls back to first repo
        assert client.get("/api/repos/bg-api").status_code == 200
        assert client.get("/api/repos/bg-api/symbol", params={"q": "NonExistentXYZ"}).status_code == 404
        r_fallback = client.post("/api/chat", json={"question": "StateGraph", "repo": "unknown-slug", "top_k": 2})
        assert r_fallback.status_code == 200
        assert r_fallback.json()["repo"] == "bg-api"

        # Unexpected exception during repo resolution in /api/chat -> 400
        monkeypatch.setattr(empty_app.state.repo_manager, "find_by_url", lambda url: (_ for _ in ()).throw(RuntimeError("boom")))
        r_boom = client.post("/api/chat", json={"question": "https://github.com/org/x hi"})
        assert r_boom.status_code == 400
        assert "boom" in r_boom.json()["detail"]

        # Update ALL settings fields
        r_all_set = client.post(
            "/api/settings",
            json={
                "llm_provider": "auto",
                "llm_model": "gpt-4o",
                "openai_api_key": "sk-1",
                "openai_base_url": "https://custom.openai.local/v1/",
                "gemini_api_key": "gem-1",
                "anthropic_api_key": "ant-1",
                "ollama_host": "http://localhost:11435/",
            },
        )
        assert r_all_set.status_code == 200
        s_body = r_all_set.json()
        assert s_body["openai_configured"] is True
        assert s_body["gemini_configured"] is True
        assert s_body["anthropic_configured"] is True
        assert s_body["openai_base_url"] == "https://custom.openai.local/v1"
        assert s_body["ollama_host"] == "http://localhost:11435"

        # Delete existing repo -> 200
        r_del = client.delete("/api/repos/bg-api")
        assert r_del.status_code == 200
        assert r_del.json() == {"deleted": "bg-api"}

    # 2. Missing static/index.html -> 404 & lifespan warm-load exception swallowed
    monkeypatch.setattr(main_mod, "STATIC_DIR", tmp_path / "missing_static")
    s_warm = Settings(data_dir=tmp_path / "warm_data", embedding_dim=64)
    warm_app = create_app(custom_settings=s_warm)
    monkeypatch.setattr(warm_app.state.repo_manager, "list_repos", lambda: (_ for _ in ()).throw(RuntimeError("warm err")))
    with TestClient(warm_app) as client2:
        assert client2.get("/").status_code == 404
        time.sleep(0.05)  # allow background warm-load thread to exercise except branch

    # 3. SSE keepalive & worker exiting without putting result (patch ONLY app.main.queue.Queue, never global queue.Queue!)
    s_sse = Settings(data_dir=tmp_path / "sse_data", embedding_dim=64)
    sse_app = create_app(custom_settings=s_sse)
    sse_repo = _make_sample_langgraph_like_repo(tmp_path / "sse_src")
    sse_app.state.repo_manager.index_repository(str(sse_repo), repo_name="sse-repo")

    real_queue_cls = queue.Queue
    state_flag = {"raised_once": False}

    class KeepaliveOnceQueue(real_queue_cls):
        def get(self, *args, **kwargs):
            if not state_flag["raised_once"]:
                state_flag["raised_once"] = True
                raise queue.Empty()
            return super().get(*args, **kwargs)

    class AlwaysEmptyQueue(real_queue_cls):
        def get(self, *args, **kwargs):
            raise queue.Empty()

    with TestClient(sse_app) as client3:
        orig_is_indexed = sse_app.state.repo_manager.is_indexed

        def delayed_is_indexed(name):
            time.sleep(0.08)
            return orig_is_indexed(name)

        monkeypatch.setattr(sse_app.state.repo_manager, "is_indexed", delayed_is_indexed)
        monkeypatch.setattr(main_mod.queue, "Queue", KeepaliveOnceQueue)
        with client3.stream("POST", "/api/chat/stream", json={"question": "StateGraph", "repo": "sse-repo", "top_k": 2}) as s_ka:
            raw_ka = "".join(s_ka.iter_text())
            assert ": keepalive" in raw_ka
            assert "event: done" in raw_ka

        # Now simulate worker dying without writing to queue (resolved_payload is None)
        class SilentDeadThread:
            def __init__(self, target=None, daemon=None):
                pass

            def start(self):
                pass

            def is_alive(self):
                return False

        monkeypatch.setattr(main_mod.threading, "Thread", SilentDeadThread)
        monkeypatch.setattr(main_mod.queue, "Queue", AlwaysEmptyQueue)
        with client3.stream("POST", "/api/chat/stream", json={"question": "StateGraph", "repo": "sse-repo"}) as s_dead:
            raw_dead = "".join(s_dead.iter_text())
            assert "stopped unexpectedly" in raw_dead

    # 4. Module-level lazy __getattr__("app") and AttributeError for unknown name
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "lazy_data"))
    monkeypatch.setattr(main_mod, "_DEFAULT_APP", None)
    lazy_app = main_mod.__getattr__("app")
    assert lazy_app is main_mod.__getattr__("app")
    lazy_app.state.vector_store.close()
    monkeypatch.setattr(main_mod, "_DEFAULT_APP", None)
    try:
        main_mod.__getattr__("nonexistent_symbol")
        assert False, "Expected AttributeError"
    except AttributeError:
        pass



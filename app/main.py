"""FastAPI server for the LangGraph Hybrid AST + BM25 + Qdrant Vector RAG Chat App."""
from __future__ import annotations

import json
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.chat_service import ChatService
from app.config import Settings, get_settings
from app.hybrid_rag import HybridRAGEngine
from app.repository_manager import RepositoryManager, extract_git_url_and_question
from app.schemas import (
    ASTSubgraph,
    ChatRequest,
    ChatResponse,
    ContextStats,
    IndexingJobStatus,
    IndexRepoRequest,
    RepoSummary,
    SearchRequest,
    SearchResponse,
    SettingsUpdateRequest,
    SettingsView,
)
from app.vector_store import QdrantVectorStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    settings.ensure_dirs()

    vector_store = QdrantVectorStore(
        local_path=settings.qdrant_local_path,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )
    repo_manager = RepositoryManager(settings=settings, vector_store=vector_store)
    rag_engine = HybridRAGEngine(repo_manager=repo_manager, vector_store=vector_store)
    chat_service = ChatService(settings=settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        def _warm_default_repo():
            try:
                repos = repo_manager.list_repos()
                if repos:
                    target = next((r.name for r in repos if r.name == settings.default_repo_name), repos[0].name)
                    rag_engine._load(target)
                    vector_store.count(target)
            except Exception:
                pass

        threading.Thread(target=_warm_default_repo, daemon=True).start()
        yield
        vector_store.close()

    app = FastAPI(
        title="LangGraph Hybrid AST + BM25 + Qdrant RAG Chat",
        version="1.0.0",
        description="Codebase Q&A chat powered by AST symbol chunking, SQLite FTS5 BM25, Qdrant dual-vector DB, and Knowledge Graph RRF.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.repo_manager = repo_manager
    app.state.rag_engine = rag_engine
    app.state.chat_service = chat_service

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index():
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Frontend static/index.html not found")
        return FileResponse(str(index_html))

    @app.get("/api/health")
    def health():
        resolved = settings.resolved_llm_provider()
        return {
            "status": "ok",
            "qdrant_backend": vector_store.backend,
            "embedding_provider": settings.embedding_provider,
            "llm_provider": resolved,
            "llm_model": settings.default_model_for(resolved),
            "indexed_repos": [r.name for r in repo_manager.list_repos()],
        }

    @app.get("/api/repos", response_model=list[RepoSummary])
    def list_repos():
        return repo_manager.list_repos()

    @app.get("/api/repos/{repo}", response_model=RepoSummary)
    def get_repo(repo: str):
        summary = repo_manager.get_repo_summary(repo)
        if not summary:
            raise HTTPException(status_code=404, detail=f"Repository '{repo}' is not indexed.")
        return summary

    @app.delete("/api/repos/{repo}")
    def delete_repo(repo: str):
        if not repo_manager.delete_repo(repo):
            raise HTTPException(status_code=404, detail=f"Repository '{repo}' not found.")
        return {"deleted": repo}

    @app.post("/api/repos/index", response_model=IndexingJobStatus)
    def start_index_repo(req: IndexRepoRequest):
        return repo_manager.start_background_index(
            repo_url=req.repo_url,
            repo_name=req.repo_name,
            priority_paths=req.priority_paths or None,
            exclude_dirs=req.exclude_dirs,
            embedding_provider=req.embedding_provider,
            embedding_dim=req.embedding_dim,
            chunk_strategy=req.chunk_strategy,
            incremental=req.incremental,
            include_tests=req.include_tests,
        )

    @app.get("/api/jobs/{job_id}", response_model=IndexingJobStatus)
    def get_job(job_id: str):
        job = repo_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.post("/api/search", response_model=SearchResponse)
    def search_code(req: SearchRequest):
        try:
            chunks, subgraph, kv_packet, ctx_stats, timings = rag_engine.retrieve(
                repo_name=req.repo,
                query=req.query,
                mode=req.mode,
                top_k=req.top_k,
                expand_graph=req.expand_graph,
                include_tests=req.include_tests,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return SearchResponse(
            query=req.query,
            repo=req.repo,
            mode=req.mode,
            chunks=chunks,
            ast_subgraph=subgraph,
            kv_packet_preview=kv_packet,
            context_stats=ctx_stats,
            timing_ms=timings,
        )

    @app.get("/api/repos/{repo}/symbol")
    def inspect_symbol(repo: str, q: str = Query(..., min_length=1)):
        try:
            card = rag_engine.get_symbol_card(repo, q)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not card:
            raise HTTPException(status_code=404, detail=f"Symbol '{q}' not found in '{repo}'.")
        return card

    @app.get("/api/settings", response_model=SettingsView)
    def get_current_settings():
        resolved = settings.resolved_llm_provider()
        return SettingsView(
            llm_provider=settings.llm_provider,
            resolved_provider=resolved,
            active_model=settings.default_model_for(resolved),
            embedding_provider=settings.embedding_provider,
            embedding_dim=settings.embedding_dim,
            qdrant_backend=vector_store.backend,
            openai_configured=bool(settings.openai_api_key),
            gemini_configured=bool(settings.gemini_api_key),
            anthropic_configured=bool(settings.anthropic_api_key),
            openai_base_url=settings.openai_base_url,
            ollama_host=settings.ollama_host,
        )

    @app.post("/api/settings", response_model=SettingsView)
    def update_settings(req: SettingsUpdateRequest):
        if req.llm_provider is not None:
            settings.llm_provider = req.llm_provider
        if req.llm_model is not None:
            settings.llm_model = req.llm_model.strip()
        if req.openai_api_key is not None:
            settings.openai_api_key = req.openai_api_key.strip()
        if req.openai_base_url is not None and req.openai_base_url.strip():
            settings.openai_base_url = req.openai_base_url.strip().rstrip("/")
        if req.gemini_api_key is not None:
            settings.gemini_api_key = req.gemini_api_key.strip()
        if req.anthropic_api_key is not None:
            settings.anthropic_api_key = req.anthropic_api_key.strip()
        if req.ollama_host is not None and req.ollama_host.strip():
            settings.ollama_host = req.ollama_host.strip().rstrip("/")
        return get_current_settings()

    def _resolve_target_repo(req: ChatRequest, progress_cb=None) -> tuple[str, str, str | None, RepoSummary | None, float]:
        """
        Detect a Git URL inside the chat prompt. If found, clone ephemerally, build AST+BM25+Qdrant
        index, delete the clone immediately, and strip the URL from the question so the repo is
        NEVER placed into LLM prompt context.
        """
        detected_url, detected_slug, cleaned_question = extract_git_url_and_question(req.question)
        indexed_from_url: str | None = None
        new_summary: RepoSummary | None = None
        index_ms = 0.0

        if detected_url and detected_slug:
            existing = None if req.force_reindex else repo_manager.find_by_url(detected_url)
            if existing:
                active_repo = existing.name
                new_summary = existing
                indexed_from_url = detected_url
                if progress_cb:
                    progress_cb(f"Using existing AST RAG index for '{active_repo}' ({existing.chunk_count} chunks in Qdrant + BM25).")
            else:
                ti = time.perf_counter()
                new_summary = repo_manager.index_repository(
                    repo_url=detected_url,
                    repo_name=detected_slug,
                    include_tests=req.include_tests,
                    progress_cb=progress_cb,
                )
                index_ms = round((time.perf_counter() - ti) * 1000, 2)
                active_repo = new_summary.name
                indexed_from_url = detected_url
            return active_repo, cleaned_question, indexed_from_url, new_summary, index_ms

        # No Git URL in prompt: use requested repo or first available indexed repo
        if req.repo and repo_manager.is_indexed(req.repo):
            return req.repo, cleaned_question, None, None, 0.0
        repos = repo_manager.list_repos()
        if repos:
            return repos[0].name, cleaned_question, None, None, 0.0
        raise HTTPException(
            status_code=400,
            detail="No repository is indexed yet. Paste a GitHub URL (e.g. https://github.com/langchain-ai/langgraph) directly into the chat box to clone and index it.",
        )

    def _build_url_only_confirmation(summary: RepoSummary) -> str:
        top_nodes = ", ".join(f"`{g.label}`" for g in summary.god_nodes[:6]) or "core symbols"
        return (
            f"### Indexed `{summary.name}` into Hybrid AST RAG\n\n"
            f"- **Source:** `{summary.repo_url}` (`{summary.commit_sha or 'HEAD'}`)\n"
            f"- **AST Chunks:** `{summary.chunk_count:,}` across `{summary.files_scanned:,}` source files\n"
            f"- **Vector Database (`{summary.qdrant_backend}`):** `{summary.vector_count:,}` dual (`nlp` + `code`) vectors (`{summary.embedding_provider}`, dim=`{summary.embedding_dim}`)\n"
            f"- **BM25 Lexical Store:** SQLite FTS5 identifier-expanded index\n"
            f"- **AST Knowledge Graph:** `{summary.graph_edges:,}` call/type/override edges across `{summary.communities}` communities\n"
            f"- **Temporary Git Clone:** Deleted from disk — **not stored** in disk cache or prompt context.\n\n"
            f"**Top architectural hubs:** {top_nodes}\n\n"
            "Ask any question about this codebase now — only the top-K relevant AST chunks retrieved by Hybrid Search (BM25 + Qdrant Vector + AST Graph) will be used to answer."
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        t_start = time.perf_counter()
        try:
            active_repo, cleaned_q, indexed_url, summary, index_ms = _resolve_target_repo(req)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not cleaned_q and summary is not None:
            return ChatResponse(
                answer=_build_url_only_confirmation(summary),
                provider_used="indexer",
                model_used="ast-rag-v3.1",
                mode=req.mode,
                repo=active_repo,
                chunks=[],
                ast_subgraph=ASTSubgraph(),
                kv_packet_preview="",
                context_stats=ContextStats(
                    retrieved_chunks=0,
                    total_repo_chunks=summary.chunk_count,
                    context_tokens=0,
                    repo_coverage_pct=0.0,
                    repo_clone_retained=False,
                ),
                indexed_from_url=indexed_url,
                repo_summary=summary,
                timing_ms={"index_ms": index_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
            )

        chunks, subgraph, kv_packet, ctx_stats, timings = rag_engine.retrieve(
            repo_name=active_repo,
            query=cleaned_q,
            mode=req.mode,
            top_k=req.top_k,
            expand_graph=req.expand_graph,
            include_tests=req.include_tests,
        )
        t_gen = time.perf_counter()
        answer, provider_used, model_used = chat_service.generate_answer(
            question=cleaned_q,
            repo_name=active_repo,
            chunks=chunks,
            kv_packet=kv_packet,
            mode=req.mode,
            history=req.history,
            override=req.llm_override,
        )
        timings["generation_ms"] = round((time.perf_counter() - t_gen) * 1000, 2)
        if index_ms:
            timings["index_ms"] = index_ms
        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

        return ChatResponse(
            answer=answer,
            provider_used=provider_used,
            model_used=model_used,
            mode=req.mode,
            repo=active_repo,
            chunks=chunks,
            ast_subgraph=subgraph,
            kv_packet_preview=kv_packet,
            context_stats=ctx_stats,
            indexed_from_url=indexed_url,
            repo_summary=summary,
            timing_ms=timings,
        )

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest):
        def _sse(event: str, payload: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(payload)}\n\n"

        def event_generator() -> Iterator[str]:
            t_start = time.perf_counter()
            stage_queue: queue.Queue[tuple[str, object]] = queue.Queue()

            detected_url, _, _ = extract_git_url_and_question(req.question)
            if detected_url:
                yield _sse(
                    "status",
                    {"stage": f"Detected Git URL: {detected_url}. Starting ephemeral clone & AST RAG pipeline..."},
                )

            def _resolve_worker():
                try:
                    res = _resolve_target_repo(
                        req,
                        progress_cb=lambda msg: stage_queue.put(("status", msg)),
                    )
                    stage_queue.put(("result", res))
                except Exception as exc:
                    detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                    stage_queue.put(("error", detail))

            worker = threading.Thread(target=_resolve_worker, daemon=True)
            worker.start()

            resolved_payload = None
            while True:
                try:
                    kind, val = stage_queue.get(timeout=0.5)
                except queue.Empty:
                    if not worker.is_alive():
                        break
                    yield ": keepalive\n\n"
                    continue
                if kind == "status":
                    yield _sse("status", {"stage": str(val)})
                elif kind == "error":
                    yield _sse("error", {"detail": str(val)})
                    return
                elif kind == "result":
                    resolved_payload = val
                    break

            if resolved_payload is None:
                yield _sse("error", {"detail": "Repository resolution stopped unexpectedly."})
                return

            active_repo, cleaned_q, indexed_url, summary, index_ms = resolved_payload

            if summary is not None:
                yield _sse("repo_indexed", {"repo": active_repo, "summary": summary.model_dump()})

            if not cleaned_q and summary is not None:
                confirmation = _build_url_only_confirmation(summary)
                yield _sse(
                    "retrieval",
                    {
                        "repo": active_repo,
                        "mode": req.mode,
                        "chunks": [],
                        "ast_subgraph": ASTSubgraph().model_dump(),
                        "kv_packet_preview": "",
                        "context_stats": ContextStats(
                            retrieved_chunks=0,
                            total_repo_chunks=summary.chunk_count,
                            context_tokens=0,
                            repo_coverage_pct=0.0,
                            repo_clone_retained=False,
                        ).model_dump(),
                        "indexed_from_url": indexed_url,
                    },
                )
                for tok in chat_service.stream_tokens(confirmation):
                    yield _sse("token", {"text": tok})
                yield _sse(
                    "done",
                    {
                        "provider_used": "indexer",
                        "model_used": "ast-rag-v3.1",
                        "repo": active_repo,
                        "timing_ms": {"index_ms": index_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
                    },
                )
                return

            yield _sse(
                "status",
                {"stage": f"Running {req.mode.upper()} search (Qdrant Vector DB + BM25 FTS5 + AST Graph) on '{active_repo}'..."},
            )
            chunks, subgraph, kv_packet, ctx_stats, timings = rag_engine.retrieve(
                repo_name=active_repo,
                query=cleaned_q,
                mode=req.mode,
                top_k=req.top_k,
                expand_graph=req.expand_graph,
                include_tests=req.include_tests,
            )
            yield _sse(
                "retrieval",
                {
                    "repo": active_repo,
                    "mode": req.mode,
                    "chunks": [c.model_dump() for c in chunks],
                    "ast_subgraph": subgraph.model_dump(),
                    "kv_packet_preview": kv_packet,
                    "context_stats": ctx_stats.model_dump(),
                    "indexed_from_url": indexed_url,
                },
            )

            t_gen = time.perf_counter()
            answer, provider_used, model_used = chat_service.generate_answer(
                question=cleaned_q,
                repo_name=active_repo,
                chunks=chunks,
                kv_packet=kv_packet,
                mode=req.mode,
                history=req.history,
                override=req.llm_override,
            )
            timings["generation_ms"] = round((time.perf_counter() - t_gen) * 1000, 2)
            if index_ms:
                timings["index_ms"] = index_ms
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

            for tok in chat_service.stream_tokens(answer):
                yield _sse("token", {"text": tok})

            yield _sse(
                "done",
                {
                    "provider_used": provider_used,
                    "model_used": model_used,
                    "repo": active_repo,
                    "timing_ms": timings,
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str):
    """Lazily create the default FastAPI instance so importing `create_app` never locks local Qdrant."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

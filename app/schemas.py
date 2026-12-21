"""Pydantic schemas for the Hybrid AST + BM25 + Vector RAG Chat API."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ScoreBreakdown(BaseModel):
    rrf_score: float = 0.0
    vector_score: float = 0.0
    nlp_cosine: float = 0.0
    code_cosine: float = 0.0
    vector_rank: int | None = None
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    ast_score: float = 0.0
    ast_rank: int | None = None
    graph_bonus: float = 0.0
    expanded_from: str | None = None


class TestLink(BaseModel):
    test_id: str
    file: str
    line: int
    link: str


class RationaleNote(BaseModel):
    tag: str
    text: str
    line: int


class RetrievedChunk(BaseModel):
    citation_index: int
    chunk_id: str
    name: str
    kind: str
    language: str
    file: str
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    code: str
    community_label: str = "root"
    degree: int = 0
    kv_page_id: int = 0
    kv_token_offset: int = 0
    priority_boost: float = 1.0
    is_test: bool = False
    callers: list[str] = Field(default_factory=list)
    callees: list[str] = Field(default_factory=list)
    super_types: list[str] = Field(default_factory=list)
    sub_types: list[str] = Field(default_factory=list)
    super_implementation: str | None = None
    rationale: list[RationaleNote] = Field(default_factory=list)
    tests: list[TestLink] = Field(default_factory=list)
    github_url: str | None = None
    scores: ScoreBreakdown = Field(default_factory=ScoreBreakdown)


class SubgraphNode(BaseModel):
    id: str
    label: str
    kind: str
    file: str
    line: int
    community_label: str = "root"
    degree: int = 0
    is_primary: bool = False


class SubgraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    confidence: str
    line: int = 0


class ASTSubgraph(BaseModel):
    nodes: list[SubgraphNode] = Field(default_factory=list)
    edges: list[SubgraphEdge] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class LLMOverride(BaseModel):
    provider: Literal["auto", "grounded", "openai", "gemini", "anthropic", "ollama"] | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class ContextStats(BaseModel):
    retrieved_chunks: int = 0
    total_repo_chunks: int = 0
    context_tokens: int = 0
    repo_coverage_pct: float = 0.0
    repo_clone_retained: bool = False


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    repo: str | None = Field(default=None)
    mode: Literal["hybrid", "vector", "bm25", "ast"] = "hybrid"
    top_k: int = Field(default=6, ge=1, le=15)
    expand_graph: bool = True
    include_tests: bool = False
    force_reindex: bool = False
    history: list[ChatMessage] = Field(default_factory=list)
    llm_override: LLMOverride | None = None


class ChatResponse(BaseModel):
    answer: str
    provider_used: str
    model_used: str
    mode: str
    repo: str
    chunks: list[RetrievedChunk]
    ast_subgraph: ASTSubgraph
    kv_packet_preview: str
    context_stats: ContextStats
    indexed_from_url: str | None = None
    repo_summary: RepoSummary | None = None
    timing_ms: dict[str, float]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    repo: str = "langgraph"
    mode: Literal["hybrid", "vector", "bm25", "ast"] = "hybrid"
    top_k: int = Field(default=6, ge=1, le=20)
    expand_graph: bool = True
    include_tests: bool = False


class SearchResponse(BaseModel):
    query: str
    repo: str
    mode: str
    chunks: list[RetrievedChunk]
    ast_subgraph: ASTSubgraph
    kv_packet_preview: str
    context_stats: ContextStats
    timing_ms: dict[str, float]


class IndexRepoRequest(BaseModel):
    repo_url: str = Field(..., min_length=1)
    repo_name: str | None = None
    priority_paths: list[str] = Field(default_factory=list)
    exclude_dirs: list[str] = Field(default_factory=lambda: ["docs", "examples", "bench"])
    embedding_provider: Literal["tfidf", "sentence-transformers", "openai", "ollama"] = "tfidf"
    embedding_dim: int = Field(default=256, ge=32, le=3072)
    chunk_strategy: Literal["hybrid", "function", "class", "file"] = "hybrid"
    incremental: bool = True
    include_tests: bool = False


class GodNode(BaseModel):
    id: str
    label: str
    kind: str
    file: str
    degree: int
    community: str


class RepoSummary(BaseModel):
    name: str
    repo_url: str
    commit_sha: str = ""
    files_scanned: int = 0
    chunk_count: int = 0
    vector_count: int = 0
    graph_edges: int = 0
    communities: int = 0
    kv_pages: int = 0
    embedding_provider: str = "tfidf"
    embedding_dim: int = 256
    qdrant_backend: str = "local"
    indexed_at: str = ""
    god_nodes: list[GodNode] = Field(default_factory=list)


class IndexingJobStatus(BaseModel):
    job_id: str
    repo_name: str
    repo_url: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str = ""
    error: str | None = None
    summary: RepoSummary | None = None


class SettingsUpdateRequest(BaseModel):
    llm_provider: Literal["auto", "grounded", "openai", "gemini", "anthropic", "ollama"] | None = None
    llm_model: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    gemini_api_key: str | None = None
    anthropic_api_key: str | None = None
    ollama_host: str | None = None


class SettingsView(BaseModel):
    llm_provider: str
    resolved_provider: str
    active_model: str
    embedding_provider: str
    embedding_dim: int
    qdrant_backend: str
    openai_configured: bool
    gemini_configured: bool
    anthropic_configured: bool
    openai_base_url: str
    ollama_host: str

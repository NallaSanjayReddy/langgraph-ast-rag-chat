"""
Chat Answer Generation Service.

Supports:
  - OpenAI / OpenAI-compatible Chat Completions (Groq, OpenRouter, Together, vLLM, LM Studio)
  - Google Gemini REST API
  - Anthropic Claude Messages API
  - Ollama local chat API
  - Zero-key Grounded AST Synthesizer (default offline fallback so localhost chat works
    immediately with real Hybrid BM25 + Qdrant + AST evidence even without an API key)

Prompt Context Guarantee:
  Only the top-K retrieved AST chunks (`kv_packet`) and short sanitized conversation turns
  are ever passed in prompt context — never the full cloned repository.
"""
from __future__ import annotations

import re
from typing import Iterator

import httpx

from app.config import Settings
from app.repository_manager import GIT_URL_RE
from app.schemas import ChatMessage, LLMOverride, RetrievedChunk

SYSTEM_PROMPT = """You are a senior software architect answering questions strictly about the indexed codebase using ONLY the retrieved AST code chunks provided in the KV-Cache context block.

Rules:
1. Ground every technical claim in the retrieved chunks and cite them inline using bracketed numbers like [1], [2] along with exact `file:Lstart-Lend` references.
2. Explain control flow, class inheritance, and caller/callee relationships directly from the AST metadata when helpful.
3. Never invent classes, functions, parameters, or files that do not appear in the retrieved chunks. If the retrieved chunks do not fully cover part of the question, state clearly what is missing and suggest a sharper symbol or keyword query.
4. Keep explanations clear, concise, and developer-ready with fenced code blocks where appropriate."""


def _sanitize_history(history: list[ChatMessage], max_turns: int = 6) -> list[dict[str, str]]:
    """Strip any embedded git URLs from prior turns and keep prompt history compact."""
    cleaned = []
    for msg in history[-max_turns:]:
        text = GIT_URL_RE.sub("[indexed-repo]", msg.content).strip()
        if text:
            cleaned.append({"role": msg.role, "content": text[:1200]})
    return cleaned


def _resolve_provider_and_credentials(
    settings: Settings, override: LLMOverride | None
) -> tuple[str, str, str, str]:
    """Return (provider, model, api_key, base_url)."""
    req_provider = (override.provider if override and override.provider else settings.llm_provider).lower()

    openai_key = (override.api_key if override and override.api_key and req_provider in ("openai", "auto") else "") or settings.openai_api_key
    gemini_key = (override.api_key if override and override.api_key and req_provider in ("gemini", "auto") else "") or settings.gemini_api_key
    anthropic_key = (override.api_key if override and override.api_key and req_provider in ("anthropic", "auto") else "") or settings.anthropic_api_key

    if req_provider == "auto":
        if openai_key:
            provider = "openai"
        elif gemini_key:
            provider = "gemini"
        elif anthropic_key:
            provider = "anthropic"
        else:
            provider = "grounded"
    else:
        provider = req_provider

    model = (override.model if override and override.model else "") or settings.default_model_for(provider)
    base_url = (override.base_url if override and override.base_url else "").rstrip("/")

    if provider == "openai":
        api_key = (override.api_key if override and override.api_key else "") or settings.openai_api_key
        if not api_key:
            return "grounded", settings.default_model_for("grounded"), "", ""
        return "openai", model, api_key, base_url or settings.openai_base_url

    if provider == "gemini":
        api_key = (override.api_key if override and override.api_key else "") or settings.gemini_api_key
        if not api_key:
            return "grounded", settings.default_model_for("grounded"), "", ""
        return "gemini", model, api_key, base_url or "https://generativelanguage.googleapis.com/v1beta"

    if provider == "anthropic":
        api_key = (override.api_key if override and override.api_key else "") or settings.anthropic_api_key
        if not api_key:
            return "grounded", settings.default_model_for("grounded"), "", ""
        return "anthropic", model, api_key, base_url or "https://api.anthropic.com/v1"

    if provider == "ollama":
        return "ollama", model, "", base_url or settings.ollama_host

    return "grounded", settings.default_model_for("grounded"), "", ""


def synthesize_grounded_answer(
    question: str,
    repo_name: str,
    chunks: list[RetrievedChunk],
    mode: str,
) -> str:
    """
    Zero-key local grounded answer synthesizer built directly from the retrieved
    Qdrant Vector + BM25 + AST Knowledge Graph chunks.
    """
    if not chunks:
        return (
            f"No matching AST chunks were found in **{repo_name}** for `{question}`.\n\n"
            "Try naming a specific class, method, or concept (for example `StateGraph`, `Pregel`, `Command`, `Send`, or `BaseCheckpointSaver`), or switch retrieval mode to **Hybrid RRF**."
        )

    primary = chunks[0]
    lines: list[str] = [
        f"### Grounded AST Answer for `{repo_name}`\n",
        f"Based on **{len(chunks)} retrieved AST chunks** (ranked via **{mode.upper()}** — Qdrant dual vectors + SQLite FTS5 BM25 + AST call/type graph), the primary implementation lives in **`{primary.chunk_id}`** (`{primary.file}:L{primary.start_line}-L{primary.end_line}`) [{primary.citation_index}].",
    ]

    if primary.docstring:
        first_para = primary.docstring.split("\n\n")[0].replace("\n", " ").strip()
        lines.append(f"\n> {first_para} [{primary.citation_index}]")

    lines.append("\n### Key Symbols & Responsibilities\n")
    for ch in chunks[:5]:
        signals = []
        if ch.scores.vector_rank:
            signals.append(f"Vector #{ch.scores.vector_rank} ({ch.scores.vector_score:.2f})")
        if ch.scores.bm25_rank:
            signals.append(f"BM25 #{ch.scores.bm25_rank} ({ch.scores.bm25_score:.1f})")
        if ch.scores.ast_rank:
            signals.append(f"AST #{ch.scores.ast_rank}")
        if ch.scores.expanded_from:
            signals.append(f"1-hop AST neighbor of `{ch.scores.expanded_from.split('.')[-1]}`")
        sig_str = f" — {', '.join(signals)}" if signals else ""

        doc_summary = ""
        if ch.docstring:
            first_line = ch.docstring.splitlines()[0].strip()
            doc_summary = f"\n  {first_line}"

        lines.append(
            f"- **[{ch.citation_index}] `{ch.name}`** (`{ch.kind}` at `{ch.file}:L{ch.start_line}-L{ch.end_line}`{sig_str})\n"
            f"  Signature: `{ch.signature}`{doc_summary}"
        )

    # AST Structural Relationships section
    rel_lines: list[str] = []
    for ch in chunks[:3]:
        parts = []
        if ch.super_types:
            parts.append(f"inherits `{', '.join(ch.super_types[:3])}`")
        if ch.sub_types:
            parts.append(f"subclassed by `{', '.join(s.split('.')[-1] for s in ch.sub_types[:3])}`")
        if ch.super_implementation:
            parts.append(f"overrides `{ch.super_implementation}`")
        if ch.callees:
            parts.append(f"calls `{', '.join(c.split('.')[-1] for c in ch.callees[:4])}`")
        if ch.callers:
            parts.append(f"called by `{', '.join(c.split('.')[-1] for c in ch.callers[:4])}`")
        if parts:
            rel_lines.append(f"- **`{ch.name}`** [{ch.citation_index}]: " + "; ".join(parts) + ".")

    if rel_lines:
        lines.append("\n### AST Call & Type Relationships\n")
        lines.extend(rel_lines)

    # Concise code excerpt from the top-ranked AST chunk
    excerpt_lines = primary.code.splitlines()[:28]
    excerpt = "\n".join(excerpt_lines)
    if len(primary.code.splitlines()) > 28:
        excerpt += "\n# ... (expand chunk [1] in the right-hand inspector for full source)"
    lang_tag = primary.language.lower() if primary.language else "python"
    lines.append(
        f"\n### Primary Implementation Excerpt [{primary.citation_index}]\n"
        f"```{lang_tag}\n{excerpt}\n```"
    )

    # Linked tests & design rationale if present
    test_refs = [t for ch in chunks[:3] for t in ch.tests][:3]
    if test_refs:
        formatted = ", ".join(f"`{t.file}:L{t.line}`" for t in test_refs)
        lines.append(f"\n**Linked tests:** {formatted}")

    lines.append(
        "\n*Running in zero-key Grounded AST Synthesis mode — only the retrieved top-K chunks above entered context. "
        "Open **Settings** to connect OpenAI, Gemini, Anthropic, or Ollama for full generative answers over these same retrieved chunks.*"
    )
    return "\n".join(lines)


class ChatService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def generate_answer(
        self,
        question: str,
        repo_name: str,
        chunks: list[RetrievedChunk],
        kv_packet: str,
        mode: str,
        history: list[ChatMessage],
        override: LLMOverride | None = None,
    ) -> tuple[str, str, str]:
        """Return (answer_markdown, provider_used, model_used)."""
        provider, model, api_key, base_url = _resolve_provider_and_credentials(self.settings, override)
        if provider == "grounded":
            return synthesize_grounded_answer(question, repo_name, chunks, mode), "grounded", model

        clean_history = _sanitize_history(history)
        user_payload = (
            f"Repository: {repo_name}\n"
            f"Retrieval Mode: {mode} (top {len(chunks)} relevant AST chunks only)\n\n"
            f"{kv_packet}\n\n"
            f"Answer the user's question thoroughly and cite chunks as [1], [2], etc.:\n{question}"
        )

        try:
            if provider == "openai":
                answer = self._call_openai(base_url, api_key, model, clean_history, user_payload)
                return answer, "openai", model
            if provider == "gemini":
                answer = self._call_gemini(base_url, api_key, model, clean_history, user_payload)
                return answer, "gemini", model
            if provider == "anthropic":
                answer = self._call_anthropic(base_url, api_key, model, clean_history, user_payload)
                return answer, "anthropic", model
            if provider == "ollama":
                answer = self._call_ollama(base_url, model, clean_history, user_payload)
                return answer, "ollama", model
        except Exception as exc:
            fallback = synthesize_grounded_answer(question, repo_name, chunks, mode)
            notice = f"> **Provider fallback (`{provider}` error: `{exc}`):** Falling back to local Grounded AST Synthesis.\n\n"
            return notice + fallback, f"grounded (fallback from {provider})", model

        return synthesize_grounded_answer(question, repo_name, chunks, mode), "grounded", model

    def stream_tokens(self, answer: str) -> Iterator[str]:
        """Yield clean line-sized chunks for responsive, low-overhead SSE streaming."""
        for line in answer.splitlines(keepends=True):
            yield line

    @staticmethod
    def _call_openai(
        base_url: str, api_key: str, model: str, history: list[dict], user_payload: str
    ) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user_payload}]
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": messages, "temperature": 0.15},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _call_gemini(
        base_url: str, api_key: str, model: str, history: list[dict], user_payload: str
    ) -> str:
        contents = []
        for h in history:
            role = "model" if h["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": h["content"]}]})
        contents.append({"role": "user", "parts": [{"text": user_payload}]})
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{base_url}/models/{model}:generateContent",
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json={
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.15},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()

    @staticmethod
    def _call_anthropic(
        base_url: str, api_key: str, model: str, history: list[dict], user_payload: str
    ) -> str:
        messages = [*history, {"role": "user", "content": user_payload}]
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{base_url}/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 2048,
                    "temperature": 0.15,
                    "system": SYSTEM_PROMPT,
                    "messages": messages,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text").strip()

    @staticmethod
    def _call_ollama(base_url: str, model: str, history: list[dict], user_payload: str) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user_payload}]
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{base_url}/api/chat",
                json={"model": model, "messages": messages, "stream": False},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()

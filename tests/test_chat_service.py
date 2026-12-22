"""Unit tests for app.chat_service ChatService, provider resolution, and grounded synthesis."""
from __future__ import annotations

from pathlib import Path

from app.chat_service import (
    ChatService,
    _resolve_provider_and_credentials,
    _sanitize_history,
    synthesize_grounded_answer,
)
from app.config import Settings
from app.schemas import ChatMessage, LLMOverride, RetrievedChunk, ScoreBreakdown, TestLink as ChunkTestLink


def _make_chunk(
    citation_index: int = 1,
    name: str = "compile",
    lines: int = 5,
    super_impl: str | None = None,
    with_tests: bool = False,
) -> RetrievedChunk:
    code = "\n".join(f"    line_{i} = {i}" for i in range(lines))
    return RetrievedChunk(
        citation_index=citation_index,
        chunk_id=f"pkg.state.{name}",
        name=name,
        kind="method",
        language="Python",
        file="pkg/state.py",
        start_line=10,
        end_line=10 + lines,
        signature=f"def {name}(self):",
        docstring="Compile graph into Pregel.\n\nDetailed notes.",
        code=code,
        super_types=["BaseGraph"],
        sub_types=["pkg.state.SubGraph"],
        super_implementation=super_impl,
        callers=["pkg.app.main"],
        callees=["pkg.pregel.run"],
        tests=[ChunkTestLink(test_id="tests.test_state.test_compile", file="tests/test_state.py", line=7, link="direct_call")]
        if with_tests
        else [],
        scores=ScoreBreakdown(
            rrf_score=0.05,
            vector_score=0.82,
            vector_rank=1,
            bm25_score=14.2,
            bm25_rank=2,
            ast_score=18.0,
            ast_rank=1,
            expanded_from="pkg.state.StateGraph",
        ),
    )


def test_sanitizeHistory_messagesWithGitUrlsAndBlanks_replacesUrlsAndDropsEmpty():
    # Given
    history = [
        ChatMessage(role="user", content="Check https://github.com/langchain-ai/langgraph please"),
        ChatMessage(role="assistant", content="   "),
        ChatMessage(role="assistant", content="Answered cleanly."),
    ]

    # When
    actual_cleaned = _sanitize_history(history)

    # Then
    assert len(actual_cleaned) == 2
    assert actual_cleaned[0]["content"] == "Check [indexed-repo] please"
    assert actual_cleaned[1]["content"] == "Answered cleanly."


def test_resolveProvider_autoPriorityAndMissingKeyFallbacks_resolvesExpectedProvider(tmp_path: Path):
    # Given / When / Then: auto picks openai -> gemini -> anthropic -> grounded
    s_openai = Settings(data_dir=tmp_path, llm_provider="auto", openai_api_key="ok", gemini_api_key="gk")
    assert _resolve_provider_and_credentials(s_openai, None)[0] == "openai"

    s_gemini = Settings(data_dir=tmp_path, llm_provider="auto", openai_api_key="", gemini_api_key="gk", anthropic_api_key="ak")
    assert _resolve_provider_and_credentials(s_gemini, None)[0] == "gemini"

    s_anth = Settings(data_dir=tmp_path, llm_provider="auto", openai_api_key="", gemini_api_key="", anthropic_api_key="ak")
    assert _resolve_provider_and_credentials(s_anth, None)[0] == "anthropic"

    s_none = Settings(data_dir=tmp_path, llm_provider="auto", openai_api_key="", gemini_api_key="", anthropic_api_key="")
    assert _resolve_provider_and_credentials(s_none, None)[0] == "grounded"

    # Explicit providers missing API keys fall back to grounded
    for missing_prov in ("openai", "gemini", "anthropic"):
        actual_prov, _, _, _ = _resolve_provider_and_credentials(s_none, LLMOverride(provider=missing_prov))
        assert actual_prov == "grounded"

    # Ollama needs no API key
    actual_ollama = _resolve_provider_and_credentials(s_none, LLMOverride(provider="ollama", model="llama3.2"))
    assert actual_ollama[0] == "ollama"
    assert actual_ollama[1] == "llama3.2"


def test_synthesizeGroundedAnswer_emptyChunks_returnsHelpfulGuidance():
    # When
    actual_answer = synthesize_grounded_answer("unknown symbol", "langgraph", [], "hybrid")

    # Then
    assert "No matching AST chunks were found" in actual_answer
    assert "langgraph" in actual_answer


def test_synthesizeGroundedAnswer_chunkWithOverrideLongCodeAndTests_rendersAllSections():
    # Given
    chunk = _make_chunk(lines=35, super_impl="pkg.base.BaseGraph.compile", with_tests=True)

    # When
    actual_answer = synthesize_grounded_answer("How does compile work?", "langgraph", [chunk], "hybrid")

    # Then
    assert "overrides `pkg.base.BaseGraph.compile`" in actual_answer
    assert "expand chunk [1] in the right-hand inspector" in actual_answer
    assert "**Linked tests:** `tests/test_state.py:L7`" in actual_answer


def _install_fake_httpx_client(monkeypatch, response_json: dict, capture: dict, should_raise: Exception | None = None):
    class FakeResponse:
        def raise_for_status(self):
            if should_raise is not None:
                raise should_raise

        def json(self):
            return response_json

    class FakeClient:
        def __init__(self, timeout: float):
            capture["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url: str, **kwargs):
            capture["url"] = url
            capture["kwargs"] = kwargs
            return FakeResponse()

    monkeypatch.setattr("app.chat_service.httpx.Client", FakeClient)


def test_generateAnswer_openaiProvider_callsChatCompletionsAndReturnsAnswer(tmp_path: Path, monkeypatch):
    # Given
    capture: dict = {}
    _install_fake_httpx_client(
        monkeypatch,
        {"choices": [{"message": {"content": "OpenAI grounded reply [1]"}}]},
        capture,
    )
    settings = Settings(data_dir=tmp_path, llm_provider="openai", openai_api_key="sk-test")
    service = ChatService(settings)
    history = [ChatMessage(role="user", content="Prev question")]

    # When
    actual_answer, actual_provider, actual_model = service.generate_answer(
        "Explain compile", "langgraph", [_make_chunk()], "KV_PACKET", "hybrid", history
    )

    # Then
    assert actual_answer == "OpenAI grounded reply [1]"
    assert actual_provider == "openai"
    assert actual_model == "gpt-4o-mini"
    assert capture["url"].endswith("/chat/completions")


def test_generateAnswer_geminiProvider_callsGenerateContentWithHistory(tmp_path: Path, monkeypatch):
    # Given
    capture: dict = {}
    _install_fake_httpx_client(
        monkeypatch,
        {"candidates": [{"content": {"parts": [{"text": "Gemini "}, {"text": "reply [1]"}]}}]},
        capture,
    )
    settings = Settings(data_dir=tmp_path, llm_provider="gemini", gemini_api_key="gem-key")
    service = ChatService(settings)
    history = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello"),
    ]

    # When
    actual_answer, actual_provider, _ = service.generate_answer(
        "Explain compile", "langgraph", [_make_chunk()], "KV_PACKET", "hybrid", history
    )

    # Then
    assert actual_answer == "Gemini reply [1]"
    assert actual_provider == "gemini"
    assert ":generateContent" in capture["url"]
    roles = [c["role"] for c in capture["kwargs"]["json"]["contents"]]
    assert roles == ["user", "model", "user"]


def test_generateAnswer_anthropicProvider_callsMessagesEndpoint(tmp_path: Path, monkeypatch):
    # Given
    capture: dict = {}
    _install_fake_httpx_client(
        monkeypatch,
        {"content": [{"type": "text", "text": "Claude reply [1]"}, {"type": "other", "text": "ignored"}]},
        capture,
    )
    settings = Settings(data_dir=tmp_path, llm_provider="anthropic", anthropic_api_key="ant-key")
    service = ChatService(settings)

    # When
    actual_answer, actual_provider, _ = service.generate_answer(
        "Explain compile", "langgraph", [_make_chunk()], "KV_PACKET", "hybrid", []
    )

    # Then
    assert actual_answer == "Claude reply [1]"
    assert actual_provider == "anthropic"
    assert capture["url"].endswith("/messages")


def test_generateAnswer_ollamaProvider_callsLocalChatEndpoint(tmp_path: Path, monkeypatch):
    # Given
    capture: dict = {}
    _install_fake_httpx_client(
        monkeypatch,
        {"message": {"content": "Ollama local reply [1]"}},
        capture,
    )
    settings = Settings(data_dir=tmp_path, llm_provider="ollama")
    service = ChatService(settings)

    # When
    actual_answer, actual_provider, _ = service.generate_answer(
        "Explain compile", "langgraph", [_make_chunk()], "KV_PACKET", "hybrid", []
    )

    # Then
    assert actual_answer == "Ollama local reply [1]"
    assert actual_provider == "ollama"
    assert capture["url"].endswith("/api/chat")


def test_generateAnswer_providerHttpError_fallsBackToGroundedWithNotice(tmp_path: Path, monkeypatch):
    # Given
    capture: dict = {}
    _install_fake_httpx_client(monkeypatch, {}, capture, should_raise=RuntimeError("503 upstream down"))
    settings = Settings(data_dir=tmp_path, llm_provider="openai", openai_api_key="sk-test")
    service = ChatService(settings)

    # When
    actual_answer, actual_provider, _ = service.generate_answer(
        "Explain compile", "langgraph", [_make_chunk()], "KV_PACKET", "hybrid", []
    )

    # Then
    assert actual_provider == "grounded (fallback from openai)"
    assert "Provider fallback (`openai` error: `503 upstream down`)" in actual_answer
    assert "Grounded AST Answer for `langgraph`" in actual_answer

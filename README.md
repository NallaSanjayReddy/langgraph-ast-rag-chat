# AST RAG Code Atlas — Hybrid BM25 + Qdrant Vector + AST Knowledge Graph Chat

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Vector%20DB-Qdrant%20Dual%20Vectors-DC244C" alt="Qdrant Vector DB" />
  <img src="https://img.shields.io/badge/Lexical-SQLite%20FTS5%20BM25-003B57?logo=sqlite&logoColor=white" alt="SQLite FTS5 BM25" />
  <img src="https://img.shields.io/badge/Coverage-100%25-brightgreen" alt="100% Test Coverage" />
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" />
</p>

A localhost codebase Q&A chat application that answers questions over any Git repository — demonstrated with **[`langchain-ai/langgraph`](https://github.com/langchain-ai/langgraph)** — using **3-way Hybrid RAG**:

1. **AST Symbol Chunking & Knowledge Graph** (classes, methods, functions, full signatures including keyword-only args, inheritance, callers/callees, overrides, communities, and KV-Cache PagedAttention pages)
2. **SQLite FTS5 BM25** (column-weighted lexical search with camelCase / PascalCase / snake_case identifier expansion)
3. **Qdrant Vector Database** (dual named cosine vectors: `nlp` documentation/structure + `code` source implementation)

> **Ephemeral Clone & Strict Prompt-Context Isolation:** Paste any GitHub/GitLab URL directly in the chat box or the **Index Git URL** modal. The server shallow-clones it into a temporary directory, indexes its AST chunks into Qdrant + SQLite BM25, and **immediately deletes the cloned git repository from disk**. During Q&A, **only the top-K relevant retrieved AST chunks** enter the prompt context — never the raw repository.

---

## UI Showcase

### 1. Hybrid Q&A Chat + Retrieved AST Chunks & Signal Decomposition
Ask a question about **LangGraph** (or paste any other Git URL directly in chat) to get a cited answer with inline `[1]`, `[2]` pills synced to the right-hand **Retrieved chunks** inspector — complete with per-chunk **Qdrant Vector**, **BM25**, **AST Graph degree**, **KV-Page**, full Python signatures, inheritance/caller links, collapsed source toggles, and a **Context Budget** bar (`6 / 3,001 AST chunks (0.2%) · Git clone deleted`).

![AST RAG Code Atlas — Hybrid Chat and Retrieved AST Chunks Inspector](./assets/ui-hybrid-chat-and-chunks.png)

### 2. Interactive AST Call & Inheritance Subgraph + Grounded Code Excerpts
Switch to the **AST graph** tab to explore the 1-hop AST call and inheritance neighborhood around the retrieved symbols (`StateGraph`, `add_node`, `compile`, `CompiledStateGraph`, `Pregel`, `MessageGraph`, `ToolNode`, `ChannelWrite`), with `EXTRACTED` (solid) vs `INFERRED` (dashed) confidence edges and live retrieval latency badges (`vector 83.69ms`, `bm25 23.92ms`, `total 151.96ms`).

![AST RAG Code Atlas — Interactive AST Call and Inheritance Graph](./assets/ui-ast-graph-and-code.png)

---

## Architecture

```mermaid
flowchart LR
    U["User Chat on localhost:8000\n(Question or Git URL + Question)"] --> API["FastAPI SSE Chat API\n(/api/chat/stream)"]
    API -->|Git URL detected| CLONE["Ephemeral git clone --depth 1\n(temp dir deleted in finally:)"]
    CLONE --> AST["AST & Knowledge Graph Engine\n(symbols, full signatures, calls, types)"]
    AST --> QDRANT[("Qdrant Vector DB\nDual Named Vectors: nlp + code")]
    AST --> BM25[("SQLite FTS5 BM25\nIdentifier-Expanded Lexical Store")]
    AST --> GRAPH[("AST Knowledge Graph\nEXTRACTED / INFERRED / AMBIGUOUS")]

    API -->|Sanitized Question Only| HYB["3-Way Hybrid RRF Engine\nVector + BM25 + AST + 1-Hop Expand"]
    QDRANT --> HYB
    BM25 --> HYB
    GRAPH --> HYB

    HYB --> KV["KV-Cache PagedAttention Packer\n(Top-K Relevant Chunks Only)"]
    KV --> LLM["Answer Synthesizer\n(Grounded Local / OpenAI / Gemini / Anthropic / Ollama)"]
    LLM --> UI["Split-Pane Engineering Workbench\nCited Answer + Score Badges + SVG AST Graph + KV Context"]
```

---

## Key Features

- **Chat-Driven Ephemeral Git Indexing:** Paste `https://github.com/langchain-ai/langgraph How does StateGraph compile into Pregel?` (or any GitHub/GitLab URL) directly into chat. The backend clones it into a temp directory, indexes AST + BM25 + Qdrant, deletes the clone immediately, strips the URL from prompt history, and answers using only the top-K retrieved chunks.
- **3-Way Hybrid Reciprocal Rank Fusion (`hybrid` | `vector` | `bm25` | `ast`):**
  - **Qdrant Vector DB (`app/vector_store.py`):** Dual named cosine vectors (`nlp` + `code`). Uses fast local in-memory Qdrant with compact `float32` `.npz` disk snapshots out of the box (zero Docker required, ~0.5s upsert for 3,000 chunks) and switches seamlessly to an external Qdrant server when `QDRANT_URL` is configured.
  - **SQLite FTS5 BM25 (`app/bm25_store.py`):** Field-weighted `bm25()` with camelCase/PascalCase/snake_case splitting so prose queries match exact code identifiers cleanly.
  - **AST Structural & 1-Hop Graph Expansion (`app/ast_engine.py`, `app/hybrid_rag.py`):** Exact symbol/signature matching, graph centrality bonus, and optional 1-hop `EXTRACTED` caller/callee/inheritance expansion.
- **Multi-Language Support:** Native Python `ast` extraction (full signatures via `ast.unparse(node.args)`, docstrings, decorators, calls, inheritance, overrides, rationale comments) plus generic parser support for Java, TypeScript, JavaScript, Go, Rust, Kotlin, C#, and PHP.
- **Zero-Key Local Mode + Pluggable LLMs:** Works immediately on `localhost` with no API keys via the built-in **Grounded AST Synthesizer**, and upgrades anytime via **Settings** (or `.env`) to **OpenAI / OpenAI-compatible**, **Google Gemini**, **Anthropic Claude**, or **Ollama**.
- **Corporate Proxy Ready on Windows:** Automatically honors `HTTPS_PROXY`/`HTTP_PROXY` from the shell or `.env`, and falls back to Windows Internet Settings (`ProxyServer` / PAC) when `git clone` runs from a plain `cmd.exe` without proxy env vars.

---

## Benchmarks (`langchain-ai/langgraph`)

| Metric | Value |
| :--- | :--- |
| **End-to-end remote GitHub clone → AST → BM25 → Qdrant → delete clone** | **`~15–17s`** (`223` production files, `3,001` AST chunks, `8,604` graph edges) |
| **Qdrant dual-vector local upsert (`3,000` chunks)** | **`~0.54s`** (`float32` `.npz` snapshot persistence) |
| **Warm 3-way Hybrid Retrieval (`Vector` + `BM25` + `AST`)** | **`~112–152 ms`** (`vector ~84ms`, `bm25 ~11–24ms`, `ast ~9ms`) |
| **Prompt context sent per turn (default `top_k=6`)** | **`0.2%` of repo** (`6 / 3,001` chunks; raw git clone deleted) |

---

## Installation & Quick Start

### Prerequisites
- **Python 3.11+** (`python --version`)
- **Git** on `PATH` (`git --version`)

### 1. Clone & Install

#### Windows (PowerShell)
```powershell
git clone https://github.com/NallaSanjayReddy/langgraph-ast-rag-chat.git
cd langgraph-ast-rag-chat

# Option A — One-command launcher (creates .venv, installs deps, starts server)
.\start.ps1

# Option B — Manual setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### Windows (`cmd.exe`)
```cmd
git clone https://github.com/NallaSanjayReddy/langgraph-ast-rag-chat.git
cd langgraph-ast-rag-chat
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

#### macOS / Linux
```bash
git clone https://github.com/NallaSanjayReddy/langgraph-ast-rag-chat.git
cd langgraph-ast-rag-chat
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Optional) Pre-Index LangGraph from CLI

You can skip this step and simply paste `https://github.com/langchain-ai/langgraph` directly into the chat UI, or pre-index it via CLI first:

```bash
# Fast production-first index (skips tests/ by default; pass --include-tests to include test files)
python scripts/index_langgraph.py --repo https://github.com/langchain-ai/langgraph
```

### 3. Start the Localhost Chat Server

```bash
python run.py
```
*(Note: `run.py` automatically delegates to the project's `.venv` if invoked with global `python`.)*

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## Configuration (Optional LLM Providers & Embeddings)

Copy `.env.example` to `.env` if you want persistent environment settings, or configure your LLM provider per session from the **Settings** button in the top-right corner of the UI:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_HOST` / `APP_PORT` | `127.0.0.1` / `8000` | Localhost bind address and port |
| `LLM_PROVIDER` | `auto` | `auto`, `grounded` (zero-key local), `openai`, `gemini`, `anthropic`, or `ollama` |
| `LLM_MODEL` | provider default | Optional model override (e.g. `gpt-4o-mini`, `gemini-2.5-flash`, `claude-sonnet-4-20250514`, `qwen2.5-coder:7b`) |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI or any OpenAI-compatible endpoint (Groq, OpenRouter, Together, vLLM, LM Studio) |
| `GEMINI_API_KEY` | — | Google Gemini API key |
| `ANTHROPIC_API_KEY` | — | Anthropic Claude API key |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama endpoint |
| `EMBEDDING_PROVIDER` | `tfidf` | `tfidf` (zero-key offline default), `sentence-transformers`, `openai`, or `ollama` |
| `QDRANT_URL` / `QDRANT_API_KEY` | empty (local embedded) | Set `QDRANT_URL=http://localhost:6333` to use an external/Docker Qdrant server |
| `HTTPS_PROXY` / `HTTP_PROXY` | auto-detected on Windows | Optional proxy for `git clone` on corporate networks |

---

## Optional: Run with Docker Compose (External Qdrant Server)

```bash
cp .env.example .env
# Optionally add OPENAI_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY to .env
docker compose up --build
```

Then open **[http://localhost:8000](http://localhost:8000)**.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Split-pane Chat & AST Evidence Workbench UI |
| `GET` | `/api/health` | Service status, active Qdrant backend, LLM provider, indexed repos |
| `GET` | `/api/repos` | List indexed repositories with AST, Qdrant, and God Node stats |
| `DELETE` | `/api/repos/{repo}` | Remove an indexed repository and its Qdrant collection |
| `POST` | `/api/repos/index` | Start async ephemeral clone → AST RAG → Qdrant + BM25 indexing job |
| `GET` | `/api/jobs/{job_id}` | Poll background indexing stage progress |
| `POST` | `/api/search` | Direct `hybrid` / `vector` / `bm25` / `ast` retrieval over an indexed repo |
| `GET` | `/api/repos/{repo}/symbol?q=...` | Inspect AST callers, callees, inheritance, and code for any symbol |
| `POST` | `/api/chat` | JSON Q&A (auto-detects Git URL in prompt, clones ephemerally, deletes clone) |
| `POST` | `/api/chat/stream` | SSE streaming Q&A with real-time clone/index/retrieval progress events |
| `GET` / `POST` | `/api/settings` | Inspect or update session LLM provider/model/credentials |

---

## Project Structure

```text
langgraph-ast-rag-chat/
├── app/
│   ├── ast_engine.py          # Python AST & multi-language parser, Knowledge Graph, dual embeddings, KV pages
│   ├── vector_store.py        # Qdrant dual-vector DB (local fast .npz + remote QDRANT_URL)
│   ├── bm25_store.py          # SQLite FTS5 identifier-expanded BM25 lexical store
│   ├── hybrid_rag.py          # 3-way Hybrid RRF engine, 1-hop AST expansion, KV prefix packer
│   ├── repository_manager.py  # Ephemeral git clone, OS proxy detection, auto-cleanup, job tracker
│   ├── chat_service.py        # Grounded AST Synthesizer + OpenAI / Gemini / Anthropic / Ollama
│   ├── config.py              # Environment / .env settings
│   ├── schemas.py             # Pydantic v2 models
│   └── main.py                # FastAPI REST + SSE streaming app
├── static/
│   ├── index.html             # Workbench layout & Full view / Settings / Index modals
│   ├── styles.css             # Responsive split-pane styling & retrieval signal tokens
│   └── app.js                 # SSE client, clickable citations, SVG AST graph, evidence cards
├── scripts/
│   └── index_langgraph.py     # CLI ephemeral repository indexer
├── tests/
│   ├── test_api.py
│   ├── test_ast_and_hybrid_rag.py
│   ├── test_ast_engine.py
│   ├── test_bm25_store.py
│   ├── test_chat_service.py
│   ├── test_config.py
│   ├── test_hybrid_rag.py
│   ├── test_repository_manager.py
│   └── test_vector_store.py
├── assets/
│   ├── ui-hybrid-chat-and-chunks.png
│   └── ui-ast-graph-and-code.png
├── run.py                     # Auto-.venv localhost launcher
├── start.ps1                  # One-command Windows PowerShell launcher
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Running Tests (100% Coverage Gate)

`pyproject.toml` and GitHub Actions CI enforce `--cov=app --cov-fail-under=100`:

```bash
pytest -v
```

---

## License

MIT — see [LICENSE](./LICENSE).

# LangGraph AST RAG Chat — Hybrid BM25 + Qdrant Vector + AST Knowledge Graph

A standalone, localhost-ready codebase Q&A chat application built on **AST-aware code chunking**, **SQLite FTS5 BM25 lexical search**, **Qdrant dual-vector database (`nlp` + `code` embeddings)**, and **AST Knowledge Graph Reciprocal Rank Fusion (RRF)** — showcasing **`langchain-ai/langgraph`** as the default example and letting you paste **any GitHub/GitLab repository URL directly in chat** to ephemerally clone, index, and query it.

> **Zero raw-repo prompt bloat & zero clone retention:** Whenever you paste a Git URL in chat (or in the Index dialog), the backend shallow-clones it into an ephemeral temporary directory, builds the AST + BM25 + Qdrant vector index, and **immediately deletes the temporary git clone from disk**. During Q&A, **only the top-K relevant retrieved AST chunks** enter the prompt context — never the full git repository.

---

## Architecture

```mermaid
flowchart LR
    U["User Chat on localhost:8000\n(Question or Git URL + Question)"] --> API["FastAPI SSE Chat API"]
    API -->|Git URL detected| CLONE["Ephemeral git clone --depth 1\n(temp dir — deleted immediately)"]
    CLONE --> AST["AST & Knowledge Graph Parser\n(classes, methods, calls, inheritance, tests)"]
    AST --> QDRANT[("Qdrant Vector DB\nDual Named Vectors: nlp + code")]
    AST --> BM25[("SQLite FTS5 BM25\nIdentifier-Expanded Lexical Index")]
    AST --> GRAPH[("AST Knowledge Graph\nEXTRACTED / INFERRED / AMBIGUOUS")]

    API -->|Clean Question Only| HYB["3-Way Hybrid RRF Engine\nVector + BM25 + AST + 1-Hop Graph"]
    QDRANT --> HYB
    BM25 --> HYB
    GRAPH --> HYB

    HYB --> KV["KV-Cache Prefix-Stable Packer\n(Top-K Relevant Chunks Only)"]
    KV --> LLM["Chat Synthesizer\n(Grounded Local / OpenAI / Gemini / Anthropic / Ollama)"]
    LLM --> UI["Split-Pane Engineering Workbench\nCited Answer + Score Bars + SVG AST Graph + KV Context"]
```

---

## Key Features

- **Paste Any Git URL Directly in Chat:** Send `https://github.com/langchain-ai/langgraph How does StateGraph compile into Pregel?` (or just a repo URL) directly in the chat box. The server clones it ephemerally, indexes AST symbols + Qdrant dual vectors + BM25 FTS5, deletes the temporary clone, strips the URL from prompt context, and streams the grounded answer.
- **3-Way Hybrid Search (RRF):**
  1. **Qdrant Vector Database (`app/vector_store.py`):** Dual named cosine vectors per AST chunk (`nlp` documentation/structure + `code` source implementation). Runs **embedded locally with zero Docker required** (in-memory Qdrant + fast `float32` `.npz` disk snapshots for sub-second upserts), or connects to a Qdrant server via `QDRANT_URL`.
  2. **SQLite FTS5 BM25 (`app/bm25_store.py`):** Column-weighted BM25 with camelCase/PascalCase/snake_case identifier expansion so natural-language queries match exact symbol names (`StateGraph`, `add_conditional_edges`, `BaseCheckpointSaver`).
  3. **AST Structural & Knowledge Graph (`app/ast_engine.py`, `app/hybrid_rag.py`):** Exact symbol/signature scoring, graph centrality bonus, and optional 1-hop `EXTRACTED` caller/callee/inheritance expansion.
- **Transparent Evidence & Prompt Context Inspector:**
  - Click any inline `[1]`, `[2]` citation in an answer to jump straight to the matching AST chunk with line numbers, GitHub source link, and per-signal **Vector / BM25 / AST** rank badges.
  - Explore the live **SVG AST Call & Inheritance Subgraph** around retrieved symbols.
  - Inspect the exact **Prompt Context (KV-Cache PagedAttention packet)** and **Context Budget bar** proving only the top-K chunks entered prompt context.
- **Works Immediately with Zero API Keys + Pluggable LLMs:**
  - Built-in **Grounded AST Synthesizer** answers right away out of the box on `localhost:8000` with zero keys.
  - Open **Settings** (or configure `.env`) to connect **OpenAI / OpenAI-compatible**, **Google Gemini**, **Anthropic Claude**, or **Ollama** over the exact same retrieved AST chunks.

---

## Quick Start (Localhost, Zero Docker)

```bash
# 1. Clone this repository
git clone <your-repo-url>
cd langgraph-ast-rag-chat

# 2. Create virtual environment and install dependencies
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 3. (Optional) Pre-index LangGraph from GitHub (ephemeral clone deleted automatically; skips tests/ by default for speed — pass --include-tests to index test suites too)
python scripts/index_langgraph.py --repo https://github.com/langchain-ai/langgraph

# 4. Launch localhost chat server
python run.py
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## Optional: Run with Docker Compose (External Qdrant Server)

```bash
cp .env.example .env
# Optionally set OPENAI_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY in .env
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Localhost split-pane chat & AST evidence workbench UI |
| `GET` | `/api/health` | Service health, active Qdrant backend, LLM provider, indexed repos |
| `GET` | `/api/repos` | List indexed repositories with AST, Qdrant, and God Node stats |
| `POST` | `/api/repos/index` | Start async ephemeral clone → AST RAG → Qdrant + BM25 job |
| `GET` | `/api/jobs/{job_id}` | Poll background indexing stage progress |
| `POST` | `/api/search` | Direct `hybrid` / `vector` / `bm25` / `ast` retrieval over a repo |
| `GET` | `/api/repos/{repo}/symbol?q=...` | Inspect AST callers, callees, inheritance, and linked tests for a symbol |
| `POST` | `/api/chat` | JSON Q&A (auto-detects Git URL in message, clones ephemerally, deletes clone) |
| `POST` | `/api/chat/stream` | SSE streaming Q&A with real-time clone/index/retrieval stage events |
| `GET` / `POST` | `/api/settings` | Inspect or update session LLM provider/model/credentials |

---

## Running Tests

```bash
pytest -v
```

---

## License

MIT — see [LICENSE](./LICENSE).

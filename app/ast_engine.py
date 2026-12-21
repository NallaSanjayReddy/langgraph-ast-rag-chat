"""
AST Codebase Parser, Knowledge Graph, Dual Embedding & KV-Cache/PagedAttention Indexer.

Adapted and extended from codebase-ast-rag-indexer (v3.0):
  - Python native `ast` extraction (classes, methods, functions, async functions, decorators,
    signatures, full docstrings, inheritance, type annotations, call edges, rationale notes).
  - Multi-language fallback parser (TypeScript, JavaScript, Java, Go, Rust, Kotlin, C#, PHP).
  - Confidence-tagged Knowledge Graph (EXTRACTED / INFERRED / AMBIGUOUS), production-isolated
    subsystem communities, God Nodes, import-cycle detection, and test traceability.
  - Dual NLP + Code dense embeddings (zero-dependency offline TF-IDF subword projection with
    separate NLP/Code IDF vocabularies, plus pluggable sentence-transformers, OpenAI, Ollama).
  - Canonical KV-Cache prefix-stable PagedAttention virtual token pages.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA_VERSION = "3.1.0"

DEFAULT_SKIP_DIRS = {
    ".git", "node_modules", "target", "build", "dist", "out", ".gradle",
    ".idea", ".vscode", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
    "vendor", ".next", ".nuxt", "coverage", ".ruff_cache", ".tox",
}

CODE_EXTS = {".py", ".java", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".kt", ".cs", ".php"}

LANG_FAMILY = {
    ".py": "python", ".java": "jvm", ".kt": "jvm",
    ".ts": "js", ".tsx": "js", ".js": "js", ".jsx": "js",
    ".go": "go", ".rs": "rust", ".cs": "dotnet", ".php": "php",
}

BUILTIN_NOISE = frozenset({
    "str", "int", "float", "bool", "bytes", "list", "dict", "set", "tuple", "object",
    "Exception", "ValueError", "TypeError", "KeyError", "RuntimeError", "Path", "Any",
    "Optional", "List", "Dict", "Set", "Tuple", "Union", "Callable", "Enum", "ABC",
    "Mock", "MagicMock", "AsyncMock", "TestCase", "String", "Integer", "Boolean",
    "Object", "Error", "Promise", "Array", "Record", "Map", "len", "print", "super",
    "isinstance", "getattr", "setattr", "hasattr", "range", "enumerate", "zip",
    "__init__", "__repr__", "__str__", "__eq__", "__hash__", "__len__", "__iter__",
})

RATIONALE_RE = re.compile(r"(?:#|//)\s*(WHY|NOTE|ADR|DECISION|INVARIANT)\s*:\s*(.+)", re.IGNORECASE)

_ST_MODEL_CACHE: dict[str, object] = {}


def est_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4.0))


def sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def split_identifier(token: str) -> list[str]:
    """Split camelCase, PascalCase, and snake_case identifiers into lowercase sub-tokens."""
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", token)
    s2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s1)
    return [part.lower() for part in s2.split("_") if len(part) >= 2]


def expand_identifiers_for_bm25(text: str) -> str:
    """Append split camelCase/snake_case tokens so BM25 matches both exact symbols and prose."""
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
    extras: list[str] = []
    seen = set()
    for tok in raw:
        parts = split_identifier(tok)
        if len(parts) > 1:
            for p in parts:
                if p not in seen:
                    seen.add(p)
                    extras.append(p)
    if not extras:
        return text
    return f"{text} {' '.join(extras)}"


def tokenize_code_and_text(text: str) -> list[str]:
    """Identifier-aware tokenizer splitting camelCase, PascalCase, snake_case, and adding 3-grams."""
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", text)
    tokens: list[str] = []
    for tok in raw:
        low = tok.lower()
        if len(low) >= 2:
            tokens.append(low)
        parts = split_identifier(tok)
        for p in parts:
            if p != low:
                tokens.append(p)
            if len(p) >= 4:
                for i in range(len(p) - 2):
                    tokens.append("3g:" + p[i : i + 3])
    return tokens


def embed_tfidf_batch(texts: list[str], dim: int = 256) -> tuple[list[list[float]], dict[str, float]]:
    """Fast deterministic dense L2-normalized TF-IDF hashed-projection embeddings (pre-hashed vocab)."""
    doc_tokens = [tokenize_code_and_text(t) for t in texts]
    n_docs = max(1, len(doc_tokens))
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1
    idf = {t: round(math.log((n_docs + 1.0) / (c + 1.0)) + 1.0, 4) for t, c in df.items()}

    # Pre-hash each unique vocabulary token once instead of hashing per occurrence across all chunks
    tok_proj: dict[str, tuple[int, float]] = {}
    for tok, w_idf in idf.items():
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        tok_proj[tok] = (idx, sign * w_idf)

    vectors: list[list[float]] = []
    for toks in doc_tokens:
        vec = [0.0] * dim
        if toks:
            tf = Counter(toks)
            inv_total = 1.0 / len(toks)
            for tok, cnt in tf.items():
                idx, signed_idf = tok_proj[tok]
                vec[idx] += (cnt * inv_total) * signed_idf
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                inv_norm = 1.0 / norm
                vec = [round(v * inv_norm, 5) for v in vec]
        vectors.append(vec)
    return vectors, idf


def embed_query_tfidf(query: str, dim: int, idf: dict[str, float]) -> list[float]:
    toks = tokenize_code_and_text(query)
    vec = [0.0] * dim
    tf = Counter(toks)
    total = max(1, len(toks))
    for tok, cnt in tf.items():
        w = (cnt / total) * float(idf.get(tok, 1.5))
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign * w
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 1e-12 else vec


def _get_sentence_transformer(model_name: str):
    if model_name not in _ST_MODEL_CACHE:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _ST_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _ST_MODEL_CACHE[model_name]


def embed_texts(
    texts: list[str],
    provider: str = "tfidf",
    dim: int = 256,
    model: str = "",
) -> tuple[list[list[float]], int, dict]:
    """Pluggable embedding engine supporting offline TF-IDF, sentence-transformers, OpenAI, and Ollama."""
    if not texts or provider == "none":
        return [], 0, {}

    if provider == "tfidf":
        vecs, idf = embed_tfidf_batch(texts, dim=dim)
        return vecs, dim, {"idf_vocab_size": len(idf), "idf": idf}

    if provider == "sentence-transformers":
        m_name = model or "all-MiniLM-L6-v2"
        st = _get_sentence_transformer(m_name)
        arr = st.encode(texts, normalize_embeddings=True)
        vecs = [[round(float(x), 5) for x in row] for row in arr]
        return vecs, len(vecs[0]) if vecs else 384, {"model": m_name}

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY must be set for embedding_provider='openai'")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        m_name = model or "text-embedding-3-small"
        vecs = []
        for i in range(0, len(texts), 64):
            batch = [t[:6000] for t in texts[i : i + 64]]
            req = urllib.request.Request(
                f"{base_url}/embeddings",
                data=json.dumps({"model": m_name, "input": batch}).encode("utf-8"),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for item in data["data"]:
                    vecs.append([round(float(x), 5) for x in item["embedding"]])
        return vecs, len(vecs[0]) if vecs else 1536, {"model": m_name}

    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        m_name = model or "nomic-embed-text"
        vecs = []
        for t in texts:
            req = urllib.request.Request(
                f"{host}/api/embeddings",
                data=json.dumps({"model": m_name, "prompt": t[:6000]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                vecs.append([round(float(x), 5) for x in data["embedding"]])
        return vecs, len(vecs[0]) if vecs else 768, {"model": m_name}

    raise ValueError(f"Unsupported embedding provider: {provider}")


def embed_query_dual(query: str, vector_meta: dict) -> tuple[list[float], list[float]]:
    """Produce matching (nlp_query_vec, code_query_vec) for the indexed vector metadata."""
    provider = vector_meta.get("provider", "tfidf")
    dim = int(vector_meta.get("dim", 256))
    model = vector_meta.get("model", "")

    if provider == "tfidf":
        nlp_idf = vector_meta.get("nlp_idf") or vector_meta.get("idf") or {}
        code_idf = vector_meta.get("code_idf") or nlp_idf
        return (
            embed_query_tfidf(query, dim, nlp_idf),
            embed_query_tfidf(query, dim, code_idf),
        )

    vecs, _, _ = embed_texts([query], provider=provider, dim=dim, model=model)
    q_vec = vecs[0] if vecs else [0.0] * dim
    return q_vec, q_vec


def extract_rationale_notes(lines: list[str], start_line: int, end_line: int) -> list[dict]:
    notes = []
    lo = max(1, start_line - 3)
    hi = min(len(lines), end_line)
    for ln_no in range(lo, hi + 1):
        m = RATIONALE_RE.search(lines[ln_no - 1])
        if m:
            notes.append({"tag": m.group(1).upper(), "text": m.group(2).strip(), "line": ln_no})
    return notes


def _clean_docstring(raw: str, max_chars: int = 2000) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"\n{3,}", "\n\n", raw.strip())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
    return cleaned


def parse_python_file(rel_path: str, source: str, is_test: bool):
    symbols, calls, imports = [], [], []
    lines = source.splitlines()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return symbols, calls, imports

    mod_id = rel_path.replace("/", ".").removesuffix(".py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            for alias in node.names:
                imports.append((f"{base}.{alias.name}".strip("."), node.lineno))

    def get_ann(ann):
        if ann is None:
            return None
        try:
            return ast.unparse(ann)
        except Exception:
            return None

    def extract_calls_in_body(func_node, caller_id):
        for sub in ast.walk(func_node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    calls.append((caller_id, sub.func.id, getattr(sub, "lineno", func_node.lineno), "EXTRACTED"))
                elif isinstance(sub.func, ast.Attribute):
                    calls.append((caller_id, sub.func.attr, getattr(sub, "lineno", func_node.lineno), "INFERRED"))

    def visit_block(body, parent_id=None, parent_class=None):
        for node in body:
            if isinstance(node, ast.ClassDef):
                cid = f"{mod_id}.{node.name}" if not parent_class else f"{parent_id}.{node.name}"
                bases = [get_ann(b) for b in node.bases if get_ann(b)]
                s_ln, e_ln = node.lineno, getattr(node, "end_lineno", node.lineno)
                code_slice = "\n".join(lines[s_ln - 1 : e_ln])
                doc = _clean_docstring(ast.get_docstring(node) or "")
                symbols.append({
                    "id": cid, "name": node.name, "kind": "class", "language": "Python", "lang_family": "python",
                    "file": rel_path, "module": mod_id, "start_line": s_ln, "end_line": e_ln,
                    "parent_id": parent_id or mod_id, "parent_class": parent_class,
                    "signature": f"class {node.name}({', '.join(bases)}):" if bases else f"class {node.name}:",
                    "docstring": doc,
                    "rationale": extract_rationale_notes(lines, s_ln, e_ln),
                    "super_types": bases, "param_types": [], "return_type": None,
                    "is_test": is_test or node.name.startswith("Test"),
                    "code": code_slice, "tokens": est_tokens(code_slice), "sha256": sha256_short(code_slice),
                })
                visit_block(node.body, parent_id=cid, parent_class=node.name)

            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fid = f"{parent_id}.{node.name}" if parent_id else f"{mod_id}.{node.name}"
                s_ln, e_ln = node.lineno, getattr(node, "end_lineno", node.lineno)
                code_slice = "\n".join(lines[s_ln - 1 : e_ln])
                p_types = []
                all_arg_nodes = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                if node.args.vararg:
                    all_arg_nodes.append(node.args.vararg)
                if node.args.kwarg:
                    all_arg_nodes.append(node.args.kwarg)
                for a in all_arg_nodes:
                    t_ann = get_ann(a.annotation)
                    if t_ann:
                        p_types.append(t_ann)
                try:
                    params_str = ast.unparse(node.args)
                except Exception:
                    params_str = ", ".join(a.arg for a in all_arg_nodes)
                ret_t = get_ann(node.returns)
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                sig = f"{prefix} {node.name}({params_str})" + (f" -> {ret_t}" if ret_t else "")
                doc = _clean_docstring(ast.get_docstring(node) or "")
                symbols.append({
                    "id": fid, "name": node.name, "kind": "method" if parent_class else "function",
                    "language": "Python", "lang_family": "python",
                    "file": rel_path, "module": mod_id, "start_line": s_ln, "end_line": e_ln,
                    "parent_id": parent_id or mod_id, "parent_class": parent_class,
                    "signature": sig, "docstring": doc,
                    "rationale": extract_rationale_notes(lines, s_ln, e_ln),
                    "super_types": [], "param_types": p_types, "return_type": ret_t,
                    "is_test": is_test or node.name.startswith("test_"),
                    "code": code_slice, "tokens": est_tokens(code_slice), "sha256": sha256_short(code_slice),
                })
                extract_calls_in_body(node, fid)

    visit_block(tree.body)
    return symbols, calls, imports


def parse_generic_file(rel_path: str, source: str, ext: str, is_test: bool):
    symbols, calls, imports = [], [], []
    lines = source.splitlines()
    lang_map = {
        ".java": "Java", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript",
        ".jsx": "JavaScript", ".go": "Go", ".rs": "Rust", ".kt": "Kotlin", ".cs": "C#", ".php": "PHP",
    }
    lang = lang_map.get(ext, "Code")
    lfam = LANG_FAMILY.get(ext, "code")
    mod_id = rel_path.replace("/", ".").removesuffix(ext)

    for idx, ln in enumerate(lines, 1):
        m = re.match(r"^\s*(?:import|use|using)\s+([^;]+)", ln)
        if m:
            imports.append((m.group(1).strip(), idx))

    cls_pat = re.compile(
        r"\b(class|interface|enum|record|struct|trait)\s+([A-Za-z_][A-Za-z0-9_]*)(?:<[^>]+>)?"
        r"(?:\s+extends\s+([A-Za-z0-9_.,\s<>]+?))?(?:\s+implements\s+([A-Za-z0-9_.,\s<>]+?))?\s*\{"
    )
    fn_pat = re.compile(
        r"(?:public|private|protected|static|async|export|func|fn|function|def|\s)+\s*"
        r"(?:([A-Za-z0-9_<>\[\]\.?]+)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]{0,160})\)"
        r"\s*(?::\s*([A-Za-z0-9_<>\[\]|]+))?\s*\{"
    )

    def find_block_end(start_idx: int) -> int:
        depth, opened = 0, False
        for j in range(start_idx, min(len(lines), start_idx + 250)):
            for ch in lines[j]:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth == 0:
                        return j + 1
        return min(len(lines), start_idx + 25)

    current_class = None
    for i, ln in enumerate(lines):
        cm = cls_pat.search(ln)
        if cm:
            kind, cname, ext_s, imp_s = cm.group(1), cm.group(2), cm.group(3), cm.group(4)
            supers = []
            for raw_s in (ext_s, imp_s):
                if raw_s:
                    for part in raw_s.split(","):
                        cleaned = re.sub(r"<.*>", "", part).strip()
                        if cleaned:
                            supers.append(cleaned)
            e_ln = find_block_end(i)
            code_slice = "\n".join(lines[i:e_ln])
            cid = f"{mod_id}.{cname}"
            current_class = cid
            symbols.append({
                "id": cid, "name": cname, "kind": kind, "language": lang, "lang_family": lfam,
                "file": rel_path, "module": mod_id, "start_line": i + 1, "end_line": e_ln,
                "parent_id": mod_id, "parent_class": None,
                "signature": ln.strip().rstrip("{").strip(), "docstring": "",
                "rationale": extract_rationale_notes(lines, i + 1, e_ln),
                "super_types": supers, "param_types": [], "return_type": None,
                "is_test": is_test or "Test" in cname, "code": code_slice,
                "tokens": est_tokens(code_slice), "sha256": sha256_short(code_slice),
            })
            continue

        fm = fn_pat.search(ln)
        if fm:
            ret_t, fname, params_s, ts_ret = fm.group(1), fm.group(2), fm.group(3), fm.group(4)
            if fname in ("if", "for", "while", "switch", "catch", "synchronized", "return"):
                continue
            e_ln = find_block_end(i)
            code_slice = "\n".join(lines[i:e_ln])
            fid = f"{current_class}.{fname}" if current_class else f"{mod_id}.{fname}"
            symbols.append({
                "id": fid, "name": fname, "kind": "method" if current_class else "function",
                "language": lang, "lang_family": lfam,
                "file": rel_path, "module": mod_id, "start_line": i + 1, "end_line": e_ln,
                "parent_id": current_class or mod_id,
                "parent_class": current_class.split(".")[-1] if current_class else None,
                "signature": ln.strip().rstrip("{").strip(), "docstring": "",
                "rationale": extract_rationale_notes(lines, i + 1, e_ln),
                "super_types": [], "param_types": [p.strip() for p in params_s.split(",") if p.strip()],
                "return_type": ts_ret or ret_t, "is_test": is_test or fname.lower().startswith("test"),
                "code": code_slice, "tokens": est_tokens(code_slice), "sha256": sha256_short(code_slice),
            })
            for call_m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", code_slice):
                if call_m.group(1) != fname and call_m.group(1) not in ("if", "for", "while", "switch", "catch", "new"):
                    calls.append((fid, call_m.group(1), i + 1, "INFERRED"))

    return symbols, calls, imports


def find_import_cycles(module_imports: dict[str, set[str]]) -> list[list[str]]:
    visited, on_stack, stack = set(), set(), []
    cycles, seen_keys = [], set()

    def dfs(u: str):
        visited.add(u)
        on_stack.add(u)
        stack.append(u)
        for v in sorted(module_imports.get(u, ())):
            if v not in visited:
                dfs(v)
            elif v in on_stack:
                idx = stack.index(v)
                cyc = stack[idx:] + [v]
                key = tuple(sorted(cyc[:-1]))
                if key not in seen_keys and len(cyc) >= 3:
                    seen_keys.add(key)
                    cycles.append(cyc)
        stack.pop()
        on_stack.remove(u)

    for m in sorted(module_imports.keys()):
        if m not in visited:
            dfs(m)
    return cycles[:20]


def detect_communities(
    node_ids: list[str], edges: list[dict], node_meta: dict[str, dict]
) -> tuple[dict[str, int], dict[int, dict]]:
    """Production-isolated label propagation community detection."""
    prod_ids = [nid for nid in node_ids if not node_meta[nid]["is_test"]]
    test_ids = [nid for nid in node_ids if node_meta[nid]["is_test"]]
    prod_set = set(prod_ids)

    adj: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        u, v = e["source"], e["target"]
        if u != v and u in prod_set and v in prod_set:
            adj[u].add(v)
            adj[v].add(u)

    labels = {}
    for nid in prod_ids:
        f = node_meta[nid]["file"]
        parts = f.split("/")
        if len(parts) >= 4 and parts[0] == "libs":
            labels[nid] = "/".join(parts[1:4])
        elif len(parts) > 2:
            labels[nid] = "/".join(parts[:2])
        else:
            labels[nid] = parts[0] if len(parts) > 1 else "root"

    for _ in range(8):
        changed = False
        for nid in sorted(prod_ids):
            nbrs = adj.get(nid)
            if not nbrs:
                continue
            counts = Counter(labels[nb] for nb in nbrs if nb in labels)
            if not counts:
                continue
            best_label = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            if best_label != labels[nid]:
                labels[nid] = best_label
                changed = True
        if not changed:
            break

    groups: dict[str, list[str]] = defaultdict(list)
    for nid, lbl in labels.items():
        groups[lbl].append(nid)
    if test_ids:
        groups["tests"].extend(test_ids)

    sorted_groups = sorted(groups.items(), key=lambda kv: (kv[0] == "tests", -len(kv[1]), kv[0]))
    node_to_cid, communities = {}, {}
    for cid, (lbl, members) in enumerate(sorted_groups):
        for m in members:
            node_to_cid[m] = cid

    internal_edge_counts: Counter[int] = Counter()
    for e in edges:
        c_src = node_to_cid.get(e["source"])
        if c_src is not None and c_src == node_to_cid.get(e["target"]):
            internal_edge_counts[c_src] += 1

    for cid, (lbl, members) in enumerate(sorted_groups):
        possible = max(1, len(members) * (len(members) - 1) / 2)
        communities[cid] = {
            "id": cid, "label": lbl, "size": len(members),
            "cohesion": round(min(1.0, internal_edge_counts[cid] / possible), 3),
            "sample_nodes": members[:6],
        }
    return node_to_cid, communities


def build_nlp_text(chunk_meta: dict) -> str:
    parts = [
        f"{chunk_meta['language']} {chunk_meta['kind']} {chunk_meta['chunk_id']} in {chunk_meta['file']}.",
        f"Signature: {chunk_meta['signature']}.",
    ]
    if chunk_meta["docstring"]:
        parts.append(f"Documentation: {chunk_meta['docstring']}")
    if chunk_meta["super_types"]:
        parts.append(f"Inherits/Implements: {', '.join(chunk_meta['super_types'])}.")
    if chunk_meta["super_implementation"]:
        parts.append(f"Overrides: {chunk_meta['super_implementation']}.")
    if chunk_meta["callers"]:
        parts.append(f"Called by: {', '.join(chunk_meta['callers'][:5])}.")
    if chunk_meta["callees"]:
        parts.append(f"Calls: {', '.join(chunk_meta['callees'][:5])}.")
    if chunk_meta["rationale"]:
        notes = "; ".join(f"{r['tag']}: {r['text']}" for r in chunk_meta["rationale"][:3])
        parts.append(f"Rationale: {notes}")
    return " ".join(parts)


def build_full_rag_index(
    repo_path: Path,
    repo_name: str,
    page_size: int = 512,
    chunk_strategy: str = "hybrid",
    embedding_provider: str = "tfidf",
    embedding_dim: int = 256,
    embedding_model: str = "",
    priority_paths: list[str] | None = None,
    exclude_dirs: set[str] | None = None,
    prev_manifest: dict[str, str] | None = None,
    include_tests: bool = False,
) -> dict:
    """Scan a repository, parse AST chunks, build Knowledge Graph, KV pages, and dual vectors."""
    priority_paths = [p.strip().strip("/") for p in (priority_paths or []) if p.strip()]
    test_dir_names = {"tests", "test", "__tests__", "testing"} if not include_tests else set()
    skip_dirs = DEFAULT_SKIP_DIRS | (exclude_dirs or set()) | test_dir_names

    all_symbols, raw_calls = [], []
    file_imports: dict[str, list[tuple[str, int]]] = defaultdict(list)
    file_manifest: dict[str, str] = {}
    files_scanned = 0

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs and not d.startswith(".")]
        for fname in sorted(files):
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            if ext not in CODE_EXTS:
                continue
            rel_path = str(fpath.relative_to(repo_path)).replace("\\", "/")
            is_test = (
                "/tests/" in f"/{rel_path.lower()}/"
                or "/test/" in f"/{rel_path.lower()}/"
                or fname.lower().startswith("test_")
                or fname.lower().endswith("_test.py")
                or "spec" in fname.lower()
            )
            if is_test and not include_tests:
                continue
            try:
                source = fpath.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            files_scanned += 1
            file_hash = sha256_short(source)
            file_manifest[rel_path] = file_hash

            if chunk_strategy == "file":
                mod_id = rel_path.replace("/", ".").removesuffix(ext)
                all_symbols.append({
                    "id": mod_id, "name": fpath.stem, "kind": "file", "language": ext.lstrip("."),
                    "lang_family": LANG_FAMILY.get(ext, "code"), "file": rel_path, "module": mod_id,
                    "start_line": 1, "end_line": max(1, len(source.splitlines())),
                    "parent_id": rel_path.split("/")[0] if "/" in rel_path else "root", "parent_class": None,
                    "signature": f"file {rel_path}", "docstring": "",
                    "rationale": extract_rationale_notes(source.splitlines(), 1, len(source.splitlines())),
                    "super_types": [], "param_types": [], "return_type": None, "is_test": is_test,
                    "code": source[:4500], "tokens": est_tokens(source[:4500]), "sha256": file_hash,
                })
                continue

            syms, cls, imps = (
                parse_python_file(rel_path, source, is_test)
                if ext == ".py"
                else parse_generic_file(rel_path, source, ext, is_test)
            )
            file_imports[rel_path].extend(imps)
            if chunk_strategy == "function":
                syms = [s for s in syms if s["kind"] in ("function", "method")]
            elif chunk_strategy == "class":
                syms = [s for s in syms if s["kind"] in ("class", "interface", "enum", "record", "struct", "trait")]

            all_symbols.extend(syms)
            raw_calls.extend(cls)

    prev_manifest = prev_manifest or {}
    delta = {
        "added": sorted(k for k in file_manifest if k not in prev_manifest),
        "modified": sorted(k for k in file_manifest if k in prev_manifest and prev_manifest[k] != file_manifest[k]),
        "unchanged": sorted(k for k in file_manifest if k in prev_manifest and prev_manifest[k] == file_manifest[k]),
        "deleted": sorted(k for k in prev_manifest if k not in file_manifest),
    }

    seen_ids: set[str] = set()
    for s in all_symbols:
        base_id = s["id"]
        if base_id in seen_ids:
            s["id"] = f"{base_id}#L{s['start_line']}"
        seen_ids.add(s["id"])

    by_id = {s["id"]: s for s in all_symbols}
    by_name: dict[str, list[str]] = defaultdict(list)
    by_module: dict[str, list[str]] = defaultdict(list)
    class_methods: dict[str, dict[str, str]] = defaultdict(dict)
    for s in all_symbols:
        by_name[s["name"]].append(s["id"])
        by_module[s["module"]].append(s["id"])
        if s["kind"] == "method" and s.get("parent_class"):
            class_methods[s["parent_class"]][s["name"]] = s["id"]

    module_imports: dict[str, set[str]] = defaultdict(set)
    file_imported_tokens: dict[str, set[str]] = defaultdict(set)
    for rel_file, imps in file_imports.items():
        src_mod = rel_file.replace("/", ".").rsplit(".", 1)[0]
        for imp_name, _ in imps:
            cleaned = imp_name.strip().strip("'\"")
            file_imported_tokens[rel_file].add(cleaned)
            file_imported_tokens[rel_file].add(cleaned.split(".")[-1])
            if cleaned in by_module and cleaned != src_mod:
                module_imports[src_mod].add(cleaned)

    import_cycles = find_import_cycles(module_imports)

    outgoing_calls: dict[str, set[str]] = defaultdict(set)
    incoming_calls: dict[str, set[str]] = defaultdict(set)
    references: dict[str, list[dict]] = defaultdict(list)
    graph_edges: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(src: str, tgt: str, relation: str, confidence: str, line: int = 0):
        if src == tgt or src not in by_id or tgt not in by_id:
            return
        key = (src, tgt, relation)
        if key not in seen_edges:
            seen_edges.add(key)
            graph_edges.append({
                "source": src, "target": tgt, "relation": relation, "confidence": confidence, "line": line,
            })

    file_imported_dots: dict[str, tuple[str, ...]] = {
        rf: tuple(tok for tok in toks if "." in tok)
        for rf, toks in file_imported_tokens.items()
    }

    for caller_id, callee_name, line, base_conf in raw_calls:
        if caller_id not in by_id or callee_name in BUILTIN_NOISE:
            continue
        caller = by_id[caller_id]
        caller_file = caller["file"]
        caller_fam = caller["lang_family"]
        raw_cands = by_name.get(callee_name)
        if not raw_cands:
            continue
        # Cap candidate fanout on ultra-common method names like get/run/invoke to avoid O(N^2) blowup
        candidates = [
            tid for tid in raw_cands[:25]
            if tid != caller_id and by_id[tid]["lang_family"] == caller_fam
        ]
        if not candidates:
            continue

        imp_toks = file_imported_tokens.get(caller_file, set())
        imp_dots = file_imported_dots.get(caller_file, ())
        imported_matches = [
            tid for tid in candidates
            if by_id[tid]["file"] == caller_file
            or by_id[tid]["module"] in imp_toks
            or (imp_dots and any(tok in tid for tok in imp_dots))
        ]
        if imported_matches:
            selected = imported_matches[:2]
            conf = "EXTRACTED" if len(imported_matches) == 1 else "INFERRED"
        else:
            prod_candidates = [tid for tid in candidates if not by_id[tid]["is_test"]]
            pool = prod_candidates or candidates
            selected = pool[:3]
            conf = "AMBIGUOUS" if len(pool) > 2 else base_conf

        for tid in selected:
            outgoing_calls[caller_id].add(tid)
            incoming_calls[tid].add(caller_id)
            references[tid].append({
                "from_symbol": caller_id, "file": caller_file, "line": line, "kind": "call", "confidence": conf,
            })
            add_edge(caller_id, tid, "calls", conf, line)

    type_hierarchy: dict[str, dict] = {}
    sub_types: dict[str, list[str]] = defaultdict(list)
    super_impls: dict[str, str] = {}
    type_defs: dict[str, list[str]] = defaultdict(list)

    for s in all_symbols:
        if s["kind"] in ("class", "interface", "enum", "record", "struct", "trait"):
            resolved_supers = []
            for st in s["super_types"]:
                st_clean = re.sub(r"\[.*\]", "", st).split(".")[-1].strip()
                matched = [
                    mid for mid in by_name.get(st_clean, [])
                    if by_id[mid]["lang_family"] == s["lang_family"] and mid != s["id"]
                ]
                if matched:
                    conf = "EXTRACTED" if len(matched) == 1 else "AMBIGUOUS"
                    for mid in matched[:2]:
                        resolved_supers.append(mid)
                        sub_types[mid].append(s["id"])
                        references[mid].append({
                            "from_symbol": s["id"], "file": s["file"], "line": s["start_line"],
                            "kind": "extends/implements", "confidence": conf,
                        })
                        add_edge(s["id"], mid, "inherits", conf, s["start_line"])
                else:
                    resolved_supers.append(st)
            type_hierarchy[s["id"]] = {
                "kind": s["kind"], "file": s["file"], "line": s["start_line"],
                "super_types": resolved_supers, "sub_types": [], "implementations": [],
            }

    for tid, info in type_hierarchy.items():
        children = sub_types.get(tid, [])
        info["sub_types"] = children
        info["implementations"] = [c for c in children if by_id.get(c, {}).get("kind") == "class"]

    for s in all_symbols:
        if s["kind"] == "method" and s.get("parent_class") and s["parent_id"] in type_hierarchy:
            for sup_id in type_hierarchy[s["parent_id"]]["super_types"]:
                sup_name = sup_id.split(".")[-1]
                if s["name"] in class_methods.get(sup_name, {}):
                    parent_m = class_methods[sup_name][s["name"]]
                    if parent_m != s["id"]:
                        super_impls[s["id"]] = parent_m
                        add_edge(s["id"], parent_m, "overrides", "INFERRED", s["start_line"])
        for ann in list(s.get("param_types", [])) + ([s["return_type"]] if s.get("return_type") else []):
            for tok in re.findall(r"\b([A-Z][A-Za-z0-9_]+)\b", str(ann)):
                if tok in BUILTIN_NOISE:
                    continue
                for td_id in by_name.get(tok, [])[:2]:
                    if by_id[td_id]["lang_family"] == s["lang_family"] and td_id not in type_defs[s["id"]]:
                        type_defs[s["id"]].append(td_id)
                        add_edge(s["id"], td_id, "uses_type", "EXTRACTED", s["start_line"])

    test_map: dict[str, list[dict]] = defaultdict(list)
    for ts in [s for s in all_symbols if s["is_test"]]:
        for callee_id in outgoing_calls.get(ts["id"], []):
            if not by_id[callee_id]["is_test"]:
                test_map[callee_id].append({
                    "test_id": ts["id"], "file": ts["file"], "line": ts["start_line"], "link": "direct_call",
                })
                add_edge(ts["id"], callee_id, "tests", "EXTRACTED", ts["start_line"])

    def is_priority(rel_file: str) -> bool:
        return any(rel_file.startswith(p + "/") or rel_file == p for p in priority_paths)

    canonical_symbols = sorted(
        all_symbols,
        key=lambda s: (s["is_test"], not is_priority(s["file"]), s["file"], s["start_line"], s["id"]),
    )

    kv_pages: list[dict] = []
    chunks: list[dict] = []
    cur_page = {"kv_page_id": 0, "capacity_tokens": page_size, "used_tokens": 0, "chunks": []}

    for s in canonical_symbols:
        toks = min(s["tokens"], page_size)
        if cur_page["used_tokens"] + toks > page_size and cur_page["chunks"]:
            cur_page["prefix_hash"] = sha256_short("|".join(cur_page["chunks"]))
            cur_page["utilization_pct"] = round(cur_page["used_tokens"] * 100.0 / page_size, 1)
            kv_pages.append(cur_page)
            cur_page = {"kv_page_id": len(kv_pages), "capacity_tokens": page_size, "used_tokens": 0, "chunks": []}

        page_id, token_offset = cur_page["kv_page_id"], cur_page["used_tokens"]
        cur_page["chunks"].append(s["id"])
        cur_page["used_tokens"] += toks
        ch = {
            "chunk_id": s["id"], "name": s["name"], "kind": s["kind"], "language": s["language"],
            "file": s["file"], "start_line": s["start_line"], "end_line": s["end_line"],
            "parent_id": s["parent_id"], "signature": s["signature"], "docstring": s["docstring"],
            "rationale": s["rationale"], "priority_boost": 1.6 if is_priority(s["file"]) else 1.0,
            "token_count": s["tokens"], "sha256": s["sha256"],
            "kv_page_id": page_id, "kv_token_offset": token_offset,
            "callers": sorted(incoming_calls.get(s["id"], [])),
            "callees": sorted(outgoing_calls.get(s["id"], [])),
            "super_types": type_hierarchy.get(s["id"], {}).get("super_types", []),
            "sub_types": type_hierarchy.get(s["id"], {}).get("sub_types", []),
            "super_implementation": super_impls.get(s["id"]),
            "type_definitions": type_defs.get(s["id"], []),
            "references_count": len(references.get(s["id"], [])),
            "tests": test_map.get(s["id"], [])[:8],
            "is_test": s["is_test"], "code": s["code"],
        }
        ch["nlp_text"] = build_nlp_text(ch)
        ch["code_text"] = s["code"][:4500]
        chunks.append(ch)

    if cur_page["chunks"]:
        cur_page["prefix_hash"] = sha256_short("|".join(cur_page["chunks"]))
        cur_page["utilization_pct"] = round(cur_page["used_tokens"] * 100.0 / page_size, 1)
        kv_pages.append(cur_page)

    degree: Counter[str] = Counter()
    for e in graph_edges:
        degree[e["source"]] += 1
        degree[e["target"]] += 1

    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    node_ids = [c["chunk_id"] for c in chunks]
    node_to_cid, communities = detect_communities(node_ids, graph_edges, chunk_by_id)

    graph_nodes = []
    for c in chunks:
        cid = node_to_cid.get(c["chunk_id"], 0)
        c["community_id"] = cid
        c["community_label"] = communities[cid]["label"] if cid in communities else "root"
        c["degree"] = degree[c["chunk_id"]]
        graph_nodes.append({
            "id": c["chunk_id"], "label": c["name"], "kind": c["kind"],
            "file": c["file"], "line": c["start_line"], "kv_page_id": c["kv_page_id"],
            "degree": c["degree"], "community": cid, "community_label": c["community_label"],
            "is_test": c["is_test"],
        })

    god_nodes = [
        {
            "id": n["id"], "label": n["label"], "kind": n["kind"],
            "file": n["file"], "degree": n["degree"], "community": n["community_label"],
        }
        for n in sorted(graph_nodes, key=lambda x: (-x["degree"], x["id"]))
        if not n["is_test"] and n["label"] not in BUILTIN_NOISE and n["degree"] > 0
    ][:12]

    conf_counts = Counter(e["confidence"] for e in graph_edges)
    graph_data = {
        "schema_version": SCHEMA_VERSION, "repo": repo_name,
        "stats": {
            "nodes": len(graph_nodes), "edges": len(graph_edges),
            "communities": len(communities), "import_cycles": len(import_cycles),
            "confidence_breakdown": dict(conf_counts),
        },
        "god_nodes": god_nodes,
        "import_cycles": import_cycles,
        "communities": communities,
        "nodes": graph_nodes,
        "edges": graph_edges,
    }

    tree_index: dict = {
        "repo": repo_name, "schema_version": SCHEMA_VERSION,
        "total_files": files_scanned, "total_symbols": len(chunks), "modules": {},
    }
    for c in chunks:
        mod = c["file"].split("/")[0] if "/" in c["file"] else "root"
        mod_node = tree_index["modules"].setdefault(mod, {"files": {}, "symbol_count": 0, "total_tokens": 0})
        mod_node["symbol_count"] += 1
        mod_node["total_tokens"] += c["token_count"]
        f_node = mod_node["files"].setdefault(c["file"], {"symbols": []})
        f_node["symbols"].append({
            "id": c["chunk_id"], "kind": c["kind"], "signature": c["signature"],
            "lines": f"{c['start_line']}-{c['end_line']}", "kv_page_id": c["kv_page_id"],
            "community": c["community_id"], "community_label": c["community_label"], "degree": c["degree"],
            "callers": len(c["callers"]), "callees": len(c["callees"]), "tests": len(c["tests"]),
        })

    vector_bundle: dict = {
        "enabled": False, "provider": "none", "dim": 0, "model": "",
        "records": [], "nlp_idf": {}, "code_idf": {},
    }
    if embedding_provider != "none" and chunks:
        nlp_vecs, actual_dim, nlp_meta = embed_texts(
            [c["nlp_text"] for c in chunks],
            provider=embedding_provider,
            dim=embedding_dim,
            model=embedding_model,
        )
        code_vecs, _, code_meta = embed_texts(
            [c["code_text"] for c in chunks],
            provider=embedding_provider,
            dim=embedding_dim,
            model=embedding_model,
        )
        records = []
        for c, nv, cv in zip(chunks, nlp_vecs, code_vecs):
            records.append({
                "chunk_id": c["chunk_id"], "name": c["name"], "file": c["file"],
                "kind": c["kind"], "start_line": c["start_line"], "end_line": c["end_line"],
                "priority_boost": c["priority_boost"], "kv_page_id": c["kv_page_id"],
                "community_label": c["community_label"], "degree": c["degree"],
                "is_test": c["is_test"], "nlp_vector": nv, "code_vector": cv,
            })
        vector_bundle = {
            "enabled": True, "provider": embedding_provider, "dim": actual_dim,
            "model": nlp_meta.get("model", embedding_provider),
            "records": records,
            "nlp_idf": nlp_meta.get("idf", {}),
            "code_idf": code_meta.get("idf", {}),
        }

    return {
        "repo_name": repo_name, "files_scanned": files_scanned, "chunk_strategy": chunk_strategy,
        "priority_paths": priority_paths, "file_manifest": file_manifest, "delta": delta,
        "chunks": chunks, "tree_index": tree_index, "graph": graph_data, "vectors": vector_bundle,
        "call_graph": {
            "outgoing": {k: sorted(v) for k, v in outgoing_calls.items()},
            "incoming": {k: sorted(v) for k, v in incoming_calls.items()},
        },
        "type_hierarchy": type_hierarchy, "super_implementations": super_impls,
        "type_definitions": dict(type_defs), "references": dict(references),
        "test_map": dict(test_map), "kv_pages": kv_pages, "page_size": page_size,
    }


def write_index_artifacts(bundle: dict, index_dir: Path, repo_url: str = "", commit_sha: str = "") -> None:
    """Persist AST chunks, Knowledge Graph, KV pages, vector metadata, and pgvector SQL schema."""
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "file_manifest.json").write_text(json.dumps(bundle["file_manifest"], indent=2), encoding="utf-8")
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for ch in bundle["chunks"]:
            f.write(json.dumps(ch) + "\n")

    (index_dir / "tree_index.json").write_text(json.dumps(bundle["tree_index"]), encoding="utf-8")
    (index_dir / "graph.json").write_text(json.dumps(bundle["graph"]), encoding="utf-8")
    (index_dir / "kv_paged_blocks.json").write_text(
        json.dumps({
            "page_size_tokens": bundle["page_size"],
            "total_pages": len(bundle["kv_pages"]),
            "pages": bundle["kv_pages"],
        }),
        encoding="utf-8",
    )

    vbundle = bundle["vectors"]
    if vbundle.get("enabled"):
        (index_dir / "vector_meta.json").write_text(
            json.dumps({
                "schema_version": SCHEMA_VERSION,
                "provider": vbundle["provider"],
                "model": vbundle["model"],
                "dim": vbundle["dim"],
                "total_vectors": len(vbundle["records"]),
                "nlp_idf": vbundle["nlp_idf"],
                "code_idf": vbundle["code_idf"],
            }),
            encoding="utf-8",
        )

    vec_dim = vbundle["dim"] if vbundle.get("enabled") else 256
    (index_dir / "pgvector_schema.sql").write_text(
        f"""-- PostgreSQL pgvector 0.8+ Dual-Embedding Hybrid AST RAG Schema (dim={vec_dim})
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS code_ast_chunks (
    chunk_id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    kind TEXT NOT NULL,
    signature TEXT NOT NULL,
    start_line INT NOT NULL,
    end_line INT NOT NULL,
    kv_page_id INT NOT NULL,
    degree INT NOT NULL DEFAULT 0,
    nlp_text TEXT NOT NULL,
    code_text TEXT NOT NULL,
    fts TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', signature || ' ' || nlp_text || ' ' || code_text)) STORED,
    nlp_embedding HALFVEC({vec_dim}),
    code_embedding HALFVEC({vec_dim})
);
CREATE INDEX IF NOT EXISTS idx_ast_chunks_nlp_hnsw  ON code_ast_chunks USING hnsw (nlp_embedding halfvec_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_ast_chunks_code_hnsw ON code_ast_chunks USING hnsw (code_embedding halfvec_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_ast_chunks_fts       ON code_ast_chunks USING gin (fts);
""",
        encoding="utf-8",
    )

    (index_dir / "repo_meta.json").write_text(
        json.dumps(
            {
                "name": bundle["repo_name"],
                "repo_url": repo_url,
                "commit_sha": commit_sha,
                "files_scanned": bundle["files_scanned"],
                "chunk_count": len(bundle["chunks"]),
                "vector_count": len(vbundle["records"]) if vbundle.get("enabled") else 0,
                "graph_edges": bundle["graph"]["stats"]["edges"],
                "communities": bundle["graph"]["stats"]["communities"],
                "kv_pages": len(bundle["kv_pages"]),
                "embedding_provider": vbundle.get("provider", "none"),
                "embedding_dim": vbundle.get("dim", 0),
                "god_nodes": bundle["graph"]["god_nodes"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

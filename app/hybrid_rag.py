"""
Hybrid Search Engine fusing:
  1. Qdrant Vector Database (dual `nlp` + `code` cosine similarity)
  2. SQLite FTS5 BM25 (identifier-expanded lexical search)
  3. AST Structural & Knowledge Graph ranking + 1-hop AST call/type expansion

Packs ONLY the top-K relevant chunks into canonical KV-Cache / PagedAttention order
so the full repository is NEVER placed into LLM prompt context.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from app.ast_engine import embed_query_dual, est_tokens, split_identifier
from app.bm25_store import BM25Store, STOP_WORDS
from app.repository_manager import RepositoryManager
from app.schemas import (
    ASTSubgraph,
    ContextStats,
    RationaleNote,
    RetrievedChunk,
    ScoreBreakdown,
    SubgraphEdge,
    SubgraphNode,
    TestLink,
)
from app.vector_store import QdrantVectorStore


@dataclass
class _LoadedRepo:
    chunks_by_id: dict[str, dict]
    chunks_list: list[dict]
    graph: dict
    edges_by_node: dict[str, list[dict]]
    vector_meta: dict
    repo_meta: dict
    bm25: BM25Store


def _build_github_url(repo_url: str, commit_sha: str, rel_file: str, start_line: int, end_line: int) -> str | None:
    if not repo_url.startswith(("http://", "https://")):
        return None
    base = repo_url.rstrip("/").removesuffix(".git")
    ref = commit_sha or "main"
    if "github.com" in base:
        return f"{base}/blob/{ref}/{rel_file}#L{start_line}-L{end_line}"
    if "gitlab.com" in base:
        return f"{base}/-/blob/{ref}/{rel_file}#L{start_line}-{end_line}"
    return None


def _extract_ast_terms(query: str) -> list[str]:
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        low = tok.lower()
        if len(low) >= 2 and low not in seen:
            seen.add(low)
            terms.append(low)
        for sub in split_identifier(tok):
            if len(sub) >= 2 and sub not in seen:
                seen.add(sub)
                terms.append(sub)
    meaningful = [t for t in terms if t not in STOP_WORDS]
    return meaningful if meaningful else terms


class HybridRAGEngine:
    def __init__(self, repo_manager: RepositoryManager, vector_store: QdrantVectorStore):
        self.repo_manager = repo_manager
        self.vector_store = vector_store
        self._cache: dict[str, _LoadedRepo] = {}
        self._lock = threading.RLock()
        self.repo_manager.add_index_listener(self.invalidate)

    def invalidate(self, repo_name: str) -> None:
        with self._lock:
            self._cache.pop(repo_name.lower(), None)

    def _load(self, repo_name: str) -> _LoadedRepo:
        key = repo_name.strip().lower()
        with self._lock:
            if key in self._cache:
                return self._cache[key]

            idx_dir = self.repo_manager.repo_index_dir(key)
            chunks_path = idx_dir / "chunks.jsonl"
            if not chunks_path.exists():
                raise FileNotFoundError(
                    f"Repository '{repo_name}' is not indexed yet. Paste its GitHub URL in chat or index it first."
                )

            chunks_list: list[dict] = []
            with chunks_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        chunks_list.append(json.loads(line))
            chunks_by_id = {c["chunk_id"]: c for c in chunks_list}

            graph_path = idx_dir / "graph.json"
            graph = json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {"nodes": [], "edges": []}
            edges_by_node: dict[str, list[dict]] = defaultdict(list)
            for e in graph.get("edges", []):
                edges_by_node[e["source"]].append(e)
                edges_by_node[e["target"]].append(e)

            vmeta_path = idx_dir / "vector_meta.json"
            vmeta = json.loads(vmeta_path.read_text(encoding="utf-8")) if vmeta_path.exists() else {}

            rmeta_path = idx_dir / "repo_meta.json"
            rmeta = json.loads(rmeta_path.read_text(encoding="utf-8")) if rmeta_path.exists() else {}

            loaded = _LoadedRepo(
                chunks_by_id=chunks_by_id,
                chunks_list=chunks_list,
                graph=graph,
                edges_by_node=edges_by_node,
                vector_meta=vmeta,
                repo_meta=rmeta,
                bm25=BM25Store(idx_dir / "bm25.sqlite"),
            )
            self._cache[key] = loaded
            return loaded

    def _ast_structural_search(
        self, loaded: _LoadedRepo, query: str, top_k: int, include_tests: bool
    ) -> list[dict]:
        """Score AST chunks directly by symbol name, signature, class-method structure, and docstring."""
        terms = _extract_ast_terms(query)
        if not terms:
            return []

        raw_identifiers = {m.lower() for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)}
        scored: list[dict] = []
        for c in loaded.chunks_list:
            if not include_tests and c.get("is_test"):
                continue
            name_low = c["name"].lower()
            cid_low = c["chunk_id"].lower()
            sig_low = c["signature"].lower()
            doc_low = c.get("docstring", "").lower()
            file_low = c["file"].lower()

            score = 0.0
            if name_low in raw_identifiers:
                score += 24.0
            for t in terms:
                if t == name_low:
                    score += 18.0
                elif t in name_low:
                    score += 9.0
                elif t in cid_low:
                    score += 6.0
                elif t in sig_low:
                    score += 5.0
                elif t in doc_low:
                    score += 3.0
                elif t in file_low:
                    score += 2.0

            if score > 0:
                if c["kind"] in ("class", "interface"):
                    score *= 1.15
                score *= float(c.get("priority_boost", 1.0))
                score += 0.35 * math.log1p(int(c.get("degree", 0)))
                scored.append({"chunk_id": c["chunk_id"], "ast_score": round(score, 4)})

        scored.sort(key=lambda x: x["ast_score"], reverse=True)
        return scored[:top_k]

    def retrieve(
        self,
        repo_name: str,
        query: str,
        mode: str = "hybrid",
        top_k: int = 6,
        expand_graph: bool = True,
        include_tests: bool = False,
        rrf_k: int = 60,
    ) -> tuple[list[RetrievedChunk], ASTSubgraph, str, ContextStats, dict[str, float]]:
        """Execute Hybrid (Qdrant Vector + BM25 + AST Graph) or single-signal retrieval."""
        t0 = time.perf_counter()
        loaded = self._load(repo_name)
        candidate_k = max(top_k * 4, 24)

        timings: dict[str, float] = {}
        vec_hits: list[dict] = []
        bm25_hits: list[dict] = []
        ast_hits: list[dict] = []

        if mode in ("hybrid", "vector") and loaded.vector_meta:
            tv = time.perf_counter()
            q_nlp, q_code = embed_query_dual(query, loaded.vector_meta)
            vec_hits = self.vector_store.search(
                repo_name=repo_name,
                nlp_query_vec=q_nlp,
                code_query_vec=q_code,
                top_k=candidate_k,
                include_tests=include_tests,
            )
            timings["vector_ms"] = round((time.perf_counter() - tv) * 1000, 2)

        if mode in ("hybrid", "bm25"):
            tb = time.perf_counter()
            bm25_hits = loaded.bm25.search(query=query, top_k=candidate_k, include_tests=include_tests)
            timings["bm25_ms"] = round((time.perf_counter() - tb) * 1000, 2)

        if mode in ("hybrid", "ast"):
            ta = time.perf_counter()
            ast_hits = self._ast_structural_search(loaded, query, top_k=candidate_k, include_tests=include_tests)
            timings["ast_ms"] = round((time.perf_counter() - ta) * 1000, 2)

        scores_map: dict[str, ScoreBreakdown] = {}

        def _entry(cid: str) -> ScoreBreakdown:
            if cid not in scores_map:
                scores_map[cid] = ScoreBreakdown()
            return scores_map[cid]

        for rank, h in enumerate(vec_hits, 1):
            cid = h["chunk_id"]
            if cid not in loaded.chunks_by_id:
                continue
            sb = _entry(cid)
            sb.vector_rank = rank
            sb.vector_score = h["vector_score"]
            sb.nlp_cosine = h["nlp_cosine"]
            sb.code_cosine = h["code_cosine"]
            if mode == "hybrid":
                sb.rrf_score += 1.0 / (rrf_k + rank)
            elif mode == "vector":
                sb.rrf_score = h["vector_score"]

        for rank, h in enumerate(bm25_hits, 1):
            cid = h["chunk_id"]
            if cid not in loaded.chunks_by_id:
                continue
            sb = _entry(cid)
            sb.bm25_rank = rank
            sb.bm25_score = h["bm25_score"]
            if mode == "hybrid":
                sb.rrf_score += 1.15 / (rrf_k + rank)
            elif mode == "bm25":
                sb.rrf_score = h["bm25_score"]

        for rank, h in enumerate(ast_hits, 1):
            cid = h["chunk_id"]
            if cid not in loaded.chunks_by_id:
                continue
            sb = _entry(cid)
            sb.ast_rank = rank
            sb.ast_score = h["ast_score"]
            if mode == "hybrid":
                sb.rrf_score += 0.9 / (rrf_k + rank)
            elif mode == "ast":
                sb.rrf_score = h["ast_score"]

        for cid, sb in scores_map.items():
            deg = int(loaded.chunks_by_id[cid].get("degree", 0))
            if mode == "hybrid":
                sb.graph_bonus = round(0.002 * math.log1p(deg), 6)
                sb.rrf_score = round(sb.rrf_score + sb.graph_bonus, 6)
            else:
                sb.rrf_score = round(sb.rrf_score, 6)

        ranked_ids = sorted(scores_map.keys(), key=lambda cid: scores_map[cid].rrf_score, reverse=True)
        selected_ids = ranked_ids[:top_k]

        # 1-hop AST Knowledge Graph Expansion for structural completeness
        if expand_graph and mode in ("hybrid", "ast") and selected_ids and top_k >= 3:
            selected_set = set(selected_ids)
            expansion_candidates: list[tuple[float, str, str]] = []
            for seed_id in selected_ids[:2]:
                for edge in loaded.edges_by_node.get(seed_id, []):
                    if edge["confidence"] != "EXTRACTED":
                        continue
                    if edge["relation"] not in ("calls", "inherits", "overrides"):
                        continue
                    nbr = edge["target"] if edge["source"] == seed_id else edge["source"]
                    if nbr in selected_set or nbr not in loaded.chunks_by_id:
                        continue
                    nbr_ch = loaded.chunks_by_id[nbr]
                    if not include_tests and nbr_ch.get("is_test"):
                        continue
                    weight = 3.0 if edge["relation"] == "inherits" else 2.0
                    weight += 0.25 * math.log1p(int(nbr_ch.get("degree", 0)))
                    expansion_candidates.append((weight, nbr, seed_id))

            expansion_candidates.sort(key=lambda x: x[0], reverse=True)
            added = 0
            for _, nbr_id, seed_id in expansion_candidates:
                if nbr_id in selected_set or added >= 1:
                    continue
                selected_set.add(nbr_id)
                sb = scores_map.get(nbr_id, ScoreBreakdown())
                sb.expanded_from = seed_id
                scores_map[nbr_id] = sb
                if len(selected_ids) >= top_k:
                    selected_ids[-1] = nbr_id
                else:
                    selected_ids.append(nbr_id)
                added += 1

        repo_url = loaded.repo_meta.get("repo_url", "")
        commit_sha = loaded.repo_meta.get("commit_sha", "")

        retrieved: list[RetrievedChunk] = []
        for idx, cid in enumerate(selected_ids, 1):
            c = loaded.chunks_by_id[cid]
            retrieved.append(
                RetrievedChunk(
                    citation_index=idx,
                    chunk_id=cid,
                    name=c["name"],
                    kind=c["kind"],
                    language=c["language"],
                    file=c["file"],
                    start_line=c["start_line"],
                    end_line=c["end_line"],
                    signature=c["signature"],
                    docstring=c.get("docstring", ""),
                    code=c["code"],
                    community_label=c.get("community_label", "root"),
                    degree=int(c.get("degree", 0)),
                    kv_page_id=int(c.get("kv_page_id", 0)),
                    kv_token_offset=int(c.get("kv_token_offset", 0)),
                    priority_boost=float(c.get("priority_boost", 1.0)),
                    is_test=bool(c.get("is_test", False)),
                    callers=c.get("callers", [])[:8],
                    callees=c.get("callees", [])[:8],
                    super_types=c.get("super_types", [])[:6],
                    sub_types=c.get("sub_types", [])[:6],
                    super_implementation=c.get("super_implementation"),
                    rationale=[RationaleNote(**r) for r in c.get("rationale", [])[:4]],
                    tests=[TestLink(**t) for t in c.get("tests", [])[:5]],
                    github_url=_build_github_url(repo_url, commit_sha, c["file"], c["start_line"], c["end_line"]),
                    scores=scores_map[cid],
                )
            )

        subgraph = self._build_ast_subgraph(loaded, retrieved)
        kv_packet = self.pack_kv_prefix(retrieved, query)

        total_repo_chunks = len(loaded.chunks_list)
        context_tokens = est_tokens(kv_packet)
        coverage_pct = round((len(retrieved) / max(1, total_repo_chunks)) * 100.0, 2)
        ctx_stats = ContextStats(
            retrieved_chunks=len(retrieved),
            total_repo_chunks=total_repo_chunks,
            context_tokens=context_tokens,
            repo_coverage_pct=coverage_pct,
            repo_clone_retained=False,
        )

        timings["total_retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return retrieved, subgraph, kv_packet, ctx_stats, timings

    def _build_ast_subgraph(self, loaded: _LoadedRepo, retrieved: list[RetrievedChunk]) -> ASTSubgraph:
        primary_ids = {c.chunk_id for c in retrieved}
        node_ids = set(primary_ids)
        edges: list[SubgraphEdge] = []
        seen_e: set[tuple[str, str, str]] = set()

        for cid in primary_ids:
            inc_edges = loaded.edges_by_node.get(cid, [])
            # Prefer high-confidence production edges
            inc_sorted = sorted(
                inc_edges,
                key=lambda e: (
                    0 if e["confidence"] == "EXTRACTED" else (1 if e["confidence"] == "INFERRED" else 2),
                    0 if e["relation"] in ("inherits", "overrides", "calls") else 1,
                ),
            )
            for e in inc_sorted[:5]:
                other = e["target"] if e["source"] == cid else e["source"]
                if other not in loaded.chunks_by_id:
                    continue
                if loaded.chunks_by_id[other].get("is_test") and other not in primary_ids:
                    continue
                key = (e["source"], e["target"], e["relation"])
                if key not in seen_e and len(node_ids) < 22:
                    seen_e.add(key)
                    node_ids.add(other)
                    edges.append(
                        SubgraphEdge(
                            source=e["source"],
                            target=e["target"],
                            relation=e["relation"],
                            confidence=e["confidence"],
                            line=int(e.get("line", 0)),
                        )
                    )

        nodes = []
        for nid in node_ids:
            c = loaded.chunks_by_id[nid]
            nodes.append(
                SubgraphNode(
                    id=nid,
                    label=c["name"],
                    kind=c["kind"],
                    file=c["file"],
                    line=int(c["start_line"]),
                    community_label=c.get("community_label", "root"),
                    degree=int(c.get("degree", 0)),
                    is_primary=nid in primary_ids,
                )
            )
        nodes.sort(key=lambda n: (not n.is_primary, -n.degree, n.id))
        return ASTSubgraph(nodes=nodes, edges=edges)

    @staticmethod
    def pack_kv_prefix(retrieved: list[RetrievedChunk], query: str) -> str:
        """
        Pack ONLY the retrieved AST chunks in canonical PagedAttention (kv_page_id, kv_token_offset)
        order for KV-Cache prefix stability. Never includes unretrieved repository files.
        """
        canonical = sorted(retrieved, key=lambda c: (c.kv_page_id, c.kv_token_offset))
        pages = sorted({c.kv_page_id for c in canonical})
        lines = [
            "<<<STATIC_KV_PREFIX_START>>>",
            f"# PagedAttention Block Table: pages={pages} | retrieved_chunks={len(canonical)}",
        ]
        for ch in canonical:
            lines.append(
                f"\n## [{ch.citation_index}] {ch.chunk_id} ({ch.kind} | KV-Page {ch.kv_page_id} | {ch.file}:L{ch.start_line}-L{ch.end_line})"
            )
            if ch.super_types:
                lines.append(f"# Inherits: {', '.join(ch.super_types)}")
            if ch.callers:
                lines.append(f"# Callers: {', '.join(ch.callers[:4])}")
            if ch.callees:
                lines.append(f"# Callees: {', '.join(ch.callees[:4])}")
            lines.append(ch.code[:6000])
        lines.append("\n<<<STATIC_KV_PREFIX_END>>>")
        lines.append(f"<<<DYNAMIC_QUERY_SUFFIX>>>\nQuestion: {query}")
        return "\n".join(lines)

    def get_symbol_card(self, repo_name: str, symbol_query: str) -> dict | None:
        loaded = self._load(repo_name)
        q = symbol_query.strip().lower()
        match = None
        for c in loaded.chunks_list:
            if c["chunk_id"].lower() == q or c["name"].lower() == q:
                match = c
                break
        if match is None:
            for c in loaded.chunks_list:
                if q in c["chunk_id"].lower() or q in c["name"].lower():
                    match = c
                    break
        if match is None:
            return None
        return {
            "chunk_id": match["chunk_id"],
            "name": match["name"],
            "kind": match["kind"],
            "file": match["file"],
            "lines": f"{match['start_line']}-{match['end_line']}",
            "signature": match["signature"],
            "docstring": match.get("docstring", ""),
            "community": match.get("community_label", "root"),
            "degree": match.get("degree", 0),
            "kv_page_id": match.get("kv_page_id", 0),
            "callers": match.get("callers", []),
            "callees": match.get("callees", []),
            "super_types": match.get("super_types", []),
            "sub_types": match.get("sub_types", []),
            "super_implementation": match.get("super_implementation"),
            "tests": match.get("tests", []),
            "code": match["code"],
        }

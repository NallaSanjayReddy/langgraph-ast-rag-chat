/**
 * AST RAG Code Atlas — Interactive Frontend
 * Connects to FastAPI SSE /api/chat/stream, Qdrant+BM25+AST evidence inspector,
 * inline SVG AST call/type graph, and ephemeral Git URL indexing.
 */

const state = {
  repos: [],
  activeRepo: "",
  mode: "hybrid",
  history: [],
  lastChunks: [],
  lastSubgraph: { nodes: [], edges: [] },
  lastKvPacket: "",
  lastContextStats: null,
  busy: false,
  settings: null,
};

const LANGGRAPH_STARTERS = [
  "How does StateGraph compile into a Pregel executable?",
  "How do Send and Command implement dynamic routing and map-reduce?",
  "How does BaseCheckpointSaver save and restore graph checkpoints?",
  "How does interrupt() pause execution for human-in-the-loop workflows?",
  "What are the differences between LastValue and BinaryOperatorAggregate channels?",
];

const $ = (id) => document.getElementById(id);

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Lightweight safe Markdown renderer with clickable [1], [2] citation pills.
 */
function renderMarkdown(md) {
  const codeBlocks = [];
  let text = String(md || "").replace(/```([^\r\n]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${escHtml(lang.trim())}">${escHtml(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  const lines = text.split(/\r?\n/);
  const out = [];
  let inList = false;
  let openLi = false;

  const closeList = () => {
    if (openLi) {
      out.push("</li>");
      openLi = false;
    }
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
  };

  const formatInline = (line) => {
    // Protect inline `code` spans first so Python * / **kwargs aren't parsed as italic/bold
    const inlineCodes = [];
    let s = escHtml(line).replace(/`([^`]+)`/g, (_, code) => {
      const idx = inlineCodes.length;
      inlineCodes.push(`<code>${code}</code>`);
      return `@@INLINECODE_${idx}@@`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    // Turn citation markers like [1] into clickable inspector jump buttons
    s = s.replace(/\[(\d{1,2})\](?!\()/g, '<button type="button" class="cite-pill" data-cite="$1">[$1]</button>');
    inlineCodes.forEach((htmlCode, idx) => {
      s = s.replace(`@@INLINECODE_${idx}@@`, htmlCode);
    });
    return s;
  };

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    if (/^@@CODEBLOCK_\d+@@$/.test(line.trim())) {
      closeList();
      out.push(line.trim());
      continue;
    }
    if (line.startsWith("### ")) {
      closeList();
      out.push(`<h3>${formatInline(line.slice(4))}</h3>`);
    } else if (line.startsWith("## ")) {
      closeList();
      out.push(`<h3>${formatInline(line.slice(3))}</h3>`);
    } else if (line.startsWith("> ")) {
      closeList();
      out.push(`<blockquote>${formatInline(line.slice(2))}</blockquote>`);
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      if (openLi) {
        out.push("</li>");
      }
      out.push(`<li><div>${formatInline(line.slice(2))}</div>`);
      openLi = true;
    } else if (inList && openLi && /^\s{2,}\S/.test(rawLine)) {
      // Keep indented continuation lines (e.g. Signature & docstring) inside the function bullet
      out.push(`<div class="li-sub">${formatInline(line.trim())}</div>`);
    } else if (line.trim() === "") {
      closeList();
    } else {
      closeList();
      out.push(`<p>${formatInline(line)}</p>`);
    }
  }
  closeList();

  let html = out.join("\n");
  codeBlocks.forEach((block, idx) => {
    html = html.replace(`@@CODEBLOCK_${idx}@@`, block);
  });
  return html;
}

async function fetchRepos() {
  const res = await fetch("/api/repos");
  state.repos = await res.json();
  const select = $("repoSelect");
  select.innerHTML = "";
  if (state.repos.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No repo indexed (paste Git URL)";
    select.appendChild(opt);
    state.activeRepo = "";
  } else {
    state.repos.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.name;
      opt.textContent = `${r.name} (${r.chunk_count.toLocaleString()} chunks)`;
      select.appendChild(opt);
    });
    if (!state.activeRepo || !state.repos.some((r) => r.name === state.activeRepo)) {
      const lg = state.repos.find((r) => r.name === "langgraph");
      state.activeRepo = lg ? lg.name : state.repos[0].name;
    }
    select.value = state.activeRepo;
  }
  if (state.history.length === 0) {
    renderWelcomeState();
  }
}

async function fetchSettings() {
  const res = await fetch("/api/settings");
  state.settings = await res.json();
  const labelMap = {
    grounded: "Grounded AST",
    openai: "OpenAI",
    gemini: "Gemini",
    anthropic: "Anthropic",
    ollama: "Ollama",
  };
  $("providerLabel").textContent = labelMap[state.settings.resolved_provider] || state.settings.resolved_provider;
  $("providerDot").style.background = state.settings.resolved_provider === "grounded" ? "#0f766e" : "#1d4ed8";

  $("settingsProvider").value = state.settings.llm_provider;
  $("settingsOpenaiBase").value = state.settings.openai_base_url || "https://api.openai.com/v1";
  $("settingsOllamaHost").value = state.settings.ollama_host || "http://localhost:11434";
  $("openaiStatus").textContent = state.settings.openai_configured ? "(configured)" : "";
  $("geminiStatus").textContent = state.settings.gemini_configured ? "(configured)" : "";
  $("anthropicStatus").textContent = state.settings.anthropic_configured ? "(configured)" : "";
}

function getActiveRepoSummary() {
  return state.repos.find((r) => r.name === state.activeRepo) || null;
}

function renderWelcomeState() {
  const container = $("messagesContainer");
  const summary = getActiveRepoSummary();

  if (!summary) {
    container.innerHTML = `
      <div class="welcome-block">
        <h1 class="welcome-title">Paste any Git repository URL to build an AST RAG</h1>
        <p class="welcome-desc">
          Paste a GitHub URL directly into the chat box below (for example <code>https://github.com/langchain-ai/langgraph</code>) with or without a question. The server clones it ephemerally, indexes AST symbols into Qdrant + BM25, deletes the temporary clone, and answers using only the top-K relevant chunks.
        </p>
        <div class="starter-list">
          <button type="button" class="starter-btn" data-starter="https://github.com/langchain-ai/langgraph How does StateGraph compile into a Pregel executable?">
            https://github.com/langchain-ai/langgraph How does StateGraph compile into a Pregel executable?
          </button>
        </div>
      </div>
    `;
    bindStarterButtons();
    return;
  }

  const starters =
    summary.name === "langgraph"
      ? LANGGRAPH_STARTERS
      : [
          `What are the core architectural classes and entry points in ${summary.name}?`,
          ...summary.god_nodes.slice(0, 3).map((g) => `Explain how ${g.label} in ${g.file} works and what calls it.`),
        ];

  const hubsHtml = summary.god_nodes
    .slice(0, 8)
    .map(
      (g) =>
        `<button type="button" class="hub-tag" data-starter="Explain ${escHtml(g.label)} (${escHtml(g.file)}) and its callers and callees">${escHtml(g.label)} (${g.degree})</button>`
    )
    .join("");

  container.innerHTML = `
    <div class="welcome-block">
      <h1 class="welcome-title">Ask anything about <code>${escHtml(summary.name)}</code></h1>
      <p class="welcome-desc">
        Hybrid retrieval fuses <strong>Qdrant dual-vector cosine search</strong>, <strong>SQLite FTS5 BM25</strong>, and <strong>AST call/type graph ranking</strong>. Paste any other GitHub URL right into chat to clone, index, and query it on the fly.
      </p>

      <div class="repo-metrics-grid">
        <div class="metric-cell">
          <div class="metric-value">${summary.files_scanned.toLocaleString()}</div>
          <div class="metric-label">Source files</div>
        </div>
        <div class="metric-cell">
          <div class="metric-value">${summary.chunk_count.toLocaleString()}</div>
          <div class="metric-label">AST chunks</div>
        </div>
        <div class="metric-cell">
          <div class="metric-value">${summary.vector_count.toLocaleString()}</div>
          <div class="metric-label">Qdrant vectors</div>
        </div>
        <div class="metric-cell">
          <div class="metric-value">${summary.graph_edges.toLocaleString()}</div>
          <div class="metric-label">AST graph edges</div>
        </div>
        <div class="metric-cell">
          <div class="metric-value">${summary.kv_pages.toLocaleString()}</div>
          <div class="metric-label">KV pages</div>
        </div>
      </div>

      <div class="guarantee-banner">
        <strong>Zero raw-repo prompt bloat:</strong> Ephemeral git clones are deleted immediately after indexing. Each answer retrieves only the top-K relevant chunks from Qdrant + BM25 + AST graph.
      </div>

      <p class="starter-heading">Try asking</p>
      <div class="starter-list">
        ${starters
          .map((q) => `<button type="button" class="starter-btn" data-starter="${escHtml(q)}">${escHtml(q)}</button>`)
          .join("")}
      </div>

      ${hubsHtml ? `<p class="starter-heading" style="margin-top:16px;">Top AST architectural hubs</p><div class="hub-tags">${hubsHtml}</div>` : ""}
    </div>
  `;
  bindStarterButtons();
}

function bindStarterButtons() {
  document.querySelectorAll("[data-starter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("questionInput").value = btn.dataset.starter;
      submitQuestion();
    });
  });
}

function appendUserMessage(text) {
  const container = $("messagesContainer");
  const welcome = container.querySelector(".welcome-block");
  if (welcome) welcome.remove();

  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="msg-bubble">${escHtml(text)}</div>`;
  container.appendChild(row);
  container.scrollTop = container.scrollHeight;
}

function createAssistantTurn() {
  const container = $("messagesContainer");
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-bubble">
      <div class="stage-log"></div>
      <div class="msg-content"></div>
    </div>
    <div class="msg-meta"></div>
  `;
  container.appendChild(row);
  container.scrollTop = container.scrollHeight;
  return {
    row,
    stageLog: row.querySelector(".stage-log"),
    content: row.querySelector(".msg-content"),
    meta: row.querySelector(".msg-meta"),
  };
}

function pushStage(stageLog, text) {
  stageLog.querySelectorAll(".stage-item.active").forEach((el) => el.classList.remove("active"));
  const div = document.createElement("div");
  div.className = "stage-item active";
  div.textContent = `• ${text}`;
  stageLog.appendChild(div);
  $("messagesContainer").scrollTop = $("messagesContainer").scrollHeight;
}

function renderContextBudget(stats) {
  const bar = $("contextBudgetBar");
  if (!stats) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  bar.innerHTML = `
    <span><strong>${stats.retrieved_chunks}</strong> / ${stats.total_repo_chunks.toLocaleString()} AST chunks (${stats.repo_coverage_pct}%)</span>
    <span>~${stats.context_tokens.toLocaleString()} context tokens</span>
    <span class="budget-ok">Git clone deleted</span>
  `;
}

function renderRetrievedChunks(chunks) {
  state.lastChunks = chunks;
  $("chunkCountBadge").textContent = String(chunks.length);
  const pane = $("tabChunks");

  if (!chunks.length) {
    pane.innerHTML = `
      <div class="inspector-empty">
        <p class="empty-title">No chunks retrieved for this turn</p>
        <p class="empty-desc">Ask a technical question about the repository to inspect hybrid BM25, Qdrant vector, and AST graph rankings.</p>
      </div>
    `;
    return;
  }

  pane.innerHTML = chunks
    .map((ch, i) => {
      const s = ch.scores || {};
      const vecBadge =
        s.vector_rank != null
          ? `<span class="sig-badge sig-vector" title="Qdrant NLP cosine ${s.nlp_cosine} | Code cosine ${s.code_cosine}">Vector #${s.vector_rank} (${Number(s.vector_score).toFixed(2)})</span>`
          : "";
      const bm25Badge =
        s.bm25_rank != null
          ? `<span class="sig-badge sig-bm25">BM25 #${s.bm25_rank} (${Number(s.bm25_score).toFixed(1)})</span>`
          : "";
      const astBadge =
        s.ast_rank != null
          ? `<span class="sig-badge sig-ast">AST #${s.ast_rank} (deg ${ch.degree})</span>`
          : `<span class="sig-badge sig-ast">AST deg ${ch.degree}</span>`;
      const expandedBadge = s.expanded_from
        ? `<span class="sig-badge sig-ast">1-hop from ${escHtml(s.expanded_from.split(".").pop())}</span>`
        : "";
      const kvBadge = `<span class="sig-badge sig-kv">KV-Page ${ch.kv_page_id}</span>`;

      const astMetaLines = [];
      if (ch.super_types?.length) {
        astMetaLines.push(`<div><strong>Inherits:</strong> <code>${escHtml(ch.super_types.join(", "))}</code></div>`);
      }
      if (ch.callees?.length) {
        astMetaLines.push(
          `<div><strong>Calls:</strong> <code>${escHtml(ch.callees.slice(0, 4).map((x) => x.split(".").pop()).join(", "))}</code></div>`
        );
      }
      if (ch.callers?.length) {
        astMetaLines.push(
          `<div><strong>Called by:</strong> <code>${escHtml(ch.callers.slice(0, 4).map((x) => x.split(".").pop()).join(", "))}</code></div>`
        );
      }

      const codeLines = ch.code.split("\n");
      const numberedCode = codeLines
        .map(
          (line, idx) =>
            `<div class="code-line"><span class="line-no">${ch.start_line + idx}</span><span class="code-text">${escHtml(line) || " "}</span></div>`
        )
        .join("");

      const ghLink = ch.github_url
        ? `<a href="${escHtml(ch.github_url)}" target="_blank" rel="noopener noreferrer">GitHub</a>`
        : "";

      const signatureBlock = ch.signature
        ? `<div class="chunk-signature">${escHtml(ch.signature)}</div>`
        : "";

      const expandedByDefault = false;
      return `
        <article class="chunk-card" id="chunk-card-${ch.citation_index}" data-cite-card="${ch.citation_index}">
          <div class="chunk-head">
            <div class="chunk-title-row">
              <div class="chunk-id-wrap">
                <span class="chunk-num">[${ch.citation_index}]</span>
                <span class="chunk-name" title="${escHtml(ch.chunk_id)}">${escHtml(ch.chunk_id)}</span>
              </div>
              <span class="kind-tag">${escHtml(ch.kind)}</span>
            </div>
            ${signatureBlock}
            <div class="chunk-file-row">
              <span title="${escHtml(ch.file)}">${escHtml(ch.file)}:L${ch.start_line}-L${ch.end_line}</span>
              ${ghLink}
            </div>
          </div>
          <div class="signal-row">
            ${vecBadge}${bm25Badge}${astBadge}${expandedBadge}${kvBadge}
          </div>
          ${astMetaLines.length ? `<div class="chunk-ast-meta">${astMetaLines.join("")}</div>` : ""}
          <div class="chunk-code-actions">
            <button type="button" class="chunk-code-toggle" data-toggle-code="${ch.citation_index}">
              <span>${expandedByDefault ? "Hide source code" : "Show full source code"}</span>
              <span>${codeLines.length} lines</span>
            </button>
            <button type="button" class="chunk-expand-btn" data-fullview-code="${ch.citation_index}">Full view</button>
          </div>
          <div class="chunk-code-box ${expandedByDefault ? "" : "hidden"}" id="chunk-code-${ch.citation_index}">
            ${numberedCode}
          </div>
        </article>
      `;
    })
    .join("");

  pane.querySelectorAll("[data-toggle-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = btn.dataset.toggleCode;
      const box = $(`chunk-code-${idx}`);
      const isHidden = box.classList.toggle("hidden");
      btn.querySelector("span").textContent = isHidden ? "Show full source code" : "Hide source code";
    });
  });

  pane.querySelectorAll("[data-fullview-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cite = Number(btn.dataset.fullviewCode);
      const ch = state.lastChunks.find((x) => x.citation_index === cite);
      if (!ch) return;
      $("codeModalTitle").textContent = `[${ch.citation_index}] ${ch.chunk_id}`;
      $("codeModalMeta").innerHTML = `
        <div>${escHtml(ch.file)}:L${ch.start_line}-L${ch.end_line} (${ch.code.split("\n").length} lines · ${escHtml(ch.kind)})</div>
        ${ch.signature ? `<div class="chunk-signature">${escHtml(ch.signature)}</div>` : ""}
      `;
      $("codeModalBody").innerHTML = ch.code
        .split("\n")
        .map(
          (line, idx) =>
            `<div class="code-line"><span class="line-no">${ch.start_line + idx}</span><span class="code-text">${escHtml(line) || " "}</span></div>`
        )
        .join("");
      openModal("codeModal");
    });
  });
}

function renderAstSubgraph(subgraph) {
  state.lastSubgraph = subgraph || { nodes: [], edges: [] };
  const wrap = $("graphCanvasWrap");
  const detail = $("graphNodeDetail");
  detail.classList.add("hidden");

  const nodes = state.lastSubgraph.nodes || [];
  const edges = state.lastSubgraph.edges || [];
  if (!nodes.length) {
    wrap.innerHTML = `
      <div class="inspector-empty">
        <p class="empty-title">No AST graph edges for this turn</p>
        <p class="empty-desc">Ask a question that retrieves code symbols to explore their call and inheritance graph.</p>
      </div>
    `;
    return;
  }

  const W = 540;
  const H = 360;
  const cx = W / 2;
  const cy = H / 2;
  const primaries = nodes.filter((n) => n.is_primary);
  const neighbors = nodes.filter((n) => !n.is_primary);

  const pos = {};
  primaries.forEach((n, i) => {
    const angle = (i / Math.max(1, primaries.length)) * Math.PI * 2 - Math.PI / 2;
    const r = primaries.length === 1 ? 0 : 72;
    pos[n.id] = { x: cx + Math.cos(angle) * r, y: cy + Math.sin(angle) * r };
  });
  neighbors.forEach((n, i) => {
    const angle = (i / Math.max(1, neighbors.length)) * Math.PI * 2;
    pos[n.id] = { x: cx + Math.cos(angle) * 155, y: cy + Math.sin(angle) * 130 };
  });

  const edgeSvg = edges
    .filter((e) => pos[e.source] && pos[e.target])
    .map((e) => {
      const s = pos[e.source];
      const t = pos[e.target];
      const dash = e.confidence === "EXTRACTED" ? "" : 'stroke-dasharray="4 3"';
      const stroke = e.relation === "inherits" ? "#6d28d9" : "#64748b";
      return `<line x1="${s.x.toFixed(1)}" y1="${s.y.toFixed(1)}" x2="${t.x.toFixed(1)}" y2="${t.y.toFixed(1)}" stroke="${stroke}" stroke-opacity="0.55" stroke-width="1.4" ${dash} />`;
    })
    .join("");

  const nodeSvg = nodes
    .map((n) => {
      const p = pos[n.id];
      const r = n.is_primary ? 11 : 7;
      const fill = n.is_primary ? "#1d4ed8" : "#6d28d9";
      const lbl = n.label.length > 20 ? n.label.slice(0, 19) + "…" : n.label;
      return `
        <g class="graph-node" data-node-id="${escHtml(n.id)}" style="cursor:pointer;">
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${fill}" stroke="#ffffff" stroke-width="2" />
          <text x="${(p.x + r + 5).toFixed(1)}" y="${(p.y + 4).toFixed(1)}" font-size="11" font-family="Cascadia Code, Consolas, monospace" fill="#0f172a">${escHtml(lbl)}</text>
        </g>
      `;
    })
    .join("");

  wrap.innerHTML = `
    <div style="width:100%;">
      <svg class="graph-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="AST knowledge subgraph">
        ${edgeSvg}
        ${nodeSvg}
      </svg>
      <div class="graph-legend" style="padding:6px 12px;border-top:1px solid #dce3ec;background:#fff;">
        <span><strong style="color:#1d4ed8;">●</strong> Retrieved chunk</span>
        <span><strong style="color:#6d28d9;">●</strong> 1-hop AST neighbor</span>
        <span>Solid = EXTRACTED · Dashed = INFERRED</span>
      </div>
    </div>
  `;

  wrap.querySelectorAll(".graph-node").forEach((g) => {
    g.addEventListener("click", () => {
      const nid = g.dataset.nodeId;
      const node = nodes.find((x) => x.id === nid);
      if (!node) return;
      const relEdges = edges.filter((e) => e.source === nid || e.target === nid);
      detail.classList.remove("hidden");
      detail.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
          <strong style="font-family:var(--font-mono);">${escHtml(node.id)}</strong>
          <button type="button" class="btn btn-secondary" style="height:26px;font-size:11.5px;" id="askNodeBtn">Ask about symbol</button>
        </div>
        <div style="color:var(--ink-secondary);margin-bottom:6px;">
          ${escHtml(node.kind)} · <code>${escHtml(node.file)}:L${node.line}</code> · degree ${node.degree}
        </div>
        ${relEdges
          .slice(0, 8)
          .map(
            (e) =>
              `<div style="font-family:var(--font-mono);font-size:11.5px;">${e.source === nid ? "→" : "←"} <strong>${escHtml(e.relation)}</strong> [${escHtml(e.confidence)}] ${escHtml((e.source === nid ? e.target : e.source).split(".").pop())}</div>`
          )
          .join("")}
      `;
      $("askNodeBtn").addEventListener("click", () => {
        $("questionInput").value = `Explain ${node.label} in ${node.file} and how it interacts with its callers and callees.`;
        submitQuestion();
      });
    });
  });
}

function focusCitation(citeIndex) {
  switchInspectorTab("chunks");
  document.querySelectorAll(".chunk-card.focused").forEach((el) => el.classList.remove("focused"));
  const card = $(`chunk-card-${citeIndex}`);
  if (!card) return;
  card.classList.add("focused");
  const box = $(`chunk-code-${citeIndex}`);
  if (box && box.classList.contains("hidden")) {
    box.classList.remove("hidden");
    const toggle = card.querySelector(`[data-toggle-code="${citeIndex}"] span`);
    if (toggle) toggle.textContent = "Hide source code";
  }
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function switchInspectorTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  $("tabChunks").classList.toggle("active", tabName === "chunks");
  $("tabGraph").classList.toggle("active", tabName === "graph");
  $("tabKv").classList.toggle("active", tabName === "kv");
}

async function submitQuestion() {
  if (state.busy) return;
  const input = $("questionInput");
  const question = input.value.trim();
  if (!question) return;

  state.busy = true;
  $("sendBtn").disabled = true;
  input.value = "";

  appendUserMessage(question);
  const turn = createAssistantTurn();
  pushStage(turn.stageLog, "Preparing hybrid AST + BM25 + Qdrant request...");

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        repo: state.activeRepo || null,
        mode: state.mode,
        top_k: Number($("topKSelect").value),
        expand_graph: $("expandGraphToggle").checked,
        include_tests: $("includeTestsToggle").checked,
        history: state.history.slice(-6),
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Chat request failed");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let sseBuffer = "";

    let answerBuffer = "";
    let finalMeta = null;
    let rafId = null;

    const flushMarkdown = () => {
      rafId = null;
      turn.content.innerHTML = renderMarkdown(answerBuffer);
      $("messagesContainer").scrollTop = $("messagesContainer").scrollHeight;
    };

    const handleEvent = (eventType, data) => {
      if (eventType === "status") {
        pushStage(turn.stageLog, data.stage);
      } else if (eventType === "repo_indexed") {
        state.activeRepo = data.repo;
        fetchRepos();
      } else if (eventType === "retrieval") {
        state.activeRepo = data.repo;
        renderRetrievedChunks(data.chunks || []);
        renderAstSubgraph(data.ast_subgraph);
        state.lastKvPacket = data.kv_packet_preview || "";
        $("kvPacketCode").textContent =
          state.lastKvPacket || "No prompt context packet generated (URL-only indexing turn).";
        renderContextBudget(data.context_stats);
      } else if (eventType === "token") {
        answerBuffer += data.text || "";
        if (rafId === null) {
          rafId = requestAnimationFrame(flushMarkdown);
        }
      } else if (eventType === "done") {
        finalMeta = data;
      } else if (eventType === "error") {
        throw new Error(data.detail || "Streaming error");
      }
    };

    const processSseBlock = (block) => {
      if (!block.trim()) return;
      let evt = "message";
      const dataLines = [];
      for (const rawLine of block.split(/\r?\n/)) {
        if (!rawLine || rawLine.startsWith(":")) continue;
        if (rawLine.startsWith("event:")) evt = rawLine.slice(6).trim();
        else if (rawLine.startsWith("data:")) dataLines.push(rawLine.slice(5).trim());
      }
      if (dataLines.length > 0) {
        handleEvent(evt, JSON.parse(dataLines.join("\n")));
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });
      const blocks = sseBuffer.split(/\r?\n\r?\n/);
      sseBuffer = blocks.pop() || "";
      for (const block of blocks) {
        processSseBlock(block);
      }
    }
    sseBuffer += decoder.decode();
    if (sseBuffer.trim()) {
      processSseBlock(sseBuffer);
    }

    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (answerBuffer) {
      turn.content.innerHTML = renderMarkdown(answerBuffer);
      $("messagesContainer").scrollTop = $("messagesContainer").scrollHeight;
    }
    turn.stageLog.querySelectorAll(".stage-item.active").forEach((el) => el.classList.remove("active"));

    if (finalMeta) {
      const t = finalMeta.timing_ms || {};
      const chips = [
        `repo: ${finalMeta.repo}`,
        `mode: ${state.mode}`,
        `provider: ${finalMeta.provider_used}`,
      ];
      if (t.vector_ms != null) chips.push(`vector ${t.vector_ms}ms`);
      if (t.bm25_ms != null) chips.push(`bm25 ${t.bm25_ms}ms`);
      if (t.total_ms != null) chips.push(`total ${t.total_ms}ms`);
      turn.meta.innerHTML = chips.map((c) => `<span class="meta-chip">${escHtml(c)}</span>`).join("");
    }

    if (state.lastChunks.length > 0) {
      state.history.push({ role: "user", content: question });
      state.history.push({ role: "assistant", content: answerBuffer });
    }
  } catch (err) {
    turn.content.innerHTML = `<p style="color:#b91c1c;"><strong>Error:</strong> ${escHtml(err.message)}</p>`;
  } finally {
    state.busy = false;
    $("sendBtn").disabled = false;
    input.focus();
  }
}

/* Modal helpers */
function openModal(id) {
  $(id).classList.remove("hidden");
}

function closeModal(id) {
  $(id).classList.add("hidden");
}

async function handleIndexModalSubmit(e) {
  e.preventDefault();
  const repoUrl = $("indexRepoUrl").value.trim();
  if (!repoUrl) return;
  const repoName = $("indexRepoName").value.trim() || null;
  const priorityPaths = $("indexPriorityPaths")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const embProvider = $("indexEmbProvider").value;

  $("startIndexBtn").disabled = true;
  $("indexProgressBox").classList.remove("hidden");
  $("indexProgressText").textContent = "Queued for ephemeral git clone & AST RAG indexing...";

  try {
    const res = await fetch("/api/repos/index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repo_url: repoUrl,
        repo_name: repoName,
        priority_paths: priorityPaths,
        embedding_provider: embProvider,
        include_tests: $("indexIncludeTests").checked,
      }),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Failed to start indexing");

    while (true) {
      await new Promise((r) => setTimeout(r, 800));
      const jres = await fetch(`/api/jobs/${job.job_id}`);
      const status = await jres.json();
      $("indexProgressText").textContent = status.stage || status.status;
      if (status.status === "completed") {
        state.activeRepo = status.summary.name;
        await fetchRepos();
        closeModal("indexModal");
        $("indexRepoForm").reset();
        break;
      }
      if (status.status === "failed") {
        throw new Error(status.error || "Indexing failed");
      }
    }
  } catch (err) {
    $("indexProgressText").textContent = `Error: ${err.message}`;
  } finally {
    $("startIndexBtn").disabled = false;
  }
}

async function handleSettingsSubmit(e) {
  e.preventDefault();
  const payload = {
    llm_provider: $("settingsProvider").value,
    llm_model: $("settingsModel").value.trim(),
    openai_base_url: $("settingsOpenaiBase").value.trim(),
    ollama_host: $("settingsOllamaHost").value.trim(),
  };
  if ($("settingsOpenaiKey").value.trim()) payload.openai_api_key = $("settingsOpenaiKey").value.trim();
  if ($("settingsGeminiKey").value.trim()) payload.gemini_api_key = $("settingsGeminiKey").value.trim();
  if ($("settingsAnthropicKey").value.trim()) payload.anthropic_api_key = $("settingsAnthropicKey").value.trim();

  const res = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    await fetchSettings();
    $("settingsOpenaiKey").value = "";
    $("settingsGeminiKey").value = "";
    $("settingsAnthropicKey").value = "";
    closeModal("settingsModal");
  }
}

function wireEvents() {
  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion();
  });

  $("questionInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuestion();
    }
  });

  $("repoSelect").addEventListener("change", (e) => {
    state.activeRepo = e.target.value;
    state.history = [];
    renderWelcomeState();
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchInspectorTab(btn.dataset.tab));
  });

  $("clearChatBtn").addEventListener("click", () => {
    state.history = [];
    renderWelcomeState();
  });

  $("openIndexModalBtn").addEventListener("click", () => {
    $("indexProgressBox").classList.add("hidden");
    openModal("indexModal");
  });

  $("openSettingsBtn").addEventListener("click", () => openModal("settingsModal"));

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
  });

  document.querySelectorAll(".modal-backdrop").forEach((bg) => {
    bg.addEventListener("click", (e) => {
      if (e.target === bg) closeModal(bg.id);
    });
  });

  $("messagesContainer").addEventListener("click", (e) => {
    const pill = e.target.closest(".cite-pill");
    if (pill) {
      focusCitation(Number(pill.dataset.cite));
    }
  });

  $("indexRepoForm").addEventListener("submit", handleIndexModalSubmit);
  $("settingsForm").addEventListener("submit", handleSettingsSubmit);
}

async function init() {
  wireEvents();
  try {
    await Promise.all([fetchRepos(), fetchSettings()]);
  } catch (err) {
    $("messagesContainer").innerHTML = `
      <div class="welcome-block">
        <h1 class="welcome-title">Cannot reach the local AST RAG API</h1>
        <p class="welcome-desc">
          Start the server with <code>python run.py</code> (or <code>.\\start.ps1</code>) and reload this page. Details: <code>${escHtml(err.message)}</code>
        </p>
      </div>
    `;
  }
}

init();

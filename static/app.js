const state = {
  sites: [],
  activeSiteId: null,
  histories: {}, // site_id -> [{ role, content }]
  busy: false,
};

const els = {
  apiBanner: document.getElementById("api-banner"),
  healthPill: document.getElementById("health-pill"),
  ingestForm: document.getElementById("ingest-form"),
  urlInput: document.getElementById("url-input"),
  maxPages: document.getElementById("max-pages"),
  maxDepth: document.getElementById("max-depth"),
  ingestBtn: document.getElementById("ingest-btn"),
  ingestStatus: document.getElementById("ingest-status"),
  sitesList: document.getElementById("sites-list"),
  sitesCount: document.getElementById("sites-count"),
  activeTitle: document.getElementById("active-title"),
  activeUrl: document.getElementById("active-url"),
  activeStats: document.getElementById("active-stats"),
  summaryStyle: document.getElementById("summary-style"),
  summarizeBtn: document.getElementById("summarize-btn"),
  chatMessages: document.getElementById("chat-messages"),
  chatForm: document.getElementById("chat-form"),
  questionInput: document.getElementById("question-input"),
  sendBtn: document.getElementById("send-btn"),
};

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderMarkdown(raw) {
  const escaped = escapeHtml(raw || "");
  const lines = escaped.split(/\r?\n/);
  const out = [];
  let inList = false;

  const formatInline = (str) =>
    str
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      const level = heading[1].length;
      out.push(`<h${level}>${formatInline(heading[2])}</h${level}>`);
      continue;
    }

    const bullet = line.match(/^[-*•]\s+(.*)$/);
    if (bullet) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${formatInline(bullet[1])}</li>`);
      continue;
    }

    if (inList) {
      out.push("</ul>");
      inList = false;
    }
    out.push(`<p>${formatInline(line)}</p>`);
  }

  if (inList) out.push("</ul>");
  return out.join("");
}

function setStatus(message, kind = "info") {
  if (!message) {
    els.ingestStatus.className = "status-msg hidden";
    els.ingestStatus.textContent = "";
    return;
  }
  els.ingestStatus.className = `status-msg ${kind}`;
  els.ingestStatus.textContent = message;
}

function setBusy(isBusy) {
  state.busy = isBusy;
  const hasSite = Boolean(state.activeSiteId);
  els.ingestBtn.disabled = isBusy;
  els.summarizeBtn.disabled = isBusy || !hasSite;
  els.summaryStyle.disabled = isBusy || !hasSite;
  els.questionInput.disabled = isBusy || !hasSite;
  els.sendBtn.disabled = isBusy || !hasSite;
}

function getActiveSite() {
  return state.sites.find((s) => s.site_id === state.activeSiteId) || null;
}

function renderSites() {
  els.sitesCount.textContent = String(state.sites.length);
  if (state.sites.length === 0) {
    els.sitesList.innerHTML =
      '<p class="empty-hint">No websites indexed yet. Enter a URL above to extract and store it in ChromaDB.</p>';
    return;
  }

  els.sitesList.innerHTML = "";
  for (const site of state.sites) {
    const card = document.createElement("div");
    card.className = `site-card${site.site_id === state.activeSiteId ? " active" : ""}`;
    card.innerHTML = `
      <div class="site-card-main">
        <div class="site-card-title" title="${escapeHtml(site.title)}">${escapeHtml(site.title)}</div>
        <div class="site-card-domain">${escapeHtml(site.domain)}</div>
        <div class="site-card-stats">${site.pages_count} page(s) · ${site.chunks_count} chunks</div>
      </div>
      <button type="button" class="delete-btn" title="Delete indexed site" aria-label="Delete ${escapeHtml(site.title)}">✕</button>
    `;

    card.querySelector(".site-card-main").addEventListener("click", () => selectSite(site.site_id));
    card.querySelector(".delete-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteSite(site.site_id);
    });
    els.sitesList.appendChild(card);
  }
}

function updateHeader() {
  const site = getActiveSite();
  if (!site) {
    els.activeTitle.textContent = "Select or index a website";
    els.activeUrl.classList.add("hidden");
    els.activeStats.classList.add("hidden");
    els.questionInput.placeholder = "Index or select a website first, then ask anything…";
    setBusy(state.busy);
    return;
  }

  els.activeTitle.textContent = site.title;
  els.activeUrl.textContent = site.url;
  els.activeUrl.href = site.url;
  els.activeUrl.classList.remove("hidden");
  els.activeStats.textContent = `${site.pages_count} page(s) indexed · ${site.chunks_count} vector chunks in ChromaDB`;
  els.activeStats.classList.remove("hidden");
  els.questionInput.placeholder = `Ask anything about ${site.domain}…`;
  setBusy(state.busy);
}

function selectSite(siteId) {
  state.activeSiteId = siteId;
  renderSites();
  updateHeader();

  // Keep welcome card only when switching to an untouched site
  if (!state.histories[siteId] || state.histories[siteId].length === 0) {
    const site = getActiveSite();
    els.chatMessages.innerHTML = "";
    const info = document.createElement("div");
    info.className = "welcome-card";
    info.innerHTML = `
      <h3>${escapeHtml(site.title)}</h3>
      <p>Ready! ${site.pages_count} page(s) and ${site.chunks_count} vector chunks are indexed in ChromaDB. Click <strong>Summarize Site</strong> for a complete overview or ask any specific question below.</p>
      <div class="starter-chips">
        <button type="button" class="chip" data-prompt="What are the main features or topics covered on this website?">Main features &amp; topics</button>
        <button type="button" class="chip" data-prompt="Are there any pricing details, plans, dates, or contact information mentioned?">Pricing &amp; contact info</button>
        <button type="button" class="chip" data-prompt="Who is the target audience of this website and what problem does it solve?">Target audience</button>
      </div>
    `;
    wireChips(info);
    els.chatMessages.appendChild(info);
  }
}

function wireChips(container) {
  container.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (!state.activeSiteId || state.busy) return;
      els.questionInput.value = chip.dataset.prompt || "";
      els.chatForm.requestSubmit();
    });
  });
}

function removeWelcomeCard() {
  const card = els.chatMessages.querySelector(".welcome-card");
  if (card) card.remove();
}

function appendMessage(role, content, options = {}) {
  removeWelcomeCard();
  const msg = document.createElement("div");
  msg.className = `message ${role}${options.isError ? " error" : ""}`;

  if (role === "user") {
    msg.textContent = content;
  } else {
    let html = "";
    if (options.tag) {
      html += `<span class="msg-tag">${escapeHtml(options.tag)}</span>`;
    }
    html += `<div class="msg-body">${renderMarkdown(content)}</div>`;

    if (options.sources && options.sources.length > 0) {
      const items = options.sources
        .map(
          (src, idx) => `
          <div class="source-item">
            <div class="source-head">
              <a href="${escapeHtml(src.url)}" target="_blank" rel="noopener noreferrer">
                [Source ${idx + 1}] ${escapeHtml(src.page_title || src.url)}
              </a>
              <span class="source-score">${Math.round(src.score * 100)}% match</span>
            </div>
            <div class="source-snippet">${escapeHtml(src.snippet)}</div>
          </div>`
        )
        .join("");

      html += `
        <details class="sources-box">
          <summary>View ${options.sources.length} retrieved source chunk(s)</summary>
          <div class="source-list">${items}</div>
        </details>
      `;
    }
    msg.innerHTML = html;
  }

  els.chatMessages.appendChild(msg);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return msg;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function loadHealth() {
  try {
    const h = await apiJson("/api/health");
    if (!h.api_key_configured) {
      els.apiBanner.classList.remove("hidden");
      els.healthPill.textContent = `⚠ Missing GEMINI_API_KEY · ${h.vector_db}`;
    } else {
      els.apiBanner.classList.add("hidden");
      els.healthPill.textContent = `● Ready · ${h.chat_model} · ChromaDB`;
    }
  } catch (err) {
    els.healthPill.textContent = "Backend unreachable";
  }
}

async function loadSites() {
  try {
    state.sites = await apiJson("/api/sites");
    if (!state.activeSiteId && state.sites.length > 0) {
      selectSite(state.sites[0].site_id);
    } else {
      renderSites();
      updateHeader();
    }
  } catch (err) {
    setStatus(`Failed to load indexed sites: ${err.message}`, "error");
  }
}

async function handleIngest(e) {
  e.preventDefault();
  const url = els.urlInput.value.trim();
  if (!url) return;

  setBusy(true);
  setStatus("Extracting website pages, chunking text, and storing embeddings in ChromaDB…", "info");

  try {
    const data = await apiJson("/api/ingest", {
      method: "POST",
      body: JSON.stringify({
        url,
        max_pages: Number(els.maxPages.value) || 5,
        max_depth: Number(els.maxDepth.value) || 2,
      }),
    });

    const site = data.site;
    const warningNote = data.warnings?.length ? ` (${data.warnings.length} skipped/warnings)` : "";
    setStatus(`Indexed ${site.pages_count} page(s) into ${site.chunks_count} vector chunks${warningNote}.`, "success");
    els.urlInput.value = "";

    await loadSites();
    state.histories[site.site_id] = [];
    selectSite(site.site_id);
    await loadHealth();
  } catch (err) {
    setStatus(err.message, "error");
  } finally {
    setBusy(false);
  }
}

async function deleteSite(siteId) {
  try {
    await apiJson(`/api/sites/${encodeURIComponent(siteId)}`, { method: "DELETE" });
    delete state.histories[siteId];
    if (state.activeSiteId === siteId) {
      state.activeSiteId = null;
    }
    await loadSites();
    await loadHealth();
  } catch (err) {
    setStatus(err.message, "error");
  }
}

async function handleSummarize() {
  if (!state.activeSiteId || state.busy) return;
  const style = els.summaryStyle.value;
  setBusy(true);
  appendMessage("user", `Summarize the entire website (${style}).`);
  const placeholder = appendMessage("assistant", "Generating full website summary from all indexed chunks…", {
    tag: "Summarizing",
  });

  try {
    const data = await apiJson("/api/summarize", {
      method: "POST",
      body: JSON.stringify({ site_id: state.activeSiteId, style }),
    });
    placeholder.remove();
    const mode = data.used_map_reduce ? "Map-Reduce" : "Full-Context";
    appendMessage("assistant", data.summary, {
      tag: `Whole-Site Summary · ${mode} · ${data.pages_covered} page(s) / ${data.chunks_covered} chunks`,
    });
    const hist = state.histories[state.activeSiteId] || [];
    hist.push({ role: "user", content: `Summarize the website (${style})` });
    hist.push({ role: "assistant", content: data.summary });
    state.histories[state.activeSiteId] = hist;
  } catch (err) {
    placeholder.remove();
    appendMessage("assistant", err.message, { tag: "Error", isError: true });
  } finally {
    setBusy(false);
  }
}

async function handleChat(e) {
  e.preventDefault();
  if (!state.activeSiteId || state.busy) return;
  const question = els.questionInput.value.trim();
  if (!question) return;

  els.questionInput.value = "";
  setBusy(true);
  appendMessage("user", question);
  const placeholder = appendMessage("assistant", "Searching ChromaDB and drafting a grounded answer…", {
    tag: "RAG Retrieval",
  });

  const hist = state.histories[state.activeSiteId] || [];
  try {
    const data = await apiJson("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        site_id: state.activeSiteId,
        question,
        top_k: 6,
        history: hist.slice(-6),
      }),
    });
    placeholder.remove();
    appendMessage("assistant", data.answer, {
      tag: "RAG Answer",
      sources: data.sources,
    });
    hist.push({ role: "user", content: question });
    hist.push({ role: "assistant", content: data.answer });
    state.histories[state.activeSiteId] = hist;
  } catch (err) {
    placeholder.remove();
    appendMessage("assistant", err.message, { tag: "Error", isError: true });
  } finally {
    setBusy(false);
  }
}

wireChips(document);
els.ingestForm.addEventListener("submit", handleIngest);
els.summarizeBtn.addEventListener("click", handleSummarize);
els.chatForm.addEventListener("submit", handleChat);

loadHealth();
loadSites();

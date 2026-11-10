"use strict";

// All server text is inserted with textContent; links are restricted to http(s).

const EXAMPLES = [
  "retry failed tasks on a schedule",
  "extract tables from PDF pages",
  "validate and serialize JSON into Python objects",
  "crawl web pages and follow links",
  "tag named entities in text",
  "store and search vector embeddings",
];
const MODE_NAMES = { bm25: "Keyword (BM25)", semantic: "Semantic", hybrid: "Hybrid" };
const SCORE_LABELS = { bm25: "BM25 score", semantic: "cosine similarity", hybrid: "RRF score" };
const DEFAULTS = { mode: "bm25", top_k: "10", evidence_k: "3" };
const STOPWORDS = new Set(("a an and are as at be by for from how i in into is it of on or " +
  "that the to with without my me we our can do does using use").split(" "));

const $ = (selector) => document.querySelector(selector);
const form = $("#search-form");
const queryInput = $("#query");
const submitButton = $("#submit");
const statusLine = $("#status");
const results = $("#results");
const intro = $("#intro");
const modeNote = $("#mode-note");

let semanticAvailable = true;
let activeRequest = null;

function element(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  for (const [name, value] of Object.entries(options.attrs || {})) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

function safeUrl(value) {
  try {
    const url = new URL(value, window.location.href);
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}

function setLink(anchor, href, text) {
  anchor.textContent = text;
  const url = safeUrl(href);
  if (url) anchor.href = url;
  else anchor.removeAttribute("href");
}

function formatScore(value, mode) {
  if (typeof value !== "number") return "";
  return mode === "hybrid" ? value.toFixed(4) : value.toFixed(3);
}

function queryTerms(text) {
  const terms = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  return [...new Set(terms.filter((term) => term.length > 1 && !STOPWORDS.has(term)))];
}

// Build highlighted text from text nodes and <mark> elements only.
function highlighted(text, terms) {
  const fragment = document.createDocumentFragment();
  if (!terms.length) {
    fragment.append(text);
    return fragment;
  }
  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const pattern = new RegExp(`(?<![\\p{L}\\p{N}])(${escaped.join("|")})(?![\\p{L}\\p{N}])`, "giu");
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    fragment.append(text.slice(last, match.index), element("mark", { text: match[0] }));
    last = match.index + match[0].length;
  }
  fragment.append(text.slice(last));
  return fragment;
}

/* ---------- form state <-> URL ---------- */

function selectedMode() {
  return form.elements.mode.value || DEFAULTS.mode;
}

function readForm() {
  const mode = selectedMode();
  const params = new URLSearchParams();
  params.set("query", queryInput.value.trim());
  if (mode !== DEFAULTS.mode) params.set("mode", mode);
  for (const name of ["category", "top_k", "evidence_k"]) {
    const value = form.elements[name].value;
    if (value && value !== DEFAULTS[name]) params.set(name, value);
  }
  const scoring = { k1: ["bm25", "hybrid"], b: ["bm25", "hybrid"], rrf_k: ["hybrid"] };
  for (const [name, modes] of Object.entries(scoring)) {
    const value = form.elements[name].value.trim();
    if (value !== "" && modes.includes(mode)) params.set(name, value);
  }
  return params;
}

function selectValue(select, value, fallback) {
  const exists = [...select.options].some((option) => option.value === value);
  select.value = exists ? value : fallback;
}

function writeForm(params) {
  queryInput.value = params.get("query") || "";
  const mode = params.get("mode") || DEFAULTS.mode;
  const radio = form.querySelector(`input[name="mode"][value="${CSS.escape(mode)}"]`);
  (radio || form.querySelector('input[name="mode"][value="bm25"]')).checked = true;
  selectValue(form.elements.category, params.get("category") || "", "");
  selectValue(form.elements.top_k, params.get("top_k"), DEFAULTS.top_k);
  selectValue(form.elements.evidence_k, params.get("evidence_k"), DEFAULTS.evidence_k);
  for (const name of ["k1", "b", "rrf_k"]) form.elements[name].value = params.get(name) || "";
  if (["k1", "b", "rrf_k"].some((name) => params.has(name))) $("#scoring").open = true;
  syncModeFields();
}

function syncModeFields() {
  const mode = selectedMode();
  for (const node of form.querySelectorAll("[data-modes]")) {
    node.hidden = !node.dataset.modes.split(" ").includes(mode);
  }
}

/* ---------- rendering ---------- */

function setStatus(text, loading = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("loading", loading);
}

function showMessage(kind, title, body, action) {
  const box = element("div", { className: `message ${kind}` },
    element("h2", { text: title }));
  if (body) box.append(element("p", { text: body }));
  if (action) box.append(element("p", {}, action));
  if (kind === "error") box.setAttribute("role", "alert");
  results.replaceChildren(box);
}

function errorDetail(status, body) {
  const detail = body && body.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => {
      const field = Array.isArray(item.loc) ? item.loc.filter((part) => part !== "query").join(".") : "";
      const message = String(item.msg || "Invalid value").replace(/^Value error, /, "");
      return field ? `${field}: ${message}` : message;
    }).join("; ");
  }
  return `The server responded with status ${status}.`;
}

function renderSnippets(container, snippets) {
  if (!snippets || !snippets.length) return;
  container.hidden = false;
  container.querySelector("summary").textContent =
    snippets.length === 1 ? "1 code example" : `${snippets.length} code examples`;
  const list = container.querySelector(".snippet-list");
  for (const snippet of snippets) {
    const source = element("a", { attrs: { target: "_blank", rel: "noopener noreferrer" } });
    setLink(source, snippet.source_url, "source");
    const label = [snippet.language, snippet.variant].filter(Boolean).join(" · ") || "code";
    list.append(element("div", { className: "snippet" },
      element("div", { className: "snippet-meta" }, element("span", { text: label }), source),
      element("pre", {}, element("code", { text: snippet.text }))));
  }
}

function passageScore(item, mode) {
  if (mode !== "hybrid") return `${formatScore(item.score, mode)}`;
  const parts = [];
  if (item.bm25_rank != null) parts.push(`BM25 #${item.bm25_rank}`);
  if (item.semantic_rank != null) parts.push(`semantic #${item.semantic_rank}`);
  return parts.join(" · ");
}

function renderPassage(item, mode, terms) {
  const node = $("#evidence-template").content.firstElementChild.cloneNode(true);
  setLink(node.querySelector(".source"), item.source_url, item.page_title || item.source_url);
  node.querySelector(".passage-score").textContent = passageScore(item, mode);
  const crumbs = node.querySelector(".crumbs");
  if (item.heading_path && item.heading_path.length) crumbs.textContent = item.heading_path.join(" › ");
  else crumbs.remove();
  const text = node.querySelector(".passage-text");
  text.append(highlighted(item.text, terms));
  if (item.text.length > 420) {
    text.classList.add("clamped");
    const more = node.querySelector(".more");
    more.hidden = false;
    more.addEventListener("click", () => {
      const clamped = text.classList.toggle("clamped");
      more.textContent = clamped ? "Show full passage" : "Show less";
    });
  }
  renderSnippets(node.querySelector(".snippets"), item.code_snippets);
  return node;
}

function renderHit(hit, mode, terms) {
  const node = $("#hit-template").content.firstElementChild.cloneNode(true);
  const library = hit.library;
  node.querySelector(".rank").textContent = hit.rank;
  setLink(node.querySelector(".library-link"), library.official_url, library.name);
  const meta = node.querySelector(".meta");
  meta.append(element("code", { text: library.package_name }), ` · version ${library.version}`);
  node.querySelector(".score-value").textContent = formatScore(hit.score, mode);
  node.querySelector(".score-label").textContent = SCORE_LABELS[mode];
  node.querySelector(".description").textContent = library.description;
  const tags = node.querySelector(".tags");
  tags.append(element("li", { className: "category", text: hit.category }));
  for (const tag of library.capability_tags || []) tags.append(element("li", { text: tag }));
  if (mode === "hybrid") {
    const components = node.querySelector(".components");
    const rank = (value) => (value == null ? "not ranked" : `#${value}`);
    components.textContent = `Keyword rank ${rank(hit.bm25_rank)} · semantic rank ${rank(hit.semantic_rank)}`;
    components.hidden = false;
  }
  const evidence = node.querySelector(".evidence");
  for (const item of hit.evidence) evidence.append(renderPassage(item, mode, terms));
  const license = node.querySelector(".license");
  const licenseLink = element("a", { attrs: { target: "_blank", rel: "noopener noreferrer" } });
  setLink(licenseLink, library.license_url, library.license_name);
  license.append("License: ", licenseLink, `. ${library.attribution}`);
  return node;
}

function renderResults(body, params) {
  const response = body.result;
  const mode = body.mode;
  const hits = response.hits;
  const category = response.query.category;
  const eligible = response.eligible_counts.libraries;
  const scope = category ? ` in ${category}` : "";
  if (!hits.length) {
    setStatus("");
    let action = null;
    if (category) {
      action = element("button", { className: "link-button", text: "Search all categories", attrs: { type: "button" } });
      action.addEventListener("click", () => {
        form.elements.category.value = "";
        search(readForm(), { push: true });
      });
    }
    const why = eligible === 0
      ? `No indexed libraries belong to ${category}.`
      : `None of the ${eligible} ${eligible === 1 ? "library" : "libraries"}${scope} had a passage matching this description.`;
    showMessage("empty", `No libraries matched “${response.query.text}”`,
      `${why} Try describing the task with different words${category ? " or widening the category" : ""}.`, action);
    return;
  }
  setStatus(`${hits.length} of ${eligible} ${eligible === 1 ? "library" : "libraries"}${scope} · ` +
    `${MODE_NAMES[mode]} · ${body.took_ms.toFixed(1)} ms`);
  const terms = mode === "semantic" ? [] : queryTerms(params.get("query"));
  results.replaceChildren(...hits.map((hit) => renderHit(hit, mode, terms)));
}

/* ---------- requests ---------- */

async function getJson(path, signal) {
  const response = await fetch(path, { headers: { Accept: "application/json" }, signal });
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  return { response, body };
}

async function search(params, { push = false } = {}) {
  const query = params.get("query") || "";
  if (!query.trim()) {
    setStatus("Describe a task to search for.");
    queryInput.focus();
    return;
  }
  const url = `?${params.toString()}`;
  if (push && url !== window.location.search) history.pushState(null, "", url);
  document.title = `${query} · LibraryLens`;
  intro.hidden = true;
  if (activeRequest) activeRequest.abort();
  const controller = new AbortController();
  activeRequest = controller;
  submitButton.disabled = true;
  results.setAttribute("aria-busy", "true");
  setStatus(`Searching with ${MODE_NAMES[params.get("mode") || "bm25"]}…`, true);
  try {
    const { response, body } = await getJson(`/api/search?${params.toString()}`, controller.signal);
    // getJson turns an abort during body parsing into body === null, and Back to the
    // intro aborts without starting a new request, so check the signal itself as well.
    if (controller.signal.aborted || activeRequest !== controller) return;
    if (!response.ok) {
      setStatus("");
      const titles = { 422: "Check the search settings", 503: "This mode is not available yet" };
      showMessage("error", titles[response.status] || "Search failed", errorDetail(response.status, body));
      return;
    }
    renderResults(body, params);
  } catch (error) {
    if (error.name === "AbortError") return;
    setStatus("");
    showMessage("error", "Could not reach the LibraryLens server",
      "Check that liblens serve is still running, then try again.");
  } finally {
    if (activeRequest === controller) {
      activeRequest = null;
      submitButton.disabled = false;
      results.setAttribute("aria-busy", "false");
    }
  }
}

function showIntro() {
  if (activeRequest) activeRequest.abort();
  intro.hidden = false;
  results.replaceChildren();
  setStatus("");
  document.title = "LibraryLens";
}

/* ---------- startup ---------- */

function renderExamples() {
  const list = $("#examples");
  for (const text of EXAMPLES) {
    const button = element("button", { text, attrs: { type: "button" } });
    button.addEventListener("click", () => {
      queryInput.value = text;
      search(readForm(), { push: true });
    });
    list.append(element("li", {}, button));
  }
}

async function loadCategories() {
  const { response, body } = await getJson("/api/categories");
  if (!response.ok) throw new Error("categories");
  const select = form.elements.category;
  // Names only: /api/categories counts indexed libraries, not query matches, so a
  // count here would read as a number of results.
  for (const item of body) {
    select.append(element("option", { text: item.category, attrs: { value: item.category } }));
  }
}

async function loadHealth() {
  const { response, body } = await getJson("/api/health");
  if (!response.ok) throw new Error("health");
  const counts = body.counts;
  const info = $("#index-info");
  const snapshots = element("details", {},
    element("summary", { text: `${body.snapshot_ids.length} frozen snapshots` }),
    element("ul", { className: "snapshot-list" },
      ...body.snapshot_ids.map((id) => element("li", {}, element("code", { text: id })))));
  info.replaceChildren(
    `Index: ${counts.libraries} ${counts.libraries === 1 ? "library" : "libraries"}, ` +
    `${counts.documents} documents, ${counts.passages} passages. ` +
    "Results are reproducible for the same snapshots and settings.", snapshots,
  );
  semanticAvailable = body.semantic.available;
  if (!semanticAvailable) {
    for (const value of ["semantic", "hybrid"]) {
      form.querySelector(`input[name="mode"][value="${value}"]`).disabled = true;
    }
    modeNote.textContent = `Semantic and hybrid search are unavailable: ${body.semantic.detail || "prepared embeddings did not load."}`;
    modeNote.hidden = false;
  }
}

async function start() {
  renderExamples();
  const indexError = () => {
    $("#index-info").textContent = "Could not load index details from the server.";
  };
  // Searching does not depend on health, so a shared link need not wait for it.
  loadHealth().catch(indexError);
  // The category select must be populated before the URL's category can be shown.
  await loadCategories().catch(indexError);
  // The form is the source of truth: values the controls cannot show fall back to defaults.
  writeForm(new URLSearchParams(window.location.search));
  if (queryInput.value.trim()) search(readForm());
  else queryInput.focus();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  search(readForm(), { push: true });
});
// Once results are shown, choices from fixed options rerun the search so the results
// match the form. Typed scoring parameters still wait for Search.
const RERUN_ON_CHANGE = new Set(["mode", "category", "top_k", "evidence_k"]);

form.addEventListener("change", (event) => {
  const name = event.target.name;
  if (name === "mode") syncModeFields();
  if (RERUN_ON_CHANGE.has(name) && intro.hidden && queryInput.value.trim()) {
    search(readForm(), { push: true });
  }
});
window.addEventListener("popstate", () => {
  writeForm(new URLSearchParams(window.location.search));
  if (queryInput.value.trim()) search(readForm());
  else showIntro();
});

start();

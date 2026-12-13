const SAMPLE_FAKE = {
  title: "SHOCKING LEAKED MEMO: Central Bank Planning Secret Overnight Cash Confiscation!",
  text: "Anonymous insiders claim top banking elites signed a secret midnight directive to freeze every citizen's checking account next Friday and replace all paper dollars with trackable digital tokens. Mainstream media outlets have been ordered to stay silent while insiders quietly move their wealth offshore. Share this urgent warning before censors delete it!"
};

const SAMPLE_REAL = {
  title: "Federal Reserve Leaves Interest Rates Unchanged Amid Inflation Outlook",
  text: "Monetary policymakers voted on Wednesday to hold the benchmark overnight lending rate steady following moderating consumer price growth. Economists noted that core services inflation remains slightly above target, prompting officials to emphasize a data-dependent outlook before considering future rate adjustments."
};

const HISTORY_STORAGE_KEY = "verilens_recent_checks_v1";
const MAX_HISTORY_ITEMS = 5;

const titleInput = document.getElementById("title");
const textInput = document.getElementById("text");
const wordCountEl = document.getElementById("wordCount");
const crossCheckToggle = document.getElementById("crossCheckToggle");
const form = document.getElementById("analyzeForm");
const submitBtn = document.getElementById("submitBtn");
const clearBtn = document.getElementById("clearBtn");
const loadFakeBtn = document.getElementById("loadFakeBtn");
const loadRealBtn = document.getElementById("loadRealBtn");
const errorAlert = document.getElementById("errorAlert");

const headerModelBadge = document.getElementById("headerModelBadge");
const headerStatusDot = document.getElementById("headerStatusDot");
const headerModelName = document.getElementById("headerModelName");

const tabAnalysisBtn = document.getElementById("tabAnalysisBtn");
const tabBenchmarkBtn = document.getElementById("tabBenchmarkBtn");
const panelAnalysis = document.getElementById("panelAnalysis");
const panelBenchmark = document.getElementById("panelBenchmark");

const emptyState = document.getElementById("emptyState");
const analyzingCard = document.getElementById("analyzingCard");
const analyzingSub = document.getElementById("analyzingSub");
const stepGoogle = document.getElementById("stepGoogle");
const stepItems = Array.from(document.querySelectorAll(".step-item"));

const resultCard = document.getElementById("resultCard");
const verdictBanner = document.getElementById("verdictBanner");
const verdictLeft = document.getElementById("verdictLeft");
const copyReportBtn = document.getElementById("copyReportBtn");
const modelUsedEl = document.getElementById("modelUsed");
const confidenceValueEl = document.getElementById("confidenceValue");
const progressTrack = document.getElementById("progressTrack");
const progressFill = document.getElementById("progressFill");
const probRealText = document.getElementById("probRealText");
const probFakeText = document.getElementById("probFakeText");
const dualBarReal = document.getElementById("dualBarReal");
const dualBarFake = document.getElementById("dualBarFake");

const signalsWrap = document.getElementById("signalsWrap");
const statsGrid = document.getElementById("statsGrid");

const googleSection = document.getElementById("googleSection");
const googleStatusPill = document.getElementById("googleStatusPill");
const googleSummary = document.getElementById("googleSummary");
const googleQueryWrap = document.getElementById("googleQueryWrap");
const googleSearchLink = document.getElementById("googleSearchLink");
const sourcesList = document.getElementById("sourcesList");

const benchmarkMeta = document.getElementById("benchmarkMeta");
const benchmarkBody = document.getElementById("benchmarkBody");

const historyList = document.getElementById("historyList");
const historyCount = document.getElementById("historyCount");
const historyFilters = document.getElementById("historyFilters");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

const BASE_ORIGIN = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
const PREDICT_URL = `${BASE_ORIGIN}/predict`;
const MODEL_INFO_URL = `${BASE_ORIGIN}/model-info`;

let stepTimers = [];
let activeModelName = "";
let lastReportData = null;
let activeHistoryId = null;
let historyFilter = "all";

const STATUS_LABELS = {
  corroborated: "Corroborated on Google News",
  related_coverage: "Related Coverage Found",
  unverified: "No Direct Matches Found",
  unavailable: "Cross-Check Unavailable"
};

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function switchTab(tabName) {
  const isAnalysis = tabName === "analysis";
  tabAnalysisBtn.classList.toggle("active", isAnalysis);
  tabBenchmarkBtn.classList.toggle("active", !isAnalysis);
  tabAnalysisBtn.setAttribute("aria-selected", String(isAnalysis));
  tabBenchmarkBtn.setAttribute("aria-selected", String(!isAnalysis));
  panelAnalysis.classList.toggle("active", isAnalysis);
  panelBenchmark.classList.toggle("active", !isAnalysis);
}

function updateWordCount() {
  const trimmed = textInput.value.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  const chars = textInput.value.length;
  wordCountEl.textContent = `${words} ${words === 1 ? "word" : "words"} · ${chars} chars`;
}

function showError(message) {
  errorAlert.textContent = message;
  errorAlert.classList.add("visible");
}

function hideError() {
  errorAlert.textContent = "";
  errorAlert.classList.remove("visible");
}

function setLoading(isLoading) {
  submitBtn.disabled = isLoading;
  submitBtn.classList.toggle("loading", isLoading);
  submitBtn.querySelector(".btn-label").textContent = isLoading ? "Analyzing..." : "Analyze Article";
}

function clearStepTimers() {
  stepTimers.forEach((id) => clearTimeout(id));
  stepTimers = [];
}

function setStepState(activeIdx) {
  stepItems.forEach((item, idx) => {
    item.classList.remove("active", "done");
    const dot = item.querySelector(".step-dot");
    if (idx < activeIdx) {
      item.classList.add("done");
      dot.textContent = "\u2713";
    } else if (idx === activeIdx) {
      item.classList.add("active");
      dot.textContent = "";
    } else {
      dot.textContent = "";
    }
  });
}

function startAnalyzingAnimation(withGoogleCheck) {
  switchTab("analysis");
  clearStepTimers();
  emptyState.style.display = "none";
  resultCard.classList.remove("visible");
  stepGoogle.style.display = withGoogleCheck ? "flex" : "none";
  analyzingSub.textContent = withGoogleCheck
    ? "Running NLP classifier and live Google News verification"
    : "Running NLP linguistic classifier";

  analyzingCard.classList.add("visible");
  setStepState(0);

  stepTimers.push(setTimeout(() => setStepState(1), 220));
  if (withGoogleCheck) {
    stepTimers.push(setTimeout(() => setStepState(2), 480));
  } else {
    stepTimers.push(setTimeout(() => setStepState(3), 480));
  }
}

function finishAnalyzingAnimation() {
  clearStepTimers();
  setStepState(stepItems.length);
  analyzingCard.classList.remove("visible");
}

function renderSignals(signals) {
  if (!Array.isArray(signals) || signals.length === 0) {
    signalsWrap.innerHTML = `<span class="sub-heading-hint">No strong lexical n-grams extracted.</span>`;
    return;
  }
  signalsWrap.innerHTML = signals
    .map((sig) => {
      const cls = sig.direction === "Fake" ? "fake" : "real";
      const arrow = sig.direction === "Fake" ? "Fake cue" : "Real cue";
      return `
        <span class="signal-chip ${cls}" title="Weight magnitude: ${sig.impact}">
          <span>${escapeHtml(sig.term)}</span>
          <span class="signal-dir">&middot; ${arrow}</span>
        </span>
      `;
    })
    .join("");
}

function renderLinguisticStats(stats) {
  if (!stats) {
    statsGrid.innerHTML = "";
    return;
  }
  const upperPct = Math.round((stats.uppercase_ratio || 0) * 100);
  const upperFlagged = upperPct >= 8;
  const exclamFlagged = (stats.exclamation_count || 0) >= 2;

  const cards = [
    { label: "Words", value: stats.word_count, flagged: false },
    { label: "Sentences", value: stats.sentence_count, flagged: false },
    { label: "ALL-CAPS", value: `${upperPct}%`, flagged: upperFlagged },
    { label: "Exclamations", value: stats.exclamation_count, flagged: exclamFlagged },
    { label: "Avg Word Len", value: stats.avg_word_length, flagged: false }
  ];

  statsGrid.innerHTML = cards
    .map(
      (c) => `
      <div class="stat-card ${c.flagged ? "flagged" : ""}">
        <div class="stat-card-label">${c.label}</div>
        <div class="stat-card-val">${c.value}</div>
      </div>
    `
    )
    .join("");
}

function renderBenchmarkTable(allResults, winningModel, datasetSource) {
  if (datasetSource) {
    benchmarkMeta.textContent = `Dataset: ${datasetSource} · 80/20 stratified train-test evaluation`;
  }
  if (!Array.isArray(allResults) || allResults.length === 0) {
    benchmarkBody.innerHTML = `<tr><td colspan="5">No benchmark metrics available.</td></tr>`;
    return;
  }

  benchmarkBody.innerHTML = allResults
    .map((row) => {
      const isWinner = row.name === winningModel;
      return `
        <tr class="${isWinner ? "winner-row" : ""}">
          <td>
            <div class="pipeline-cell">
              <span>${escapeHtml(row.name)}</span>
              ${isWinner ? '<span class="winner-tag">Best</span>' : ""}
            </div>
          </td>
          <td class="num">${(row.accuracy * 100).toFixed(1)}%</td>
          <td class="num">${(row.precision * 100).toFixed(1)}%</td>
          <td class="num">${(row.recall * 100).toFixed(1)}%</td>
          <td class="num">${(row.f1 * 100).toFixed(1)}%</td>
        </tr>
      `;
    })
    .join("");
}

function renderGoogleCheck(gc) {
  if (!gc) {
    googleSection.classList.remove("visible");
    return;
  }

  googleSection.classList.add("visible");
  googleStatusPill.className = `status-pill ${gc.status}`;
  googleStatusPill.textContent = STATUS_LABELS[gc.status] || gc.status;
  googleSummary.textContent = gc.summary;

  googleQueryWrap.innerHTML = gc.query
    ? `Query: <code>${escapeHtml(gc.query)}</code>`
    : "";
  googleSearchLink.href = gc.google_search_url || "https://news.google.com/";

  if (!gc.sources || gc.sources.length === 0) {
    sourcesList.innerHTML = "";
    return;
  }

  sourcesList.innerHTML = gc.sources
    .map((src) => {
      const matchPct = Math.round((src.relevance || 0) * 100);
      return `
        <article class="source-item">
          <div class="source-top">
            <span class="publisher-tag">${escapeHtml(src.source)}</span>
            <span class="match-score">${matchPct}% keyword match</span>
          </div>
          <a class="source-headline" href="${escapeHtml(src.url)}" target="_blank" rel="noopener noreferrer">
            ${escapeHtml(src.title)}
          </a>
          ${src.published_at ? `<div class="source-date">${escapeHtml(src.published_at)}</div>` : ""}
        </article>
      `;
    })
    .join("");
}

function renderResult(data) {
  lastReportData = data;
  const isFake = data.prediction === "Fake";
  const pct = Math.min(100, Math.max(0, Math.round(data.confidence * 1000) / 10));

  verdictBanner.className = `verdict-banner ${isFake ? "fake" : "real"}`;
  verdictLeft.innerHTML = isFake
    ? `
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
        <line x1="12" y1="9" x2="12" y2="13"></line>
        <line x1="12" y1="17" x2="12.01" y2="17"></line>
      </svg>
      <div>
        <div class="verdict-tag">NLP Verdict</div>
        <div class="verdict-label">Likely Fake News</div>
      </div>
    `
    : `
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
        <polyline points="22 4 12 14.01 9 11.01"></polyline>
      </svg>
      <div>
        <div class="verdict-tag">NLP Verdict</div>
        <div class="verdict-label">Likely Real News</div>
      </div>
    `;

  modelUsedEl.textContent = data.model_used;
  confidenceValueEl.textContent = `${pct.toFixed(1)}%`;
  progressTrack.setAttribute("aria-valuenow", String(Math.round(pct)));
  progressFill.className = `progress-fill ${isFake ? "fake" : "real"}`;
  progressFill.style.width = "0%";

  const probs = data.probabilities || {
    Real: isFake ? 1 - data.confidence : data.confidence,
    Fake: isFake ? data.confidence : 1 - data.confidence
  };
  const realPct = Math.round((probs.Real || 0) * 1000) / 10;
  const fakePct = Math.round((probs.Fake || 0) * 1000) / 10;
  probRealText.textContent = `Real: ${realPct.toFixed(1)}%`;
  probFakeText.textContent = `Fake: ${fakePct.toFixed(1)}%`;
  dualBarReal.style.width = `${realPct}%`;
  dualBarFake.style.width = `${fakePct}%`;

  renderSignals(data.top_signals);
  renderLinguisticStats(data.linguistic_stats);
  renderGoogleCheck(data.google_check);

  if (Array.isArray(data.all_results) && data.all_results.length > 0) {
    renderBenchmarkTable(data.all_results, data.model_used, null);
  }

  emptyState.style.display = "none";
  resultCard.classList.add("visible");
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      progressFill.style.width = `${pct}%`;
    });
  });
}

function getHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistoryItem(title, text, responseData) {
  try {
    const existing = getHistory().filter(
      (item) => !(item.rawTitle === title && item.text === text)
    );
    const preview =
      title ||
      (text.length > 72 ? `${text.slice(0, 72).trim()}...` : text) ||
      "(No headline)";
    const newId = Date.now();
    const entry = {
      id: newId,
      title: preview,
      rawTitle: title,
      text,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      result: responseData
    };
    const updated = [entry, ...existing].slice(0, MAX_HISTORY_ITEMS);
    activeHistoryId = newId;
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(updated));
    renderHistory();
  } catch {
    // Ignore localStorage quota/private mode errors
  }
}

function getGoogleShortTag(gc) {
  if (!gc) return "NLP Only";
  const map = {
    corroborated: "Corroborated",
    related_coverage: "Related News",
    unverified: "No Matches",
    unavailable: "RSS Offline"
  };
  return map[gc.status] || "Checked";
}

function renderHistory() {
  const allItems = getHistory();
  historyCount.textContent = `${allItems.length} / ${MAX_HISTORY_ITEMS}`;
  clearHistoryBtn.classList.toggle("hidden", allItems.length === 0);
  historyFilters.style.display = allItems.length > 0 ? "inline-flex" : "none";

  if (!allItems.length) {
    historyList.innerHTML = `
      <div class="history-empty">
        <div class="history-empty-icon" aria-hidden="true">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="10"></circle>
            <polyline points="12 6 12 12 16 14"></polyline>
          </svg>
        </div>
        <span>Your last ${MAX_HISTORY_ITEMS} analyzed articles appear here locally for quick comparison.</span>
      </div>
    `;
    return;
  }

  const filtered =
    historyFilter === "all"
      ? allItems
      : allItems.filter((item) => item.result?.prediction === historyFilter);

  if (!filtered.length) {
    historyList.innerHTML = `<div class="history-empty"><span>No ${escapeHtml(historyFilter)} articles in recent history.</span></div>`;
    return;
  }

  historyList.innerHTML = filtered
    .map((item) => {
      const isFake = item.result?.prediction === "Fake";
      const pct = Math.min(100, Math.max(0, Math.round((item.result?.confidence || 0) * 1000) / 10));
      const words = item.result?.linguistic_stats?.word_count;
      const wordLabel = typeof words === "number" ? ` · ${words}w` : "";
      const googleTag = getGoogleShortTag(item.result?.google_check);
      const googleClass = item.result?.google_check?.status === "corroborated" ? "corroborated" : "unverified";
      const isActive = item.id === activeHistoryId;

      return `
        <div class="history-row ${isFake ? "fake-accent" : "real-accent"} ${isActive ? "active" : ""}">
          <button type="button" class="history-item" data-history-id="${item.id}">
            <div class="history-info">
              <div class="history-title">${escapeHtml(item.title)}</div>
              <div class="history-meta">
                <span>${escapeHtml(item.timestamp)}${wordLabel}</span>
                <span class="history-google-tag ${googleClass}">${escapeHtml(googleTag)}</span>
              </div>
            </div>
            <div class="history-right">
              <span class="history-badge ${isFake ? "fake" : "real"}">${isFake ? "Fake" : "Real"} · ${pct.toFixed(0)}%</span>
              <div class="history-mini-bar" aria-hidden="true">
                <div class="history-mini-fill ${isFake ? "fake" : "real"}" style="width: ${pct}%;"></div>
              </div>
            </div>
          </button>
          <button type="button" class="history-delete-btn" data-delete-id="${item.id}" title="Remove from history" aria-label="Remove from history">&times;</button>
        </div>
      `;
    })
    .join("");
}

async function analyzeArticle(event) {
  if (event) event.preventDefault();
  hideError();

  const title = titleInput.value.trim();
  const text = textInput.value.trim();
  const crossCheck = crossCheckToggle.checked;

  if (!title && !text) {
    showError("Please enter an article headline, article body, or load a sample article.");
    return;
  }

  setLoading(true);
  startAnalyzingAnimation(crossCheck);

  const minAnimationDelay = new Promise((resolve) => setTimeout(resolve, 750));

  try {
    const fetchPromise = fetch(PREDICT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, text, cross_check: crossCheck })
    });

    const [response] = await Promise.all([fetchPromise, minAnimationDelay]);
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Unable to analyze article.");
    }

    setStepState(3);
    await new Promise((resolve) => setTimeout(resolve, 180));
    finishAnalyzingAnimation();
    renderResult(payload);
    saveHistoryItem(title, text, payload);
  } catch (err) {
    finishAnalyzingAnimation();
    if (!resultCard.classList.contains("visible")) {
      emptyState.style.display = "block";
    }
    showError(err.message || "Network error while contacting the prediction API.");
  } finally {
    setLoading(false);
  }
}

async function loadModelInfo() {
  try {
    const res = await fetch(MODEL_INFO_URL);
    if (!res.ok) return;
    const data = await res.json();
    activeModelName = data.model_used || "NLP Classifier";
    headerModelName.textContent = activeModelName;
    headerStatusDot.classList.add("online");
    headerModelBadge.title = `Active backend model: ${activeModelName}`;
    renderBenchmarkTable(data.all_results, activeModelName, data.dataset_source);
  } catch {
    headerModelName.textContent = "Offline";
  }
}

async function copyReportToClipboard() {
  if (!lastReportData) return;
  const d = lastReportData;
  const probs = d.probabilities || {};
  const signals = (d.top_signals || [])
    .map((s) => `${s.term} (${s.direction})`)
    .join(", ");
  const gc = d.google_check
    ? `Google News Check: ${STATUS_LABELS[d.google_check.status] || d.google_check.status} — ${d.google_check.summary}`
    : "Google News Check: Skipped";

  const report = [
    "=== VeriLens Fake News Analysis Report ===",
    `Headline: ${titleInput.value.trim() || "(none)"}`,
    `Verdict: Likely ${d.prediction} News (${(d.confidence * 100).toFixed(1)}% confidence)`,
    `Probabilities: Real ${(probs.Real * 100 || 0).toFixed(1)}% | Fake ${(probs.Fake * 100 || 0).toFixed(1)}%`,
    `Model: ${d.model_used}`,
    `Top Signals: ${signals || "N/A"}`,
    `Style Stats: ${d.linguistic_stats.word_count} words, ${d.linguistic_stats.sentence_count} sentences, ${Math.round(d.linguistic_stats.uppercase_ratio * 100)}% ALL-CAPS, ${d.linguistic_stats.exclamation_count} exclamations`,
    gc
  ].join("\n");

  try {
    await navigator.clipboard.writeText(report);
    const labelSpan = copyReportBtn.querySelector("span");
    labelSpan.textContent = "Copied!";
    setTimeout(() => {
      labelSpan.textContent = "Copy Report";
    }, 1600);
  } catch {
    showError("Clipboard access was blocked by the browser.");
  }
}

loadFakeBtn.addEventListener("click", () => {
  titleInput.value = SAMPLE_FAKE.title;
  textInput.value = SAMPLE_FAKE.text;
  updateWordCount();
  hideError();
});

loadRealBtn.addEventListener("click", () => {
  titleInput.value = SAMPLE_REAL.title;
  textInput.value = SAMPLE_REAL.text;
  updateWordCount();
  hideError();
});

clearBtn.addEventListener("click", () => {
  titleInput.value = "";
  textInput.value = "";
  activeHistoryId = null;
  updateWordCount();
  hideError();
  finishAnalyzingAnimation();
  resultCard.classList.remove("visible");
  emptyState.style.display = "block";
  renderHistory();
});

clearHistoryBtn.addEventListener("click", () => {
  localStorage.removeItem(HISTORY_STORAGE_KEY);
  activeHistoryId = null;
  historyFilter = "all";
  historyFilters.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.classList.toggle("active", pill.getAttribute("data-filter") === "all");
  });
  renderHistory();
});

historyFilters.addEventListener("click", (e) => {
  const pill = e.target.closest("[data-filter]");
  if (!pill) return;
  historyFilter = pill.getAttribute("data-filter") || "all";
  historyFilters.querySelectorAll(".filter-pill").forEach((el) => {
    el.classList.toggle("active", el === pill);
  });
  renderHistory();
});

historyList.addEventListener("click", (e) => {
  const delBtn = e.target.closest("[data-delete-id]");
  if (delBtn) {
    const delId = Number(delBtn.getAttribute("data-delete-id"));
    const updated = getHistory().filter((item) => item.id !== delId);
    if (activeHistoryId === delId) activeHistoryId = null;
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(updated));
    renderHistory();
    return;
  }

  const btn = e.target.closest("[data-history-id]");
  if (!btn) return;
  const targetId = Number(btn.getAttribute("data-history-id"));
  const chosen = getHistory().find((item) => item.id === targetId);
  if (!chosen) return;

  activeHistoryId = chosen.id;
  titleInput.value = chosen.rawTitle || "";
  textInput.value = chosen.text || "";
  updateWordCount();
  hideError();
  switchTab("analysis");
  if (chosen.result) {
    renderResult(chosen.result);
  }
  renderHistory();
});

tabAnalysisBtn.addEventListener("click", () => switchTab("analysis"));
tabBenchmarkBtn.addEventListener("click", () => switchTab("benchmark"));
copyReportBtn.addEventListener("click", copyReportToClipboard);

textInput.addEventListener("input", updateWordCount);
form.addEventListener("submit", analyzeArticle);

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    analyzeArticle();
  }
});

document.addEventListener("DOMContentLoaded", () => {
  updateWordCount();
  renderHistory();
  loadModelInfo();
});

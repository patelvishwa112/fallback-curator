const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

let currentResult = null;

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`${res.status}: ${body}`);
  }
  return res.json();
}

function linesToList(text) {
  return text.split("\n").map((s) => s.trim()).filter(Boolean);
}

function csvToList(text) {
  return text.split(",").map((s) => s.trim()).filter(Boolean);
}

// ---------------------------------------------------------------- startup
async function loadCorpusStats() {
  const stats = await api("/api/corpus");
  $("#corpusStats").textContent =
    `corpus: ${stats.n_after_normalize.toLocaleString()} utterances ` +
    `(config: ${stats.config_profile}) · index built in ${stats.index_build_seconds}s`;
}

async function loadExampleProfiles() {
  const profiles = await api("/api/example_profiles");
  const picker = $("#examplePicker");
  if (profiles.length === 0) {
    const opt = el("option");
    opt.disabled = true;
    opt.textContent = "(no example labels found in your data)";
    picker.appendChild(opt);
    return;
  }
  for (const p of profiles) {
    const opt = el("option");
    opt.value = p.topic;
    opt.textContent = p.topic;
    picker.appendChild(opt);
  }
  picker.addEventListener("change", () => {
    if (!picker.value) return;
    const profile = profiles.find((p) => p.topic === picker.value);
    if (!profile) return;
    $("#fTopic").value = profile.topic;
    $("#fDescription").value = profile.description;
    $("#fPositive").value = (profile.positive_examples || []).join("\n");
    $("#fNegative").value = (profile.negative_examples || []).join("\n");
    $("#fKeywords").value = (profile.keywords || []).join(", ");
    $("#fMaxExamples").value = profile.max_examples || 50;
  });
}

async function loadRunsList() {
  const runs = await api("/api/runs");
  const box = $("#runsList");
  box.innerHTML = "";
  if (runs.length === 0) {
    box.appendChild(el("div", "muted", "no runs yet"));
    return;
  }
  for (const r of runs) {
    const item = el("div", "run-item");
    item.innerHTML = `<div class="rt">${r.topic}</div>
      <div class="rm">${r.n_curated}/${r.max_examples} · ${r.wall_clock_sec.toFixed(1)}s · ${new Date(r.created_at).toLocaleTimeString()}</div>`;
    item.addEventListener("click", async () => {
      const run = await api(`/api/runs/${r.run_id}`);
      renderStoredRun(run);
    });
    box.appendChild(item);
  }
}

// ------------------------------------------------------------------ run
async function runCuration() {
  const btn = $("#runBtn");
  const status = $("#runStatus");
  btn.disabled = true;
  status.className = "run-status";
  status.textContent = "Running: lexical retrieval → semantic enrichment → clustering → selection…";

  const body = {
    topic: $("#fTopic").value || "untitled topic",
    description: $("#fDescription").value,
    positive_examples: linesToList($("#fPositive").value),
    negative_examples: linesToList($("#fNegative").value),
    keywords: csvToList($("#fKeywords").value),
    max_examples: parseInt($("#fMaxExamples").value, 10) || 50,
    preset: $("#fPreset").value,
  };

  const t0 = performance.now();
  try {
    const result = await api("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    status.className = "run-status ok";
    status.textContent = `Done in ${secs}s — ${result.n_curated} curated examples.`;
    currentResult = result;
    renderResult(result);
    loadRunsList();
  } catch (e) {
    status.className = "run-status error";
    status.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

function renderStoredRun(run) {
  const result = {
    run_id: run.run_id,
    profile: run.query_profile,
    corpus_size: run.corpus_size,
    funnel: run.funnel,
    n_curated: run.curated_examples.length,
    curated: run.curated_examples,
    clusters: [],
    telemetry: run.telemetry,
    wall_clock_sec: run.wall_clock_sec,
  };
  currentResult = result;
  renderResult(result);
}

// --------------------------------------------------------------- render
function scoreClass(v) {
  if (v === null || v === undefined) return "score-mid";
  if (v >= 0.66) return "score-hi";
  if (v >= 0.4) return "score-mid";
  return "score-lo";
}
function fmt(v, d = 2) {
  return v === null || v === undefined ? "—" : Number(v).toFixed(d);
}

function renderResult(result) {
  $("#emptyState").style.display = "none";
  $("#results").style.display = "flex";
  renderFunnel(result);
  renderClusters(result);
  renderExamples(result.curated);
  $("#verifyStatus").textContent = "";
}

function renderFunnel(result) {
  const box = $("#funnel");
  box.innerHTML = "";
  const steps = result.funnel || [];
  const max = steps.length ? steps[0].count : 1;
  for (const s of steps) {
    const row = el("div", "funnel-row");
    const pct = Math.max(2, (100 * s.count) / max);
    row.innerHTML = `
      <div class="funnel-label">${s.stage.replace(/_/g, " ")}</div>
      <div class="funnel-bar-track"><div class="funnel-bar-fill" style="width:${pct}%"></div></div>
      <div class="funnel-count">${s.count.toLocaleString()}</div>
      <div class="funnel-time">${s.seconds ? s.seconds.toFixed(1) + "s" : ""}</div>`;
    box.appendChild(row);
  }
  const first = steps[0]?.count || 0;
  const last = steps[steps.length - 1]?.count || 0;
  $("#funnelMeta").textContent = first
    ? `${first.toLocaleString()} → ${last.toLocaleString()} (${((100 * last) / first).toFixed(2)}% of corpus)`
    : "";
}

function renderClusters(result) {
  const box = $("#clusters");
  box.innerHTML = "";
  const clusters = result.clusters || [];
  if (clusters.length === 0) {
    box.appendChild(el("div", "muted", "no cluster breakdown available for this run"));
    return;
  }
  for (const c of clusters.slice(0, 24)) {
    const card = el("div", "cluster-card");
    const kwHtml = (c.dominant_keywords || []).slice(0, 5).map((k) => `<span class="tag">${k}</span>`).join("");
    card.innerHTML = `
      <div class="cc-head">
        <span class="cc-size">${c.size}</span>
        <span class="cc-cohesion">cohesion ${fmt(c.cohesion)}</span>
      </div>
      <div class="cc-kw">${kwHtml}</div>
      <div class="cc-example">${escapeHtml(c.representative_examples?.[0] || "")}</div>`;
    box.appendChild(card);
  }
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function renderExamples(curated) {
  const body = $("#examplesBody");
  body.innerHTML = "";
  curated.forEach((row, i) => {
    const tr = el("tr");
    const sources = (row.retrieval_sources || []).map((s) => `<span class="src-tag">${s}</span>`).join("");
    let verifyHtml = '<span class="verify-unknown">—</span>';
    if (row.verification_relevant === true) verifyHtml = `<span class="verify-yes">✓ ${fmt(row.verification_confidence)}</span>`;
    else if (row.verification_relevant === false) verifyHtml = `<span class="verify-no">✗ ${fmt(row.verification_confidence)}</span>`;

    tr.innerHTML = `
      <td>${row.selection_rank ?? i + 1}</td>
      <td class="ut">${escapeHtml(row.utterance_text)}</td>
      <td>${row.cluster_id}</td>
      <td><span class="score-pill ${scoreClass(row.cohesion_score)}">${fmt(row.cohesion_score)}</span></td>
      <td><span class="score-pill ${scoreClass(row.separation_score)}">${fmt(row.separation_score)}</span></td>
      <td><span class="score-pill ${scoreClass(row.final_score)}">${fmt(row.final_score)}</span></td>
      <td>${sources}</td>
      <td>${verifyHtml}</td>`;
    tr.querySelector(".ut").addEventListener("click", () => showEvidence(row));
    body.appendChild(tr);
  });
}

function showEvidence(row) {
  const modal = $("#evidenceModal");
  const body = $("#modalBody");
  body.innerHTML = `
    <h3>${escapeHtml(row.utterance_text)}</h3>
    <div class="evidence-grid">
      <div class="k">Cluster</div><div class="v">${row.cluster_id}</div>
      <div class="k">Cohesion</div><div class="v">${fmt(row.cohesion_score)}</div>
      <div class="k">Separation</div><div class="v">${fmt(row.separation_score)}</div>
      <div class="k">Final score</div><div class="v">${fmt(row.final_score)}</div>
      <div class="k">Lexical score</div><div class="v">${fmt(row.lexical_score)}</div>
      <div class="k">Semantic score</div><div class="v">${fmt(row.semantic_score)}</div>
      <div class="k">Phrase score</div><div class="v">${fmt(row.phrase_score)}</div>
      <div class="k">Keyword coverage</div><div class="v">${fmt(row.keyword_coverage)}</div>
      <div class="k">Retrieval sources</div><div class="v">${(row.retrieval_sources || []).join(", ")}</div>
      <div class="k">Verification</div><div class="v">${row.verification_relevant === null || row.verification_relevant === undefined ? "not checked" : (row.verification_relevant ? "relevant" : "rejected") + " (" + fmt(row.verification_confidence) + ")"}</div>
    </div>
    ${row.acceptance_reason ? `<div class="acceptance-reason"><b>Why selected:</b> ${escapeHtml(row.acceptance_reason)}</div>` : ""}
    ${row.verification_reason ? `<div class="acceptance-reason"><b>Verifier reasoning:</b> ${escapeHtml(row.verification_reason)}</div>` : ""}
  `;
  modal.style.display = "flex";
}

$("#closeModal").addEventListener("click", () => ($("#evidenceModal").style.display = "none"));
$("#evidenceModal").addEventListener("click", (e) => {
  if (e.target.id === "evidenceModal") $("#evidenceModal").style.display = "none";
});

$("#filterBox").addEventListener("input", (e) => {
  const q = e.target.value.toLowerCase();
  document.querySelectorAll("#examplesBody tr").forEach((tr) => {
    tr.style.display = tr.textContent.toLowerCase().includes(q) ? "" : "none";
  });
});

$("#runBtn").addEventListener("click", runCuration);

$("#verifyBtn").addEventListener("click", async () => {
  if (!currentResult) return;
  const btn = $("#verifyBtn");
  const status = $("#verifyStatus");
  btn.disabled = true;
  status.className = "run-status";
  status.textContent = "Running LLM verification on the curated set — calls your configured OpenAI-compatible endpoint once per example, may take a while…";
  try {
    const resp = await api(`/api/runs/${currentResult.run_id}/verify`, { method: "POST" });
    const byId = Object.fromEntries(resp.verified.map((r) => [r.utterance_id, r]));
    currentResult.curated = currentResult.curated.map((row) => ({
      ...row,
      verification_relevant: byId[row.utterance_id]?.verification_relevant,
      verification_confidence: byId[row.utterance_id]?.verification_confidence,
      verification_reason: byId[row.utterance_id]?.verification_reason,
    }));
    renderExamples(currentResult.curated);
    const t = resp.telemetry;
    status.className = "run-status ok";
    status.textContent = `Verified ${t.n_verified ?? currentResult.curated.length} examples in ${t.wall_clock_sec ? t.wall_clock_sec.toFixed(1) : "?"}s (${t.n_cache_hits || 0} cache hits).`;
  } catch (e) {
    status.className = "run-status error";
    status.textContent = "Verification error: " + e.message;
  } finally {
    btn.disabled = false;
  }
});

(async function init() {
  try {
    await loadCorpusStats();
  } catch (e) {
    $("#corpusStats").textContent = "corpus still loading…";
  }
  await loadExampleProfiles();
  await loadRunsList();
})();

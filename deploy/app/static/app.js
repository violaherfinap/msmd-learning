const state = {
  health: null,
  catalog: null,
  metrics: null,
  task1: { piece: null, page: null, windowId: null, config: null, result: null },
  task2: { windowId: null, config: null, errorId: null, result: null, batch: null, filter: "all" },
  compareTask: "task1",
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error((await response.text()) || response.statusText);
  return response.json();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const fmt = (value, digits = 2) =>
  value === null || value === undefined || Number.isNaN(value) ? "—" : Number(value).toFixed(digits);

/* ----------------------------------------------------------------- audio */

const audioCache = new Map();
let playFrame = null;

function windowAudio(id) {
  if (!audioCache.has(id)) {
    audioCache.set(id, new Audio(`/api/audio/window/${encodeURIComponent(id)}.wav`));
  }
  return audioCache.get(id);
}

function stopPlayback() {
  if (playFrame) cancelAnimationFrame(playFrame);
  playFrame = null;
  const playing = $("#t1-play");
  if (playing) {
    playing.textContent = "▶";
    playing.classList.remove("playing");
  }
}

function toggleTask1Audio() {
  const button = $("#t1-play");
  const audio = windowAudio(state.task1.windowId);
  if (!audio.paused) {
    audio.pause();
    stopPlayback();
    return;
  }
  audio.currentTime = 0;
  audio.play();
  button.textContent = "❚❚";
  button.classList.add("playing");
  const duration = (audio.duration && Number.isFinite(audio.duration) ? audio.duration : 2.1) * 1000;
  const started = performance.now();
  const step = () => {
    const progress = Math.min(1, (performance.now() - started) / duration);
    $("#t1-playhead").style.left = `${progress * 100}%`;
    if (progress < 1 && !audio.paused) {
      playFrame = requestAnimationFrame(step);
    } else if (progress >= 1) {
      stopPlayback();
    }
  };
  step();
  audio.onended = stopPlayback;
}

/* ------------------------------------------------------------------ tabs */

function activateTab(name) {
  const tab = $$(".tab").find((item) => item.dataset.tab === name);
  if (!tab) return;
  $$(".tab").forEach((item) => item.classList.toggle("active", item === tab));
  $$(".view").forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));
  if (name === "compare") refreshCompare();
}

$$(".tab").forEach((tab) => tab.addEventListener("click", () => activateTab(tab.dataset.tab)));

/* --------------------------------------------------------------- configs */

function renderConfig(container, entries, current, onPick, mode) {
  container.innerHTML = "";
  entries.forEach((entry) => {
    const button = el("button", entry.config_id === current ? "active" : "");
    button.type = "button";
    button.disabled = !entry.available;
    button.appendChild(el("span", "name", entry.short || entry.config_id));
    button.appendChild(el("span", "tag", entry.available ? entry.tag || "" : "pending"));
    button.title = entry.label;
    button.addEventListener("click", () => {
      Array.from(container.children).forEach((child) => child.classList.remove("active"));
      button.classList.add("active");
      onPick(entry.config_id);
    });
    container.appendChild(button);
  });
}

/* ------------------------------------------------------------------ task 1 */

const windows = () => state.catalog?.windows || [];
const windowById = (id) => windows().find((item) => item.window_id === id);

function fillPieceSelect() {
  const select = $("#t1-piece");
  select.innerHTML = "";
  (state.catalog?.pieces || []).forEach((piece) => {
    const option = el("option", "", piece.label);
    option.value = piece.piece;
    select.appendChild(option);
  });
  state.task1.piece = state.catalog?.pieces?.[0]?.piece || null;
}

function fillPageSelect() {
  const select = $("#t1-page");
  select.innerHTML = "";
  const piece = (state.catalog?.pieces || []).find((item) => item.piece === state.task1.piece);
  (piece?.pages || []).forEach((page) => {
    const option = el("option", "", `${String(page.page_num).padStart(2, "0")} / ${piece.pages.length}`);
    option.value = page.page_id;
    select.appendChild(option);
  });
  state.task1.page = piece?.pages?.[0]?.page_id || null;
}

function fillWindowSelect() {
  const select = $("#t1-window");
  select.innerHTML = "";
  const list = windows().filter((item) => item.page_id === state.task1.page);
  list.forEach((item) => {
    const index = windows().findIndex((entry) => entry.window_id === item.window_id) + 1;
    const option = el("option", "", `W-${String(index).padStart(3, "0")} · ${item.onset_label}`);
    option.value = item.window_id;
    select.appendChild(option);
  });
  state.task1.windowId = list[0]?.window_id || null;
  const chosen = windowById(state.task1.windowId);
  if (chosen) $("#t1-onset").textContent = chosen.onset_label;
}

function renderOverlays(candidates) {
  const image = $("#t1-page-img");
  const layer = $("#t1-overlays");
  layer.innerHTML = "";
  if (!image.naturalWidth || !candidates.length) return;
  const width = image.naturalWidth;
  const height = image.naturalHeight;

  [...candidates].sort((a, b) => b.rank - a.rank).forEach((candidate) => {
    const box = candidate.bbox;
    const node = el("div", `overlay${candidate.rank === 1 ? " top" : ""}`);
    node.style.left = `${(box.x0 / width) * 100}%`;
    node.style.top = `${(box.y0 / height) * 100}%`;
    node.style.width = `${((box.x1 - box.x0) / width) * 100}%`;
    node.style.height = `${((box.y1 - box.y0) / height) * 100}%`;
    node.appendChild(el("span", "badge", String(candidate.rank)));
    if (candidate.rank === 1) {
      node.appendChild(el("span", "match", `MATCH ${candidate.system_id.split("__").slice(-1)[0]}`));
    }
    layer.appendChild(node);
  });
}

function renderRanking(result) {
  const list = $("#t1-ranking");
  list.innerHTML = "";
  const best = Math.max(...result.candidates.map((item) => item.score), 0.0001);

  result.candidates.forEach((candidate) => {
    const row = el("div", `rank-row${candidate.rank === 1 ? " top" : ""}`);
    row.appendChild(el("span", "idx", String(candidate.rank)));

    const middle = el("div", "mid");
    middle.appendChild(el("div", "sid", candidate.system_id.split("__").slice(-1)[0]));
    const bars = candidate.bars;
    middle.appendChild(
      el(
        "div",
        "sub",
        bars ? `Bar ${bars.bar_start}–${bars.bar_end} · ${candidate.n_noteheads} notehead` : `${candidate.n_noteheads} notehead`
      )
    );
    const track = el("div", "bar");
    const fill = el("i");
    fill.style.width = `${Math.max(6, (candidate.score / best) * 100)}%`;
    track.appendChild(fill);
    middle.appendChild(track);
    row.appendChild(middle);

    row.appendChild(el("span", "score", fmt(candidate.score)));
    list.appendChild(row);
  });

  const strip = $("#t1-strip");
  strip.innerHTML = "";
  result.candidates.slice(0, 5).forEach((candidate) => {
    const item = el("div", `item${candidate.rank === 1 ? " top" : ""}`);
    item.appendChild(el("div", `val${candidate.rank === 1 ? " top" : ""}`, fmt(candidate.score)));
    const bar = el("div", "bar");
    const fill = el("i");
    fill.style.width = `${Math.max(6, (candidate.score / best) * 100)}%`;
    bar.appendChild(fill);
    item.appendChild(bar);
    item.appendChild(el("div", "sid", candidate.system_id.split("__").slice(-1)[0]));
    strip.appendChild(item);
  });

  $("#t1-lat").textContent = `${result.latency_ms} ms`;
  const truth = result.true_rank ? `#${result.true_rank}` : "—";
  $("#t1-truth").textContent = truth;
  $("#t1-truth").style.color = result.true_rank === 1 ? "var(--green)" : "var(--text)";
}

function updateTelemetry(result) {
  const metrics = state.metrics?.task1?.[state.task1.config];
  $("#t1-mrr").textContent = metrics ? fmt(metrics.full_MRR) : "—";
  $("#t1-pager1").textContent = metrics ? fmt(metrics.page_R1) : "—";
  const pending = state.health?.registry?.task1?.filter((entry) => !entry.available).length || 0;
  $("#t1-note").textContent = pending
    ? `${pending} konfigurasi menunggu checkpoint.`
    : "Skor dinormalisasi rentang 0–1. Kandidat berasal dari halaman aktif.";
  if (result) $("#t1-lat").textContent = `${result.latency_ms} ms`;
}

async function runTask1() {
  if (!state.task1.windowId) return;
  const button = $("#t1-search");
  const label = $("#t1-search-label");
  button.disabled = true;
  label.textContent = "Mencari…";

  try {
    const scope = document.querySelector('input[name="scope"]:checked').value;
    const result = await api("/api/task1/rank", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        window_id: state.task1.windowId,
        config: state.task1.config,
        scope,
        top_k: 5,
      }),
    });
    state.task1.result = result;

    $("#t1-title").textContent = `Halaman ${String(windowById(state.task1.windowId)?.page_id.split("__p")[1] || "").padStart(2, "0")} · ${result.n_candidates} system`;
    const piece = (state.catalog?.pieces || []).find((item) => item.piece === state.task1.piece);
    $("#t1-piece-chip").textContent = piece?.label || "";
    $("#t1-caption-left").textContent = `${piece?.label || ""} · halaman aktif`;

    const image = $("#t1-page-img");
    if (image.dataset.pageId !== result.page_id) {
      image.dataset.pageId = result.page_id;
      image.onload = () => renderOverlays(result.candidates);
      image.src = `/api/page/${encodeURIComponent(result.page_id)}.png?t=${Date.now()}`;
    } else {
      renderOverlays(result.candidates);
    }

    renderRanking(result);
    updateTelemetry(result);
    $("#t1-foot").textContent = `Checkpoint: ${result.run_id}\nBobot: best.pt (${state.health.registry.task1.find((e) => e.config_id === state.task1.config)?.weights_mb ?? "—"} MB)`;
    $("#t1-spectrogram").src = `/api/window/${encodeURIComponent(state.task1.windowId)}/spectrogram.png?w=280&t=${Date.now()}`;
    $("#t1-playhead").style.left = "0%";
  } catch (error) {
    $("#t1-ranking").innerHTML = `<p class="hint" style="color:var(--red)">${error.message}</p>`;
  } finally {
    button.disabled = false;
    label.textContent = "Cari";
  }
}

/* ------------------------------------------------------------------ task 2 */

function variantTag(variant) {
  if (variant.class_name === "clean") return "ref · 0.00";
  if (variant.class_name === "wrong_pitch") return `|Δ| ${variant.pitch_delta}`;
  if (variant.class_name === "delete") return `hapus · ${variant.duration_ms} ms`;
  return `+sisip · ${variant.insert_offset_ms} ms`;
}

function description(result) {
  if (result.predicted_class === "wrong_pitch" && result.pitch_delta) {
    return `Penyimpangan nada ${Math.abs(result.pitch_delta)} semiton relatif terhadap referensi partitur.`;
  }
  if (result.predicted_class === "clean") return "Tidak ada penyimpangan nada yang terdeteksi pada window ini.";
  if (result.predicted_class === "delete") return "Nada referensi tidak terdengar pada window audio.";
  if (result.predicted_class === "insert") return "Terdapat serangan nada tambahan di luar referensi.";
  return "";
}

function renderVariants(window) {
  const container = $("#t2-variants");
  container.innerHTML = "";
  (window?.variants || []).forEach((variant) => {
    const card = el("button", `variant${variant.error_id === state.task2.errorId ? " active" : ""}`);
    card.type = "button";

    const head = el("div", "v-head");
    head.appendChild(el("span", "v-name", variant.class_name));
    head.appendChild(el("span", "v-tag", variantTag(variant)));
    card.appendChild(head);

    const image = el("img");
    image.src = `/api/error/${encodeURIComponent(variant.error_id)}/spectrogram.png`;
    image.alt = variant.class_name;
    card.appendChild(image);

    card.addEventListener("click", () => {
      state.task2.errorId = variant.error_id;
      Array.from(container.children).forEach((child) => child.classList.toggle("active", child === card));
      runTask2();
      markBatchActive();
    });
    container.appendChild(card);
  });
}

function renderProbabilities(result) {
  const container = $("#t2-probs");
  container.innerHTML = "";
  const entries = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);
  entries.forEach(([name, value], index) => {
    const row = el("div", `prob-row${index === 0 ? " top" : ""}`);
    row.appendChild(el("span", "name", name));
    const track = el("div", "track");
    const fill = el("i");
    fill.style.width = `${Math.max(2, value * 100)}%`;
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("span", "val", `${(value * 100).toFixed(1)}%`));
    container.appendChild(row);
  });
}

async function runTask2() {
  if (!state.task2.errorId) return;
  $("#t2-status").textContent = "inferensi…";
  try {
    const result = await api("/api/task2/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ error_id: state.task2.errorId, config: state.task2.config }),
    });
    state.task2.result = result;

    $("#t2-pred").textContent = result.predicted_class;
    $("#t2-conf").textContent = `keyakinan ${fmt(result.confidence, 2)}`;
    $("#t2-desc").textContent = description(result);
    $("#t2-lat").textContent = `${result.latency_ms} ms`;
    $("#t2-status").textContent = "inference ok";
    $("#t2-status").className = "chip ok";

    const delta = result.true_class === "wrong_pitch" ? ` · |Δ| ${result.pitch_delta}` : "";
    $("#t2-truth").textContent = `${result.true_class}${delta}`;
    $("#t2-truth").style.color = result.predicted_class === result.true_class ? "var(--green)" : "var(--red)";
    $("#t2-foot").textContent = `Checkpoint: ${result.run_id}`;
    renderProbabilities(result);
  } catch (error) {
    $("#t2-probs").innerHTML = `<p class="hint" style="color:var(--red)">${error.message}</p>`;
    $("#t2-status").textContent = "gagal";
    $("#t2-status").className = "chip";
  }
}

function markBatchActive() {
  $$("#t2-batch .cell").forEach((cell) =>
    cell.classList.toggle("active", cell.dataset.errorId === state.task2.errorId)
  );
}

function renderBatch() {
  const container = $("#t2-batch");
  container.innerHTML = "";
  const batch = state.task2.batch;
  if (!batch) return;

  $("#t2-batch-acc").textContent = `Akurasi: ${batch.correct}/${batch.n} (${fmt(batch.accuracy, 1)}%)`;
  const errors = batch.rows.filter((row) => !row.correct).length;
  $("#t2-batch-err").textContent = `Galat: ${errors}/${batch.n}`;

  batch.rows.forEach((row, index) => {
    const cell = el("div", `cell ${row.correct ? "ok" : "err"}`);
    cell.dataset.errorId = row.error_id;
    cell.dataset.correct = String(row.correct);
    cell.dataset.delta = String(Math.abs(row.pitch_delta || 0));
    cell.textContent = row.error_id === state.task2.errorId ? String(index + 1) : row.correct ? "✓" : "✗";
    cell.title = `${row.true_class} → ${row.predicted_class} (${fmt(row.confidence, 2)})`;
    if (row.error_id === state.task2.errorId) cell.classList.add("active");
    cell.addEventListener("click", () => {
      state.task2.errorId = row.error_id;
      const window = windows().find((item) =>
        (item.variants || []).some((variant) => variant.error_id === row.error_id)
      );
      if (window && window.window_id !== state.task2.windowId) {
        state.task2.windowId = window.window_id;
        $("#t2-window").value = window.window_id;
        syncTask2Window();
      }
      $$("#t2-variants .variant").forEach((card, variantIndex) =>
        card.classList.toggle("active", window?.variants?.[variantIndex]?.error_id === row.error_id)
      );
      markBatchActive();
      runTask2();
    });
    applyBatchFilter(cell);
    container.appendChild(cell);
  });
}

function applyBatchFilter(cell) {
  const filter = state.task2.filter;
  const show =
    filter === "all" ||
    (filter === "wrong" && cell.dataset.correct === "false") ||
    (filter === "delta" && Number(cell.dataset.delta) >= 9);
  cell.classList.toggle("hidden", !show);
}

async function loadBatch() {
  try {
    state.task2.batch = await api(`/api/task2/batch?config=${state.task2.config}&limit=24`);
    renderBatch();
  } catch (error) {
    $("#t2-batch").innerHTML = `<p class="hint" style="color:var(--red)">${error.message}</p>`;
  }
}

function syncTask2Window() {
  const window = windowById(state.task2.windowId);
  state.task2.errorId = window?.variants?.[0]?.error_id || null;

  $("#t2-piece").textContent = window?.piece || "—";
  $("#t2-ref-meta").textContent = window
    ? `notehead · p${window.pitch} · halaman ${String(window.page_id.split("__p")[1]).padStart(2, "0")}`
    : "notehead · —";
  $("#t2-context").src = window
    ? `/api/notehead/${encodeURIComponent(window.notehead_id)}/context.png?t=${Date.now()}`
    : "";
  $("#t2-pred").textContent = "—";
  $("#t2-conf").textContent = "—";
  $("#t2-truth").textContent = "—";
  $("#t2-lat").textContent = "—";
  $("#t2-probs").innerHTML = "";
  $("#t2-desc").textContent = "Pilih varian window untuk memulai inferensi.";
  renderVariants(window);
  if (state.task2.errorId) runTask2();
}

/* -------------------------------------------------------------- perbandingan */

async function refreshCompare() {
  const body = $("#cmp-table tbody");
  body.innerHTML = "";
  const isTask1 = state.compareTask === "task1";

  $("#cmp-sub").textContent = isTask1
    ? "Satu query audio, empat konfigurasi Task 1 pada protokol yang sama."
    : "Satu window kesalahan, empat konfigurasi Task 2 pada protokol yang sama.";

  const head = $("#cmp-table thead tr");
  head.innerHTML = isTask1
    ? "<th>Konfigurasi</th><th>Peringkat sistem benar</th><th>Skor</th><th>Top-1 system</th><th>Latensi</th>"
    : "<th>Konfigurasi</th><th>Prediksi</th><th>Keyakinan</th><th>Kelas benar</th><th>Latensi</th>";

  if (isTask1 && !state.task1.windowId) return;
  if (!isTask1 && !state.task2.errorId) return;

  const params = new URLSearchParams({ task: state.compareTask });
  if (isTask1) params.set("window_id", state.task1.windowId);
  else params.set("error_id", state.task2.errorId);

  try {
    const payload = await api(`/api/compare?${params.toString()}`);
    const rows = payload.rows || [];
    const bestRow = pickBestRow(rows);

    rows.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.status !== "ready") {
        tr.innerHTML = `<td>${row.config}</td><td colspan="4" class="muted">Menunggu checkpoint</td>`;
        body.appendChild(tr);
        return;
      }
      if (row === bestRow) tr.classList.add("best");

      if (isTask1) {
        const rank = row.true_rank ?? null;
        tr.innerHTML = `
          <td>${row.label}${row === bestRow ? '<span class="pill-best">TERBAIK</span>' : ""}</td>
          <td class="center"><span class="badge-rank${rank === 1 ? " first" : ""}">#${rank ?? "—"}</span></td>
          <td class="num">${fmt(row.top1_score)}</td>
          <td class="center"><span class="chip mono">${(row.top1_system || "").split("__").slice(-1)[0]}</span></td>
          <td class="num">${row.latency_ms} ms</td>`;
      } else {
        const correct = row.predicted_class === row.true_class;
        tr.innerHTML = `
          <td>${row.label}${row === bestRow ? '<span class="pill-best">TERBAIK</span>' : ""}</td>
          <td class="center" style="color:${correct ? "var(--green)" : "var(--red)"}">${row.predicted_class}</td>
          <td class="num">${fmt(row.confidence)}</td>
          <td class="center"><span class="chip mono">${row.true_class}</span></td>
          <td class="num">${row.latency_ms} ms</td>`;
      }
      body.appendChild(tr);
    });

    $("#cmp-count").textContent = `Evaluasi lokal: N=${rows.length} konfigurasi`;
    renderCompareSummary(rows, bestRow);
  } catch (error) {
    body.innerHTML = `<tr><td colspan="5" class="muted" style="color:var(--red)">${error.message}</td></tr>`;
  }
}

function compareRank(row) {
  if (state.compareTask === "task1") {
    return [row.true_rank ? -row.true_rank : -999, row.top1_score || 0];
  }
  return [row.predicted_class === row.true_class ? 1 : 0, row.confidence || 0];
}

function pickBestRow(rows) {
  const ready = rows.filter((row) => row.status === "ready");
  if (!ready.length) return null;
  return ready.reduce((acc, row) => {
    const [rankA, scoreA] = compareRank(acc);
    const [rankB, scoreB] = compareRank(row);
    if (rankB !== rankA) return rankB > rankA ? row : acc;
    return scoreB > scoreA ? row : acc;
  });
}

function renderCompareSummary(rows, bestRow) {
  const ready = rows.filter((row) => row.status === "ready");
  const scoreBars = $("#cmp-score-bars");
  const latBars = $("#cmp-lat-bars");
  scoreBars.innerHTML = "";
  latBars.innerHTML = "";

  const maxScore = Math.max(...ready.map((row) => row.top1_score ?? row.confidence ?? 0), 0.0001);
  const maxLat = Math.max(...ready.map((row) => row.latency_ms), 1);
  bestRow = bestRow || ready[0];

  ready.forEach((row) => {
    const score = row.top1_score ?? row.confidence ?? 0;
    const item = el("div", `bar-item${row === bestRow ? " best" : ""}`);
    item.appendChild(el("span", "name", row.label));
    const track = el("div", "track");
    const fill = el("i");
    fill.style.width = `${(score / maxScore) * 100}%`;
    track.appendChild(fill);
    item.appendChild(track);
    item.appendChild(el("span", "val", fmt(score)));
    scoreBars.appendChild(item);

    const lat = el("div", "bar-item");
    lat.appendChild(el("span", "name", row.label));
    const latTrack = el("div", "track");
    const latFill = el("i");
    latFill.style.width = `${(row.latency_ms / maxLat) * 100}%`;
    latTrack.appendChild(latFill);
    lat.appendChild(latTrack);
    lat.appendChild(el("span", "val", `${Math.round(row.latency_ms)} ms`));
    latBars.appendChild(lat);
  });

  const stats = $("#cmp-stats");
  stats.innerHTML = "";
  const avgLat = ready.reduce((acc, row) => acc + row.latency_ms, 0) / Math.max(1, ready.length);

  const chips = [
    state.compareTask === "task1"
      ? ["Peringkat sistem benar", `#${bestRow?.true_rank ?? "—"}`]
      : ["Kelas terprediksi", bestRow?.predicted_class || "—"],
    ["Skor top-1", fmt(bestRow?.top1_score ?? bestRow?.confidence ?? 0)],
    ["Latensi rata-rata", `${Math.round(avgLat)} ms`],
  ];
  chips.forEach(([label, value]) => {
    const node = el("div", "stat", `${label}:`);
    node.appendChild(el("b", "", value));
    stats.appendChild(node);
  });
}

$$("#cmp-task button").forEach((button) =>
  button.addEventListener("click", () => {
    $$("#cmp-task button").forEach((other) => other.classList.remove("active"));
    button.classList.add("active");
    state.compareTask = button.dataset.task;
    refreshCompare();
  })
);

/* ----------------------------------------------------------------- tentang */

function renderAbout() {
  const appUrl = location.origin && location.origin !== "null" ? location.origin : "http://localhost:8000";
  const urlNode = $("#about-url");
  const urlCopy = $("#about-url-copy");
  if (urlNode) urlNode.textContent = appUrl;
  if (urlCopy) urlCopy.dataset.copy = appUrl;

  const t1 = state.metrics?.task1?.C3;
  const t2 = state.metrics?.task2?.C4;
  if (t1) {
    $("#about-mrr").textContent = fmt(t1.full_MRR, 1);
    $("#about-mrr-note").textContent = "C3 · full test";
    $("#about-pager1").textContent = fmt(t1.page_R1, 1);
    $("#about-pager1-note").textContent = "C3 · full test";
  }
  if (t2) {
    $("#about-f1").textContent = fmt(t2.full_macro_f1, 2);
    $("#about-f1-note").textContent = `C4 · n=${t2.n.toLocaleString("id-ID")}`;
  }
  const build = state.health?.build || {};
  $("#about-commit").textContent = build.commit || "—";
  $("#about-commit-2").textContent = build.commit || "—";
  $("#about-date").textContent = build.date || "—";
  $("#about-torch").textContent = `PyTorch ${String(state.health?.torch || "").split("+")[0]}`;
  const c3 = state.health?.registry?.task1?.find((entry) => entry.config_id === "C3");
  $("#about-ckpt").textContent = c3 ? `${c3.run_id || "T1-C3_seed42-full"} · best.pt` : "—";
  $("#about-weights").textContent = c3?.weights_mb ? `${c3.weights_mb} MB` : "—";
}

$$(".copy").forEach((button) =>
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "✓";
      setTimeout(() => (button.textContent = "⧉"), 1200);
    } catch {
      /* clipboard may be blocked on http */
    }
  })
);

/* ------------------------------------------------------------------- boot */

async function refreshFooter() {
  try {
    const footer = await api("/api/footer");
    $("#footer-right").textContent = `Latensi rata-rata: ${
      footer.avg_latency_ms === null ? "—" : `${footer.avg_latency_ms} ms`
    }`;
  } catch {
    /* ignore */
  }
}

async function boot() {
  try {
    state.health = await api("/api/health");
    state.catalog = await api("/api/demo/catalog");
    state.metrics = await api("/api/metrics");

    const t1Entries = state.health.registry.task1 || [];
    const t2Entries = state.health.registry.task2 || [];
    const query = new URLSearchParams(location.search);
    const wanted = (entries, key) => {
      const value = query.get(key);
      return value && entries.some((entry) => entry.available && entry.config_id === value)
        ? value
        : null;
    };
    const t1Default = wanted(t1Entries, "config")
      || t1Entries.find((entry) => entry.available)?.config_id
      || "C1";
    const t2Default = wanted(t2Entries, "t2config")
      || t2Entries.find((entry) => entry.available)?.config_id
      || "C1";
    state.task1.config = t1Default;
    state.task2.config = t2Default;

    renderConfig($("#t1-config"), t1Entries, t1Default, (config) => {
      state.task1.config = config;
      updateTelemetry(state.task1.result);
      runTask1();
    });
    renderConfig($("#t2-config"), t2Entries, t2Default, (config) => {
      state.task2.config = config;
      runTask2();
      loadBatch();
    });

    fillPieceSelect();
    fillPageSelect();
    fillWindowSelect();

    const deepWindow = windowById(query.get("window"));
    if (deepWindow) {
      state.task1.piece = deepWindow.piece;
      $("#t1-piece").value = deepWindow.piece;
      fillPageSelect();
      state.task1.page = deepWindow.page_id;
      $("#t1-page").value = deepWindow.page_id;
      fillWindowSelect();
      state.task1.windowId = deepWindow.window_id;
      $("#t1-window").value = deepWindow.window_id;
      $("#t1-onset").textContent = deepWindow.onset_label || "—";
    }

    $("#t1-piece").addEventListener("change", (event) => {
      state.task1.piece = event.target.value;
      fillPageSelect();
      fillWindowSelect();
      runTask1();
    });
    $("#t1-page").addEventListener("change", (event) => {
      state.task1.page = event.target.value;
      fillWindowSelect();
      runTask1();
    });
    $("#t1-window").addEventListener("change", (event) => {
      state.task1.windowId = event.target.value;
      $("#t1-onset").textContent = windowById(state.task1.windowId)?.onset_label || "—";
      stopPlayback();
      $("#t1-playhead").style.left = "0%";
      runTask1();
    });
    $("#t1-search").addEventListener("click", runTask1);
    $("#t1-play").addEventListener("click", toggleTask1Audio);

    $("#t1-toggle-boxes").addEventListener("click", (event) => {
      const overlays = $("#t1-overlays");
      const hidden = overlays.style.display === "none";
      overlays.style.display = hidden ? "" : "none";
      event.target.textContent = hidden ? "Sembunyikan kotak" : "Tampilkan kotak";
    });
    $("#t1-zoom").addEventListener("click", (event) => {
      const wrap = $("#t1-page-wrap");
      const img = $("#t1-page-img");
      const zoomed = wrap.classList.toggle("zoom");
      img.style.width = zoomed ? "150%" : "100%";
      event.currentTarget.textContent = zoomed ? "Perkecil" : "Perbesar";
    });

    const t2Windows = windows();
    const t2Select = $("#t2-window");
    t2Windows.forEach((item, index) => {
      const option = el("option", "", `W-${String(index + 1).padStart(3, "0")} · ${item.onset_label}`);
      option.value = item.window_id;
      t2Select.appendChild(option);
    });
    state.task2.windowId = t2Windows[0]?.window_id || null;
    t2Select.addEventListener("change", (event) => {
      state.task2.windowId = event.target.value;
      syncTask2Window();
    });

    $$("#t2-filters input").forEach((input) =>
      input.addEventListener("change", () => {
        const checked = $$("#t2-filters input:checked").map((item) => item.value);
        $$("#t2-batch .cell").forEach((cell) => {
          const id = cell.dataset.errorId;
          const variant = (state.task2.batch?.rows || []).find((row) => row.error_id === id);
          cell.classList.toggle("hidden", variant ? !checked.includes(variant.true_class) : false);
        });
      })
    );

    $$("#t2-batch-filters button").forEach((button) =>
      button.addEventListener("click", () => {
        $$("#t2-batch-filters button").forEach((other) => other.classList.remove("active"));
        button.classList.add("active");
        state.task2.filter = button.dataset.filter;
        $$("#t2-batch .cell").forEach(applyBatchFilter);
      })
    );

    syncTask2Window();
    await runTask1();
    await runTask2();
    await loadBatch();
    renderAbout();
    await refreshFooter();
    setInterval(refreshFooter, 10000);

    const hash = (location.hash || "").replace("#", "");
    if (["task1", "task2", "compare", "about"].includes(hash)) activateTab(hash);
  } catch (error) {
    console.error(error);
    document.body.insertAdjacentHTML(
      "afterbegin",
      `<div style="background:#c0392b;color:#fff;padding:10px 16px;font:12px Inter">Gagal memuat demo: ${error.message}</div>`
    );
  }
}

boot();

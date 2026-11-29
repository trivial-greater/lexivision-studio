const state = {
  items: [],
  refItemId: null,
  uploadedDataUrl: null,
  status: null,
};

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-view").forEach((v) => {
    v.classList.toggle("active", v.id === `tab-${tabName}`);
  });
}

function renderStatus(data) {
  state.status = data;
  document.getElementById("stat-gallery").textContent = data.gallery_size;
  document.getElementById("stat-vocab").textContent = `${data.bpe_merges} / ${data.vocab_size}`;
  const m = data.metrics || {};
  const valR5 = m.infonce_val ? `${(m.infonce_val.r5_t2i * 100).toFixed(1)}%` : "—";
  document.getElementById("stat-r5").textContent = valR5;
  document.getElementById("stat-tau").textContent = m.learned_temperature ?? "—";

  if (m.infonce_val) {
    document.getElementById("kpi-val-r1").textContent = `${(m.infonce_val.r1_t2i * 100).toFixed(1)}%`;
    document.getElementById("kpi-val-r5").textContent = `${(m.infonce_val.r5_t2i * 100).toFixed(1)}%`;
    document.getElementById("kpi-val-mrr").textContent = m.infonce_val.mrr_t2i.toFixed(3);
  }
  if (m.cca_full) {
    document.getElementById("kpi-cca-r1").textContent = `${(m.cca_full.r1_t2i * 100).toFixed(1)}%`;
  }
  if (m.history && m.history.epochs && m.history.epochs.length > 1) {
    renderTrainingSVG(m.history);
  }
}

function renderTrainingSVG(hist) {
  const svg = document.getElementById("training-svg");
  const W = 680, H = 270;
  const padL = 52, padR = 52, padT = 22, padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const epochs = hist.epochs;
  const losses = hist.loss;
  const trR1 = hist.train_r1;
  const vaR1 = hist.val_r1;

  const maxEp = Math.max(...epochs, 1);
  const maxLoss = Math.max(...losses, 0.5);

  const xOf = (ep) => padL + (ep / maxEp) * plotW;
  const yLoss = (v) => padT + (1 - v / (maxLoss * 1.08)) * plotH;
  const yAcc = (v) => padT + (1 - v) * plotH;

  const poly = (xs, ys) => xs.map((x, i) => `${x.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");
  const xs = epochs.map(xOf);

  const gridLines = [0, 0.25, 0.5, 0.75, 1.0]
    .map((f) => {
      const y = padT + (1 - f) * plotH;
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="4 4"/>
              <text x="${W - padR + 8}" y="${y + 4}" fill="#34d399" font-size="10">${Math.round(f * 100)}%</text>
              <text x="${padL - 8}" y="${y + 4}" fill="#38bdf8" font-size="10" text-anchor="end">${(f * maxLoss * 1.08).toFixed(1)}</text>`;
    })
    .join("");

  svg.innerHTML = `
    ${gridLines}
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(148,163,184,0.35)"/>
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${poly(xs, losses.map(yLoss))}" />
    <polyline fill="none" stroke="#34d399" stroke-width="2.2" points="${poly(xs, vaR1.map(yAcc))}" />
    <polyline fill="none" stroke="#818cf8" stroke-width="1.7" stroke-dasharray="5 4" points="${poly(xs, trR1.map(yAcc))}" />
    <text x="${W / 2}" y="${H - 8}" fill="#94a3b8" font-size="11" text-anchor="middle">Training Epoch (max=${maxEp})</text>
    <g transform="translate(${padL + 150}, ${padT + 8})">
      <rect width="10" height="3" y="4" fill="#38bdf8"/><text x="16" y="9" fill="#cbd5e1" font-size="11">InfoNCE Loss</text>
      <rect x="115" width="10" height="3" y="4" fill="#34d399"/><text x="131" y="9" fill="#cbd5e1" font-size="11">Val Recall@1</text>
      <rect x="230" width="10" height="3" y="4" fill="#818cf8"/><text x="246" y="9" fill="#cbd5e1" font-size="11">Train Recall@1</text>
    </g>
  `;
}

async function loadItems() {
  const data = await api("/api/items");
  state.items = data.items || [];
  const select = document.getElementById("ground-item-select");
  select.innerHTML = state.items
    .map((it) => `<option value="${it.item_id}">${it.title} (${it.item_id})</option>`)
    .join("");
}

function setComposedRef(item) {
  state.refItemId = item.item_id;
  document.getElementById("composed-thumb").src = item.image_url;
  document.getElementById("composed-label").textContent = `${item.title} — "${item.caption.slice(0, 72)}..."`;
  document.getElementById("composed-banner").classList.remove("hidden");
}

function clearComposedRef() {
  state.refItemId = null;
  document.getElementById("composed-banner").classList.add("hidden");
}

async function runSearch() {
  const query = document.getElementById("search-input").value.trim();
  if (!query) return;
  const model = document.getElementById("search-model").value;
  const modifierWeight = parseFloat(document.getElementById("modifier-weight").value);

  const data = await api("/api/search", {
    method: "POST",
    body: JSON.stringify({
      query,
      top_k: 12,
      model,
      ref_item_id: state.refItemId,
      modifier_weight: modifierWeight,
    }),
  });

  // Render NLP breakdown
  const bd = document.getElementById("nlp-breakdown");
  bd.classList.remove("hidden");
  const badges = [];
  (data.parsed.positive_terms || []).slice(0, 6).forEach((t) => badges.push(`<span class="badge pos">+ ${t}</span>`));
  (data.parsed.negative_terms || []).forEach((t) => badges.push(`<span class="badge neg">− ${t}</span>`));
  (data.parsed.spatial_terms || []).forEach((t) => badges.push(`<span class="badge spa">◎ ${t}</span>`));
  (data.parsed.concepts || []).slice(0, 4).forEach((t) => badges.push(`<span class="badge con">${t}</span>`));
  document.getElementById("parsed-badges").innerHTML = badges.join("");

  const tokBars = (data.token_contributions || [])
    .slice(0, 5)
    .map((c) => `<span class="token-pill"><span>${c.token}</span><span class="w">${c.weight >= 0 ? "+" : ""}${c.weight.toFixed(3)}</span></span>`)
    .join("");
  document.getElementById("token-bars").innerHTML = tokBars || `<span class="muted">Switch to InfoNCE for token attributions</span>`;

  // Render cards
  const grid = document.getElementById("search-results");
  grid.innerHTML = "";
  (data.results || []).forEach((item) => {
    const card = document.createElement("div");
    card.className = "result-card glass";
    card.innerHTML = `
      <div class="card-media">
        <img src="${item.image_url}" alt="${item.title}" loading="lazy" />
        <span class="rank-pill">#${item.rank}</span>
        <span class="score-pill">${(item.score * 100).toFixed(1)}%</span>
      </div>
      <div class="card-body">
        <div class="card-title">${item.title}</div>
        <div class="card-caption">${item.caption}</div>
        <div class="card-actions">
          <button class="primary-sm btn-ground-card">Grounding Heatmap</button>
          <button class="btn-compose-card">Compose +Text</button>
        </div>
      </div>
    `;
    card.querySelector(".btn-ground-card").addEventListener("click", () => {
      document.getElementById("ground-item-select").value = item.item_id;
      document.getElementById("ground-query-input").value = query;
      switchTab("grounding");
      runGrounding();
    });
    card.querySelector(".btn-compose-card").addEventListener("click", () => {
      setComposedRef(item);
      document.getElementById("search-input").focus();
    });
    grid.appendChild(card);
  });
}

async function runGrounding() {
  const item_id = document.getElementById("ground-item-select").value;
  const query = document.getElementById("ground-query-input").value.trim();
  if (!item_id || !query) return;

  const data = await api("/api/ground", {
    method: "POST",
    body: JSON.stringify({ item_id, query }),
  });

  document.getElementById("ground-orig-img").src = data.original_url;
  document.getElementById("ground-overlay-img").src = data.overlay_data_url;
  document.getElementById("ground-caption-text").textContent = `${data.title}: ${data.caption}`;

  document.getElementById("g-sim").textContent = `${(data.global_similarity * 100).toFixed(1)}%`;
  document.getElementById("g-peak").textContent = `(${data.peak_xy_norm[0].toFixed(2)}, ${data.peak_xy_norm[1].toFixed(2)})`;
  document.getElementById("g-bbox").textContent = data.pred_bbox_norm.map((v) => v.toFixed(2)).join(", ");

  // 5x5 matrix heat cells
  const matEl = document.getElementById("g-matrix");
  matEl.innerHTML = "";
  const flat = data.score_grid.flat();
  const lo = Math.min(...flat), hi = Math.max(...flat);
  flat.forEach((v) => {
    const t = hi > lo ? (v - lo) / (hi - lo) : 0;
    const cell = document.createElement("div");
    cell.className = "matrix-cell";
    const r = Math.round(15 + 225 * t);
    const g = Math.round(28 + 140 * (1 - Math.abs(t - 0.5) * 2));
    const b = Math.round(70 + 165 * (1 - t));
    cell.style.background = `rgba(${r}, ${g}, ${b}, 0.85)`;
    cell.textContent = v.toFixed(2);
    matEl.appendChild(cell);
  });

  // Token contribution bars
  const attrEl = document.getElementById("g-attribs");
  const contribs = data.token_contributions || [];
  const maxAbs = Math.max(...contribs.map((c) => Math.abs(c.weight)), 0.05);
  attrEl.innerHTML = contribs
    .map((c) => {
      const pct = Math.min(100, Math.round((Math.max(0, c.weight) / maxAbs) * 100));
      return `
        <div class="attrib-row">
          <span>${c.token}</span>
          <div class="attrib-track"><div class="attrib-fill" style="width:${pct}%"></div></div>
          <span style="text-align:right; color:#6ee7b7">${c.weight >= 0 ? "+" : ""}${c.weight.toFixed(3)}</span>
        </div>
      `;
    })
    .join("");
}

function handleFileSelect(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    state.uploadedDataUrl = e.target.result;
    const img = document.getElementById("upload-preview");
    img.src = state.uploadedDataUrl;
    img.classList.remove("hidden");
    document.getElementById("drop-placeholder").classList.add("hidden");
    if (!document.getElementById("upload-title").value) {
      document.getElementById("upload-title").value = file.name.replace(/\.[^.]+$/, "");
    }
  };
  reader.readAsDataURL(file);
}

async function runImageToText() {
  if (!state.uploadedDataUrl) {
    document.getElementById("upload-status").textContent = "Please drop or choose an image first.";
    return;
  }
  const data = await api("/api/query-by-image", {
    method: "POST",
    body: JSON.stringify({ image_data: state.uploadedDataUrl, top_k: 6 }),
  });
  document.getElementById("i2t-hint").textContent = `Suggested Caption: "${data.suggested_caption}"`;
  document.getElementById("i2t-tags").innerHTML = (data.predicted_tags || [])
    .map((t) => `<span class="badge spa">${t.tag} · ${(t.confidence * 100).toFixed(0)}%</span>`)
    .join("");
  document.getElementById("i2t-results").innerHTML = (data.results || [])
    .map(
      (r) => `
      <div class="mini-res-card">
        <img src="${r.image_url}" alt="${r.title}" />
        <div>
          <div style="font-size:12.5px; font-weight:700">${r.title}</div>
          <div class="muted" style="font-size:11.5px">Sim ${(r.score * 100).toFixed(1)}%</div>
        </div>
      </div>`
    )
    .join("");
}

async function addUploadedToGallery() {
  if (!state.uploadedDataUrl) {
    document.getElementById("upload-status").textContent = "Please select an image first.";
    return;
  }
  const res = await api("/api/upload", {
    method: "POST",
    body: JSON.stringify({
      title: document.getElementById("upload-title").value || "Custom Image",
      caption: document.getElementById("upload-caption").value || "custom uploaded image",
      tags: document.getElementById("upload-tags").value,
      image_data: state.uploadedDataUrl,
    }),
  });
  document.getElementById("upload-status").textContent = `Indexed "${res.title}" (${res.item_id}) — Gallery now has ${res.gallery_size} items!`;
  await loadItems();
  renderStatus(await api("/api/status"));
}

async function runLiveRetrain() {
  const btn = document.getElementById("btn-retrain");
  const msg = document.getElementById("train-status");
  btn.disabled = true;
  msg.textContent = "Training InfoNCE dual-encoder & Regularized CCA in pure NumPy...";
  try {
    const res = await api("/api/train", {
      method: "POST",
      body: JSON.stringify({
        epochs: parseInt(document.getElementById("hp-epochs").value, 10),
        temperature: parseFloat(document.getElementById("hp-temp").value),
        lr: parseFloat(document.getElementById("hp-lr").value),
        embed_dim: parseInt(document.getElementById("hp-dim").value, 10),
        weight_decay: parseFloat(document.getElementById("hp-wd").value),
      }),
    });
    const st = await api("/api/status");
    renderStatus(st);
    msg.textContent = `Trained in ${res.metrics.train_duration_s}s · Val R@5 = ${(res.metrics.infonce_val.r5_t2i * 100).toFixed(1)}%, τ = ${res.metrics.learned_temperature}`;
  } catch (err) {
    msg.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function bootstrap() {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.addEventListener("click", () => switchTab(b.dataset.tab));
  });
  document.getElementById("btn-search").addEventListener("click", runSearch);
  document.getElementById("search-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearch();
  });
  document.getElementById("search-model").addEventListener("change", runSearch);
  document.getElementById("modifier-weight").addEventListener("input", (e) => {
    document.getElementById("alpha-val").textContent = e.target.value;
  });
  document.getElementById("clear-composed").addEventListener("click", () => {
    clearComposedRef();
    runSearch();
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("search-input").value = chip.dataset.q;
      runSearch();
    });
  });

  document.getElementById("btn-ground").addEventListener("click", runGrounding);
  document.getElementById("ground-query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runGrounding();
  });

  const dz = document.getElementById("dropzone");
  const fi = document.getElementById("file-input");
  dz.addEventListener("click", () => fi.click());
  fi.addEventListener("change", (e) => handleFileSelect(e.target.files[0]));
  dz.addEventListener("dragover", (e) => e.preventDefault());
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    handleFileSelect(e.dataTransfer.files[0]);
  });

  document.getElementById("btn-img2txt").addEventListener("click", runImageToText);
  document.getElementById("btn-add-gallery").addEventListener("click", addUploadedToGallery);

  [
    ["hp-epochs", "val-epochs"],
    ["hp-temp", "val-temp"],
    ["hp-lr", "val-lr"],
    ["hp-dim", "val-dim"],
    ["hp-wd", "val-wd"],
  ].forEach(([id, out]) => {
    document.getElementById(id).addEventListener("input", (e) => {
      document.getElementById(out).textContent = e.target.value;
    });
  });
  document.getElementById("btn-retrain").addEventListener("click", runLiveRetrain);

  renderStatus(await api("/api/status"));
  await loadItems();
  await runSearch();
  if (state.items.length > 0) {
    await runGrounding();
  }
}

bootstrap();

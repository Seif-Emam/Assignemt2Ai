/**
 * app.js — Iris K-Means Clustering Model (D3) Frontend Controller
 */

const PRESETS = {
  setosa: { sepal_length: 5.0, sepal_width: 3.4, petal_length: 1.5, petal_width: 0.2 },
  versicolor: { sepal_length: 5.9, sepal_width: 2.8, petal_length: 4.3, petal_width: 1.3 },
  virginica: { sepal_length: 6.7, sepal_width: 3.1, petal_length: 5.6, petal_width: 2.1 },
  boundary: { sepal_length: 6.1, sepal_width: 2.9, petal_length: 4.8, petal_width: 1.6 },
};

const state = {
  model: null,
  apiLive: false,
  projection: "pca",
  colorMode: "cluster",
  livePrediction: null,
  tablePage: 1,
  tablePageSize: 12,
  tableSearch: "",
  tableClusterFilter: "all",
};

const $ = (sel) => document.querySelector(sel);

async function init() {
  bindEvents();
  bindScrollSpy();
  await loadModel();
}

async function loadModel() {
  const badge = $("#api-status-badge");
  const text = $("#api-status-text");

  try {
    const res = await fetch("/api/model", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.model = await res.json();
    state.apiLive = true;
    badge.classList.remove("static");
    text.textContent = "Live Model API";
  } catch (err) {
    state.apiLive = false;
    badge.classList.add("static");
    text.textContent = "Server Offline";
    showBanner(`Unable to reach the model server (${err.message}). Start the app via \`python main.py\`.`);
    return;
  }

  renderAll();
  if (state.apiLive) {
    await runPrediction(getPredictorValues());
  }
}

function showBanner(msg) {
  const el = $("#global-banner");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideBanner() {
  $("#global-banner").classList.add("hidden");
}

function renderAll() {
  const m = state.model;
  if (!m) return;

  $("#ctrl-k").value = String(m.k);
  $("#ctrl-scaler").value = m.scaler_used;

  // KPIs
  $("#kpi-samples").textContent = String(m.total_samples);
  $("#kpi-k-sub").textContent = `Grouped into K = ${m.k} clusters (${m.scaler_used})`;
  $("#kpi-silhouette").textContent = m.silhouette_score.toFixed(3);
  $("#kpi-inertia").textContent = m.inertia.toFixed(1);
  $("#kpi-iter-sub").textContent = `Converged in ${m.n_iterations} iterations`;
  $("#kpi-purity").textContent = `${(m.purity_accuracy * 100).toFixed(1)}%`;
  $("#kpi-ari-sub").textContent = `ARI = ${m.adjusted_rand_index.toFixed(3)}`;
  $("#kpi-dbi").textContent = m.davies_bouldin_index.toFixed(3);
  $("#kpi-chi-sub").textContent = `Calinski-Harabasz: ${m.calinski_harabasz_index.toFixed(1)}`;

  $("#elbow-active-tag").textContent = `Active: K=${m.k}`;
  $("#centroids-count-tag").textContent = `${m.k} Clusters`;

  renderScatter();
  window.IrisCharts.renderElbowChart($("#elbow-chart"), m.k_metrics, m.k);
  window.IrisCharts.renderSilhouetteChart($("#silhouette-chart"), m.k_metrics, m.k);
  renderClusterProfiles(m.cluster_profiles);
  populateClusterFilter(m);
  renderObjectsTable();
}

function renderScatter() {
  const m = state.model;
  if (!m) return;

  const titles = {
    pca: "2D PCA Cluster Map & Centroids",
    petal: "Petal Space Cluster Map (Length vs. Width)",
    sepal: "Sepal Space Cluster Map (Length vs. Width)",
  };
  $("#scatter-title").textContent = titles[state.projection] || titles.pca;

  window.IrisCharts.renderClusterScatter(
    $("#cluster-scatter-chart"),
    $("#scatter-tooltip"),
    $("#scatter-legend"),
    m,
    {
      projection: state.projection,
      colorMode: state.colorMode,
      livePrediction: state.livePrediction,
    }
  );
}

function renderClusterProfiles(profiles) {
  $("#cluster-profiles").innerHTML = profiles
    .map((p) => {
      const col = window.IrisCharts.CLUSTER_COLORS[p.cluster_id % window.IrisCharts.CLUSTER_COLORS.length];
      const spPills = Object.entries(p.species_breakdown)
        .map(([sp, cnt]) => `<span class="tag tag-neutral">${sp.replace("Iris-", "")}: ${cnt}</span>`)
        .join("");

      return `
        <article class="profile-card" style="border-top-color:${col}">
          <div class="profile-top">
            <div>
              <h3>${p.label}</h3>
              <span style="font-size:0.8rem;color:var(--text-muted)">Dominant: <strong>${p.dominant_species}</strong></span>
            </div>
            <span class="profile-count">${p.sample_count} objects (${p.percentage}%)</span>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;font-size:0.78rem;margin-bottom:4px">
              <span>Purity</span>
              <strong class="mono">${(p.purity * 100).toFixed(1)}%</strong>
            </div>
            <div class="purity-bar-track">
              <div class="purity-bar-fill" style="width:${(p.purity * 100).toFixed(1)}%;background:${col}"></div>
            </div>
          </div>
          <div class="centroid-grid">
            <div class="centroid-cell"><span>Sepal L</span><strong>${p.centroid_original.sepal_length} cm</strong></div>
            <div class="centroid-cell"><span>Sepal W</span><strong>${p.centroid_original.sepal_width} cm</strong></div>
            <div class="centroid-cell"><span>Petal L</span><strong>${p.centroid_original.petal_length} cm</strong></div>
            <div class="centroid-cell"><span>Petal W</span><strong>${p.centroid_original.petal_width} cm</strong></div>
          </div>
          <div class="species-pills">${spPills}</div>
        </article>`;
    })
    .join("");
}

function populateClusterFilter(m) {
  const sel = $("#table-cluster-filter");
  sel.innerHTML = `<option value="all">All Clusters (${m.points.length})</option>`;
  m.cluster_profiles.forEach((p) => {
    sel.innerHTML += `<option value="${p.cluster_id}">${p.label} (${p.sample_count})</option>`;
  });
  state.tableClusterFilter = "all";
  state.tablePage = 1;
}

function renderObjectsTable() {
  const points = state.model?.points || [];
  const q = state.tableSearch.trim().toLowerCase();

  const filtered = points.filter((p) => {
    const matchCluster = state.tableClusterFilter === "all" || String(p.cluster_id) === state.tableClusterFilter;
    const matchQuery =
      !q ||
      String(p.record_id).includes(q) ||
      p.true_species.toLowerCase().includes(q) ||
      `cluster ${p.cluster_id}`.includes(q);
    return matchCluster && matchQuery;
  });

  const totalPages = Math.max(1, Math.ceil(filtered.length / state.tablePageSize));
  state.tablePage = Math.min(state.tablePage, totalPages);
  const start = (state.tablePage - 1) * state.tablePageSize;
  const slice = filtered.slice(start, start + state.tablePageSize);

  $("#d3-objects-table tbody").innerHTML = slice
    .map((p) => {
      const col = window.IrisCharts.CLUSTER_COLORS[p.cluster_id % window.IrisCharts.CLUSTER_COLORS.length];
      return `
        <tr>
          <td class="mono">#${p.record_id}</td>
          <td class="mono">${p.sepal_length.toFixed(1)}</td>
          <td class="mono">${p.sepal_width.toFixed(1)}</td>
          <td class="mono">${p.petal_length.toFixed(1)}</td>
          <td class="mono">${p.petal_width.toFixed(1)}</td>
          <td>
            <span class="tag" style="background:${col}18;color:${col};border:1px solid ${col}44">
              Cluster ${p.cluster_id}
            </span>
          </td>
          <td class="mono">${p.distance_to_centroid.toFixed(3)}</td>
          <td>${p.true_species}</td>
        </tr>`;
    })
    .join("");

  $("#table-pagination").innerHTML = `
    <span>Showing ${filtered.length ? start + 1 : 0}–${Math.min(start + state.tablePageSize, filtered.length)} of ${filtered.length} objects</span>
    <div style="display:flex;gap:0.4rem">
      <button id="pg-prev" class="btn btn-secondary btn-xs" ${state.tablePage <= 1 ? "disabled" : ""}>← Prev</button>
      <span style="padding:0.2rem 0.5rem">Page ${state.tablePage} / ${totalPages}</span>
      <button id="pg-next" class="btn btn-secondary btn-xs" ${state.tablePage >= totalPages ? "disabled" : ""}>Next →</button>
    </div>
  `;
  $("#pg-prev")?.addEventListener("click", () => { state.tablePage = Math.max(1, state.tablePage - 1); renderObjectsTable(); });
  $("#pg-next")?.addEventListener("click", () => { state.tablePage = Math.min(totalPages, state.tablePage + 1); renderObjectsTable(); });
}

/* ======================== TRAIN & PREDICT ======================== */
async function trainModel() {
  if (!state.apiLive) {
    showBanner("Start `python main.py` to train K-Means interactively.");
    return;
  }

  const btn = $("#btn-train");
  btn.disabled = true;
  btn.textContent = "Training…";

  try {
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        k: Number($("#ctrl-k").value),
        scaler: $("#ctrl-scaler").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Training failed");

    state.model = data;
    state.livePrediction = null;
    hideBanner();
    renderAll();
    await runPrediction(getPredictorValues());
  } catch (err) {
    showBanner(`Train error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Train Model";
  }
}

function getPredictorValues() {
  return {
    sepal_length: Number($("#in-sl").value),
    sepal_width: Number($("#in-sw").value),
    petal_length: Number($("#in-pl").value),
    petal_width: Number($("#in-pw").value),
  };
}

async function runPrediction(features) {
  const out = $("#predictor-output");
  if (!state.apiLive) {
    out.innerHTML = `<div class="pred-empty">Start <code>python main.py</code> to categorize objects live.</div>`;
    return;
  }

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(features),
    });
    const pred = await res.json();
    if (!res.ok) throw new Error(pred.error || "Prediction error");

    state.livePrediction = pred;
    renderPrediction(pred);
    renderScatter();
  } catch (err) {
    out.innerHTML = `<div class="pred-empty" style="color:#9e2a2b">Error: ${err.message}</div>`;
  }
}

function renderPrediction(pred) {
  const col = window.IrisCharts.CLUSTER_COLORS[pred.predicted_cluster % window.IrisCharts.CLUSTER_COLORS.length];
  const bars = pred.distances_to_centroids
    .map((d) => {
      const c = window.IrisCharts.CLUSTER_COLORS[d.cluster_id % window.IrisCharts.CLUSTER_COLORS.length];
      const pct = Math.round(d.proximity_weight * 100);
      return `
        <div class="dist-bar-row">
          <div class="dist-bar-label">
            <span><strong>${d.cluster_label}</strong> (${d.mapped_species.replace("Iris-", "")})</span>
            <code>d = ${d.euclidean_distance.toFixed(3)}</code>
          </div>
          <div class="purity-bar-track">
            <div class="purity-bar-fill" style="width:${pct}%;background:${c}"></div>
          </div>
        </div>`;
    })
    .join("");

  $("#predictor-output").innerHTML = `
    <div class="pred-headline">
      <div>
        <span class="pred-kicker">Assigned K-Means Cluster</span>
        <div class="pred-cluster-title" style="color:${col}">${pred.cluster_label} · ${pred.mapped_species}</div>
      </div>
      <span class="tag tag-emerald">Nearest Centroid Match</span>
    </div>
    <h4 style="font-size:0.84rem;margin-bottom:0.65rem">Euclidean Distance to Every Centroid (${pred.scaler_used})</h4>
    ${bars}
    <div style="margin-top:0.8rem;font-size:0.79rem;color:var(--text-muted)">
      PCA Coordinates: <code class="mono">(${pred.pca_coordinates[0].toFixed(2)}, ${pred.pca_coordinates[1].toFixed(2)})</code> — plotted as ★ on the Cluster Map above.
    </div>
  `;
}

/* ======================== EVENTS ======================== */
function bindEvents() {
  $("#btn-train").addEventListener("click", trainModel);
  $("#ctrl-projection").addEventListener("change", (e) => { state.projection = e.target.value; renderScatter(); });
  $("#ctrl-color-mode").addEventListener("change", (e) => { state.colorMode = e.target.value; renderScatter(); });

  $("#table-search").addEventListener("input", (e) => { state.tableSearch = e.target.value; state.tablePage = 1; renderObjectsTable(); });
  $("#table-cluster-filter").addEventListener("change", (e) => { state.tableClusterFilter = e.target.value; state.tablePage = 1; renderObjectsTable(); });

  [["#in-sl", "#val-sl"], ["#in-sw", "#val-sw"], ["#in-pl", "#val-pl"], ["#in-pw", "#val-pw"]].forEach(([inp, out]) => {
    $(inp).addEventListener("input", (e) => { $(out).textContent = Number(e.target.value).toFixed(1); });
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      $("#in-sl").value = p.sepal_length; $("#val-sl").textContent = p.sepal_length.toFixed(1);
      $("#in-sw").value = p.sepal_width; $("#val-sw").textContent = p.sepal_width.toFixed(1);
      $("#in-pl").value = p.petal_length; $("#val-pl").textContent = p.petal_length.toFixed(1);
      $("#in-pw").value = p.petal_width; $("#val-pw").textContent = p.petal_width.toFixed(1);
      runPrediction(p);
    });
  });

  $("#predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction(getPredictorValues());
  });
}

function bindScrollSpy() {
  const navLinks = Array.from(document.querySelectorAll(".nav-pill"));
  const sections = navLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const id = `#${entry.target.id}`;
          navLinks.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === id));
        }
      });
    },
    { rootMargin: "-25% 0px -60% 0px" }
  );
  sections.forEach((s) => observer.observe(s));
}

document.addEventListener("DOMContentLoaded", init);

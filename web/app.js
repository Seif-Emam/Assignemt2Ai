/**
 * app.js — Student Performance Analytics & K-Means Frontend Controller
 * Powered 100% by real data from student_performance.csv via Python REST API.
 */

const PRESETS = {
  top: { weekly_self_study_hours: 22.0, attendance_percentage: 92.0, class_participation: 7.5, total_score: 97.5 },
  solid: { weekly_self_study_hours: 13.5, attendance_percentage: 85.0, class_participation: 6.0, total_score: 82.0 },
  struggling: { weekly_self_study_hours: 7.5, attendance_percentage: 82.0, class_participation: 5.5, total_score: 63.0 },
  at_risk: { weekly_self_study_hours: 2.0, attendance_percentage: 78.0, class_participation: 4.5, total_score: 42.0 },
};

const FEATURE_SHORT = {
  weekly_self_study_hours: "Study Hrs",
  attendance_percentage: "Attendance",
  class_participation: "Participation",
  total_score: "Total Score",
};

const state = {
  data: null,
  projection: "study_score",
  colorMode: "cluster",
  livePrediction: null,
  page: 1,
  pageSize: 15,
  searchId: "",
  clusterFilter: "all",
  gradeFilter: "all",
  searchTimer: null,
};

const $ = (sel) => document.querySelector(sel);

async function init() {
  bindEvents();
  bindScrollSpy();
  await loadAnalysis();
}

async function loadAnalysis() {
  const badge = $("#api-status-badge");
  const txt = $("#api-status-text");
  try {
    const res = await fetch("/api/analysis", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
    badge.classList.remove("offline");
    txt.textContent = "Live 1M-Row API";
    hideBanner();
    renderAll();
    await Promise.all([
      runPrediction(getPredictorValues()),
      loadStudentsPage(),
    ]);
  } catch (err) {
    badge.classList.add("offline");
    txt.textContent = "Server Offline";
    showBanner(`Unable to connect to Python API (${err.message}). Run \`python main.py\` in your terminal.`);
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
  const d = state.data;
  if (!d) return;
  const eda = d.analytics;

  // Controls sync
  $("#ctrl-k").value = String(d.k);
  $("#ctrl-features").value = d.feature_set_used;
  $("#ctrl-scaler").value = d.scaler_used;

  // Hero & KPIs
  $("#hero-total-count").textContent = eda.total_records.toLocaleString();
  $("#kpi-records").textContent = eda.total_records.toLocaleString();
  $("#kpi-audit-sub").textContent = `${eda.missing_values} nulls · ${eda.duplicate_rows} duplicates`;

  const corrStudyScore = eda.correlation_matrix.weekly_self_study_hours.total_score;
  $("#kpi-corr").textContent = `${corrStudyScore >= 0 ? "+" : ""}${corrStudyScore.toFixed(4)}`;
  $("#study-corr-badge").textContent = `Pearson r = ${corrStudyScore >= 0 ? "+" : ""}${corrStudyScore.toFixed(4)}`;

  $("#kpi-silhouette").textContent = d.silhouette_score.toFixed(4);
  $("#kpi-sil-sub").textContent = `Evaluated on ${d.silhouette_sample_size.toLocaleString()} real rows`;

  $("#kpi-purity").textContent = `${(d.purity_accuracy * 100).toFixed(1)}%`;
  $("#kpi-ari-sub").textContent = `ARI = ${d.adjusted_rand_index.toFixed(3)} · DBI = ${d.davies_bouldin_index.toFixed(3)}`;

  $("#kpi-inertia").textContent = Math.round(d.inertia).toLocaleString();
  $("#kpi-fit-sub").textContent = `K=${d.k} (${d.feature_set_used}) · ${d.training_seconds}s fit`;

  // EDA Findings & Charts
  $("#key-findings-list").innerHTML = eda.key_findings.map((f) => `<li>${f}</li>`).join("");
  window.StudentCharts.renderGradeBarChart($("#grade-bar-chart"), eda.grade_breakdown);
  window.StudentCharts.renderStudyCurveChart($("#study-curve-chart"), eda.study_vs_score_curve);
  window.StudentCharts.renderScoreHistogram($("#score-hist-chart"), eda.score_histogram);
  renderCorrelationMatrix(eda.correlation_matrix);
  renderEdaTables(eda);

  // K-Means Charts & Profiles
  $("#elbow-active-tag").textContent = `Active: K=${d.k}`;
  $("#centroids-count-tag").textContent = `${d.k} Student Segments`;
  $("#scatter-sub").textContent =
    `Displaying ${d.scatter_sample_size.toLocaleString()} real stratified students from ${eda.total_records.toLocaleString()} clustered records, with exact full-dataset centroids (★).`;

  renderScatter();
  window.StudentCharts.renderElbowChart($("#elbow-chart"), d.k_metrics, d.k);
  window.StudentCharts.renderSilhouetteChart($("#silhouette-chart"), d.k_metrics, d.k);
  renderClusterProfiles(d.cluster_profiles);

  // Populate table cluster filter
  const sel = $("#table-cluster-filter");
  sel.innerHTML = `<option value="all">All Clusters (${eda.total_records.toLocaleString()})</option>`;
  d.cluster_profiles.forEach((p) => {
    sel.innerHTML += `<option value="${p.cluster_id}">C${p.cluster_id}: ${p.tier_name} (${p.student_count.toLocaleString()})</option>`;
  });
  state.clusterFilter = "all";
  state.page = 1;
}

function renderCorrelationMatrix(matrix) {
  const keys = Object.keys(matrix);
  let html = `<table class="matrix-table"><thead><tr><th></th>`;
  keys.forEach((k) => { html += `<th>${FEATURE_SHORT[k] || k}</th>`; });
  html += `</tr></thead><tbody>`;

  keys.forEach((rk) => {
    html += `<tr><td class="matrix-row-label">${FEATURE_SHORT[rk] || rk}</td>`;
    keys.forEach((ck) => {
      const v = matrix[rk][ck];
      const absV = Math.abs(v);
      const isDiag = rk === ck;
      const bg = isDiag
        ? "rgba(26, 107, 82, 0.85)"
        : absV > 0.5
          ? `rgba(26, 107, 82, ${(0.22 + absV * 0.65).toFixed(2)})`
          : `rgba(108, 124, 116, ${(0.06 + absV * 0.25).toFixed(2)})`;
      const color = isDiag || absV > 0.55 ? "#FFFFFF" : "#15241E";
      html += `<td style="background:${bg};color:${color}">${v >= 0 ? "+" : ""}${v.toFixed(3)}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  $("#correlation-matrix").innerHTML = html;
}

function renderEdaTables(eda) {
  $("#eda-stats-table tbody").innerHTML = eda.feature_summaries
    .map(
      (f) => `
      <tr>
        <td><strong>${f.label}</strong></td>
        <td class="mono">${f.mean.toFixed(2)}</td>
        <td class="mono">${f.std.toFixed(2)}</td>
        <td class="mono">${f.min_val.toFixed(1)}</td>
        <td class="mono">${f.q25.toFixed(1)}</td>
        <td class="mono">${f.median.toFixed(1)}</td>
        <td class="mono">${f.q75.toFixed(1)}</td>
        <td class="mono">${f.max_val.toFixed(1)}</td>
        <td class="mono">${f.outlier_count.toLocaleString()}</td>
      </tr>`
    )
    .join("");

  $("#eda-grades-table tbody").innerHTML = eda.grade_breakdown
    .map((g) => {
      const col = window.StudentCharts.GRADE_COLORS[g.grade] || "#1A6B52";
      return `
        <tr>
          <td><span class="tag" style="background:${col}18;color:${col};border:1px solid ${col}44">Grade ${g.grade}</span></td>
          <td class="mono"><strong>${g.count.toLocaleString()}</strong></td>
          <td class="mono">${g.percentage.toFixed(2)}%</td>
          <td class="mono">${g.avg_study_hours.toFixed(2)} h</td>
          <td class="mono">${g.avg_attendance.toFixed(2)}%</td>
          <td class="mono">${g.avg_participation.toFixed(2)}</td>
          <td class="mono"><strong>${g.avg_total_score.toFixed(2)}</strong></td>
        </tr>`;
    })
    .join("");
}

function renderScatter() {
  if (!state.data) return;
  const titles = {
    study_score: "K-Means Student Clusters (Weekly Study Hours vs. Total Score)",
    pca: "K-Means Student Clusters (2D PCA Space)",
    attendance_score: "K-Means Student Clusters (Attendance vs. Total Score)",
    participation_score: "K-Means Student Clusters (Class Participation vs. Total Score)",
  };
  $("#scatter-title").textContent = titles[state.projection] || titles.study_score;

  window.StudentCharts.renderClusterScatter(
    $("#cluster-scatter-chart"),
    $("#scatter-tooltip"),
    $("#scatter-legend"),
    state.data,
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
      const col = window.StudentCharts.CLUSTER_COLORS[p.cluster_id % window.StudentCharts.CLUSTER_COLORS.length];
      const pills = Object.entries(p.grade_distribution)
        .map(([g, cnt]) => `<span class="tag tag-neutral">${g}: ${cnt.toLocaleString()}</span>`)
        .join("");
      const c = p.centroid_original;
      return `
        <article class="profile-card" style="border-top-color:${col}">
          <div class="profile-top">
            <div>
              <h3>C${p.cluster_id} · ${p.tier_name}</h3>
              <span style="font-size:0.8rem;color:var(--text-muted)">Dominant Grade: <strong>${p.dominant_grade}</strong></span>
            </div>
            <span class="profile-count">${p.student_count.toLocaleString()} (${p.percentage}%)</span>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;font-size:0.78rem;margin-bottom:4px">
              <span>Dominant Grade Purity</span>
              <strong class="mono">${(p.purity * 100).toFixed(1)}%</strong>
            </div>
            <div class="purity-bar-track">
              <div class="purity-bar-fill" style="width:${(p.purity * 100).toFixed(1)}%;background:${col}"></div>
            </div>
          </div>
          <div class="centroid-grid">
            <div class="centroid-cell"><span>Study / wk</span><strong>${c.weekly_self_study_hours} h</strong></div>
            <div class="centroid-cell"><span>Total Score</span><strong>${c.total_score}</strong></div>
            <div class="centroid-cell"><span>Attendance</span><strong>${c.attendance_percentage}%</strong></div>
            <div class="centroid-cell"><span>Participation</span><strong>${c.class_participation}</strong></div>
          </div>
          <div class="grade-pills">${pills}</div>
        </article>`;
    })
    .join("");
}

/* ======================== TRAIN, PREDICT & 1M TABLE ======================== */
async function trainModel() {
  const btn = $("#btn-train");
  btn.disabled = true;
  btn.textContent = "Training 1M Rows…";

  try {
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        k: Number($("#ctrl-k").value),
        feature_set: $("#ctrl-features").value,
        scaler: $("#ctrl-scaler").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Training failed");

    state.data = data;
    state.livePrediction = null;
    hideBanner();
    renderAll();
    await Promise.all([
      runPrediction(getPredictorValues()),
      loadStudentsPage(),
    ]);
  } catch (err) {
    showBanner(`Train error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Train on 1M Rows";
  }
}

function getPredictorValues() {
  return {
    weekly_self_study_hours: Number($("#in-study").value),
    attendance_percentage: Number($("#in-att").value),
    class_participation: Number($("#in-part").value),
    total_score: Number($("#in-score").value),
  };
}

async function runPrediction(features) {
  const out = $("#predictor-output");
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
  const col = window.StudentCharts.CLUSTER_COLORS[pred.predicted_cluster % window.StudentCharts.CLUSTER_COLORS.length];
  const bars = pred.distances_to_centroids
    .map((d) => {
      const c = window.StudentCharts.CLUSTER_COLORS[d.cluster_id % window.StudentCharts.CLUSTER_COLORS.length];
      const pct = Math.round(d.proximity_weight * 100);
      return `
        <div class="dist-bar-row">
          <div class="dist-bar-label">
            <span><strong>C${d.cluster_id} · ${d.tier_name}</strong> (Grade ${d.dominant_grade})</span>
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
        <span class="pred-kicker">Assigned K-Means Segment</span>
        <div class="pred-cluster-title" style="color:${col}">C${pred.predicted_cluster} · ${pred.tier_name}</div>
      </div>
      <span class="tag tag-emerald">Typical Grade: ${pred.dominant_grade}</span>
    </div>
    <div class="percentile-pair">
      <div class="pct-box">
        <span>Total Score Percentile (vs. 1M real students)</span>
        <strong>Top ${(100 - pred.score_percentile).toFixed(1)}% (P${pred.score_percentile})</strong>
      </div>
      <div class="pct-box">
        <span>Self-Study Percentile (vs. 1M real students)</span>
        <strong>Top ${(100 - pred.study_percentile).toFixed(1)}% (P${pred.study_percentile})</strong>
      </div>
    </div>
    <h4 style="font-size:0.83rem;margin-bottom:0.55rem">Euclidean Distance to Cluster Centroids (${pred.scaler_used}, ${pred.feature_set_used})</h4>
    ${bars}
  `;
}

async function loadStudentsPage() {
  const params = new URLSearchParams({
    page: String(state.page),
    page_size: String(state.pageSize),
    cluster: state.clusterFilter,
    grade: state.gradeFilter,
    search: state.searchId,
  });

  try {
    const res = await fetch(`/api/students?${params.toString()}`, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Query failed");

    const tbody = $("#students-table tbody");
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:1.5rem">No matching real student records found.</td></tr>`;
    } else {
      tbody.innerHTML = data.items
        .map((r) => {
          const cCol = window.StudentCharts.CLUSTER_COLORS[r.cluster_id % window.StudentCharts.CLUSTER_COLORS.length];
          const gCol = window.StudentCharts.GRADE_COLORS[r.grade] || "#1A6B52";
          return `
            <tr>
              <td class="mono"><strong>#${r.student_id.toLocaleString()}</strong></td>
              <td class="mono">${r.weekly_self_study_hours.toFixed(1)} h</td>
              <td class="mono">${r.attendance_percentage.toFixed(1)}%</td>
              <td class="mono">${r.class_participation.toFixed(1)}</td>
              <td class="mono"><strong>${r.total_score.toFixed(1)}</strong></td>
              <td><span class="tag" style="background:${gCol}18;color:${gCol};border:1px solid ${gCol}44">${r.grade}</span></td>
              <td><span class="tag" style="background:${cCol}18;color:${cCol};border:1px solid ${cCol}44">C${r.cluster_id} · ${r.tier_name}</span></td>
              <td class="mono">${r.distance_to_centroid.toFixed(3)}</td>
            </tr>`;
        })
        .join("");
    }

    const start = data.total_matching ? (data.page - 1) * data.page_size + 1 : 0;
    const end = Math.min(data.page * data.page_size, data.total_matching);
    $("#table-pagination").innerHTML = `
      <span>Showing ${start.toLocaleString()}–${end.toLocaleString()} of <strong>${data.total_matching.toLocaleString()}</strong> matching real students</span>
      <div style="display:flex;gap:0.4rem">
        <button id="pg-prev" class="btn btn-secondary btn-xs" ${data.page <= 1 ? "disabled" : ""}>← Prev</button>
        <span style="padding:0.2rem 0.5rem">Page ${data.page.toLocaleString()} / ${data.total_pages.toLocaleString()}</span>
        <button id="pg-next" class="btn btn-secondary btn-xs" ${data.page >= data.total_pages ? "disabled" : ""}>Next →</button>
      </div>
    `;
    $("#pg-prev")?.addEventListener("click", () => { state.page = Math.max(1, state.page - 1); loadStudentsPage(); });
    $("#pg-next")?.addEventListener("click", () => { state.page = Math.min(data.total_pages, state.page + 1); loadStudentsPage(); });
  } catch (err) {
    showBanner(`Table query error: ${err.message}`);
  }
}

/* ======================== EVENTS ======================== */
function bindEvents() {
  $("#btn-train").addEventListener("click", trainModel);
  $("#ctrl-projection").addEventListener("change", (e) => { state.projection = e.target.value; renderScatter(); });
  $("#ctrl-color-mode").addEventListener("change", (e) => { state.colorMode = e.target.value; renderScatter(); });

  $("#table-search").addEventListener("input", (e) => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => {
      state.searchId = e.target.value.trim();
      state.page = 1;
      loadStudentsPage();
    }, 220);
  });
  $("#table-cluster-filter").addEventListener("change", (e) => { state.clusterFilter = e.target.value; state.page = 1; loadStudentsPage(); });
  $("#table-grade-filter").addEventListener("change", (e) => { state.gradeFilter = e.target.value; state.page = 1; loadStudentsPage(); });

  const sliderConfigs = [
    ["#in-study", "#val-study", (v) => `${Number(v).toFixed(1)} h`],
    ["#in-att", "#val-att", (v) => `${Number(v).toFixed(1)}%`],
    ["#in-part", "#val-part", (v) => Number(v).toFixed(1)],
    ["#in-score", "#val-score", (v) => Number(v).toFixed(1)],
  ];
  sliderConfigs.forEach(([inp, out, fmt]) => {
    $(inp).addEventListener("input", (e) => { $(out).textContent = fmt(e.target.value); });
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      $("#in-study").value = p.weekly_self_study_hours; $("#val-study").textContent = `${p.weekly_self_study_hours.toFixed(1)} h`;
      $("#in-att").value = p.attendance_percentage; $("#val-att").textContent = `${p.attendance_percentage.toFixed(1)}%`;
      $("#in-part").value = p.class_participation; $("#val-part").textContent = p.class_participation.toFixed(1);
      $("#in-score").value = p.total_score; $("#val-score").textContent = p.total_score.toFixed(1);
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

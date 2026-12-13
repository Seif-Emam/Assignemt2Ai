/**
 * charts.js — Pure SVG Scientific Visualization Library for Student Performance Analytics
 */

const CLUSTER_COLORS = [
  "#C96A2B", // Cluster 0 (Lowest / At-Risk)
  "#5B4BB7", // Cluster 1 (Moderate)
  "#1A6B52", // Cluster 2 (High Achievers)
  "#2574A9", // Cluster 3
  "#A83C63", // Cluster 4
  "#7D8F29", // Cluster 5
];

const GRADE_COLORS = {
  A: "#1A6B52",
  B: "#2574A9",
  C: "#5B4BB7",
  D: "#C96A2B",
  F: "#B83B3B",
};

const SVG_NS = "http://www.w3.org/2000/svg";

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function clearSvg(svg) {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
}

function linearScale(dMin, dMax, rMin, rMax) {
  const span = dMax - dMin || 1;
  return (val) => rMin + ((val - dMin) / span) * (rMax - rMin);
}

function starPath(cx, cy, outerR, innerR) {
  let d = "";
  for (let i = 0; i < 10; i++) {
    const angle = (Math.PI / 5) * i - Math.PI / 2;
    const r = i % 2 === 0 ? outerR : innerR;
    d += (i === 0 ? "M" : "L") + (cx + Math.cos(angle) * r).toFixed(2) + "," + (cy + Math.sin(angle) * r).toFixed(2);
  }
  return d + "Z";
}

function formatCompact(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}k`;
  return String(Math.round(n));
}

function drawGridAndAxes(svg, { width, height, pad, xMin, xMax, yMin, yMax, xLabel, yLabel, xTicks = 5, yTicks = 5, formatY = null }) {
  const sx = linearScale(xMin, xMax, pad.left, width - pad.right);
  const sy = linearScale(yMin, yMax, height - pad.bottom, pad.top);
  const g = createSvgEl("g");

  for (let i = 0; i <= yTicks; i++) {
    const val = yMin + ((yMax - yMin) * i) / yTicks;
    const y = sy(val);
    g.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
    t.textContent = formatY ? formatY(val) : (Number.isInteger(val) ? String(val) : val.toFixed(1));
    g.appendChild(t);
  }

  for (let i = 0; i <= xTicks; i++) {
    const val = xMin + ((xMax - xMin) * i) / xTicks;
    const x = sx(val);
    g.appendChild(createSvgEl("line", { x1: x, x2: x, y1: pad.top, y2: height - pad.bottom, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x, y: height - pad.bottom + 18, "text-anchor": "middle", fill: "#6C7C74", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
    t.textContent = Number.isInteger(val) ? String(val) : val.toFixed(1);
    g.appendChild(t);
  }

  g.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: height - pad.bottom, y2: height - pad.bottom, stroke: "#C8C2B4", "stroke-width": 1.3 }));
  g.appendChild(createSvgEl("line", { x1: pad.left, x2: pad.left, y1: pad.top, y2: height - pad.bottom, stroke: "#C8C2B4", "stroke-width": 1.3 }));

  if (xLabel) {
    const xl = createSvgEl("text", { x: pad.left + (width - pad.left - pad.right) / 2, y: height - 7, "text-anchor": "middle", fill: "#4A5B53", "font-size": 11.5, "font-weight": 600 });
    xl.textContent = xLabel;
    g.appendChild(xl);
  }
  if (yLabel) {
    const cy = pad.top + (height - pad.top - pad.bottom) / 2;
    const yl = createSvgEl("text", { x: 14, y: cy, "text-anchor": "middle", fill: "#4A5B53", "font-size": 11.5, "font-weight": 600, transform: `rotate(-90 14 ${cy})` });
    yl.textContent = yLabel;
    g.appendChild(yl);
  }

  svg.appendChild(g);
  return { sx, sy };
}

/* 1. Grade Distribution Bar Chart */
function renderGradeBarChart(svg, grades) {
  clearSvg(svg);
  if (!grades.length) return;
  const width = 540, height = 265;
  const pad = { top: 26, right: 20, bottom: 42, left: 56 };
  const maxCnt = Math.max(...grades.map((g) => g.count)) * 1.15;
  const sy = linearScale(0, maxCnt, height - pad.bottom, pad.top);

  for (let i = 0; i <= 4; i++) {
    const val = (maxCnt * i) / 4;
    const y = sy(val);
    svg.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
    t.textContent = formatCompact(val);
    svg.appendChild(t);
  }

  const plotW = width - pad.left - pad.right;
  const slotW = plotW / grades.length;
  const barW = Math.min(54, slotW * 0.58);

  grades.forEach((g, idx) => {
    const x = pad.left + idx * slotW + (slotW - barW) / 2;
    const y = sy(g.count);
    const h = height - pad.bottom - y;
    const col = GRADE_COLORS[g.grade] || "#1A6B52";

    svg.appendChild(createSvgEl("rect", { x, y, width: barW, height: Math.max(h, 2), rx: 6, fill: col }));

    const pctTxt = createSvgEl("text", { x: x + barW / 2, y: y - 6, "text-anchor": "middle", fill: "#15241E", "font-size": 10.5, "font-weight": 700, "font-family": "JetBrains Mono, monospace" });
    pctTxt.textContent = `${g.percentage}%`;
    svg.appendChild(pctTxt);

    const lbl = createSvgEl("text", { x: x + barW / 2, y: height - pad.bottom + 18, "text-anchor": "middle", fill: "#15241E", "font-size": 12, "font-weight": 700 });
    lbl.textContent = `Grade ${g.grade}`;
    svg.appendChild(lbl);
  });
}

/* 2. Study Hours vs Mean Score Curve */
function renderStudyCurveChart(svg, curve) {
  clearSvg(svg);
  if (!curve.length) return;
  const width = 540, height = 265;
  const pad = { top: 24, right: 24, bottom: 44, left: 50 };

  const sy = linearScale(30, 105, height - pad.bottom, pad.top);
  const plotW = width - pad.left - pad.right;
  const stepX = plotW / Math.max(curve.length - 1, 1);

  [40, 60, 80, 100].forEach((val) => {
    const y = sy(val);
    svg.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
    t.textContent = String(val);
    svg.appendChild(t);
  });

  const pts = curve.map((d, i) => [pad.left + i * stepX, sy(d.avg_score)]);
  const areaD = `M${pts[0][0]},${height - pad.bottom} ` + pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") + ` L${pts[pts.length - 1][0]},${height - pad.bottom} Z`;
  svg.appendChild(createSvgEl("path", { d: areaD, fill: "#1A6B52", "fill-opacity": 0.1 }));
  svg.appendChild(createSvgEl("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "), fill: "none", stroke: "#1A6B52", "stroke-width": 2.6 }));

  curve.forEach((d, i) => {
    const [cx, cy] = pts[i];
    svg.appendChild(createSvgEl("circle", { cx, cy, r: 5, fill: "#1A6B52", stroke: "#FFFFFF", "stroke-width": 2 }));

    const vTxt = createSvgEl("text", { x: cx, y: cy - 9, "text-anchor": "middle", fill: "#15241E", "font-size": 10, "font-weight": 600, "font-family": "JetBrains Mono, monospace" });
    vTxt.textContent = d.avg_score.toFixed(1);
    svg.appendChild(vTxt);

    const xTxt = createSvgEl("text", { x: cx, y: height - pad.bottom + 18, "text-anchor": "middle", fill: "#6C7C74", "font-size": 10, "font-family": "JetBrains Mono, monospace" });
    xTxt.textContent = d.bucket;
    svg.appendChild(xTxt);
  });

  const xl = createSvgEl("text", { x: pad.left + plotW / 2, y: height - 6, "text-anchor": "middle", fill: "#4A5B53", "font-size": 11.5, "font-weight": 600 });
  xl.textContent = "Weekly Self-Study Bracket";
  svg.appendChild(xl);
}

/* 3. Total Score Histogram */
function renderScoreHistogram(svg, bins) {
  clearSvg(svg);
  if (!bins.length) return;
  const width = 540, height = 265;
  const pad = { top: 24, right: 16, bottom: 44, left: 54 };
  const maxCnt = Math.max(...bins.map((b) => b.count)) * 1.15;
  const sy = linearScale(0, maxCnt, height - pad.bottom, pad.top);

  for (let i = 0; i <= 4; i++) {
    const val = (maxCnt * i) / 4;
    const y = sy(val);
    svg.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
    t.textContent = formatCompact(val);
    svg.appendChild(t);
  }

  const plotW = width - pad.left - pad.right;
  const slotW = plotW / bins.length;
  const barW = slotW * 0.78;

  bins.forEach((b, idx) => {
    const x = pad.left + idx * slotW + (slotW - barW) / 2;
    const y = sy(b.count);
    const h = height - pad.bottom - y;
    const fill = idx >= 9 ? "#1A6B52" : idx >= 7 ? "#2574A9" : idx >= 5 ? "#5B4BB7" : "#C96A2B";

    svg.appendChild(createSvgEl("rect", { x, y, width: barW, height: Math.max(h, 1.5), rx: 4, fill }));

    if (b.percentage >= 1.5) {
      const vt = createSvgEl("text", { x: x + barW / 2, y: y - 5, "text-anchor": "middle", fill: "#4A5B53", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" });
      vt.textContent = `${b.percentage.toFixed(0)}%`;
      svg.appendChild(vt);
    }

    const bt = createSvgEl("text", { x: x + barW / 2, y: height - pad.bottom + 16, "text-anchor": "middle", fill: "#6C7C74", "font-size": 9, "font-family": "JetBrains Mono, monospace" });
    bt.textContent = b.bin;
    svg.appendChild(bt);
  });

  const xl = createSvgEl("text", { x: pad.left + plotW / 2, y: height - 6, "text-anchor": "middle", fill: "#4A5B53", "font-size": 11.5, "font-weight": 600 });
  xl.textContent = "Total Score Interval (0–100)";
  svg.appendChild(xl);
}

/* 4. Interactive K-Means Cluster Scatter Plot */
function renderClusterScatter(svg, tooltipEl, legendEl, model, { projection = "study_score", colorMode = "cluster", livePrediction = null }) {
  clearSvg(svg);
  const points = model.scatter_sample || [];
  const profiles = model.cluster_profiles || [];
  if (!points.length) return;

  const width = 920, height = 440;
  const pad = { top: 24, right: 30, bottom: 48, left: 58 };

  const cfg = {
    study_score: {
      getX: (p) => p.weekly_self_study_hours,
      getY: (p) => p.total_score,
      getCentX: (c) => c.centroid_original.weekly_self_study_hours,
      getCentY: (c) => c.centroid_original.total_score,
      getPredX: (pr) => pr.input_features.weekly_self_study_hours,
      getPredY: (pr) => pr.input_features.total_score,
      xLabel: "Weekly Self-Study Hours",
      yLabel: "Total Score (0–100)",
    },
    pca: {
      getX: (p) => p.pca_x,
      getY: (p) => p.pca_y,
      getCentX: (c) => c.centroid_pca[0],
      getCentY: (c) => c.centroid_pca[1],
      getPredX: (pr) => pr.pca_coordinates[0],
      getPredY: (pr) => pr.pca_coordinates[1],
      xLabel: `Principal Component 1 (${(model.pca_variance_ratio[0] * 100).toFixed(1)}% var)`,
      yLabel: `Principal Component 2 (${(model.pca_variance_ratio[1] * 100).toFixed(1)}% var)`,
    },
    attendance_score: {
      getX: (p) => p.attendance_percentage,
      getY: (p) => p.total_score,
      getCentX: (c) => c.centroid_original.attendance_percentage,
      getCentY: (c) => c.centroid_original.total_score,
      getPredX: (pr) => pr.input_features.attendance_percentage,
      getPredY: (pr) => pr.input_features.total_score,
      xLabel: "Attendance Percentage (%)",
      yLabel: "Total Score (0–100)",
    },
    participation_score: {
      getX: (p) => p.class_participation,
      getY: (p) => p.total_score,
      getCentX: (c) => c.centroid_original.class_participation,
      getCentY: (c) => c.centroid_original.total_score,
      getPredX: (pr) => pr.input_features.class_participation,
      getPredY: (pr) => pr.input_features.total_score,
      xLabel: "Class Participation (0–10)",
      yLabel: "Total Score (0–100)",
    },
  }[projection];

  const allX = points.map(cfg.getX);
  const allY = points.map(cfg.getY);
  if (livePrediction) {
    allX.push(cfg.getPredX(livePrediction));
    allY.push(cfg.getPredY(livePrediction));
  }
  const xSpan = Math.max(...allX) - Math.min(...allX) || 1;
  const ySpan = Math.max(...allY) - Math.min(...allY) || 1;

  const { sx, sy } = drawGridAndAxes(svg, {
    width,
    height,
    pad,
    xMin: Math.min(...allX) - xSpan * 0.06,
    xMax: Math.max(...allX) + xSpan * 0.06,
    yMin: Math.min(...allY) - ySpan * 0.08,
    yMax: Math.max(...allY) + ySpan * 0.08,
    xLabel: cfg.xLabel,
    yLabel: cfg.yLabel,
    xTicks: 6,
    yTicks: 5,
  });

  legendEl.innerHTML = "";
  if (colorMode === "cluster") {
    profiles.forEach((p) => {
      const col = CLUSTER_COLORS[p.cluster_id % CLUSTER_COLORS.length];
      legendEl.innerHTML += `<span class="legend-item"><span class="legend-swatch" style="background:${col}"></span>C${p.cluster_id}: ${p.tier_name} (${p.student_count.toLocaleString()})</span>`;
    });
  } else {
    Object.entries(GRADE_COLORS).forEach(([g, col]) => {
      legendEl.innerHTML += `<span class="legend-item"><span class="legend-swatch" style="background:${col}"></span>Grade ${g}</span>`;
    });
  }
  legendEl.innerHTML += `<span class="legend-item">★ Full-Dataset Centroid</span>`;

  const ptsG = createSvgEl("g");
  points.forEach((p) => {
    const cx = sx(cfg.getX(p));
    const cy = sy(cfg.getY(p));
    const color =
      colorMode === "grade"
        ? GRADE_COLORS[p.grade] || "#555"
        : CLUSTER_COLORS[p.cluster_id % CLUSTER_COLORS.length];

    const dot = createSvgEl("circle", {
      cx,
      cy,
      r: 3.1,
      fill: color,
      "fill-opacity": 0.62,
      style: "cursor:pointer;",
    });

    dot.addEventListener("mouseenter", (evt) => {
      dot.setAttribute("r", "6.5");
      dot.setAttribute("stroke", "#15241E");
      dot.setAttribute("stroke-width", "1.5");
      dot.setAttribute("fill-opacity", "1");
      tooltipEl.innerHTML = `
        <strong>Student #${p.student_id.toLocaleString()}</strong>
        Cluster: <b>C${p.cluster_id} · ${p.tier_name}</b><br/>
        Actual Grade: <b>${p.grade}</b> · Score: <b>${p.total_score}</b><br/>
        Study: ${p.weekly_self_study_hours}h/wk · Attend: ${p.attendance_percentage}%<br/>
        Participation: ${p.class_participation} · Dist: ${p.distance_to_centroid}
      `;
      tooltipEl.classList.remove("hidden");
      positionTooltip(evt, svg, tooltipEl);
    });
    dot.addEventListener("mousemove", (evt) => positionTooltip(evt, svg, tooltipEl));
    dot.addEventListener("mouseleave", () => {
      dot.setAttribute("r", "3.1");
      dot.removeAttribute("stroke");
      dot.setAttribute("fill-opacity", "0.62");
      tooltipEl.classList.add("hidden");
    });

    ptsG.appendChild(dot);
  });
  svg.appendChild(ptsG);

  // Full 1M-Dataset Centroids
  const centG = createSvgEl("g");
  profiles.forEach((prof) => {
    const cx = sx(cfg.getCentX(prof));
    const cy = sy(cfg.getCentY(prof));
    const color = CLUSTER_COLORS[prof.cluster_id % CLUSTER_COLORS.length];

    centG.appendChild(createSvgEl("circle", { cx, cy, r: 17, fill: "#FFFFFF", "fill-opacity": 0.78, stroke: color, "stroke-dasharray": "3 2", "stroke-width": 1.6 }));
    centG.appendChild(createSvgEl("path", { d: starPath(cx, cy, 11, 4.8), fill: color, stroke: "#15241E", "stroke-width": 1.5 }));
    const lbl = createSvgEl("text", { x: cx + 15, y: cy - 11, fill: "#15241E", "font-size": 11.5, "font-weight": 700 });
    lbl.textContent = `C${prof.cluster_id}`;
    centG.appendChild(lbl);
  });
  svg.appendChild(centG);

  // Live Predicted Student Star
  if (livePrediction) {
    const px = sx(cfg.getPredX(livePrediction));
    const py = sy(cfg.getPredY(livePrediction));
    const predG = createSvgEl("g");
    const targetProf = profiles[livePrediction.predicted_cluster];
    if (targetProf) {
      predG.appendChild(createSvgEl("line", { x1: px, y1: py, x2: sx(cfg.getCentX(targetProf)), y2: sy(cfg.getCentY(targetProf)), stroke: "#15241E", "stroke-dasharray": "5 3", "stroke-width": 2 }));
    }
    predG.appendChild(createSvgEl("circle", { cx: px, cy: py, r: 17, fill: "#F59E0B", "fill-opacity": 0.28, stroke: "#B45309", "stroke-width": 1.8 }));
    predG.appendChild(createSvgEl("path", { d: starPath(px, py, 11, 5), fill: "#F59E0B", stroke: "#15241E", "stroke-width": 1.6 }));
    const tag = createSvgEl("text", { x: px, y: py - 21, "text-anchor": "middle", fill: "#92400E", "font-size": 11.5, "font-weight": 700 });
    tag.textContent = `★ Student → C${livePrediction.predicted_cluster}`;
    predG.appendChild(tag);
    svg.appendChild(predG);
  }
}

function positionTooltip(evt, svg, tooltipEl) {
  const rect = svg.parentElement.getBoundingClientRect();
  const x = evt.clientX - rect.left + 14;
  const y = evt.clientY - rect.top - 12;
  tooltipEl.style.left = `${Math.max(8, Math.min(x, rect.width - 215))}px`;
  tooltipEl.style.top = `${Math.max(8, y)}px`;
}

/* 5. Elbow Chart */
function renderElbowChart(svg, kMetrics, activeK) {
  clearSvg(svg);
  if (!kMetrics.length) return;
  const width = 540, height = 265;
  const pad = { top: 22, right: 24, bottom: 42, left: 60 };
  const ks = kMetrics.map((d) => d.k);
  const maxInertia = Math.max(...kMetrics.map((d) => d.inertia)) * 1.1;

  const { sx, sy } = drawGridAndAxes(svg, {
    width,
    height,
    pad,
    xMin: Math.min(...ks),
    xMax: Math.max(...ks),
    yMin: 0,
    yMax: maxInertia,
    xLabel: "Clusters (K)",
    yLabel: "WCSS Inertia (50k sample)",
    xTicks: ks.length - 1,
    yTicks: 4,
    formatY: formatCompact,
  });

  const pts = kMetrics.map((d) => [sx(d.k), sy(d.inertia)]);
  svg.appendChild(createSvgEl("path", { d: `M${pts[0][0]},${height - pad.bottom} ` + pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") + ` L${pts[pts.length - 1][0]},${height - pad.bottom} Z`, fill: "#1A6B52", "fill-opacity": 0.08 }));
  svg.appendChild(createSvgEl("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "), fill: "none", stroke: "#1A6B52", "stroke-width": 2.5 }));

  kMetrics.forEach((d) => {
    const isActive = d.k === activeK;
    const cx = sx(d.k), cy = sy(d.inertia);
    svg.appendChild(createSvgEl("circle", { cx, cy, r: isActive ? 7 : 4.5, fill: isActive ? "#C96A2B" : "#1A6B52", stroke: "#FFFFFF", "stroke-width": 2 }));
    if (isActive || d.k === 1 || d.k === 3) {
      const t = createSvgEl("text", { x: cx, y: cy - 10, "text-anchor": "middle", fill: isActive ? "#C96A2B" : "#4A5B53", "font-size": 10, "font-weight": 600, "font-family": "JetBrains Mono, monospace" });
      t.textContent = formatCompact(d.inertia);
      svg.appendChild(t);
    }
  });
}

/* 6. Silhouette Bar Chart */
function renderSilhouetteChart(svg, kMetrics, activeK) {
  clearSvg(svg);
  const valid = kMetrics.filter((d) => d.silhouette_score !== null);
  if (!valid.length) return;
  const width = 540, height = 265;
  const pad = { top: 22, right: 20, bottom: 42, left: 50 };
  const yMax = Math.min(1.0, Math.max(...valid.map((d) => d.silhouette_score)) * 1.22);
  const sy = linearScale(0, yMax, height - pad.bottom, pad.top);

  for (let i = 0; i <= 4; i++) {
    const val = (yMax * i) / 4;
    const y = sy(val);
    svg.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
    t.textContent = val.toFixed(2);
    svg.appendChild(t);
  }

  const plotW = width - pad.left - pad.right;
  const slotW = plotW / valid.length;
  const barW = Math.min(42, slotW * 0.6);

  valid.forEach((d, idx) => {
    const x = pad.left + idx * slotW + (slotW - barW) / 2;
    const y = sy(d.silhouette_score);
    const h = height - pad.bottom - y;
    const isActive = d.k === activeK;

    svg.appendChild(createSvgEl("rect", { x, y, width: barW, height: Math.max(h, 2), rx: 5, fill: isActive ? "#5B4BB7" : "#9BB7AD" }));

    const vt = createSvgEl("text", { x: x + barW / 2, y: y - 6, "text-anchor": "middle", fill: isActive ? "#5B4BB7" : "#4A5B53", "font-size": 10.5, "font-weight": isActive ? 700 : 500, "font-family": "JetBrains Mono, monospace" });
    vt.textContent = d.silhouette_score.toFixed(3);
    svg.appendChild(vt);

    const kt = createSvgEl("text", { x: x + barW / 2, y: height - pad.bottom + 18, "text-anchor": "middle", fill: isActive ? "#15241E" : "#6C7C74", "font-size": 11, "font-weight": isActive ? 700 : 500, "font-family": "JetBrains Mono, monospace" });
    kt.textContent = `K=${d.k}`;
    svg.appendChild(kt);
  });

  const xl = createSvgEl("text", { x: pad.left + plotW / 2, y: height - 6, "text-anchor": "middle", fill: "#4A5B53", "font-size": 11.5, "font-weight": 600 });
  xl.textContent = "Candidate Clusters (K)";
  svg.appendChild(xl);
}

window.StudentCharts = {
  CLUSTER_COLORS,
  GRADE_COLORS,
  renderGradeBarChart,
  renderStudyCurveChart,
  renderScoreHistogram,
  renderClusterScatter,
  renderElbowChart,
  renderSilhouetteChart,
};

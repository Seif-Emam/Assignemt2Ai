/**
 * charts.js — Pure SVG Visualization Library for Iris K-Means Clustering (D3)
 */

const CLUSTER_COLORS = [
  "#1A6B52", // Cluster 0
  "#C96A2B", // Cluster 1
  "#5B4BB7", // Cluster 2
  "#2574A9", // Cluster 3
  "#A83C63", // Cluster 4
  "#7D8F29", // Cluster 5
  "#8B5A2B", // Cluster 6
  "#3F5B6B", // Cluster 7
];

const SPECIES_COLORS = {
  "Iris-setosa": "#1A6B52",
  "Iris-versicolor": "#C96A2B",
  "Iris-virginica": "#5B4BB7",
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
    const x = cx + Math.cos(angle) * r;
    const y = cy + Math.sin(angle) * r;
    d += (i === 0 ? "M" : "L") + x.toFixed(2) + "," + y.toFixed(2);
  }
  return d + "Z";
}

function drawGridAndAxes(svg, { width, height, pad, xMin, xMax, yMin, yMax, xLabel, yLabel, xTicks = 5, yTicks = 5 }) {
  const sx = linearScale(xMin, xMax, pad.left, width - pad.right);
  const sy = linearScale(yMin, yMax, height - pad.bottom, pad.top);
  const g = createSvgEl("g");

  for (let i = 0; i <= yTicks; i++) {
    const val = yMin + ((yMax - yMin) * i) / yTicks;
    const y = sy(val);
    g.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 11, "font-family": "JetBrains Mono, monospace" });
    t.textContent = Number.isInteger(val) ? String(val) : val.toFixed(1);
    g.appendChild(t);
  }

  for (let i = 0; i <= xTicks; i++) {
    const val = xMin + ((xMax - xMin) * i) / xTicks;
    const x = sx(val);
    g.appendChild(createSvgEl("line", { x1: x, x2: x, y1: pad.top, y2: height - pad.bottom, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x, y: height - pad.bottom + 18, "text-anchor": "middle", fill: "#6C7C74", "font-size": 11, "font-family": "JetBrains Mono, monospace" });
    t.textContent = Number.isInteger(val) ? String(val) : val.toFixed(1);
    g.appendChild(t);
  }

  g.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: height - pad.bottom, y2: height - pad.bottom, stroke: "#C8C2B4", "stroke-width": 1.3 }));
  g.appendChild(createSvgEl("line", { x1: pad.left, x2: pad.left, y1: pad.top, y2: height - pad.bottom, stroke: "#C8C2B4", "stroke-width": 1.3 }));

  if (xLabel) {
    const xl = createSvgEl("text", { x: pad.left + (width - pad.left - pad.right) / 2, y: height - 8, "text-anchor": "middle", fill: "#4A5B53", "font-size": 12, "font-weight": 600 });
    xl.textContent = xLabel;
    g.appendChild(xl);
  }
  if (yLabel) {
    const cy = pad.top + (height - pad.top - pad.bottom) / 2;
    const yl = createSvgEl("text", { x: 15, y: cy, "text-anchor": "middle", fill: "#4A5B53", "font-size": 12, "font-weight": 600, transform: `rotate(-90 15 ${cy})` });
    yl.textContent = yLabel;
    g.appendChild(yl);
  }

  svg.appendChild(g);
  return { sx, sy };
}

function renderClusterScatter(svg, tooltipEl, legendEl, model, { projection = "pca", colorMode = "cluster", livePrediction = null }) {
  clearSvg(svg);
  const points = model.points || [];
  const profiles = model.cluster_profiles || [];
  if (!points.length) return;

  const width = 920;
  const height = 440;
  const pad = { top: 24, right: 30, bottom: 48, left: 58 };

  const cfg = {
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
    petal: {
      getX: (p) => p.petal_length,
      getY: (p) => p.petal_width,
      getCentX: (c) => c.centroid_original.petal_length,
      getCentY: (c) => c.centroid_original.petal_width,
      getPredX: (pr) => pr.input_features.petal_length,
      getPredY: (pr) => pr.input_features.petal_width,
      xLabel: "Petal Length (cm)",
      yLabel: "Petal Width (cm)",
    },
    sepal: {
      getX: (p) => p.sepal_length,
      getY: (p) => p.sepal_width,
      getCentX: (c) => c.centroid_original.sepal_length,
      getCentY: (c) => c.centroid_original.sepal_width,
      getPredX: (pr) => pr.input_features.sepal_length,
      getPredY: (pr) => pr.input_features.sepal_width,
      xLabel: "Sepal Length (cm)",
      yLabel: "Sepal Width (cm)",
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
    xMin: Math.min(...allX) - xSpan * 0.08,
    xMax: Math.max(...allX) + xSpan * 0.08,
    yMin: Math.min(...allY) - ySpan * 0.1,
    yMax: Math.max(...allY) + ySpan * 0.1,
    xLabel: cfg.xLabel,
    yLabel: cfg.yLabel,
    xTicks: 6,
    yTicks: 5,
  });

  legendEl.innerHTML = "";
  if (colorMode === "cluster") {
    profiles.forEach((p) => {
      const col = CLUSTER_COLORS[p.cluster_id % CLUSTER_COLORS.length];
      legendEl.innerHTML += `<span class="legend-item"><span class="legend-swatch" style="background:${col}"></span>${p.label} (${p.sample_count})</span>`;
    });
  } else {
    Object.entries(SPECIES_COLORS).forEach(([sp, col]) => {
      legendEl.innerHTML += `<span class="legend-item"><span class="legend-swatch" style="background:${col}"></span>${sp}</span>`;
    });
  }
  legendEl.innerHTML += `<span class="legend-item">★ Centroid</span>`;

  // Spider lines connecting each point to its centroid in cluster mode
  if (colorMode === "cluster") {
    const linesG = createSvgEl("g", { opacity: 0.18 });
    points.forEach((p) => {
      const prof = profiles[p.cluster_id];
      if (!prof) return;
      linesG.appendChild(
        createSvgEl("line", {
          x1: sx(cfg.getX(p)),
          y1: sy(cfg.getY(p)),
          x2: sx(cfg.getCentX(prof)),
          y2: sy(cfg.getCentY(prof)),
          stroke: CLUSTER_COLORS[p.cluster_id % CLUSTER_COLORS.length],
          "stroke-width": 1,
        })
      );
    });
    svg.appendChild(linesG);
  }

  // Points
  const ptsG = createSvgEl("g");
  points.forEach((p) => {
    const cx = sx(cfg.getX(p));
    const cy = sy(cfg.getY(p));
    const color =
      colorMode === "species"
        ? SPECIES_COLORS[p.true_species] || "#555"
        : CLUSTER_COLORS[p.cluster_id % CLUSTER_COLORS.length];

    const dot = createSvgEl("circle", {
      cx,
      cy,
      r: 5.5,
      fill: color,
      "fill-opacity": 0.84,
      stroke: "#FFFFFF",
      "stroke-width": 1.3,
      style: "cursor:pointer;",
    });

    dot.addEventListener("mouseenter", (evt) => {
      dot.setAttribute("r", "8");
      dot.setAttribute("stroke", "#15241E");
      tooltipEl.innerHTML = `
        <strong>Iris Object #${p.record_id}</strong>
        Assigned: <b>Cluster ${p.cluster_id}</b><br/>
        Sepal: ${p.sepal_length} × ${p.sepal_width} cm<br/>
        Petal: ${p.petal_length} × ${p.petal_width} cm<br/>
        Centroid Dist: ${p.distance_to_centroid}<br/>
        Species: ${p.true_species}
      `;
      tooltipEl.classList.remove("hidden");
      positionTooltip(evt, svg, tooltipEl);
    });
    dot.addEventListener("mousemove", (evt) => positionTooltip(evt, svg, tooltipEl));
    dot.addEventListener("mouseleave", () => {
      dot.setAttribute("r", "5.5");
      dot.setAttribute("stroke", "#FFFFFF");
      tooltipEl.classList.add("hidden");
    });

    ptsG.appendChild(dot);
  });
  svg.appendChild(ptsG);

  // Centroids
  const centG = createSvgEl("g");
  profiles.forEach((prof) => {
    const cx = sx(cfg.getCentX(prof));
    const cy = sy(cfg.getCentY(prof));
    const color = CLUSTER_COLORS[prof.cluster_id % CLUSTER_COLORS.length];

    centG.appendChild(
      createSvgEl("circle", {
        cx,
        cy,
        r: 16,
        fill: color,
        "fill-opacity": 0.14,
        stroke: color,
        "stroke-dasharray": "3 2",
        "stroke-width": 1.2,
      })
    );
    centG.appendChild(
      createSvgEl("path", {
        d: starPath(cx, cy, 10.5, 4.6),
        fill: color,
        stroke: "#15241E",
        "stroke-width": 1.4,
      })
    );
    const lbl = createSvgEl("text", { x: cx + 14, y: cy - 10, fill: "#15241E", "font-size": 11, "font-weight": 700 });
    lbl.textContent = `C${prof.cluster_id}`;
    centG.appendChild(lbl);
  });
  svg.appendChild(centG);

  // Live Predicted Flower Star
  if (livePrediction) {
    const px = sx(cfg.getPredX(livePrediction));
    const py = sy(cfg.getPredY(livePrediction));
    const predG = createSvgEl("g");

    const targetProf = profiles[livePrediction.predicted_cluster];
    if (targetProf) {
      predG.appendChild(
        createSvgEl("line", {
          x1: px,
          y1: py,
          x2: sx(cfg.getCentX(targetProf)),
          y2: sy(cfg.getCentY(targetProf)),
          stroke: "#15241E",
          "stroke-dasharray": "5 3",
          "stroke-width": 2,
        })
      );
    }

    predG.appendChild(createSvgEl("circle", { cx: px, cy: py, r: 17, fill: "#F59E0B", "fill-opacity": 0.25, stroke: "#B45309", "stroke-width": 1.8 }));
    predG.appendChild(createSvgEl("path", { d: starPath(px, py, 11, 5), fill: "#F59E0B", stroke: "#15241E", "stroke-width": 1.6 }));
    const tag = createSvgEl("text", { x: px, y: py - 21, "text-anchor": "middle", fill: "#92400E", "font-size": 11.5, "font-weight": 700 });
    tag.textContent = `★ Input → C${livePrediction.predicted_cluster}`;
    predG.appendChild(tag);
    svg.appendChild(predG);
  }
}

function positionTooltip(evt, svg, tooltipEl) {
  const rect = svg.parentElement.getBoundingClientRect();
  const x = evt.clientX - rect.left + 14;
  const y = evt.clientY - rect.top - 12;
  tooltipEl.style.left = `${Math.max(8, Math.min(x, rect.width - 210))}px`;
  tooltipEl.style.top = `${Math.max(8, y)}px`;
}

function renderElbowChart(svg, kMetrics, activeK) {
  clearSvg(svg);
  if (!kMetrics.length) return;

  const width = 540;
  const height = 265;
  const pad = { top: 22, right: 24, bottom: 42, left: 56 };
  const ks = kMetrics.map((d) => d.k);
  const maxInertia = Math.max(...kMetrics.map((d) => d.inertia)) * 1.08;

  const { sx, sy } = drawGridAndAxes(svg, {
    width,
    height,
    pad,
    xMin: Math.min(...ks),
    xMax: Math.max(...ks),
    yMin: 0,
    yMax: maxInertia,
    xLabel: "Clusters (K)",
    yLabel: "WCSS Inertia",
    xTicks: ks.length - 1,
    yTicks: 4,
  });

  const pts = kMetrics.map((d) => [sx(d.k), sy(d.inertia)]);
  const areaD = `M${pts[0][0]},${height - pad.bottom} ` + pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") + ` L${pts[pts.length - 1][0]},${height - pad.bottom} Z`;
  svg.appendChild(createSvgEl("path", { d: areaD, fill: "#1A6B52", "fill-opacity": 0.08 }));
  svg.appendChild(createSvgEl("path", { d: pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "), fill: "none", stroke: "#1A6B52", "stroke-width": 2.5 }));

  kMetrics.forEach((d) => {
    const isActive = d.k === activeK;
    const cx = sx(d.k);
    const cy = sy(d.inertia);
    svg.appendChild(createSvgEl("circle", { cx, cy, r: isActive ? 7 : 4.5, fill: isActive ? "#C96A2B" : "#1A6B52", stroke: "#FFFFFF", "stroke-width": 2 }));
    if (isActive || d.k === 1 || d.k === 3) {
      const t = createSvgEl("text", { x: cx, y: cy - 10, "text-anchor": "middle", fill: isActive ? "#C96A2B" : "#4A5B53", "font-size": 10.5, "font-weight": 600, "font-family": "JetBrains Mono, monospace" });
      t.textContent = Math.round(d.inertia);
      svg.appendChild(t);
    }
  });
}

function renderSilhouetteChart(svg, kMetrics, activeK) {
  clearSvg(svg);
  const valid = kMetrics.filter((d) => d.silhouette_score !== null);
  if (!valid.length) return;

  const width = 540;
  const height = 265;
  const pad = { top: 22, right: 20, bottom: 42, left: 50 };
  const yMax = Math.min(1.0, Math.max(...valid.map((d) => d.silhouette_score)) * 1.2);
  const sy = linearScale(0, yMax, height - pad.bottom, pad.top);

  for (let i = 0; i <= 4; i++) {
    const val = (yMax * i) / 4;
    const y = sy(val);
    svg.appendChild(createSvgEl("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#E6E3DA", "stroke-width": 1 }));
    const t = createSvgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#6C7C74", "font-size": 11, "font-family": "JetBrains Mono, monospace" });
    t.textContent = val.toFixed(2);
    svg.appendChild(t);
  }

  const plotW = width - pad.left - pad.right;
  const slotW = plotW / valid.length;
  const barW = Math.min(40, slotW * 0.6);

  valid.forEach((d, idx) => {
    const x = pad.left + idx * slotW + (slotW - barW) / 2;
    const y = sy(d.silhouette_score);
    const h = height - pad.bottom - y;
    const isActive = d.k === activeK;

    svg.appendChild(createSvgEl("rect", { x, y, width: barW, height: Math.max(h, 2), rx: 5, fill: isActive ? "#5B4BB7" : "#9BB7AD" }));

    const vTxt = createSvgEl("text", { x: x + barW / 2, y: y - 6, "text-anchor": "middle", fill: isActive ? "#5B4BB7" : "#4A5B53", "font-size": 10.5, "font-weight": isActive ? 700 : 500, "font-family": "JetBrains Mono, monospace" });
    vTxt.textContent = d.silhouette_score.toFixed(2);
    svg.appendChild(vTxt);

    const kTxt = createSvgEl("text", { x: x + barW / 2, y: height - pad.bottom + 18, "text-anchor": "middle", fill: isActive ? "#15241E" : "#6C7C74", "font-size": 11, "font-weight": isActive ? 700 : 500, "font-family": "JetBrains Mono, monospace" });
    kTxt.textContent = `K=${d.k}`;
    svg.appendChild(kTxt);
  });

  const xl = createSvgEl("text", { x: pad.left + plotW / 2, y: height - 6, "text-anchor": "middle", fill: "#4A5B53", "font-size": 12, "font-weight": 600 });
  xl.textContent = "Candidate Clusters (K)";
  svg.appendChild(xl);
}

window.IrisCharts = {
  CLUSTER_COLORS,
  SPECIES_COLORS,
  renderClusterScatter,
  renderElbowChart,
  renderSilhouetteChart,
};

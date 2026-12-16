const pageNames = {
  overview: "Overview",
  classification: "Classification",
  clustering: "Clustering",
  regression: "Regression",
  datasets: "Dataset Explorer",
};

const API_BASE = ""; // Sama origin dengan FastAPI; ubah ke "http://127.0.0.1:8000" jika dibuka terpisah
const charts = {};
let appMetrics = null;
let appDatasets = null;
let activeDatasetId = "dry_bean";
let latestClusterPoint = null;

// Konfigurasi warna AgroControl untuk Chart.js
const PALETTE = {
  sage: "#6F8368",
  softSage: "#C2D1C6",
  mustard: "#F1DE2A",
  mustardDark: "#CDAC2F",
  olive: "#484728",
  darkBrown: "#4F320A",
  highRisk: "#d67b69",
  grid: "rgba(194,209,198,0.12)",
  tick: "#b5b8a9",
};

// Definisi field input untuk ketiga form
const CLS_FIELDS = [
  { key: "Area", label: "Area", step: "1", sample: 28395 },
  { key: "Perimeter", label: "Perimeter", step: "0.001", sample: 610.291 },
  { key: "MajorAxisLength", label: "MajorAxisLength", step: "0.0001", sample: 208.1781 },
  { key: "MinorAxisLength", label: "MinorAxisLength", step: "0.0001", sample: 173.8887 },
  { key: "AspectRation", label: "AspectRation", step: "0.0001", sample: 1.1972 },
  { key: "Eccentricity", label: "Eccentricity", step: "0.0001", sample: 0.5498 },
  { key: "ConvexArea", label: "ConvexArea", step: "1", sample: 28715 },
  { key: "EquivDiameter", label: "EquivDiameter", step: "0.0001", sample: 190.1411 },
  { key: "Extent", label: "Extent", step: "0.0001", sample: 0.7639 },
  { key: "Solidity", label: "Solidity", step: "0.0001", sample: 0.9889 },
  { key: "roundness", label: "roundness", step: "0.0001", sample: 0.9580 },
  { key: "Compactness", label: "Compactness", step: "0.0001", sample: 0.9134 },
  { key: "ShapeFactor1", label: "ShapeFactor1", step: "0.000001", sample: 0.007332 },
  { key: "ShapeFactor2", label: "ShapeFactor2", step: "0.000001", sample: 0.003147 },
  { key: "ShapeFactor3", label: "ShapeFactor3", step: "0.0001", sample: 0.8342 },
  { key: "ShapeFactor4", label: "ShapeFactor4", step: "0.0001", sample: 0.9987 },
];

const CLU_FIELDS = [
  { key: "CO(GT)", label: "CO(GT) mg/m³", step: "0.1", low: 1.1, high: 4.8 },
  { key: "PT08.S1(CO)", label: "PT08.S1(CO)", step: "1", low: 940, high: 1480 },
  { key: "C6H6(GT)", label: "C6H6(GT) µg/m³", step: "0.1", low: 4.5, high: 22.4 },
  { key: "PT08.S2(NMHC)", label: "PT08.S2(NMHC)", step: "1", low: 720, high: 1350 },
  { key: "NOx(GT)", label: "NOx(GT) ppb", step: "1", low: 140, high: 560 },
  { key: "PT08.S3(NOx)", label: "PT08.S3(NOx)", step: "1", low: 1020, high: 520 },
  { key: "NO2(GT)", label: "NO2(GT) µg/m³", step: "1", low: 92, high: 175 },
  { key: "PT08.S4(NO2)", label: "PT08.S4(NO2)", step: "1", low: 1120, high: 1820 },
  { key: "PT08.S5(O3)", label: "PT08.S5(O3)", step: "1", low: 760, high: 1650 },
  { key: "T", label: "Temperature (°C)", step: "0.1", low: 12.4, high: 16.8 },
  { key: "RH", label: "Relative Humidity (%)", step: "0.1", low: 52.0, high: 54.0 },
  { key: "AH", label: "Absolute Humidity", step: "0.01", low: 0.75, high: 1.02 },
];

const REG_FIELDS = [
  { key: "Net_Profit_Margin (%)", label: "Net Profit Margin (%)", step: "0.01", sample: 18.5 },
  { key: "Burn_Rate_Ratio", label: "Burn Rate Ratio", step: "0.001", sample: 0.84 },
  { key: "Transaction_Count", label: "Transaction Count", step: "1", sample: 165 },
  { key: "Avg_Historical_Rating", label: "Avg Historical Rating (0–5)", step: "0.01", sample: 4.65 },
  { key: "Review_Volatility", label: "Review Volatility", step: "0.01", sample: 0.32 },
  { key: "Business_Tenure_Months", label: "Business Tenure (Bulan)", step: "1", sample: 36 },
  { key: "Repeat_Order_Rate (%)", label: "Repeat Order Rate (%)", step: "0.1", sample: 42.5 },
  { key: "Digital_Adoption_Score", label: "Digital Adoption Score", step: "0.1", sample: 78.0 },
  {
    key: "Peak_Hour_Latency",
    label: "Peak Hour Latency",
    type: "select",
    options: ["Low", "Med", "High"],
    sample: "Low",
  },
  { key: "Location_Competitiveness", label: "Location Competitiveness", step: "1", sample: 7 },
  { key: "Sentiment_Score", label: "Sentiment Score (-1 s/d 1)", step: "0.01", sample: 0.62 },
];

// Navigasi halaman
function showPage(page) {
  if (!pageNames[page]) page = "overview";
  document.querySelectorAll(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${page}`));
  document.querySelectorAll(".nav-item").forEach((el) => el.classList.toggle("active", el.dataset.page === page));
  document.getElementById("breadcrumb").textContent = pageNames[page];
  document.title = `${pageNames[page]} — AgroControl ML Dashboard`;
  document.getElementById("sidebar").classList.remove("open");
  if (location.hash !== `#${page}`) history.replaceState(null, "", `#${page}`);

  if (page === "overview") renderOverviewChart();
  if (page === "classification") renderClsExpChart();
  if (page === "clustering") {
    renderElbowChart();
    renderClusterDistChart();
    renderClusterPcaChart();
  }
  if (page === "regression") renderRegressionChart();
  if (page === "datasets") renderDatasetExplorer(activeDatasetId);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll("[data-page]").forEach((btn) => {
  btn.addEventListener("click", () => showPage(btn.dataset.page));
});
window.addEventListener("hashchange", () => showPage(location.hash.slice(1) || "overview"));
document.getElementById("mobileMenu").addEventListener("click", () => {
  document.getElementById("sidebar").classList.toggle("open");
});

document.getElementById("todayDate").textContent = new Intl.DateTimeFormat("id-ID", {
  day: "numeric",
  month: "long",
  year: "numeric",
}).format(new Date());

// Helper membuat input form dinamis
function buildFormFields(containerId, fields, defaultAttr = "sample") {
  const container = document.getElementById(containerId);
  container.innerHTML = fields
    .map((f) => {
      if (f.type === "select") {
        const opts = f.options
          .map((o) => `<option value="${o}" ${o === f[defaultAttr] ? "selected" : ""}>${o}</option>`)
          .join("");
        return `<div class="field-group"><label>${f.label}</label><select name="${f.key}" required>${opts}</select></div>`;
      }
      return `<div class="field-group"><label>${f.label}</label><input type="number" step="${f.step || "any"}" name="${f.key}" value="${f[defaultAttr] ?? ""}" required></div>`;
    })
    .join("");
}

function fillForm(containerId, fields, attr) {
  const container = document.getElementById(containerId);
  fields.forEach((f) => {
    const el = container.querySelector(`[name="${CSS.escape(f.key)}"]`);
    if (el) el.value = attr ? f[attr] : "";
  });
}

function readFormPayload(formEl) {
  const data = {};
  new FormData(formEl).forEach((val, key) => {
    data[key] = isNaN(Number(val)) || val.trim() === "" ? val : Number(val);
  });
  return data;
}

function destroyChart(id) {
  if (charts[id]) {
    charts[id].destroy();
    delete charts[id];
  }
}

// Memuat health, metrics, dan datasets dari FastAPI
async function loadBackendData() {
  const statusEl = document.getElementById("apiStatusText");
  const ovWord = document.getElementById("ovBackendWord");
  const ovDetail = document.getElementById("ovBackendDetail");

  try {
    const healthRes = await fetch(`${API_BASE}/api/health`);
    if (!healthRes.ok) throw new Error("Backend tidak merespons");
    const health = await healthRes.json();
    const allModelsReady =
      health.models_loaded.classification &&
      health.models_loaded.clustering &&
      health.models_loaded.regression;

    statusEl.textContent = allModelsReady ? "API & Model Aktif" : "API Aktif (Model belum dilatih)";
    ovWord.textContent = allModelsReady ? "Ready" : "Pending";
    ovDetail.textContent = allModelsReady
      ? "3 model joblib siap inference"
      : "Jalankan python train_models.py";

    const [metricsRes, dsRes] = await Promise.all([
      fetch(`${API_BASE}/api/metrics`),
      fetch(`${API_BASE}/api/datasets`),
    ]);

    if (metricsRes.ok) {
      appMetrics = await metricsRes.json();
      hydrateMetricsUI();
    }
    if (dsRes.ok) {
      appDatasets = await dsRes.json();
      renderDatasetExplorer(activeDatasetId);
    }
  } catch (err) {
    statusEl.textContent = "API Offline";
    ovWord.textContent = "Offline";
    ovDetail.textContent = "Jalankan uvicorn backend.main:app";
  }
}

function hydrateMetricsUI() {
  if (!appMetrics) return;
  const cls = appMetrics.classification;
  const clu = appMetrics.clustering;
  const reg = appMetrics.regression;

  // Overview stats
  document.getElementById("ovClsAcc").textContent = `${(cls.accuracy * 100).toFixed(2)}%`;
  document.getElementById("ovClsF1").textContent = `${(cls.macro_avg["f1-score"] * 100).toFixed(2)}%`;
  document.getElementById("ovCluSil").textContent = clu.final_metrics.silhouette.toFixed(4);
  document.getElementById("ovCluCh").textContent = clu.final_metrics.calinski_harabasz.toLocaleString("en-US");
  const bestReg = reg.experiments.find((e) => e.is_best) || reg.experiments[0];
  document.getElementById("ovRegR2").textContent = bestReg.r2.toFixed(4);
  document.getElementById("ovRegMae").textContent = `${(bestReg.mae / 1e6).toFixed(2)}M`;

  // Classification tables
  document.getElementById("clsBestAcc").textContent = `${(cls.accuracy * 100).toFixed(2)}%`;
  document.getElementById("clsBestF1").textContent = `${(cls.macro_avg["f1-score"] * 100).toFixed(2)}%`;

  document.getElementById("clsExperimentsBody").innerHTML = cls.experiments
    .map(
      (e) => `<tr>
      <td><strong>${e.scenario}</strong> ${e.is_best ? '<span class="score-pill best">Terbaik</span>' : ""}</td>
      <td>${e.features_count}</td>
      <td>${(e.accuracy * 100).toFixed(2)}%</td>
      <td>${(e.precision_macro * 100).toFixed(2)}%</td>
      <td>${(e.recall_macro * 100).toFixed(2)}%</td>
      <td>${(e.f1_macro * 100).toFixed(2)}%</td>
    </tr>`
    )
    .join("");

  document.getElementById("clsReportBody").innerHTML = cls.classification_report
    .map(
      (r) => `<tr>
      <td><strong>${r.class}</strong></td>
      <td>${(r.precision * 100).toFixed(1)}%</td>
      <td>${(r.recall * 100).toFixed(1)}%</td>
      <td>${(r.f1_score * 100).toFixed(1)}%</td>
      <td>${r.support}</td>
    </tr>`
    )
    .join("");

  // Confusion Matrix table
  const labels = cls.confusion_matrix.labels;
  const mat = cls.confusion_matrix.matrix;
  const maxVal = Math.max(...mat.flat());
  let cmHtml = `<table class="cm-table"><thead><tr><th>Aktual \\ Prediksi</th>${labels
    .map((l) => `<th>${l}</th>`)
    .join("")}</tr></thead><tbody>`;
  mat.forEach((row, i) => {
    cmHtml += `<tr><th>${labels[i]}</th>`;
    row.forEach((val, j) => {
      const alpha = maxVal > 0 ? (0.12 + 0.65 * (val / maxVal)).toFixed(2) : 0.12;
      const bg = i === j ? `rgba(111,131,104,${alpha})` : val > 0 ? `rgba(241,222,42,${Math.min(0.45, alpha * 0.6)})` : "transparent";
      cmHtml += `<td class="cm-cell" style="background:${bg}">${val}</td>`;
    });
    cmHtml += "</tr>";
  });
  cmHtml += "</tbody></table>";
  document.getElementById("clsConfusionMatrixWrap").innerHTML = cmHtml;

  // Clustering quality & profile
  const fm = clu.final_metrics;
  document.getElementById("cluSilScore").textContent = fm.silhouette.toFixed(4);
  document.getElementById("cluQualityList").innerHTML = `
    <div><span>Silhouette Score</span><b>${fm.silhouette.toFixed(4)}</b><small>Semakin tinggi semakin baik.</small></div>
    <div><span>Davies-Bouldin Index</span><b>${fm.davies_bouldin.toFixed(4)}</b><small>Semakin rendah semakin baik.</small></div>
    <div><span>Calinski-Harabasz Index</span><b>${fm.calinski_harabasz.toLocaleString("en-US", { minimumFractionDigits: 2 })}</b><small>Semakin tinggi semakin baik.</small></div>
  `;

  document.getElementById("cluProfileBody").innerHTML = clu.cluster_profiles
    .map((p) => {
      const dotCls = p.category.includes("Rendah") ? "low" : p.category.includes("Sedang") ? "medium" : "high";
      return `<tr>
        <td><span class="cluster-label ${dotCls}"></span><strong>${p.category}</strong></td>
        <td>${p.count.toLocaleString("en-US")}</td>
        <td>${p.means["CO(GT)"]}</td>
        <td>${p.means["C6H6(GT)"]}</td>
        <td>${p.means["NOx(GT)"]}</td>
        <td>${p.means["NO2(GT)"]}</td>
        <td>${p.means["T"]} °C</td>
      </tr>`;
    })
    .join("");

  // Regression experiments table
  document.getElementById("regExperimentsBody").innerHTML = reg.experiments
    .map(
      (e) => `<tr>
      <td><strong>${e.scenario}</strong></td>
      <td>${e.features_count}</td>
      <td>${e.mae.toLocaleString("en-US", { minimumFractionDigits: 2 })}</td>
      <td>${e.rmse.toLocaleString("en-US", { minimumFractionDigits: 2 })}</td>
      <td><span class="score-pill ${e.is_best ? "best" : ""}">${e.r2.toFixed(4)}</span></td>
    </tr>`
    )
    .join("");

  // Render charts pada halaman aktif
  renderOverviewChart();
  renderClsExpChart();
  renderElbowChart();
  renderClusterDistChart();
  renderClusterPcaChart();
  renderRegressionChart();
}

function renderOverviewChart() {
  const canvas = document.getElementById("overviewCompareChart");
  if (!canvas || !window.Chart) return;
  destroyChart("overviewCompareChart");

  const clsAcc = appMetrics ? appMetrics.classification.accuracy * 100 : 89.66;
  const cluSil = appMetrics ? appMetrics.clustering.final_metrics.silhouette * 100 : 24.25;
  const regR2 = appMetrics ? (appMetrics.regression.experiments.find((e) => e.is_best)?.r2 || 0.3361) * 100 : 33.61;

  charts.overviewCompareChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: ["Classification (Accuracy)", "Clustering (Silhouette ×100)", "Regression (R² ×100)"],
      datasets: [{
        label: "Skor (%)",
        data: [clsAcc, cluSil, regR2],
        backgroundColor: [PALETTE.mustard, PALETTE.sage, PALETTE.softSage],
        borderRadius: 8,
        maxBarThickness: 48,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0, max: 100, ticks: { color: PALETTE.tick }, grid: { color: PALETTE.grid } },
        x: { ticks: { color: PALETTE.tick }, grid: { display: false } },
      },
    },
  });
}

function renderClsExpChart() {
  const canvas = document.getElementById("clsExpChart");
  if (!canvas || !window.Chart || !appMetrics) return;
  destroyChart("clsExpChart");
  const exps = appMetrics.classification.experiments;
  charts.clsExpChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: exps.map((e) => e.scenario),
      datasets: [
        { label: "Accuracy (%)", data: exps.map((e) => +(e.accuracy * 100).toFixed(2)), backgroundColor: PALETTE.mustard, borderRadius: 6 },
        { label: "Macro F1 (%)", data: exps.map((e) => +(e.f1_macro * 100).toFixed(2)), backgroundColor: PALETTE.sage, borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: PALETTE.softSage } } },
      scales: {
        y: { min: 80, max: 96, ticks: { color: PALETTE.tick }, grid: { color: PALETTE.grid } },
        x: { ticks: { color: PALETTE.tick }, grid: { display: false } },
      },
    },
  });
}

function renderElbowChart() {
  const canvas = document.getElementById("elbowChart");
  if (!canvas || !window.Chart) return;
  destroyChart("elbowChart");
  const evals = appMetrics ? appMetrics.clustering.k_evaluations : [
    { k: 2, inertia: 51792.07 }, { k: 3, inertia: 42242.17 }, { k: 4, inertia: 36009.85 },
    { k: 5, inertia: 32021.68 }, { k: 6, inertia: 29365.26 }, { k: 7, inertia: 26981.83 }, { k: 8, inertia: 24875.56 },
  ];
  charts.elbowChart = new Chart(canvas, {
    type: "line",
    data: {
      labels: evals.map((e) => String(e.k)),
      datasets: [{
        label: "Inertia (WCSS)",
        data: evals.map((e) => e.inertia),
        borderColor: PALETTE.mustard,
        backgroundColor: "rgba(241,222,42,0.14)",
        fill: true,
        tension: 0.3,
        pointRadius: 4,
        pointBackgroundColor: PALETTE.mustard,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Jumlah cluster (k)", color: PALETTE.tick }, ticks: { color: PALETTE.tick }, grid: { display: false } },
        y: { ticks: { color: PALETTE.tick, callback: (v) => `${(v / 1000).toFixed(0)}k` }, grid: { color: PALETTE.grid } },
      },
    },
  });
}

function renderClusterDistChart() {
  const canvas = document.getElementById("cluDistChart");
  if (!canvas || !window.Chart || !appMetrics) return;
  destroyChart("cluDistChart");
  const dist = appMetrics.clustering.cluster_distribution;
  const labels = ["Polusi Rendah", "Polusi Sedang", "Polusi Tinggi"];
  charts.cluDistChart = new Chart(canvas, {
    type: "doughnut",
    data: {
      labels,
      datasets: [{
        data: labels.map((l) => dist[l] || 0),
        backgroundColor: [PALETTE.sage, PALETTE.mustard, PALETTE.highRisk],
        borderColor: "#15170f",
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { color: PALETTE.softSage } } },
    },
  });
}

function renderClusterPcaChart() {
  const canvas = document.getElementById("cluPcaChart");
  if (!canvas || !window.Chart || !appMetrics) return;
  destroyChart("cluPcaChart");

  const pts = appMetrics.clustering.pca_points || [];
  const groups = {
    "Polusi Rendah": pts.filter((p) => p.category === "Polusi Rendah"),
    "Polusi Sedang": pts.filter((p) => p.category === "Polusi Sedang"),
    "Polusi Tinggi": pts.filter((p) => p.category === "Polusi Tinggi"),
  };

  const datasets = [
    { label: "Polusi Rendah", data: groups["Polusi Rendah"], backgroundColor: "rgba(111,131,104,0.75)", pointRadius: 3 },
    { label: "Polusi Sedang", data: groups["Polusi Sedang"], backgroundColor: "rgba(241,222,42,0.75)", pointRadius: 3 },
    { label: "Polusi Tinggi", data: groups["Polusi Tinggi"], backgroundColor: "rgba(214,123,105,0.78)", pointRadius: 3 },
  ];

  if (latestClusterPoint) {
    datasets.push({
      label: "Prediksi Input Baru",
      data: [latestClusterPoint],
      backgroundColor: "#ffffff",
      borderColor: PALETTE.mustard,
      borderWidth: 3,
      pointRadius: 8,
    });
  }

  const varExp = appMetrics.clustering.pca_explained_variance || [0, 0];
  charts.cluPcaChart = new Chart(canvas, {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: PALETTE.softSage } } },
      scales: {
        x: { title: { display: true, text: `PC1 (${varExp[0]}%)`, color: PALETTE.tick }, ticks: { color: PALETTE.tick }, grid: { color: PALETTE.grid } },
        y: { title: { display: true, text: `PC2 (${varExp[1]}%)`, color: PALETTE.tick }, ticks: { color: PALETTE.tick }, grid: { color: PALETTE.grid } },
      },
    },
  });
}

function renderRegressionChart() {
  const canvas = document.getElementById("regressionChart");
  if (!canvas || !window.Chart) return;
  destroyChart("regressionChart");
  const exps = appMetrics ? appMetrics.regression.experiments : [
    { scenario: "Baseline", r2: 0.3351, is_best: false },
    { scenario: "Filter", r2: 0.3361, is_best: true },
    { scenario: "Embedded", r2: 0.3351, is_best: false },
    { scenario: "Wrapper (RFE)", r2: 0.3351, is_best: false },
  ];
  charts.regressionChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: exps.map((e) => e.scenario),
      datasets: [{
        label: "R² Score",
        data: exps.map((e) => e.r2),
        backgroundColor: exps.map((e) => (e.is_best ? PALETTE.mustard : PALETTE.sage)),
        borderRadius: 6,
        maxBarThickness: 40,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0.32, max: 0.34, ticks: { color: PALETTE.tick }, grid: { color: PALETTE.grid } },
        x: { ticks: { color: PALETTE.tick }, grid: { display: false } },
      },
    },
  });
}

function renderDatasetExplorer(dsId) {
  activeDatasetId = dsId;
  document.querySelectorAll(".dataset-selector").forEach((el) => {
    el.classList.toggle("active", el.dataset.ds === dsId);
  });

  if (!appDatasets) return;
  const ds = appDatasets.datasets.find((d) => d.id === dsId);
  if (!ds) return;

  document.getElementById("dsDistTitle").textContent = `Distribusi — ${ds.name}`;
  document.getElementById("dsDistSubtitle").textContent = `Target: ${ds.target}`;
  document.getElementById("dsStatsTitle").textContent = `Statistik Deskriptif — ${ds.name}`;
  document.getElementById("dsPreviewTitle").textContent = `Preview ${ds.name} (15 Baris Pertama)`;
  document.getElementById("dsPreviewMeta").textContent = `${ds.rows.toLocaleString("en-US")} baris bersih · ${ds.columns} kolom`;

  // Distribution chart
  const canvas = document.getElementById("dsDistChart");
  if (canvas && window.Chart) {
    destroyChart("dsDistChart");
    charts.dsDistChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: ds.distribution.map((d) => d.label),
        datasets: [{
          label: "Jumlah Data",
          data: ds.distribution.map((d) => d.count),
          backgroundColor: PALETTE.mustard,
          borderRadius: 6,
          maxBarThickness: 38,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { ticks: { color: PALETTE.tick }, grid: { color: PALETTE.grid } },
          x: { ticks: { color: PALETTE.tick }, grid: { display: false } },
        },
      },
    });
  }

  // Descriptive stats table
  document.getElementById("dsStatsBody").innerHTML = ds.descriptive_stats
    .map(
      (s) => `<tr>
      <td><strong>${s.feature}</strong></td>
      <td>${s.mean}</td>
      <td>${s.std}</td>
      <td>${s.min}</td>
      <td>${s.median}</td>
      <td>${s.max}</td>
    </tr>`
    )
    .join("");

  // Preview table
  const rows = ds.preview || [];
  if (rows.length > 0) {
    const cols = Object.keys(rows[0]);
    const head = `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
    const body = `<tbody>${rows
      .map((r) => `<tr>${cols.map((c) => `<td>${r[c]}</td>`).join("")}</tr>`)
      .join("")}</tbody>`;
    document.getElementById("dsPreviewWrap").innerHTML = `<table>${head}${body}</table>`;
  }
}

document.querySelectorAll(".dataset-selector").forEach((card) => {
  card.addEventListener("click", () => renderDatasetExplorer(card.dataset.ds));
});

// Submit handlers untuk 3 model
async function handlePredict({ formId, btnId, errId, resId, endpoint, onSuccess }) {
  const form = document.getElementById(formId);
  const btn = document.getElementById(btnId);
  const errEl = document.getElementById(errId);
  const resEl = document.getElementById(resId);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errEl.classList.add("hidden");
    resEl.classList.add("hidden");
    const origText = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "Memproses...";

    try {
      const payload = readFormPayload(form);
      if (formId === "regForm") {
        payload.model_variant = document.getElementById("regModelVariant").value;
      }

      const resp = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        const msg = Array.isArray(data.detail)
          ? data.detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join(" | ")
          : data.detail || "Terjadi kesalahan saat memproses prediksi.";
        throw new Error(msg);
      }
      onSuccess(data, resEl);
      resEl.classList.remove("hidden");
    } catch (err) {
      errEl.textContent = `Error: ${err.message}`;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.innerHTML = origText;
    }
  });
}

// Inisialisasi forms & event listeners
buildFormFields("clsInputsGrid", CLS_FIELDS, "sample");
buildFormFields("cluInputsGrid", CLU_FIELDS, "low");
buildFormFields("regInputsGrid", REG_FIELDS, "sample");

document.getElementById("clsSampleBtn").addEventListener("click", () => fillForm("clsInputsGrid", CLS_FIELDS, "sample"));
document.getElementById("clsResetBtn").addEventListener("click", () => fillForm("clsInputsGrid", CLS_FIELDS, null));
document.getElementById("cluSampleLowBtn").addEventListener("click", () => fillForm("cluInputsGrid", CLU_FIELDS, "low"));
document.getElementById("cluSampleHighBtn").addEventListener("click", () => fillForm("cluInputsGrid", CLU_FIELDS, "high"));
document.getElementById("regSampleBtn").addEventListener("click", () => fillForm("regInputsGrid", REG_FIELDS, "sample"));
document.getElementById("refreshDataBtn").addEventListener("click", loadBackendData);

handlePredict({
  formId: "clsForm",
  btnId: "clsSubmitBtn",
  errId: "clsError",
  resId: "clsResult",
  endpoint: "/predict/classification",
  onSuccess: (data, resEl) => {
    const probs = Object.entries(data.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(
        ([cls, p]) => `<div class="prob-item">
          <div class="prob-item-top"><span>${cls}</span><b>${(p * 100).toFixed(1)}%</b></div>
          <div class="bar-track"><i style="width:${(p * 100).toFixed(1)}%"></i></div>
        </div>`
      )
      .join("");
    resEl.innerHTML = `
      <div class="result-head">
        <div>
          <div class="result-kicker">HASIL PREDIKSI VARIETAS</div>
          <div class="result-value">${data.predicted_class}</div>
        </div>
        <span class="score-pill best">Confidence: ${(data.confidence * 100).toFixed(1)}%</span>
      </div>
      <div class="result-sub">${data.model_info}</div>
      <div class="prob-bars">${probs}</div>
    `;
  },
});

handlePredict({
  formId: "cluForm",
  btnId: "cluSubmitBtn",
  errId: "cluError",
  resId: "cluResult",
  endpoint: "/predict/clustering",
  onSuccess: (data, resEl) => {
    latestClusterPoint = data.pca_point;
    renderClusterPcaChart();
    resEl.innerHTML = `
      <div class="result-head">
        <div>
          <div class="result-kicker">HASIL SEGMENTASI KUALITAS UDARA</div>
          <div class="result-value">${data.category} (${data.category_en})</div>
        </div>
        <span class="score-pill best">Cluster ID: ${data.cluster_id}</span>
      </div>
      <div class="result-sub">${data.interpretation}<br>Koordinat PCA 2D: PC1 = ${data.pca_point.x}, PC2 = ${data.pca_point.y} (titik putih pada grafik PCA di bawah).</div>
    `;
  },
});

handlePredict({
  formId: "regForm",
  btnId: "regSubmitBtn",
  errId: "regError",
  resId: "regResult",
  endpoint: "/predict/regression",
  onSuccess: (data, resEl) => {
    const formatted = Number(data.predicted_monthly_revenue).toLocaleString("id-ID", {
      maximumFractionDigits: 2,
    });
    resEl.innerHTML = `
      <div class="result-head">
        <div>
          <div class="result-kicker">ESTIMASI MONTHLY REVENUE</div>
          <div class="result-value">Rp ${formatted}</div>
        </div>
        <span class="score-pill best">${data.model_variant.toUpperCase()}</span>
      </div>
      <div class="result-sub">Model: ${data.model_used}<br>Fitur aktif (${data.features_used.length}): ${data.features_used.join(", ")}</div>
    `;
  },
});

showPage(location.hash.slice(1) || "overview");
loadBackendData();

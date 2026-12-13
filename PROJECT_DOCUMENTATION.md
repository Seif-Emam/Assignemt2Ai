# Student Performance Analytics & K-Means Clustering — Project Documentation

## 1. What Was Done

All previous Iris dataset logic was replaced with a complete, **100% real-data Student Performance Analytics & K-Means Clustering** system powered directly by **`student_performance.csv` (1,000,000 real records)**.

### Key Engineering Highlights
- **Zero Fake Data:** Every KPI, descriptive statistic, grade average, Pearson correlation, histogram bin, study-vs-score curve, K-Means centroid, cluster purity, percentile rank, and table row is computed live from the actual `student_performance.csv` file.
- **Full 1,000,000-Row K-Means Training:** Instead of discarding data, the K-Means++ clustering engine trains directly on all **1,000,000 real student rows** in ~3.4 seconds using vectorized `float32` NumPy arrays.
- **Honest Large-Scale Visualization:**
  - Exact aggregates (means, counts, correlations, centroids, purity, inertia) use **all 1,000,000 records**.
  - The interactive SVG scatter plot displays a deterministic **stratified real sample of 1,500 actual students** (clearly labeled) so the browser renders smoothly at 60fps while overlaying the exact full-dataset centroids (`★`).
  - The **1M Student Explorer Table** queries the full 1,000,000-row in-memory dataset via server-side filtering and pagination (`GET /api/students`), enabling instant lookup of any exact `student_id` from `1` to `1,000,000`.

---

## 2. Real Dataset Findings (`student_performance.csv`)

### Dataset Audit
- **Total Records:** `1,000,000` real students
- **Columns (6):** `student_id`, `weekly_self_study_hours`, `attendance_percentage`, `class_participation`, `total_score`, `grade`
- **Data Quality:** `0` missing values, `0` duplicate student IDs

### Descriptive Statistics (All 1,000,000 Records)

| Feature | Mean | Std Dev | Min | Q25 | Median | Q75 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weekly Self-Study Hours | 15.03 | 6.90 | 0.0 | 10.3 | 15.0 | 19.7 | 40.0 |
| Attendance (%) | 84.71 | 9.42 | 50.0 | 78.3 | 85.0 | 91.8 | 100.0 |
| Class Participation (0–10) | 5.99 | 1.96 | 0.0 | 4.7 | 6.0 | 7.3 | 10.0 |
| Total Score (0–100) | 84.28 | 15.43 | 9.4 | 73.9 | 87.5 | 100.0 | 100.0 |

### Real Grade Distribution & Averages

| Grade | Students | Share | Avg Study Hours/wk | Avg Total Score |
| --- | ---: | ---: | ---: | ---: |
| **A** | 548,644 | 54.86% | 19.38 h | 96.04 |
| **B** | 258,174 | 25.82% | 12.12 h | 77.95 |
| **C** | 141,980 | 14.20% | 7.69 h | 63.56 |
| **D** | 44,998 | 4.50% | 3.76 h | 49.38 |
| **F** | 6,204 | 0.62% | 1.52 h | 35.47 |

### Key Analytical Discovery (Pearson Correlation)
- **`weekly_self_study_hours` ↔ `total_score`:** **`r = +0.8122`** (strong positive driver of student performance).
- **`attendance_percentage` ↔ `total_score`:** **`r = -0.0010`** (statistically uncorrelated).
- **`class_participation` ↔ `total_score`:** **`r = +0.0007`** (statistically uncorrelated).

Because attendance and participation are statistically independent of scores in this dataset, clustering on **Performance Drivers (`weekly_self_study_hours` + `total_score`)** achieves a Silhouette Score of **`0.4594`** at `K = 3`, compared to **`0.2260`** when including all 4 columns. Both feature sets can be compared live inside the dashboard.

### Discovered K-Means Clusters (`K = 3`, `StandardScaler`, Performance Drivers)

| Cluster | Tier Name | Students | Share | Dominant Grade | Centroid Study Hours | Centroid Score |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| **Cluster 0** | At-Risk / Low Study | 214,790 | 21.5% | C | 6.19 h/wk | 60.97 |
| **Cluster 1** | Moderate Performers | 387,962 | 38.8% | B | 13.22 h/wk | 83.03 |
| **Cluster 2** | High Achievers | 397,248 | 39.7% | A | 21.57 h/wk | 98.12 |

- **Silhouette Score (6,000 real sample):** `0.4594`
- **Cluster Purity:** `74.7%` · **Adjusted Rand Index (ARI):** `0.4726` · **WCSS Inertia:** `451,550.7`

---

## 3. Clean Architecture & Folder Structure

The project keeps a **simple, flat folder layout** while enforcing **Clean Architecture** (Dependency Inversion: business entities and use cases never import `pandas`, `scikit-learn`, or HTTP libraries).

```text
Assignemt2Ai/
├── student_performance.csv   # Real 1,000,000-row dataset
├── domain.py                 # Layer 1 & 2: Pure Domain Entities, Ports (ABC), Use Cases
├── student_analytics.py      # Layer 3: Infrastructure (Pandas 1M EDA + scikit-learn K-Means++)
├── server.py                 # Layer 4: Presentation (HTTP REST API + Static File Server)
├── main.py                   # Composition Root & CLI Entrypoint
├── web/                      # Frontend Presentation (Flat, Zero External Build Tools)
│   ├── index.html            # Dashboard layout
│   ├── styles.css            # Design system & responsive styling
│   ├── charts.js             # Dependency-free SVG charts library
│   └── app.js                # State management, API client & live controls
├── requirements.txt          # Python dependencies
├── README.md                 # Quick-start guide
└── PROJECT_DOCUMENTATION.md  # This technical documentation
```

### Architecture Dependency Flow

```mermaid
flowchart LR
    CSV["student_performance.csv (1M Real Rows)"] --> INFRA["student_analytics.py (Infrastructure)"]
    INFRA --> DOM["domain.py (Domain Entities, Ports & Use Cases)"]
    SRV["server.py (Presentation HTTP API)"] --> DOM
    MAIN["main.py (Composition Root)"] --> INFRA
    MAIN --> DOM
    MAIN --> SRV
    WEB["web/ (index.html, styles.css, charts.js, app.js)"] <--> SRV
```

### Responsibility of Every File

| File | Architecture Layer | Responsible For |
| --- | --- | --- |
| `domain.py` | Domain & Application | Pure immutable dataclasses (`FeatureSummary`, `GradeBreakdown`, `DatasetAnalytics`, `ClusterProfile`, `StudentPoint`, `StudentAnalysisResult`, `StudentPrediction`, `StudentPage`), the abstract port (`StudentAnalyticsEngine`), session state (`AnalyticsSession`), and 3 application use cases (`RunStudentAnalysisUseCase`, `CategorizeStudentUseCase`, `QueryStudentsUseCase`). |
| `student_analytics.py` | Infrastructure | Concrete adapter (`PandasSklearnStudentEngine`) implementing `StudentAnalyticsEngine`. Loads all 1M rows via Pandas, computes exact EDA statistics/correlations/histograms/curves, scales features, fits PCA + K-Means++ across all 1M rows, calculates Elbow/Silhouette metrics, computes live percentiles & cluster predictions, and runs fast vectorized filtering for `/api/students`. |
| `server.py` | Presentation (Backend) | Multi-threaded `ThreadingHTTPServer` (`StudentAnalyticsServer`) serving `web/` files safely and exposing 5 JSON endpoints with thread-safe locking. |
| `main.py` | Composition Root | Instantiates concrete adapters, injects them into use cases (`build_app`), parses CLI arguments (`--k`, `--scaler`, `--features`, `--port`, `--no-serve`), runs initial 1M-row analysis, prints CLI output, and launches the HTTP server. |
| `web/index.html` | Presentation (Frontend) | Semantic HTML5 dashboard structure: model controls, KPI strip, Dataset Analysis charts & tables, K-Means Cluster Map, Elbow/Silhouette diagnostics, Centroid cards, Live Student Categorizer, and 1M Student Explorer table. |
| `web/styles.css` | Presentation (Styling) | Responsive layout, typography, cards, correlation heatmap styles, sliders, tooltips, and accessible contrast. |
| `web/charts.js` | Presentation (Charts) | Pure SVG chart renderer (`StudentCharts`): Grade Distribution Bar Chart, Study-vs-Score Curve, Total Score Histogram, Interactive 2D Cluster Scatter Plot with tooltips & centroid stars, Elbow Curve, and Silhouette Bar Chart. |
| `web/app.js` | Presentation (Controller) | Loads live JSON from `/api/analysis`, triggers 1M-row retraining via `/api/train`, runs real-time student categorization via `/api/predict`, and drives debounced search/filter/pagination against `/api/students`. |

---

## 4. How the Project Works (End-to-End Flow)

1. **Startup (`python main.py`):**
   - `main.py` wires `PandasSklearnStudentEngine` into the 3 use cases and calls `RunStudentAnalysisUseCase.execute(k=3, scaler_key="standard", feature_set="performance")`.
   - `load_and_audit()` loads all `1,000,000` real rows into memory once (`~0.5s`), computes exact EDA aggregates, and caches compact `float32`/`int32` NumPy arrays in `AnalyticsSession`.
   - `train_kmeans()` scales the selected features, runs 2D PCA, evaluates Elbow & Silhouette across `K = 1..7` (50,000 real sampled rows), fits K-Means++ on all **1,000,000 rows**, sorts clusters from lowest to highest mean score, computes cluster profiles & purity, and prepares a stratified 1,500-row real scatter sample.
   - `server.py` starts listening on `http://127.0.0.1:8000`.

2. **Dashboard Load (`GET /api/analysis` & `GET /api/students`):**
   - `web/app.js` fetches the full real analytics + clustering JSON from `/api/analysis` and renders every KPI, EDA chart, correlation heatmap, scatter plot, and cluster profile card.
   - Simultaneously fetches page 1 of real student records from `/api/students`.

3. **Live Retraining (`POST /api/train`):**
   - Changing `Clusters (K)`, `Feature Set` (`Performance Drivers` vs `All 4 Features`), or `Scaler` (`Standard`, `MinMax`, `Robust`, `Raw`) and clicking **Train on 1M Rows** re-runs K-Means++ on the already-loaded 1,000,000 rows in memory (~3–4s) and refreshes every chart, centroid card, and table assignment.

4. **Live Student Categorization (`POST /api/predict`):**
   - Adjusting the 4 sliders or clicking a preset submits the student measurements to `CategorizeStudentUseCase`.
   - The engine transforms the input using the active scaler and PCA, computes Euclidean distance to every centroid, assigns the nearest cluster tier, calculates exact **Score & Study Percentile Ranks** against all 1,000,000 sorted real students (`np.searchsorted`), and plots a `★` star marker directly onto the Cluster Map.

5. **1,000,000-Row Real Student Search (`GET /api/students`):**
   - Supports `page`, `page_size`, `cluster`, `grade`, and `search` (exact `student_id` from `1` to `1,000,000`) using NumPy boolean masking in milliseconds.

---

## 5. REST API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Returns server & model readiness status. |
| `GET` | `/api/analysis` | Returns full 1M-row EDA analytics, K-Means metrics, centroids, Elbow/Silhouette data, and 1,500 real scatter points. |
| `POST` | `/api/train` | Retrains K-Means++ on all 1M rows with JSON body `{ "k": 3, "feature_set": "performance", "scaler": "standard" }`. |
| `POST` | `/api/predict` | Categorizes a student profile `{ "weekly_self_study_hours": 18.0, "attendance_percentage": 88.0, "class_participation": 6.5, "total_score": 92.0 }`. |
| `GET` | `/api/students` | Server-side paginated real student query (`?page=1&page_size=15&cluster=all&grade=all&search=`). |

---

## 6. How to Install & Run

```powershell
cd C:\Users\user\OneDrive\Desktop\Assignemt2Ai
pip install -r requirements.txt
python main.py
```

Open **http://127.0.0.1:8000** in your browser.
Optional CLI flags: `python main.py --k 4 --features all --scaler minmax --port 8050` or `python main.py --no-serve`.

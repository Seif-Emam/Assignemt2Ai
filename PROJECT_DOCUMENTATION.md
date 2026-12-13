# Iris K-Means Clustering Model (Task D3) — Full Code & File Responsibilities

This document explains what each file in the project is responsible for and contains the complete source code for every file.

## 1. File Responsibilities Overview

| File | Architecture Layer | Responsible For |
| --- | --- | --- |
| `domain.py` | Domain & Application Layer | Defines pure business entities (`IrisSample`, `KMetricPoint`, `ClusterProfile`, `ClusteredPoint`, `KMeansModelResult`, `PredictionResult`), abstract interfaces (`DatasetRepository`, `KMeansEngine`), and application use cases (`TrainKMeansUseCase`, `CategorizeSampleUseCase`) with zero ML or HTTP library dependencies. |
| `kmeans_model.py` | Infrastructure Layer (Data & ML Engine) | Implements `CsvIrisRepository` to load and validate `IRIS.csv`, and `SklearnKMeansEngine` to scale features (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Raw`), project features into 2D PCA space, fit K-Means++ clusters, compute Elbow/Silhouette diagnostics (`K=1..8`), align clusters to species, and categorize new Iris objects. |
| `server.py` | Presentation Layer (HTTP REST API) | Runs a multi-threaded HTTP server (`IrisKMeansServer`) that serves the `web/` dashboard files and exposes JSON REST endpoints: `GET /api/health`, `GET /api/model`, `POST /api/train`, and `POST /api/predict`. |
| `main.py` | Composition Root & Entrypoint | Wires all Clean Architecture layers together via Dependency Injection (`build_app`), parses CLI flags (`--k`, `--scaler`, `--port`, `--no-serve`), runs initial K-Means training, prints the terminal model summary, and launches the web server. |
| `web/index.html` | Frontend Structure (Dashboard Layout) | Defines the semantic HTML5 layout of the Iris K-Means Studio: navigation bar, K/Scaler training toolbar, KPI cards, interactive 2D Cluster Map, Elbow & Silhouette chart containers, Centroid profile cards, Live Object Categorizer form, and Categorized Objects table. |
| `web/styles.css` | Frontend Styling (Design System) | Implements the clean scientific editorial UI design system (warm light palette, responsive CSS grids, typography, cards, cluster tags, range sliders, tooltips, and tables). |
| `web/charts.js` | Frontend Visualizations (SVG Charts) | Dependency-free SVG visualization library rendering the interactive 2D Cluster Scatter Plot (PCA / Petal / Sepal views with centroids, hover tooltips, and live predicted specimen star), Elbow Curve (`K=1..8`), and Silhouette Score Bar Chart (`K=2..8`). |
| `web/app.js` | Frontend Controller (State & API Client) | Manages dashboard state, communicates with the Python REST API (`/api/model`, `/api/train`, `/api/predict`), renders KPIs/charts/centroid cards, powers the Live Object Categorizer sliders and presets, and handles table search, cluster filtering, and pagination. |
| `requirements.txt` | Project Dependencies | Specifies the Python scientific packages (`numpy`, `pandas`, `scikit-learn`, `scipy`) required to run the K-Means clustering model. |
| `IRIS.csv` | Dataset | Source Iris Flower Dataset containing 150 observations (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`, `species`). |

## 2. Architecture Flow

```mermaid
flowchart LR
    CSV["IRIS.csv (Dataset)"] --> KM["kmeans_model.py (Infrastructure)"]
    KM --> DOM["domain.py (Domain & Use Cases)"]
    SRV["server.py (Presentation API)"] --> DOM
    MAIN["main.py (Composition Root)"] --> KM
    MAIN --> DOM
    MAIN --> SRV
    WEB["web/ (index.html, styles.css, charts.js, app.js)"] <--> SRV
```

## 3. Complete Code by File

### 3.1 `domain.py` — Domain & Application Layer

**Responsible for:** Defines pure business entities (`IrisSample`, `KMetricPoint`, `ClusterProfile`, `ClusteredPoint`, `KMeansModelResult`, `PredictionResult`), abstract interfaces (`DatasetRepository`, `KMeansEngine`), and application use cases (`TrainKMeansUseCase`, `CategorizeSampleUseCase`) with zero ML or HTTP library dependencies.

```python
"""Domain & Application Layer: pure entities, abstract ports, and K-Means use cases.

Contains zero third-party ML or HTTP dependencies to preserve Clean Architecture
boundaries in a flat, easy-to-navigate project layout.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)

VALID_SCALERS = frozenset({"standard", "minmax", "robust", "raw"})


# ---------------------------------------------------------------------------
# Domain Entities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IrisSample:
    """Single botanical observation loaded from IRIS.csv."""

    record_id: int
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    species: str

    def feature_vector(self) -> list[float]:
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


@dataclass(frozen=True)
class KMetricPoint:
    """Elbow & Silhouette diagnostics for a candidate cluster count K."""

    k: int
    inertia: float
    silhouette_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterProfile:
    """Summary profile for one discovered K-Means cluster."""

    cluster_id: int
    label: str
    dominant_species: str
    sample_count: int
    percentage: float
    purity: float
    species_breakdown: dict[str, int]
    centroid_original: dict[str, float]
    centroid_pca: list[float]
    avg_distance_to_centroid: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusteredPoint:
    """Single Iris object categorized into a K-Means cluster."""

    record_id: int
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    true_species: str
    cluster_id: int
    mapped_species: str
    distance_to_centroid: float
    pca_x: float
    pca_y: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KMeansModelResult:
    """Complete output of the trained K-Means clustering model (Task D3)."""

    generated_at: str
    dataset_name: str
    total_samples: int
    k: int
    scaler_used: str
    n_iterations: int
    inertia: float
    silhouette_score: float
    davies_bouldin_index: float
    calinski_harabasz_index: float
    adjusted_rand_index: float
    purity_accuracy: float
    pca_variance_ratio: list[float]
    k_metrics: list[KMetricPoint]
    cluster_profiles: list[ClusterProfile]
    points: list[ClusteredPoint]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PredictionResult:
    """Live K-Means cluster categorization result for a custom flower."""

    input_features: dict[str, float]
    scaler_used: str
    predicted_cluster: int
    cluster_label: str
    mapped_species: str
    distances_to_centroids: list[dict[str, Any]]
    pca_coordinates: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Ports (Abstract Interfaces)
# ---------------------------------------------------------------------------

class DatasetRepository(ABC):
    """Port for loading Iris observations."""

    @abstractmethod
    def load_samples(self) -> list[IrisSample]:
        """Load and validate Iris observations from storage."""


class KMeansEngine(ABC):
    """Port for training K-Means and categorizing Iris objects."""

    @abstractmethod
    def train(
        self,
        samples: list[IrisSample],
        k: int = 3,
        scaler_key: str = "standard",
    ) -> tuple[KMeansModelResult, dict[str, Any]]:
        """Scale features, fit K-Means++, and categorize all dataset objects."""

    @abstractmethod
    def categorize(
        self,
        features: dict[str, float],
        artifacts: dict[str, Any],
    ) -> dict[str, Any]:
        """Assign a single custom Iris object to its nearest centroid."""


# ---------------------------------------------------------------------------
# Application Use Cases
# ---------------------------------------------------------------------------

class ModelSession:
    """In-memory holder for the active trained K-Means model and result."""

    def __init__(self) -> None:
        self.result: KMeansModelResult | None = None
        self.artifacts: dict[str, Any] = {}


class TrainKMeansUseCase:
    """Loads IRIS.csv and trains the K-Means clustering model."""

    def __init__(
        self,
        repository: DatasetRepository,
        engine: KMeansEngine,
        session: ModelSession,
    ) -> None:
        self._repository = repository
        self._engine = engine
        self._session = session

    def execute(self, k: int = 3, scaler_key: str = "standard") -> KMeansModelResult:
        if not 2 <= k <= 8:
            raise ValueError("Cluster count K must be between 2 and 8.")
        if scaler_key not in VALID_SCALERS:
            raise ValueError(
                f"Unsupported scaler '{scaler_key}'. Choose from {sorted(VALID_SCALERS)}."
            )

        samples = self._repository.load_samples()
        result, artifacts = self._engine.train(samples, k=k, scaler_key=scaler_key)
        self._session.result = result
        self._session.artifacts = artifacts
        return result


class CategorizeSampleUseCase:
    """Categorizes a user-supplied Iris specimen into its nearest K-Means cluster."""

    FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
        "sepal_length": (0.5, 12.0),
        "sepal_width": (0.5, 8.0),
        "petal_length": (0.1, 10.0),
        "petal_width": (0.05, 5.0),
    }

    def __init__(self, engine: KMeansEngine, session: ModelSession) -> None:
        self._engine = engine
        self._session = session

    def execute(self, features: dict[str, float]) -> PredictionResult:
        if not self._session.artifacts:
            raise RuntimeError("K-Means model is not trained yet.")

        cleaned = self._validate_features(features)
        pred = self._engine.categorize(cleaned, self._session.artifacts)

        return PredictionResult(
            input_features=cleaned,
            scaler_used=str(self._session.artifacts["scaler_key"]),
            predicted_cluster=int(pred["predicted_cluster"]),
            cluster_label=str(pred["cluster_label"]),
            mapped_species=str(pred["mapped_species"]),
            distances_to_centroids=list(pred["distances_to_centroids"]),
            pca_coordinates=list(pred["pca_coordinates"]),
        )

    @classmethod
    def _validate_features(cls, features: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for key, (low, high) in cls.FEATURE_BOUNDS.items():
            if key not in features:
                raise ValueError(f"Missing required feature '{key}'.")
            val = float(features[key])
            if not (low <= val <= high):
                raise ValueError(
                    f"Feature '{key}' value {val} is outside valid range [{low}, {high}]."
                )
            cleaned[key] = round(val, 3)
        return cleaned
```

### 3.2 `kmeans_model.py` — Infrastructure Layer (Data & ML Engine)

**Responsible for:** Implements `CsvIrisRepository` to load and validate `IRIS.csv`, and `SklearnKMeansEngine` to scale features (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Raw`), project features into 2D PCA space, fit K-Means++ clusters, compute Elbow/Silhouette diagnostics (`K=1..8`), align clusters to species, and categorize new Iris objects.

```python
"""Infrastructure Layer: CSV repository and scikit-learn K-Means clustering engine."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

from domain import (
    FEATURE_NAMES,
    ClusteredPoint,
    ClusterProfile,
    DatasetRepository,
    IrisSample,
    KMeansEngine,
    KMeansModelResult,
    KMetricPoint,
)

SCALER_FACTORIES = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "raw": lambda: FunctionTransformer(validate=False),
}


class CsvIrisRepository(DatasetRepository):
    """Loads and validates Iris samples from a CSV file."""

    REQUIRED_COLUMNS = (*FEATURE_NAMES, "species")

    def __init__(self, csv_path: Path | str) -> None:
        self._csv_path = Path(csv_path)

    def load_samples(self) -> list[IrisSample]:
        if not self._csv_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self._csv_path}")

        samples: list[IrisSample] = []
        with self._csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError("CSV file is empty or missing header row.")

            missing = [c for c in self.REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing:
                raise ValueError(f"CSV missing required columns: {missing}")

            for idx, row in enumerate(reader, start=1):
                species = (row.get("species") or "").strip()
                if not species:
                    continue
                samples.append(
                    IrisSample(
                        record_id=idx,
                        sepal_length=float(row["sepal_length"]),
                        sepal_width=float(row["sepal_width"]),
                        petal_length=float(row["petal_length"]),
                        petal_width=float(row["petal_width"]),
                        species=species,
                    )
                )

        if not samples:
            raise ValueError("No valid Iris records loaded.")
        return samples


class SklearnKMeansEngine(KMeansEngine):
    """Concrete K-Means++ clustering engine backed by scikit-learn & NumPy."""

    def train(
        self,
        samples: list[IrisSample],
        k: int = 3,
        scaler_key: str = "standard",
    ) -> tuple[KMeansModelResult, dict[str, Any]]:
        if scaler_key not in SCALER_FACTORIES:
            raise ValueError(f"Unknown scaler key: {scaler_key}")

        x_raw = np.array([s.feature_vector() for s in samples], dtype=float)
        species_names = [s.species for s in samples]
        record_ids = [s.record_id for s in samples]

        scaler = SCALER_FACTORIES[scaler_key]()
        x_scaled = scaler.fit_transform(x_raw)

        pca = PCA(n_components=2, random_state=42)
        x_pca = pca.fit_transform(x_scaled)

        y_encoded = LabelEncoder().fit_transform(species_names)
        k_metrics = self._evaluate_k_range(x_scaled, k_max=8)

        model = KMeans(n_clusters=k, init="k-means++", n_init=25, random_state=42)
        raw_labels = model.fit_predict(x_scaled)

        # Order cluster IDs deterministically by mean petal length (smallest -> largest)
        petal_idx = FEATURE_NAMES.index("petal_length")
        cluster_order = sorted(
            range(k),
            key=lambda cid: float(np.mean(x_raw[raw_labels == cid, petal_idx])),
        )
        old_to_new = {old: new for new, old in enumerate(cluster_order)}
        labels = np.array([old_to_new[int(lbl)] for lbl in raw_labels], dtype=int)

        centroids_scaled = model.cluster_centers_[cluster_order]
        centroids_pca = pca.transform(centroids_scaled)
        centroids_original = np.array(
            [np.mean(x_raw[labels == cid], axis=0) for cid in range(k)]
        )

        cluster_to_species = self._align_clusters_to_species(labels, species_names, k)
        distances = np.linalg.norm(x_scaled - centroids_scaled[labels], axis=1)

        points = [
            ClusteredPoint(
                record_id=int(record_ids[i]),
                sepal_length=round(float(x_raw[i, 0]), 2),
                sepal_width=round(float(x_raw[i, 1]), 2),
                petal_length=round(float(x_raw[i, 2]), 2),
                petal_width=round(float(x_raw[i, 3]), 2),
                true_species=species_names[i],
                cluster_id=int(labels[i]),
                mapped_species=cluster_to_species[int(labels[i])],
                distance_to_centroid=round(float(distances[i]), 4),
                pca_x=round(float(x_pca[i, 0]), 4),
                pca_y=round(float(x_pca[i, 1]), 4),
            )
            for i in range(len(labels))
        ]

        profiles: list[ClusterProfile] = []
        for cid in range(k):
            mask = labels == cid
            count = int(np.sum(mask))
            sp_counts = Counter(species_names[i] for i in range(len(labels)) if mask[i])
            dom_species = cluster_to_species[cid]
            dom_count = sp_counts.get(dom_species, max(sp_counts.values()) if sp_counts else 0)
            purity = dom_count / count if count > 0 else 0.0

            profiles.append(
                ClusterProfile(
                    cluster_id=cid,
                    label=f"Cluster {cid}",
                    dominant_species=dom_species,
                    sample_count=count,
                    percentage=round((count / len(labels)) * 100.0, 1),
                    purity=round(purity, 4),
                    species_breakdown=dict(sorted(sp_counts.items())),
                    centroid_original={
                        feat: round(float(centroids_original[cid, f_idx]), 2)
                        for f_idx, feat in enumerate(FEATURE_NAMES)
                    },
                    centroid_pca=[
                        round(float(centroids_pca[cid, 0]), 4),
                        round(float(centroids_pca[cid, 1]), 4),
                    ],
                    avg_distance_to_centroid=round(float(np.mean(distances[mask])), 4),
                )
            )

        result = KMeansModelResult(
            generated_at=datetime.now(timezone.utc).isoformat(),
            dataset_name="Iris Flower Dataset (IRIS.csv)",
            total_samples=len(labels),
            k=k,
            scaler_used=scaler_key,
            n_iterations=int(model.n_iter_),
            inertia=round(float(model.inertia_), 2),
            silhouette_score=round(float(silhouette_score(x_scaled, labels)), 4),
            davies_bouldin_index=round(float(davies_bouldin_score(x_scaled, labels)), 4),
            calinski_harabasz_index=round(float(calinski_harabasz_score(x_scaled, labels)), 2),
            adjusted_rand_index=round(float(adjusted_rand_score(y_encoded, labels)), 4),
            purity_accuracy=round(self._compute_purity(labels, species_names, k), 4),
            pca_variance_ratio=[round(float(v), 4) for v in pca.explained_variance_ratio_],
            k_metrics=k_metrics,
            cluster_profiles=profiles,
            points=points,
        )

        artifacts = {
            "k": k,
            "scaler_key": scaler_key,
            "scaler": scaler,
            "pca": pca,
            "centroids_scaled": centroids_scaled,
            "cluster_to_species": cluster_to_species,
            "cluster_labels": {p.cluster_id: p.label for p in profiles},
        }
        return result, artifacts

    def categorize(
        self,
        features: dict[str, float],
        artifacts: dict[str, Any],
    ) -> dict[str, Any]:
        vec = np.array([[features[f] for f in FEATURE_NAMES]], dtype=float)
        vec_scaled = artifacts["scaler"].transform(vec)
        vec_pca = artifacts["pca"].transform(vec_scaled)[0]

        centroids = artifacts["centroids_scaled"]
        dists = np.linalg.norm(centroids - vec_scaled[0], axis=1)
        nearest = int(np.argmin(dists))

        inv = 1.0 / (dists + 1e-6)
        weights = inv / np.sum(inv)

        distance_list = sorted(
            [
                {
                    "cluster_id": int(cid),
                    "cluster_label": artifacts["cluster_labels"][int(cid)],
                    "mapped_species": artifacts["cluster_to_species"][int(cid)],
                    "euclidean_distance": round(float(dists[cid]), 4),
                    "proximity_weight": round(float(weights[cid]), 4),
                }
                for cid in range(len(dists))
            ],
            key=lambda item: item["euclidean_distance"],
        )

        return {
            "predicted_cluster": nearest,
            "cluster_label": artifacts["cluster_labels"][nearest],
            "mapped_species": artifacts["cluster_to_species"][nearest],
            "distances_to_centroids": distance_list,
            "pca_coordinates": [round(float(vec_pca[0]), 4), round(float(vec_pca[1]), 4)],
        }

    @staticmethod
    def _evaluate_k_range(x_scaled: np.ndarray, k_max: int = 8) -> list[KMetricPoint]:
        metrics: list[KMetricPoint] = []
        for k_val in range(1, k_max + 1):
            km = KMeans(n_clusters=k_val, init="k-means++", n_init=20, random_state=42)
            lbls = km.fit_predict(x_scaled)
            sil = None if k_val == 1 else round(float(silhouette_score(x_scaled, lbls)), 4)
            metrics.append(KMetricPoint(k=k_val, inertia=round(float(km.inertia_), 2), silhouette_score=sil))
        return metrics

    @staticmethod
    def _align_clusters_to_species(labels: np.ndarray, species_names: list[str], k: int) -> dict[int, str]:
        unique_species = sorted(set(species_names))
        if k == len(unique_species):
            cost = np.zeros((k, k), dtype=int)
            for cid in range(k):
                for s_idx, sp in enumerate(unique_species):
                    cost[cid, s_idx] = -sum(
                        1 for i in range(len(labels)) if labels[i] == cid and species_names[i] == sp
                    )
            row_ind, col_ind = linear_sum_assignment(cost)
            return {int(r): unique_species[int(c)] for r, c in zip(row_ind, col_ind)}

        return {
            cid: Counter(species_names[i] for i in range(len(labels)) if labels[i] == cid).most_common(1)[0][0]
            for cid in range(k)
        }

    @staticmethod
    def _compute_purity(labels: np.ndarray, species_names: list[str], k: int) -> float:
        correct = sum(
            Counter(species_names[i] for i in range(len(labels)) if labels[i] == cid).most_common(1)[0][1]
            for cid in range(k)
        )
        return correct / len(labels)
```

### 3.3 `server.py` — Presentation Layer (HTTP REST API)

**Responsible for:** Runs a multi-threaded HTTP server (`IrisKMeansServer`) that serves the `web/` dashboard files and exposes JSON REST endpoints: `GET /api/health`, `GET /api/model`, `POST /api/train`, and `POST /api/predict`.

```python
"""Presentation Layer: lightweight HTTP server exposing REST API & web dashboard."""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from domain import CategorizeSampleUseCase, ModelSession, TrainKMeansUseCase


class IrisKMeansServer:
    """Binds HTTP endpoints to K-Means application use cases and serves web/ assets."""

    def __init__(
        self,
        web_root: Path,
        train_uc: TrainKMeansUseCase,
        categorize_uc: CategorizeSampleUseCase,
        session: ModelSession,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        self._web_root = web_root.resolve()
        self._train = train_uc
        self._categorize = categorize_uc
        self._session = session
        self._host = host
        self._port = port
        self._lock = threading.RLock()

    def serve_forever(self) -> None:
        server = ThreadingHTTPServer((self._host, self._port), self._build_handler())
        print(f"Iris K-Means Model Dashboard running at http://{self._host}:{self._port}")
        print("Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped cleanly.")
        finally:
            server.server_close()

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class RequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                print(f"[HTTP] {self.address_string()} - {format % args}")

            def do_GET(self) -> None:
                path = urlparse(self.path).path

                if path == "/api/health":
                    self._send_json({"status": "ok", "model_ready": parent._session.result is not None})
                    return

                if path == "/api/model":
                    with parent._lock:
                        result = parent._session.result
                    if result is None:
                        self._send_json({"error": "Model not trained."}, HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_json(result.to_dict())
                    return

                self._serve_static(path)

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                try:
                    payload = self._read_json_body()
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/predict":
                    try:
                        with parent._lock:
                            pred = parent._categorize.execute(payload)
                        self._send_json(pred.to_dict())
                    except (ValueError, RuntimeError) as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/train":
                    try:
                        k = int(payload.get("k", 3))
                        scaler = str(payload.get("scaler", "standard"))
                        with parent._lock:
                            result = parent._train.execute(k=k, scaler_key=scaler)
                        self._send_json(result.to_dict())
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON payload: {exc}") from exc
                if not isinstance(data, dict):
                    raise ValueError("JSON payload must be an object.")
                return data

            def _serve_static(self, url_path: str) -> None:
                rel = "index.html" if url_path in {"", "/"} else url_path.lstrip("/")
                target = (parent._web_root / rel).resolve()
                try:
                    target.relative_to(parent._web_root)
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                    return

                if not target.exists() or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, f"Not found: {rel}")
                    return

                mime_type, _ = mimetypes.guess_type(str(target))
                content_type = mime_type or "application/octet-stream"
                if content_type.startswith("text/") or content_type in {"application/javascript", "application/json"}:
                    content_type += "; charset=utf-8"

                body = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        return RequestHandler
```

### 3.4 `main.py` — Composition Root & Entrypoint

**Responsible for:** Wires all Clean Architecture layers together via Dependency Injection (`build_app`), parses CLI flags (`--k`, `--scaler`, `--port`, `--no-serve`), runs initial K-Means training, prints the terminal model summary, and launches the web server.

```python
"""Composition Root & Entrypoint for the Iris K-Means Clustering App (Task D3)."""

from __future__ import annotations

import argparse
from pathlib import Path

from domain import CategorizeSampleUseCase, ModelSession, TrainKMeansUseCase
from kmeans_model import CsvIrisRepository, SklearnKMeansEngine
from server import IrisKMeansServer

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "IRIS.csv"
WEB_ROOT = PROJECT_ROOT / "web"


def build_app(
    dataset_path: Path = DATASET_PATH,
) -> tuple[TrainKMeansUseCase, CategorizeSampleUseCase, ModelSession]:
    """Wire Clean Architecture layers via Dependency Injection."""
    session = ModelSession()
    repository = CsvIrisRepository(dataset_path)
    engine = SklearnKMeansEngine()

    train_uc = TrainKMeansUseCase(repository=repository, engine=engine, session=session)
    categorize_uc = CategorizeSampleUseCase(engine=engine, session=session)
    return train_uc, categorize_uc, session


def print_summary(result_dict: dict) -> None:
    print("\n" + "=" * 66)
    print(" Iris K-Means Clustering Model (Task D3)")
    print("=" * 66)
    print(f" Dataset      : {result_dict['dataset_name']} ({result_dict['total_samples']} objects)")
    print(f" Model Config : K={result_dict['k']} | Scaler={result_dict['scaler_used']} | Iterations={result_dict['n_iterations']}")
    print(
        f" Metrics      : Silhouette={result_dict['silhouette_score']} | "
        f"Inertia={result_dict['inertia']} | "
        f"Purity={round(result_dict['purity_accuracy'] * 100, 1)}% | "
        f"ARI={result_dict['adjusted_rand_index']}"
    )
    print("-" * 66)
    for prof in result_dict["cluster_profiles"]:
        c = prof["centroid_original"]
        print(
            f" {prof['label']} ({prof['sample_count']:>2} objs, {prof['percentage']:>4.1f}%) -> "
            f"{prof['dominant_species']:<16} | "
            f"Centroid: SL={c['sepal_length']}, SW={c['sepal_width']}, "
            f"PL={c['petal_length']}, PW={c['petal_width']}"
        )
    print("=" * 66 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Iris K-Means Clustering Model & Dashboard.")
    parser.add_argument("--k", type=int, default=3, help="Number of clusters K (default: 3)")
    parser.add_argument(
        "--scaler",
        choices=["standard", "minmax", "robust", "raw"],
        default="standard",
        help="Feature scaler (default: standard)",
    )
    parser.add_argument("--no-serve", action="store_true", help="Train model and print CLI output without starting server.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_uc, categorize_uc, session = build_app()

    result = train_uc.execute(k=args.k, scaler_key=args.scaler)
    print_summary(result.to_dict())

    if not args.no_serve:
        IrisKMeansServer(
            web_root=WEB_ROOT,
            train_uc=train_uc,
            categorize_uc=categorize_uc,
            session=session,
            host=args.host,
            port=args.port,
        ).serve_forever()


if __name__ == "__main__":
    main()
```

### 3.5 `web/index.html` — Frontend Structure (Dashboard Layout)

**Responsible for:** Defines the semantic HTML5 layout of the Iris K-Means Studio: navigation bar, K/Scaler training toolbar, KPI cards, interactive 2D Cluster Map, Elbow & Silhouette chart containers, Centroid profile cards, Live Object Categorizer form, and Categorized Objects table.

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Iris K-Means Clustering Model — D3 Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&family=Fraunces:opsz,wght@9..144,600;9..144,700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="styles.css" />
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a href="#overview" class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 28 28" width="24" height="24" fill="none">
            <circle cx="14" cy="14" r="12" stroke="currentColor" stroke-width="1.6" opacity="0.25"/>
            <circle cx="9.5" cy="11" r="3.2" fill="#1A6B52"/>
            <circle cx="18.5" cy="11.5" r="3.2" fill="#C96A2B"/>
            <circle cx="14" cy="18.5" r="3.2" fill="#5B4BB7"/>
          </svg>
        </span>
        <span class="brand-text">
          <strong>Iris K-Means Studio</strong>
          <small>D3 Cluster Model · Clean Architecture</small>
        </span>
      </a>

      <nav class="nav-links" aria-label="Model dashboard navigation">
        <a href="#overview" class="nav-pill active">Overview</a>
        <a href="#cluster-map" class="nav-pill">Cluster Map</a>
        <a href="#centroids" class="nav-pill">Centroids</a>
        <a href="#categorizer" class="nav-pill nav-pill-accent">Live Categorizer</a>
        <a href="#objects-table" class="nav-pill">Categorized Objects</a>
      </nav>

      <span id="api-status-badge" class="status-badge">
        <span class="status-dot"></span>
        <span id="api-status-text">Connecting…</span>
      </span>
    </div>
  </header>

  <main class="container">
    <div id="global-banner" class="banner hidden" role="alert"></div>

    <!-- HERO & MODEL KPIs -->
    <section id="overview" class="section-hero">
      <div class="hero-header">
        <div>
          <span class="task-badge">Task 01 · D3 — K-Means Cluster Model</span>
          <h1>Iris Dataset K-Means Categorization</h1>
          <p class="hero-sub">
            Unsupervised K-Means++ clustering model trained on <code>IRIS.csv</code> (4 botanical features) to categorize dataset objects into natural clusters.
          </p>
        </div>
        <div class="control-bar">
          <div class="control-group">
            <label for="ctrl-k">Clusters (K)</label>
            <select id="ctrl-k">
              <option value="2">K = 2</option>
              <option value="3" selected>K = 3</option>
              <option value="4">K = 4</option>
              <option value="5">K = 5</option>
              <option value="6">K = 6</option>
            </select>
          </div>
          <div class="control-group">
            <label for="ctrl-scaler">Feature Scaler</label>
            <select id="ctrl-scaler">
              <option value="standard" selected>StandardScaler</option>
              <option value="minmax">MinMaxScaler</option>
              <option value="robust">RobustScaler</option>
              <option value="raw">Raw (cm)</option>
            </select>
          </div>
          <button id="btn-train" class="btn btn-primary">Train Model</button>
        </div>
      </div>

      <!-- KPI Strip -->
      <div class="kpi-grid">
        <article class="kpi-card">
          <span class="kpi-label">Categorized Objects</span>
          <strong class="kpi-value" id="kpi-samples">—</strong>
          <span class="kpi-sub" id="kpi-k-sub">IRIS.csv observations</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Silhouette Score</span>
          <strong class="kpi-value" id="kpi-silhouette">—</strong>
          <span class="kpi-sub">Cluster separation [-1, 1]</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">WCSS Inertia</span>
          <strong class="kpi-value" id="kpi-inertia">—</strong>
          <span class="kpi-sub" id="kpi-iter-sub">Converged iterations</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Cluster Purity</span>
          <strong class="kpi-value" id="kpi-purity">—</strong>
          <span class="kpi-sub" id="kpi-ari-sub">ARI alignment check</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Davies-Bouldin</span>
          <strong class="kpi-value" id="kpi-dbi">—</strong>
          <span class="kpi-sub" id="kpi-chi-sub">Lower is tighter</span>
        </article>
      </div>
    </section>

    <!-- INTERACTIVE CLUSTER SCATTER PLOT & DIAGNOSTICS -->
    <section id="cluster-map" class="section-block">
      <div class="card">
        <div class="card-header-row">
          <div>
            <h2 id="scatter-title">2D PCA Cluster Map &amp; Centroids</h2>
            <p class="card-sub" id="scatter-sub">Hover over any object to inspect measurements, assigned cluster, and centroid distance.</p>
          </div>
          <div class="view-controls">
            <select id="ctrl-projection" aria-label="Plot axes">
              <option value="pca" selected>Axes: PCA (PC1 vs PC2)</option>
              <option value="petal">Axes: Petal Length vs Width</option>
              <option value="sepal">Axes: Sepal Length vs Width</option>
            </select>
            <select id="ctrl-color-mode" aria-label="Color mode">
              <option value="cluster" selected>Color: Assigned Cluster</option>
              <option value="species">Color: True Species</option>
            </select>
          </div>
        </div>

        <div id="scatter-legend" class="chart-legend"></div>

        <div class="scatter-wrap">
          <svg id="cluster-scatter-chart" class="chart-svg" viewBox="0 0 920 440" role="img" aria-label="Iris K-Means cluster scatter plot"></svg>
          <div id="scatter-tooltip" class="chart-tooltip hidden"></div>
        </div>
      </div>

      <!-- Compact Elbow + Silhouette Diagnostics -->
      <div class="two-col-grid">
        <article class="card">
          <div class="card-header-row">
            <div>
              <h3>Elbow Curve (WCSS Inertia, K = 1..8)</h3>
              <p class="card-sub">Within-cluster sum of squared distances across K values.</p>
            </div>
            <span class="tag tag-emerald" id="elbow-active-tag">Active: K=3</span>
          </div>
          <svg id="elbow-chart" class="chart-svg" viewBox="0 0 540 265"></svg>
        </article>

        <article class="card">
          <div class="card-header-row">
            <div>
              <h3>Silhouette Score by Cluster Count (K = 2..8)</h3>
              <p class="card-sub">Internal cohesion &amp; separation quality across candidate K.</p>
            </div>
            <span class="tag tag-iris">Higher = Better</span>
          </div>
          <svg id="silhouette-chart" class="chart-svg" viewBox="0 0 540 265"></svg>
        </article>
      </div>
    </section>

    <!-- CLUSTER CENTROIDS & PROFILES -->
    <section id="centroids" class="section-block">
      <div class="section-title-row">
        <h2>Cluster Centroids &amp; Object Distribution</h2>
        <span class="tag tag-neutral" id="centroids-count-tag">3 Clusters</span>
      </div>
      <div class="profiles-grid" id="cluster-profiles"></div>
    </section>

    <!-- LIVE OBJECT CATEGORIZER -->
    <section id="categorizer" class="section-block">
      <div class="card">
        <div class="card-header-row">
          <div>
            <span class="tag tag-emerald">Live K-Means Inference</span>
            <h2 style="margin-top:0.3rem">Categorize a New Iris Object</h2>
            <p class="card-sub">Set sepal &amp; petal measurements to assign a flower to its nearest K-Means centroid and plot it on the cluster map.</p>
          </div>
          <div class="preset-buttons">
            <button class="btn btn-secondary btn-xs preset-btn" data-preset="setosa">Setosa-like</button>
            <button class="btn btn-secondary btn-xs preset-btn" data-preset="versicolor">Versicolor-like</button>
            <button class="btn btn-secondary btn-xs preset-btn" data-preset="virginica">Virginica-like</button>
            <button class="btn btn-secondary btn-xs preset-btn" data-preset="boundary">Boundary</button>
          </div>
        </div>

        <div class="predictor-grid">
          <form id="predict-form" class="predictor-inputs">
            <div class="slider-field">
              <div class="slider-header">
                <label for="in-sl">Sepal Length (cm)</label>
                <output id="val-sl">5.8</output>
              </div>
              <input id="in-sl" type="range" min="4.0" max="8.2" step="0.1" value="5.8" />
            </div>

            <div class="slider-field">
              <div class="slider-header">
                <label for="in-sw">Sepal Width (cm)</label>
                <output id="val-sw">3.0</output>
              </div>
              <input id="in-sw" type="range" min="1.8" max="4.6" step="0.1" value="3.0" />
            </div>

            <div class="slider-field">
              <div class="slider-header">
                <label for="in-pl">Petal Length (cm)</label>
                <output id="val-pl">4.3</output>
              </div>
              <input id="in-pl" type="range" min="0.8" max="7.2" step="0.1" value="4.3" />
            </div>

            <div class="slider-field">
              <div class="slider-header">
                <label for="in-pw">Petal Width (cm)</label>
                <output id="val-pw">1.3</output>
              </div>
              <input id="in-pw" type="range" min="0.1" max="2.8" step="0.1" value="1.3" />
            </div>

            <button type="submit" class="btn btn-primary full-width">Assign to Cluster</button>
          </form>

          <div class="predictor-output" id="predictor-output">
            <div class="pred-empty">Adjust sliders or select a preset to categorize a flower via <code>POST /api/predict</code>.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- CATEGORIZED DATASET OBJECTS TABLE -->
    <section id="objects-table" class="section-block">
      <div class="card">
        <div class="card-header-row">
          <div>
            <h2>Categorized Dataset Objects</h2>
            <p class="card-sub">All <code>IRIS.csv</code> objects with assigned K-Means cluster and Euclidean distance to centroid.</p>
          </div>
          <div class="table-filters">
            <input id="table-search" type="search" placeholder="Search ID or species…" aria-label="Search objects" />
            <select id="table-cluster-filter" aria-label="Filter by cluster">
              <option value="all">All Clusters</option>
            </select>
          </div>
        </div>

        <div class="table-scroll">
          <table class="data-table" id="d3-objects-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Sepal L (cm)</th>
                <th>Sepal W (cm)</th>
                <th>Petal L (cm)</th>
                <th>Petal W (cm)</th>
                <th>Assigned Cluster</th>
                <th>Centroid Distance</th>
                <th>Reference Species</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>

        <div class="pagination-bar" id="table-pagination"></div>
      </div>
    </section>
  </main>

  <footer class="footer">
    <div class="footer-inner">
      <strong>Iris K-Means Studio (Task D3)</strong>
      <span id="footer-meta">Clean Architecture · Domain → Application → Infrastructure → Presentation</span>
    </div>
  </footer>

  <script src="charts.js"></script>
  <script src="app.js"></script>
</body>
</html>
```

### 3.6 `web/styles.css` — Frontend Styling (Design System)

**Responsible for:** Implements the clean scientific editorial UI design system (warm light palette, responsive CSS grids, typography, cards, cluster tags, range sliders, tooltips, and tables).

```css
/* ==========================================================================
   Iris K-Means Studio (D3) — Clean Scientific UI Stylesheet
   ========================================================================== */

:root {
  --bg: #f6f4ee;
  --bg-subtle: #edeae0;
  --surface: #ffffff;
  --surface-elevated: #fcfbf8;
  --border: #e2dfd5;
  --border-strong: #cfc9ba;

  --text: #15241e;
  --text-secondary: #4a5b53;
  --text-muted: #6c7c74;

  --primary: #1a6b52;
  --primary-hover: #145540;
  --primary-soft: #e6f3ee;

  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --shadow-sm: 0 1px 3px rgba(21, 36, 30, 0.05), 0 1px 2px rgba(21, 36, 30, 0.04);
  --shadow-md: 0 8px 24px rgba(21, 36, 30, 0.08);

  --font-display: "Fraunces", Georgia, serif;
  --font-sans: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "JetBrains Mono", Consolas, monospace;
}

*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 15px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}

h1, h2, h3, h4 { margin: 0; color: var(--text); line-height: 1.25; }
h1 { font-family: var(--font-display); font-size: clamp(1.75rem, 2.8vw, 2.35rem); font-weight: 700; letter-spacing: -0.02em; }
h2 { font-family: var(--font-display); font-size: clamp(1.25rem, 1.9vw, 1.55rem); font-weight: 600; }
h3 { font-size: 1.02rem; font-weight: 600; }
p { margin: 0.35rem 0 0; color: var(--text-secondary); }

code {
  font-family: var(--font-mono);
  font-size: 0.85em;
  background: var(--bg-subtle);
  padding: 0.12em 0.38em;
  border-radius: 5px;
  color: var(--text);
}

/* Topbar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: rgba(246, 244, 238, 0.92);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
}

.topbar-inner {
  max-width: 1220px;
  margin: 0 auto;
  padding: 0.72rem 1.25rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  text-decoration: none;
  color: var(--text);
}

.brand-mark {
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: var(--shadow-sm);
}

.brand-text { display: flex; flex-direction: column; line-height: 1.15; }
.brand-text strong { font-family: var(--font-display); font-size: 1rem; }
.brand-text small { font-size: 0.72rem; color: var(--text-muted); }

.nav-links { display: flex; align-items: center; gap: 0.3rem; flex-wrap: wrap; }

.nav-pill {
  text-decoration: none;
  font-size: 0.84rem;
  font-weight: 500;
  color: var(--text-secondary);
  padding: 0.38rem 0.75rem;
  border-radius: 999px;
  transition: all 0.15s ease;
}

.nav-pill:hover, .nav-pill.active {
  background: var(--surface);
  color: var(--text);
  box-shadow: var(--shadow-sm);
}

.nav-pill-accent { background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.nav-pill-accent:hover { background: var(--primary); color: #fff; }

.status-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.76rem;
  font-weight: 500;
  color: var(--text-secondary);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 0.3rem 0.72rem;
}

.status-dot { width: 8px; height: 8px; border-radius: 50%; background: #22a06b; }
.status-badge.static .status-dot { background: #c96a2b; }

/* Layout */
.container {
  max-width: 1220px;
  margin: 0 auto;
  padding: 1.8rem 1.25rem 3.5rem;
}

.section-hero, .section-block {
  scroll-margin-top: 84px;
  display: flex;
  flex-direction: column;
  gap: 1.15rem;
}

.section-block { margin-top: 2.2rem; }

.hero-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.25rem;
  flex-wrap: wrap;
}

.hero-sub { max-width: 62ch; font-size: 0.94rem; }

.task-badge {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  font-weight: 600;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  background: #eeebfb;
  color: #44349c;
  border: 1px solid #cfc6f5;
  margin-bottom: 0.5rem;
}

.control-bar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.75rem 0.95rem;
  box-shadow: var(--shadow-sm);
  display: flex;
  align-items: flex-end;
  gap: 0.75rem;
  flex-wrap: wrap;
}

.control-group { display: flex; flex-direction: column; gap: 0.22rem; }
.control-group label {
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
}

select, input[type="search"] {
  font-family: var(--font-sans);
  font-size: 0.85rem;
  padding: 0.46rem 0.7rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--surface-elevated);
  color: var(--text);
}

/* KPI Grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.85rem;
}

.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.95rem 1.05rem;
  box-shadow: var(--shadow-sm);
  display: flex;
  flex-direction: column;
  gap: 0.18rem;
}

.kpi-label {
  font-size: 0.73rem;
  font-weight: 600;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.kpi-value {
  font-family: var(--font-display);
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--text);
}

.kpi-sub { font-size: 0.77rem; color: var(--text-secondary); }

/* Cards & Grids */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.3rem 1.4rem;
  box-shadow: var(--shadow-sm);
}

.card-header-row, .section-title-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}

.card-header-row { margin-bottom: 0.9rem; }
.card-sub { font-size: 0.86rem; }

.view-controls, .table-filters, .preset-buttons {
  display: flex;
  gap: 0.45rem;
  flex-wrap: wrap;
}

.two-col-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1.15rem;
}

/* Scatter & Charts */
.scatter-wrap {
  position: relative;
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.5rem;
  margin-top: 0.65rem;
}

.chart-svg { width: 100%; height: auto; display: block; }

.chart-legend {
  display: flex;
  align-items: center;
  gap: 0.9rem;
  flex-wrap: wrap;
  font-size: 0.81rem;
  color: var(--text-secondary);
}

.legend-item { display: inline-flex; align-items: center; gap: 0.36rem; }
.legend-swatch { width: 10px; height: 10px; border-radius: 50%; }

.chart-tooltip {
  position: absolute;
  pointer-events: none;
  background: rgba(21, 36, 30, 0.95);
  color: #f6f4ee;
  padding: 0.62rem 0.8rem;
  border-radius: var(--radius-sm);
  font-size: 0.78rem;
  line-height: 1.45;
  box-shadow: var(--shadow-md);
  z-index: 20;
  min-width: 190px;
}

.chart-tooltip strong { color: #fff; display: block; margin-bottom: 0.2rem; }

/* Cluster Profiles */
.profiles-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 1rem;
}

.profile-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 4px solid var(--primary);
  border-radius: var(--radius-md);
  padding: 1.15rem 1.2rem;
  box-shadow: var(--shadow-sm);
  display: flex;
  flex-direction: column;
  gap: 0.7rem;
}

.profile-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.5rem; }

.profile-count {
  font-family: var(--font-mono);
  font-size: 0.77rem;
  font-weight: 600;
  color: var(--text-secondary);
  background: var(--bg);
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
}

.centroid-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.45rem; }
.centroid-cell {
  background: var(--bg);
  border-radius: 7px;
  padding: 0.42rem 0.6rem;
  font-size: 0.79rem;
  display: flex;
  justify-content: space-between;
}
.centroid-cell strong { font-family: var(--font-mono); }

.purity-bar-track { height: 7px; background: var(--bg-subtle); border-radius: 999px; overflow: hidden; }
.purity-bar-fill { height: 100%; border-radius: 999px; }

.species-pills { display: flex; flex-wrap: wrap; gap: 0.38rem; }

/* Live Categorizer */
.predictor-grid {
  display: grid;
  grid-template-columns: 360px 1fr;
  gap: 1.35rem;
  align-items: start;
}

.predictor-inputs {
  display: flex;
  flex-direction: column;
  gap: 0.88rem;
  background: var(--bg);
  padding: 1.15rem;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
}

.slider-field { display: flex; flex-direction: column; gap: 0.25rem; }
.slider-header { display: flex; justify-content: space-between; font-size: 0.85rem; font-weight: 500; }
.slider-header output { font-family: var(--font-mono); font-weight: 600; color: var(--primary); }
.slider-field input[type="range"] { width: 100%; accent-color: var(--primary); }

.predictor-output {
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 1.2rem;
  min-height: 250px;
}

.pred-empty { color: var(--text-muted); font-size: 0.9rem; padding: 2rem 1rem; text-align: center; }

.pred-headline {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.9rem;
}

.pred-kicker {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-muted);
  font-weight: 600;
}

.pred-cluster-title { font-family: var(--font-display); font-size: 1.38rem; font-weight: 700; }

.dist-bar-row { display: flex; flex-direction: column; gap: 0.22rem; margin-bottom: 0.65rem; }
.dist-bar-label { display: flex; justify-content: space-between; font-size: 0.83rem; }
.dist-bar-label code { background: transparent; padding: 0; }

/* Tags & Buttons */
.tag {
  display: inline-flex;
  align-items: center;
  font-size: 0.74rem;
  font-weight: 600;
  padding: 0.22rem 0.6rem;
  border-radius: 999px;
  white-space: nowrap;
}
.tag-neutral { background: var(--bg-subtle); color: var(--text-secondary); }
.tag-emerald { background: #e3f4ec; color: #135942; }
.tag-iris { background: #eeebfb; color: #44349c; }

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-sans);
  font-size: 0.86rem;
  font-weight: 600;
  padding: 0.52rem 1rem;
  border-radius: var(--radius-sm);
  border: 1px solid transparent;
  cursor: pointer;
  transition: all 0.15s ease;
}
.btn-primary { background: var(--primary); color: #fff; }
.btn-primary:hover { background: var(--primary-hover); }
.btn-secondary { background: var(--surface); border-color: var(--border-strong); color: var(--text); }
.btn-secondary:hover { background: var(--bg); }
.btn-xs { padding: 0.28rem 0.6rem; font-size: 0.76rem; }
.full-width { width: 100%; }

/* Table */
.table-scroll { overflow-x: auto; }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.data-table th {
  text-align: left;
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  padding: 0.65rem 0.75rem;
  border-bottom: 2px solid var(--border);
  white-space: nowrap;
}
.data-table td {
  padding: 0.62rem 0.75rem;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}
.data-table tbody tr:hover { background: var(--bg); }
.mono { font-family: var(--font-mono); }

.pagination-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 0.85rem;
  font-size: 0.82rem;
  color: var(--text-muted);
  flex-wrap: wrap;
  gap: 0.5rem;
}

.banner {
  padding: 0.75rem 1rem;
  border-radius: var(--radius-md);
  margin-bottom: 1rem;
  font-size: 0.86rem;
  border: 1px solid #f2cba8;
  background: #fdf0e4;
  color: #7c3b10;
}
.hidden { display: none !important; }

.footer {
  border-top: 1px solid var(--border);
  background: var(--surface);
  padding: 1.25rem;
}
.footer-inner {
  max-width: 1220px;
  margin: 0 auto;
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
  font-size: 0.82rem;
  color: var(--text-muted);
}

@media (max-width: 980px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .two-col-grid, .predictor-grid { grid-template-columns: 1fr; }
}
@media (max-width: 600px) {
  .kpi-grid { grid-template-columns: 1fr; }
}
```

### 3.7 `web/charts.js` — Frontend Visualizations (SVG Charts)

**Responsible for:** Dependency-free SVG visualization library rendering the interactive 2D Cluster Scatter Plot (PCA / Petal / Sepal views with centroids, hover tooltips, and live predicted specimen star), Elbow Curve (`K=1..8`), and Silhouette Score Bar Chart (`K=2..8`).

```javascript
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
```

### 3.8 `web/app.js` — Frontend Controller (State & API Client)

**Responsible for:** Manages dashboard state, communicates with the Python REST API (`/api/model`, `/api/train`, `/api/predict`), renders KPIs/charts/centroid cards, powers the Live Object Categorizer sliders and presets, and handles table search, cluster filtering, and pagination.

```javascript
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
```

### 3.9 `requirements.txt` — Project Dependencies

**Responsible for:** Specifies the Python scientific packages (`numpy`, `pandas`, `scikit-learn`, `scipy`) required to run the K-Means clustering model.

```text
numpy>=1.26.0
pandas>=2.1.0
scikit-learn>=1.4.0
scipy>=1.12.0
```

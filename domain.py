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

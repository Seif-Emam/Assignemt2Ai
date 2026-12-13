"""Domain & Application Layer for Student Performance Analytics & K-Means Clustering.

Pure Python entities, abstract interfaces (ports), and application use cases.
Zero dependency on pandas, scikit-learn, or HTTP frameworks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

ALL_FEATURES: tuple[str, ...] = (
    "weekly_self_study_hours",
    "attendance_percentage",
    "class_participation",
    "total_score",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "performance": ("weekly_self_study_hours", "total_score"),
    "all": ALL_FEATURES,
}

FEATURE_LABELS: dict[str, str] = {
    "weekly_self_study_hours": "Weekly Self-Study Hours",
    "attendance_percentage": "Attendance (%)",
    "class_participation": "Class Participation (0–10)",
    "total_score": "Total Score (0–100)",
}

VALID_SCALERS = frozenset({"standard", "minmax", "robust", "raw"})


# ---------------------------------------------------------------------------
# Domain Entities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSummary:
    """Exact descriptive statistics computed across all dataset records."""

    feature: str
    label: str
    mean: float
    std: float
    min_val: float
    q25: float
    median: float
    q75: float
    max_val: float
    outlier_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GradeBreakdown:
    """Real grade group summary computed from all dataset students."""

    grade: str
    count: int
    percentage: float
    avg_study_hours: float
    avg_attendance: float
    avg_participation: float
    avg_total_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetAnalytics:
    """Comprehensive EDA summary computed strictly from real CSV rows."""

    dataset_name: str
    total_records: int
    total_columns: int
    missing_values: int
    duplicate_rows: int
    feature_summaries: list[FeatureSummary]
    grade_breakdown: list[GradeBreakdown]
    correlation_matrix: dict[str, dict[str, float]]
    score_histogram: list[dict[str, Any]]
    study_vs_score_curve: list[dict[str, Any]]
    key_findings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KMetricPoint:
    """Elbow & Silhouette diagnostics for candidate cluster count K."""

    k: int
    inertia: float
    silhouette_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterProfile:
    """Interpretable summary of one discovered K-Means student segment."""

    cluster_id: int
    tier_name: str
    dominant_grade: str
    student_count: int
    percentage: float
    purity: float
    grade_distribution: dict[str, int]
    centroid_original: dict[str, float]
    centroid_pca: list[float]
    avg_distance_to_centroid: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StudentPoint:
    """Single real student record with cluster assignment and projection."""

    student_id: int
    weekly_self_study_hours: float
    attendance_percentage: float
    class_participation: float
    total_score: float
    grade: str
    cluster_id: int
    tier_name: str
    distance_to_centroid: float
    pca_x: float
    pca_y: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StudentAnalysisResult:
    """Top-level aggregate combining full-dataset EDA and trained K-Means model."""

    generated_at: str
    k: int
    scaler_used: str
    feature_set_used: str
    active_features: list[str]
    n_iterations: int
    training_seconds: float
    inertia: float
    silhouette_score: float
    silhouette_sample_size: int
    davies_bouldin_index: float
    calinski_harabasz_index: float
    adjusted_rand_index: float
    purity_accuracy: float
    pca_variance_ratio: list[float]
    analytics: DatasetAnalytics
    k_metrics: list[KMetricPoint]
    cluster_profiles: list[ClusterProfile]
    scatter_sample: list[StudentPoint]
    scatter_sample_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StudentPrediction:
    """Live K-Means cluster categorization result for an input student profile."""

    input_features: dict[str, float]
    scaler_used: str
    feature_set_used: str
    predicted_cluster: int
    tier_name: str
    dominant_grade: str
    score_percentile: float
    study_percentile: float
    distances_to_centroids: list[dict[str, Any]]
    pca_coordinates: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StudentPage:
    """Paginated slice of real categorized students from the full dataset."""

    page: int
    page_size: int
    total_matching: int
    total_pages: int
    items: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Ports (Abstract Interfaces)
# ---------------------------------------------------------------------------

class StudentAnalyticsEngine(ABC):
    """Port for loading real student CSV data, running EDA, K-Means, and queries."""

    @abstractmethod
    def load_and_audit(self) -> tuple[DatasetAnalytics, dict[str, Any]]:
        """Load student_performance.csv and compute exact full-dataset analytics."""

    @abstractmethod
    def train_kmeans(
        self,
        dataset_store: dict[str, Any],
        analytics: DatasetAnalytics,
        k: int = 3,
        scaler_key: str = "standard",
        feature_set: str = "performance",
    ) -> tuple[StudentAnalysisResult, dict[str, Any]]:
        """Train K-Means++ on all real records and return full analysis result."""

    @abstractmethod
    def categorize_student(
        self,
        features: dict[str, float],
        dataset_store: dict[str, Any],
        model_artifacts: dict[str, Any],
    ) -> StudentPrediction:
        """Assign an input student profile to the nearest K-Means centroid."""

    @abstractmethod
    def query_students(
        self,
        dataset_store: dict[str, Any],
        model_artifacts: dict[str, Any],
        page: int = 1,
        page_size: int = 15,
        cluster_filter: str = "all",
        grade_filter: str = "all",
        search_id: str = "",
    ) -> StudentPage:
        """Query real categorized student rows with server-side filter & pagination."""


# ---------------------------------------------------------------------------
# Application Session & Use Cases
# ---------------------------------------------------------------------------

class AnalyticsSession:
    """In-memory state holding loaded real dataset arrays and active K-Means model."""

    def __init__(self) -> None:
        self.analytics: DatasetAnalytics | None = None
        self.dataset_store: dict[str, Any] = {}
        self.result: StudentAnalysisResult | None = None
        self.model_artifacts: dict[str, Any] = {}


class RunStudentAnalysisUseCase:
    """Loads real student data (once) and trains K-Means with chosen configuration."""

    def __init__(self, engine: StudentAnalyticsEngine, session: AnalyticsSession) -> None:
        self._engine = engine
        self._session = session

    def execute(
        self,
        k: int = 3,
        scaler_key: str = "standard",
        feature_set: str = "performance",
    ) -> StudentAnalysisResult:
        if not 2 <= k <= 6:
            raise ValueError("Cluster count K must be between 2 and 6.")
        if scaler_key not in VALID_SCALERS:
            raise ValueError(f"Unsupported scaler '{scaler_key}'. Choose from {sorted(VALID_SCALERS)}.")
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unsupported feature_set '{feature_set}'. Choose from {list(FEATURE_SETS)}.")

        if self._session.analytics is None:
            analytics, dataset_store = self._engine.load_and_audit()
            self._session.analytics = analytics
            self._session.dataset_store = dataset_store

        result, artifacts = self._engine.train_kmeans(
            dataset_store=self._session.dataset_store,
            analytics=self._session.analytics,
            k=k,
            scaler_key=scaler_key,
            feature_set=feature_set,
        )
        self._session.result = result
        self._session.model_artifacts = artifacts
        return result


class CategorizeStudentUseCase:
    """Validates student input measurements and categorizes them into a K-Means tier."""

    BOUNDS: dict[str, tuple[float, float]] = {
        "weekly_self_study_hours": (0.0, 40.0),
        "attendance_percentage": (50.0, 100.0),
        "class_participation": (0.0, 10.0),
        "total_score": (0.0, 100.0),
    }

    def __init__(self, engine: StudentAnalyticsEngine, session: AnalyticsSession) -> None:
        self._engine = engine
        self._session = session

    def execute(self, features: dict[str, float]) -> StudentPrediction:
        if not self._session.model_artifacts:
            raise RuntimeError("K-Means model is not trained yet.")

        cleaned = self._validate(features)
        return self._engine.categorize_student(
            features=cleaned,
            dataset_store=self._session.dataset_store,
            model_artifacts=self._session.model_artifacts,
        )

    @classmethod
    def _validate(cls, features: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for key, (low, high) in cls.BOUNDS.items():
            if key not in features:
                raise ValueError(f"Missing required feature '{key}'.")
            val = float(features[key])
            if not (low <= val <= high):
                raise ValueError(f"'{key}' value {val} must be between {low} and {high}.")
            cleaned[key] = round(val, 2)
        return cleaned


class QueryStudentsUseCase:
    """Fetches paginated, filtered real students from the 1,000,000-row dataset."""

    def __init__(self, engine: StudentAnalyticsEngine, session: AnalyticsSession) -> None:
        self._engine = engine
        self._session = session

    def execute(
        self,
        page: int = 1,
        page_size: int = 15,
        cluster_filter: str = "all",
        grade_filter: str = "all",
        search_id: str = "",
    ) -> StudentPage:
        if not self._session.model_artifacts:
            raise RuntimeError("K-Means model is not trained yet.")

        safe_page = max(1, int(page))
        safe_size = max(5, min(50, int(page_size)))
        return self._engine.query_students(
            dataset_store=self._session.dataset_store,
            model_artifacts=self._session.model_artifacts,
            page=safe_page,
            page_size=safe_size,
            cluster_filter=cluster_filter,
            grade_filter=grade_filter,
            search_id=search_id.strip(),
        )

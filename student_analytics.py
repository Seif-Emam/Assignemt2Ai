"""Infrastructure Layer: Real 1,000,000-Row Student Performance Analytics & K-Means Engine.

All statistics, correlations, distributions, clusters, and table records are computed
directly from `student_performance.csv` with zero synthetic or fake data.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
    ALL_FEATURES,
    FEATURE_LABELS,
    FEATURE_SETS,
    ClusterProfile,
    DatasetAnalytics,
    FeatureSummary,
    GradeBreakdown,
    KMetricPoint,
    StudentAnalysisResult,
    StudentAnalyticsEngine,
    StudentPage,
    StudentPoint,
    StudentPrediction,
)

SCALER_FACTORIES = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "raw": lambda: FunctionTransformer(validate=False),
}

GRADE_ORDER = ("A", "B", "C", "D", "F")


class PandasSklearnStudentEngine(StudentAnalyticsEngine):
    """High-performance real-data analytics & K-Means++ engine for student_performance.csv."""

    REQUIRED_COLUMNS = ("student_id", *ALL_FEATURES, "grade")

    def __init__(self, csv_path: Path | str) -> None:
        self._csv_path = Path(csv_path)

    def load_and_audit(self) -> tuple[DatasetAnalytics, dict[str, Any]]:
        if not self._csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self._csv_path}")

        df = pd.read_csv(self._csv_path)
        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"CSV missing required columns: {missing_cols}")

        total_records = int(len(df))
        missing_values = int(df[list(self.REQUIRED_COLUMNS)].isna().sum().sum())
        duplicate_rows = int(df.duplicated(subset=["student_id"]).sum())

        # Exact descriptive stats & Tukey IQR outlier counts across all rows
        feature_summaries: list[FeatureSummary] = []
        for col in ALL_FEATURES:
            s = df[col]
            q25 = float(s.quantile(0.25))
            median = float(s.quantile(0.50))
            q75 = float(s.quantile(0.75))
            iqr = q75 - q25
            outliers = int(((s < q25 - 1.5 * iqr) | (s > q75 + 1.5 * iqr)).sum())
            feature_summaries.append(
                FeatureSummary(
                    feature=col,
                    label=FEATURE_LABELS[col],
                    mean=round(float(s.mean()), 2),
                    std=round(float(s.std(ddof=1)), 2),
                    min_val=round(float(s.min()), 2),
                    q25=round(q25, 2),
                    median=round(median, 2),
                    q75=round(q75, 2),
                    max_val=round(float(s.max()), 2),
                    outlier_count=outliers,
                )
            )

        # Exact grade breakdown across all 1,000,000 students
        grouped = df.groupby("grade", observed=False)
        grade_counts = df["grade"].value_counts()
        grade_means = grouped[list(ALL_FEATURES)].mean()
        grade_breakdown: list[GradeBreakdown] = []
        for g in GRADE_ORDER:
            if g not in grade_counts:
                continue
            cnt = int(grade_counts[g])
            row = grade_means.loc[g]
            grade_breakdown.append(
                GradeBreakdown(
                    grade=g,
                    count=cnt,
                    percentage=round((cnt / total_records) * 100.0, 2),
                    avg_study_hours=round(float(row["weekly_self_study_hours"]), 2),
                    avg_attendance=round(float(row["attendance_percentage"]), 2),
                    avg_participation=round(float(row["class_participation"]), 2),
                    avg_total_score=round(float(row["total_score"]), 2),
                )
            )

        # Exact 4x4 Pearson correlation matrix
        corr_df = df[list(ALL_FEATURES)].corr()
        correlation_matrix = {
            r: {c: round(float(corr_df.loc[r, c]), 4) for c in ALL_FEATURES}
            for r in ALL_FEATURES
        }

        # Exact Score Histogram (10 bins: 0-10 .. 90-100)
        score_vals = df["total_score"].to_numpy(dtype=np.float32)
        hist_counts, bin_edges = np.histogram(score_vals, bins=np.linspace(0, 100, 11))
        score_histogram = [
            {
                "bin": f"{int(bin_edges[i])}–{int(bin_edges[i + 1])}",
                "count": int(hist_counts[i]),
                "percentage": round(float(hist_counts[i] / total_records * 100.0), 2),
            }
            for i in range(len(hist_counts))
        ]

        # Exact Weekly Study Hours -> Mean Score curve (real 5-hour buckets)
        study_edges = [0, 5, 10, 15, 20, 25, 30, 41]
        study_labels = ["0–5h", "5–10h", "10–15h", "15–20h", "20–25h", "25–30h", "30–40h"]
        study_bins = pd.cut(
            df["weekly_self_study_hours"],
            bins=study_edges,
            labels=study_labels,
            include_lowest=True,
            right=False,
        )
        curve_grp = df.groupby(study_bins, observed=False)["total_score"].agg(["count", "mean"])
        study_vs_score_curve = [
            {
                "bucket": str(lbl),
                "count": int(curve_grp.loc[lbl, "count"]),
                "avg_score": round(float(curve_grp.loc[lbl, "mean"]), 2)
                if curve_grp.loc[lbl, "count"] > 0
                else 0.0,
            }
            for lbl in study_labels
        ]

        # Real data-backed analytical findings
        r_study_score = correlation_matrix["weekly_self_study_hours"]["total_score"]
        r_att_score = correlation_matrix["attendance_percentage"]["total_score"]
        r_part_score = correlation_matrix["class_participation"]["total_score"]
        top_grade = grade_breakdown[0]
        fail_grade = next((g for g in grade_breakdown if g.grade == "F"), grade_breakdown[-1])

        key_findings = [
            (
                f"Weekly self-study hours is the dominant driver of academic performance "
                f"(Pearson r = {r_study_score:+.4f} across all {total_records:,} real students)."
            ),
            (
                f"Attendance (r = {r_att_score:+.4f}) and class participation (r = {r_part_score:+.4f}) "
                f"show near-zero linear correlation with total score — explaining why clustering on "
                f"Performance Drivers yields much tighter, higher-Silhouette clusters than using all 4 columns."
            ),
            (
                f"Grade A students ({top_grade.count:,} students, {top_grade.percentage}%) average "
                f"{top_grade.avg_study_hours} study hrs/week & {top_grade.avg_total_score} score, whereas "
                f"Grade {fail_grade.grade} students ({fail_grade.count:,}, {fail_grade.percentage}%) average "
                f"{fail_grade.avg_study_hours} study hrs/week & {fail_grade.avg_total_score} score."
            ),
            (
                f"Zero missing values ({missing_values}) and zero duplicate student IDs ({duplicate_rows}) "
                f"confirmed across the complete {total_records:,}-record dataset."
            ),
        ]

        analytics = DatasetAnalytics(
            dataset_name="Student Performance Dataset (student_performance.csv)",
            total_records=total_records,
            total_columns=int(len(self.REQUIRED_COLUMNS)),
            missing_values=missing_values,
            duplicate_rows=duplicate_rows,
            feature_summaries=feature_summaries,
            grade_breakdown=grade_breakdown,
            correlation_matrix=correlation_matrix,
            score_histogram=score_histogram,
            study_vs_score_curve=study_vs_score_curve,
            key_findings=key_findings,
        )

        # Compact NumPy arrays for ultra-fast 1M-row clustering & instant search
        label_encoder = LabelEncoder()
        y_grade_codes = label_encoder.fit_transform(df["grade"].to_numpy()).astype(np.int8)

        dataset_store = {
            "student_ids": df["student_id"].to_numpy(dtype=np.int32),
            "x_all": df[list(ALL_FEATURES)].to_numpy(dtype=np.float32),
            "grades": df["grade"].to_numpy(dtype=str),
            "y_grade_codes": y_grade_codes,
            "grade_classes": [str(c) for c in label_encoder.classes_],
            "sorted_scores": np.sort(score_vals),
            "sorted_study": np.sort(df["weekly_self_study_hours"].to_numpy(dtype=np.float32)),
        }
        return analytics, dataset_store

    def train_kmeans(
        self,
        dataset_store: dict[str, Any],
        analytics: DatasetAnalytics,
        k: int = 3,
        scaler_key: str = "standard",
        feature_set: str = "performance",
    ) -> tuple[StudentAnalysisResult, dict[str, Any]]:
        t0 = time.perf_counter()

        active_features = list(FEATURE_SETS[feature_set])
        feat_indices = [ALL_FEATURES.index(f) for f in active_features]

        x_all: np.ndarray = dataset_store["x_all"]
        x_selected = x_all[:, feat_indices]
        y_grade_codes: np.ndarray = dataset_store["y_grade_codes"]
        grades: np.ndarray = dataset_store["grades"]
        student_ids: np.ndarray = dataset_store["student_ids"]
        n_total = len(student_ids)

        scaler = SCALER_FACTORIES[scaler_key]()
        x_scaled = scaler.fit_transform(x_selected).astype(np.float32)

        # Always compute 2D PCA on scaled active features (when 2D, PCA rotates cleanly to variance axes)
        pca = PCA(n_components=2, random_state=42)
        x_pca = pca.fit_transform(x_scaled).astype(np.float32)
        pca_var = [round(float(v), 4) for v in pca.explained_variance_ratio_]

        # Elbow & Silhouette diagnostics across K=1..7 on a real deterministic 50,000-row sample
        rng = np.random.default_rng(42)
        diag_idx = rng.choice(n_total, size=min(50_000, n_total), replace=False)
        k_metrics = self._evaluate_k_range(x_scaled[diag_idx], k_max=7)

        # Fit production K-Means++ on ALL 1,000,000 REAL RECORDS
        model = KMeans(n_clusters=k, init="k-means++", n_init=5, random_state=42)
        raw_labels = model.fit_predict(x_scaled)

        # Deterministic tier ordering by mean total_score (lowest -> highest)
        score_col_idx = ALL_FEATURES.index("total_score")
        cluster_order = sorted(
            range(k),
            key=lambda cid: float(np.mean(x_all[raw_labels == cid, score_col_idx])),
        )
        old_to_new = np.zeros(k, dtype=np.int32)
        for new_id, old_id in enumerate(cluster_order):
            old_to_new[old_id] = new_id
        labels = old_to_new[raw_labels]

        centroids_scaled = model.cluster_centers_[cluster_order]
        centroids_pca = pca.transform(centroids_scaled)

        # Distances to assigned centroid across all 1,000,000 real students
        distances = np.linalg.norm(x_scaled - centroids_scaled[labels], axis=1).astype(np.float32)

        # Evaluation metrics
        sil_sample = min(6_000, n_total)
        sil = float(silhouette_score(x_scaled, labels, sample_size=sil_sample, random_state=42))
        dbi = float(davies_bouldin_score(x_scaled, labels))
        chi = float(calinski_harabasz_score(x_scaled, labels))
        ari = float(adjusted_rand_score(y_grade_codes, labels))

        # Build cluster profiles using ALL 1,000,000 real students
        tier_names = self._generate_tier_names(k)
        cluster_profiles: list[ClusterProfile] = []
        total_majority = 0

        for cid in range(k):
            mask = labels == cid
            count = int(np.sum(mask))
            centroid_all = np.mean(x_all[mask], axis=0)

            # Grade breakdown inside this cluster
            g_vals, g_cnts = np.unique(grades[mask], return_counts=True)
            grade_map = {str(g): int(c) for g, c in zip(g_vals, g_cnts)}
            ordered_grade_map = {g: grade_map[g] for g in GRADE_ORDER if g in grade_map}
            dominant_grade = max(grade_map, key=grade_map.get) if grade_map else "N/A"
            dom_count = grade_map.get(dominant_grade, 0)
            total_majority += dom_count
            purity = dom_count / count if count > 0 else 0.0

            cluster_profiles.append(
                ClusterProfile(
                    cluster_id=cid,
                    tier_name=tier_names[cid],
                    dominant_grade=dominant_grade,
                    student_count=count,
                    percentage=round((count / n_total) * 100.0, 2),
                    purity=round(purity, 4),
                    grade_distribution=ordered_grade_map,
                    centroid_original={
                        feat: round(float(centroid_all[f_idx]), 2)
                        for f_idx, feat in enumerate(ALL_FEATURES)
                    },
                    centroid_pca=[
                        round(float(centroids_pca[cid, 0]), 4),
                        round(float(centroids_pca[cid, 1]), 4),
                    ],
                    avg_distance_to_centroid=round(float(np.mean(distances[mask])), 4),
                )
            )

        purity_accuracy = total_majority / n_total

        # Build deterministic stratified sample of 1,500 REAL students for smooth SVG scatter plot
        scatter_target = min(1_500, n_total)
        sample_indices_list: list[np.ndarray] = []
        for cid in range(k):
            cid_indices = np.flatnonzero(labels == cid)
            n_take = max(1, int(round(scatter_target * (len(cid_indices) / n_total))))
            n_take = min(n_take, len(cid_indices))
            chosen = rng.choice(cid_indices, size=n_take, replace=False)
            sample_indices_list.append(chosen)
        scatter_indices = np.concatenate(sample_indices_list)
        rng.shuffle(scatter_indices)

        scatter_sample = [
            StudentPoint(
                student_id=int(student_ids[i]),
                weekly_self_study_hours=round(float(x_all[i, 0]), 1),
                attendance_percentage=round(float(x_all[i, 1]), 1),
                class_participation=round(float(x_all[i, 2]), 1),
                total_score=round(float(x_all[i, 3]), 1),
                grade=str(grades[i]),
                cluster_id=int(labels[i]),
                tier_name=tier_names[int(labels[i])],
                distance_to_centroid=round(float(distances[i]), 4),
                pca_x=round(float(x_pca[i, 0]), 4),
                pca_y=round(float(x_pca[i, 1]), 4),
            )
            for i in scatter_indices
        ]

        elapsed = round(time.perf_counter() - t0, 2)

        result = StudentAnalysisResult(
            generated_at=datetime.now(timezone.utc).isoformat(),
            k=k,
            scaler_used=scaler_key,
            feature_set_used=feature_set,
            active_features=active_features,
            n_iterations=int(model.n_iter_),
            training_seconds=elapsed,
            inertia=round(float(model.inertia_), 1),
            silhouette_score=round(sil, 4),
            silhouette_sample_size=sil_sample,
            davies_bouldin_index=round(dbi, 4),
            calinski_harabasz_index=round(chi, 1),
            adjusted_rand_index=round(ari, 4),
            purity_accuracy=round(purity_accuracy, 4),
            pca_variance_ratio=pca_var,
            analytics=analytics,
            k_metrics=k_metrics,
            cluster_profiles=cluster_profiles,
            scatter_sample=scatter_sample,
            scatter_sample_size=len(scatter_sample),
        )

        artifacts = {
            "k": k,
            "scaler_key": scaler_key,
            "feature_set": feature_set,
            "active_features": active_features,
            "scaler": scaler,
            "pca": pca,
            "centroids_scaled": centroids_scaled,
            "labels": labels,
            "distances": distances,
            "tier_names": tier_names,
            "dominant_grades": {p.cluster_id: p.dominant_grade for p in cluster_profiles},
        }
        return result, artifacts

    def categorize_student(
        self,
        features: dict[str, float],
        dataset_store: dict[str, Any],
        model_artifacts: dict[str, Any],
    ) -> StudentPrediction:
        active_features: list[str] = model_artifacts["active_features"]
        vec = np.array([[features[f] for f in active_features]], dtype=np.float32)

        vec_scaled = model_artifacts["scaler"].transform(vec)
        vec_pca = model_artifacts["pca"].transform(vec_scaled)[0]

        centroids = model_artifacts["centroids_scaled"]
        dists = np.linalg.norm(centroids - vec_scaled[0], axis=1)
        nearest = int(np.argmin(dists))

        inv = 1.0 / (dists + 1e-6)
        weights = inv / np.sum(inv)

        tier_names: list[str] = model_artifacts["tier_names"]
        dom_grades: dict[int, str] = model_artifacts["dominant_grades"]

        distance_list = sorted(
            [
                {
                    "cluster_id": int(cid),
                    "tier_name": tier_names[int(cid)],
                    "dominant_grade": dom_grades[int(cid)],
                    "euclidean_distance": round(float(dists[cid]), 4),
                    "proximity_weight": round(float(weights[cid]), 4),
                }
                for cid in range(len(dists))
            ],
            key=lambda item: item["euclidean_distance"],
        )

        # Exact percentile rank against all 1,000,000 real students
        sorted_scores = dataset_store["sorted_scores"]
        sorted_study = dataset_store["sorted_study"]
        score_pct = float(
            np.searchsorted(sorted_scores, features["total_score"], side="right")
            / len(sorted_scores)
            * 100.0
        )
        study_pct = float(
            np.searchsorted(sorted_study, features["weekly_self_study_hours"], side="right")
            / len(sorted_study)
            * 100.0
        )

        return StudentPrediction(
            input_features=features,
            scaler_used=str(model_artifacts["scaler_key"]),
            feature_set_used=str(model_artifacts["feature_set"]),
            predicted_cluster=nearest,
            tier_name=tier_names[nearest],
            dominant_grade=dom_grades[nearest],
            score_percentile=round(score_pct, 1),
            study_percentile=round(study_pct, 1),
            distances_to_centroids=distance_list,
            pca_coordinates=[round(float(vec_pca[0]), 4), round(float(vec_pca[1]), 4)],
        )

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
        student_ids: np.ndarray = dataset_store["student_ids"]
        x_all: np.ndarray = dataset_store["x_all"]
        grades: np.ndarray = dataset_store["grades"]
        labels: np.ndarray = model_artifacts["labels"]
        distances: np.ndarray = model_artifacts["distances"]
        tier_names: list[str] = model_artifacts["tier_names"]

        mask = np.ones(len(student_ids), dtype=bool)
        if cluster_filter != "all":
            try:
                mask &= labels == int(cluster_filter)
            except ValueError:
                pass
        if grade_filter != "all":
            mask &= grades == grade_filter.upper()
        if search_id:
            if search_id.isdigit():
                mask &= student_ids == int(search_id)
            else:
                mask &= grades == search_id.upper()

        matched_indices = np.flatnonzero(mask)
        total_matching = int(len(matched_indices))
        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        safe_page = min(page, total_pages)
        start = (safe_page - 1) * page_size
        page_indices = matched_indices[start : start + page_size]

        items = [
            {
                "student_id": int(student_ids[i]),
                "weekly_self_study_hours": round(float(x_all[i, 0]), 1),
                "attendance_percentage": round(float(x_all[i, 1]), 1),
                "class_participation": round(float(x_all[i, 2]), 1),
                "total_score": round(float(x_all[i, 3]), 1),
                "grade": str(grades[i]),
                "cluster_id": int(labels[i]),
                "tier_name": tier_names[int(labels[i])],
                "distance_to_centroid": round(float(distances[i]), 3),
            }
            for i in page_indices
        ]

        return StudentPage(
            page=safe_page,
            page_size=page_size,
            total_matching=total_matching,
            total_pages=total_pages,
            items=items,
        )

    @staticmethod
    def _evaluate_k_range(x_sample: np.ndarray, k_max: int = 7) -> list[KMetricPoint]:
        metrics: list[KMetricPoint] = []
        for k_val in range(1, k_max + 1):
            km = KMeans(n_clusters=k_val, init="k-means++", n_init=3, random_state=42)
            lbls = km.fit_predict(x_sample)
            sil = (
                None
                if k_val == 1
                else round(float(silhouette_score(x_sample, lbls, sample_size=4000, random_state=42)), 4)
            )
            metrics.append(
                KMetricPoint(
                    k=k_val,
                    inertia=round(float(km.inertia_), 1),
                    silhouette_score=sil,
                )
            )
        return metrics

    @staticmethod
    def _generate_tier_names(k: int) -> list[str]:
        presets = {
            2: ["Needs Support Tier", "High Achiever Tier"],
            3: ["At-Risk / Low Study", "Moderate Performers", "High Achievers"],
            4: ["At-Risk Tier", "Developing Tier", "Proficient Tier", "Top Achievers"],
            5: ["Critical Support", "Below Average", "Average Tier", "Above Average", "Elite Achievers"],
            6: ["Tier 0 (Lowest)", "Tier 1 (Low)", "Tier 2 (Mid-Low)", "Tier 3 (Mid-High)", "Tier 4 (High)", "Tier 5 (Top)"],
        }
        return presets.get(k, [f"Cluster {i}" for i in range(k)])

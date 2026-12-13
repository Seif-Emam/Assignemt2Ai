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

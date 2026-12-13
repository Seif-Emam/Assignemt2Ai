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
        try:
            IrisKMeansServer(
                web_root=WEB_ROOT,
                train_uc=train_uc,
                categorize_uc=categorize_uc,
                session=session,
                host=args.host,
                port=args.port,
            ).serve_forever()
        except RuntimeError as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()

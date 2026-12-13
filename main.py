"""Composition Root & Entrypoint for Student Performance Analytics & K-Means App."""

from __future__ import annotations

import argparse
from pathlib import Path

from domain import (
    AnalyticsSession,
    CategorizeStudentUseCase,
    QueryStudentsUseCase,
    RunStudentAnalysisUseCase,
)
from server import StudentAnalyticsServer
from student_analytics import PandasSklearnStudentEngine

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "student_performance.csv"
WEB_ROOT = PROJECT_ROOT / "web"


def build_app(
    dataset_path: Path = DATASET_PATH,
) -> tuple[
    RunStudentAnalysisUseCase,
    CategorizeStudentUseCase,
    QueryStudentsUseCase,
    AnalyticsSession,
]:
    """Wire Clean Architecture layers via Dependency Injection."""
    session = AnalyticsSession()
    engine = PandasSklearnStudentEngine(dataset_path)

    run_analysis = RunStudentAnalysisUseCase(engine=engine, session=session)
    categorize_student = CategorizeStudentUseCase(engine=engine, session=session)
    query_students = QueryStudentsUseCase(engine=engine, session=session)
    return run_analysis, categorize_student, query_students, session


def print_cli_summary(result_dict: dict) -> None:
    eda = result_dict["analytics"]
    print("\n" + "=" * 74)
    print(" Student Performance Analytics & K-Means Clustering (100% Real Data)")
    print("=" * 74)
    print(
        f" Dataset      : {eda['dataset_name']} | "
        f"Records={eda['total_records']:,} | Missing={eda['missing_values']} | Duplicates={eda['duplicate_rows']}"
    )
    print(
        f" Model Config : K={result_dict['k']} | Features={result_dict['feature_set_used']} "
        f"| Scaler={result_dict['scaler_used']} | Fit={result_dict['training_seconds']}s"
    )
    print(
        f" Metrics      : Silhouette={result_dict['silhouette_score']} | "
        f"Inertia={result_dict['inertia']:,.1f} | "
        f"Purity={round(result_dict['purity_accuracy'] * 100, 1)}% | "
        f"ARI={result_dict['adjusted_rand_index']}"
    )
    print("-" * 74)
    for prof in result_dict["cluster_profiles"]:
        c = prof["centroid_original"]
        print(
            f" Cluster {prof['cluster_id']} [{prof['tier_name']:<20}] "
            f"{prof['student_count']:>7,} ({prof['percentage']:>5.1f}%) | "
            f"Dom Grade={prof['dominant_grade']} | "
            f"Study={c['weekly_self_study_hours']}h | Score={c['total_score']}"
        )
    print("=" * 74 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Student Performance Real-Data Analytics & K-Means Dashboard."
    )
    parser.add_argument("--k", type=int, default=3, help="Number of K-Means clusters (default: 3)")
    parser.add_argument(
        "--scaler",
        choices=["standard", "minmax", "robust", "raw"],
        default="standard",
        help="Feature scaler (default: standard)",
    )
    parser.add_argument(
        "--features",
        choices=["performance", "all"],
        default="performance",
        help="Feature set: performance (study+score) or all (4 features)",
    )
    parser.add_argument("--no-serve", action="store_true", help="Print CLI analysis only without HTTP server.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_analysis, categorize_student, query_students, session = build_app()

    result = run_analysis.execute(
        k=args.k,
        scaler_key=args.scaler,
        feature_set=args.features,
    )
    print_cli_summary(result.to_dict())

    if not args.no_serve:
        StudentAnalyticsServer(
            web_root=WEB_ROOT,
            run_analysis=run_analysis,
            categorize_student=categorize_student,
            query_students=query_students,
            session=session,
            host=args.host,
            port=args.port,
        ).serve_forever()


if __name__ == "__main__":
    main()

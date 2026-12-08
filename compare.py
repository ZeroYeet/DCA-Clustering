from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from tabulate import tabulate

from benchmark_data import (
    load_csv_file,
    load_csv_file_with_feature_names,
    sample_indices_preserving_clusters,
)
from feature_selection import apply_feature_subset, prompt_for_feature_subset
from model.dca import hard_mssc_objective, ip_dca
from model.fcm import fuzzy_c_means
from model.kmeans import kmeans


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
METRIC_SAMPLE_LIMIT = 2000

ProgressCallback = Callable[[str, int, int], None]


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def show_progress(
    completed: int,
    total: int,
    dataset_name: str,
    algorithm: str,
    start_time: float,
) -> None:
    elapsed = time.perf_counter() - start_time
    eta = (
        format_duration(elapsed / completed * (total - completed))
        if completed
        else "--:--"
    )
    fraction = completed / total
    bar_width = 30
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)
    sys.stdout.write(
        f"\r[{bar}] {fraction:6.1%} | {dataset_name} | {algorithm} | ETA {eta}"
    )
    sys.stdout.flush()
    if completed == total:
        sys.stdout.write("\n")


def _score_clustering(
    features: np.ndarray,
    labels: np.ndarray,
    true_labels: np.ndarray | None,
    *,
    random_state: int,
) -> tuple[int, float | None, float | None, float | None]:
    cluster_count = len(np.unique(labels))
    davies_bouldin = None
    silhouette = None
    ari = None

    if 1 < cluster_count < len(labels):
        davies_bouldin = float(davies_bouldin_score(features, labels))

    sample_size = min(METRIC_SAMPLE_LIMIT, len(labels))
    if sample_size < len(labels):
        sample_indices = sample_indices_preserving_clusters(
            labels,
            sample_size,
            random_state,
        )
    else:
        sample_indices = np.arange(len(labels))

    if sample_indices is not None:
        sampled_labels = labels[sample_indices]
        if 1 < len(np.unique(sampled_labels)) < len(sampled_labels):
            silhouette = float(
                silhouette_score(features[sample_indices], sampled_labels)
            )
    if true_labels is not None:
        ari = float(adjusted_rand_score(true_labels, labels))

    return cluster_count, davies_bouldin, silhouette, ari


def evaluate_dataset(
    dataset_path: Path,
    *,
    target_column: str | None = None,
    has_header: bool | None = None,
    include_target: bool = True,
    n_clusters: int | None = None,
    n_init: int = 10,
    t: float = 10.0,
    fuzziness: float = 2.0,
    max_iter: int = 1000,
    tol: float = 1e-6,
    random_state: int = 42,
    vns_init: bool = True,
    progress_callback: ProgressCallback | None = None,
    feature_indices: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Run DCA, K-means, and FCM on the same preprocessed CSV dataset."""
    if n_init <= 0:
        raise ValueError("n_init must be positive")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if not np.isfinite(fuzziness) or fuzziness <= 1.0:
        raise ValueError("fuzziness must be finite and greater than 1")

    features, true_labels = load_csv_file(
        dataset_path,
        target_column=target_column,
        has_header=has_header,
        include_target=include_target,
    )
    features = apply_feature_subset(features, feature_indices)
    if n_clusters is None:
        if true_labels is None:
            raise ValueError("n_clusters is required when the dataset has no target")
        n_clusters = len(np.unique(true_labels))
    if not 2 <= n_clusters <= len(features):
        raise ValueError("n_clusters must be in [2, n_samples]")

    dca_progress_callback = None
    if progress_callback is not None:
        def dca_progress_callback(completed: int, total: int) -> None:
            progress_callback("DCA", completed, total)

    dca_start = time.perf_counter()
    dca_result = ip_dca(
        features,
        n_clusters=n_clusters,
        t=t,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        n_init=n_init,
        progress_callback=dca_progress_callback,
        vns_init=vns_init,
    )
    dca_runtime = time.perf_counter() - dca_start

    kmeans_start = time.perf_counter()
    best_kmeans = None
    for init_index in range(n_init):
        result = kmeans(
            features,
            k=n_clusters,
            max_iter=max_iter,
            random_state=random_state + init_index,
        )
        if best_kmeans is None or result["inertia"] < best_kmeans["inertia"]:
            best_kmeans = result
        if progress_callback is not None:
            progress_callback("KMeans", init_index + 1, n_init)
    kmeans_runtime = time.perf_counter() - kmeans_start
    if best_kmeans is None:
        raise RuntimeError("K-means did not produce a clustering solution")

    fcm_start = time.perf_counter()
    best_fcm = None
    for init_index in range(n_init):
        result = fuzzy_c_means(
            features,
            n_clusters,
            fuzziness=fuzziness,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state + init_index,
        )
        if best_fcm is None or result["objective"] < best_fcm["objective"]:
            best_fcm = result
        if progress_callback is not None:
            progress_callback("FCM", init_index + 1, n_init)
    fcm_runtime = time.perf_counter() - fcm_start
    if best_fcm is None:
        raise RuntimeError("FCM failed to produce a clustering solution")

    results = []
    for algorithm, labels, objective, runtime, iterations in (
        (
            "DCA",
            dca_result["labels"],
            dca_result["hard_mssc"],
            dca_runtime,
            dca_result["iterations"],
        ),
        (
            "KMeans",
            best_kmeans["labels"],
            best_kmeans["inertia"],
            kmeans_runtime,
            best_kmeans["iterations"],
        ),
        (
            "FCM",
            best_fcm["labels"],
            hard_mssc_objective(features, best_fcm["labels"]),
            fcm_runtime,
            best_fcm["iterations"],
        ),
    ):
        cluster_count, davies_bouldin, silhouette, ari = _score_clustering(
            features,
            labels,
            true_labels,
            random_state=random_state,
        )
        results.append(
            {
                "dataset": dataset_path.name,
                "algorithm": algorithm,
                "samples": len(features),
                "features": features.shape[1],
                "clusters": cluster_count,
                "mssc": float(objective),
                "davies_bouldin": davies_bouldin,
                "silhouette": silhouette,
                "ari": ari,
                "runtime_seconds": runtime,
                "iterations": iterations,
            }
        )
    return results


def print_results(results: list[dict[str, Any]]) -> None:
    columns = (
        ("dataset", "Dataset"),
        ("algorithm", "Algorithm"),
        ("samples", "Samples"),
        ("clusters", "Clusters"),
        ("mssc", "MSSC"),
        ("davies_bouldin", "Davies-Bouldin"),
        ("silhouette", "Silhouette"),
        ("ari", "ARI"),
        ("runtime_seconds", "Runtime (s)"),
    )
    rows = [[result[key] for key, _ in columns] for result in results]
    print(
        tabulate(
            rows,
            headers=[title for _, title in columns],
            tablefmt="grid",
            floatfmt=".4f",
            missingval="N/A",
            numalign="right",
            stralign="left",
        )
    )


def save_csv(results: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    dataset_paths = sorted(DATA_DIR.glob("*.csv"))
    if not dataset_paths:
        raise FileNotFoundError(f"No CSV datasets found in {DATA_DIR}")

    parser = argparse.ArgumentParser(
        description="Compare DCA, K-means, and FCM on local CSV datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=(*[path.stem for path in dataset_paths], "all"),
        default="all",
        help="Dataset filename without .csv, or all datasets (default: all).",
    )
    parser.add_argument("--target-column")
    parser.add_argument(
        "--no-target",
        action="store_true",
        help="Use every CSV column as a feature; requires --n-clusters.",
    )
    parser.add_argument("--n-clusters", type=int)
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Treat the CSV as headerless.",
    )
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--t", type=float, default=10.0)
    parser.add_argument(
        "--fuzziness",
        type=float,
        default=2.0,
        help="FCM fuzzifier; must be greater than 1 (default: 2).",
    )
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-vns", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "CSV output path; defaults to results/"
            "<dataset>_dca_kmeans_fcm_comparison.csv."
        ),
    )
    args = parser.parse_args()

    if args.no_target and args.target_column is not None:
        parser.error("--target-column cannot be used with --no-target")
    if args.no_target and args.n_clusters is None:
        parser.error("--n-clusters is required with --no-target")
    if args.n_init <= 0:
        parser.error("--n-init must be positive")
    if args.max_iter <= 0:
        parser.error("--max-iter must be positive")
    if args.t <= 0:
        parser.error("--t must be positive")
    if not np.isfinite(args.fuzziness) or args.fuzziness <= 1.0:
        parser.error("--fuzziness must be finite and greater than 1")
    if args.tol < 0:
        parser.error("--tol must be non-negative")

    selected_paths = (
        dataset_paths
        if args.dataset == "all"
        else [path for path in dataset_paths if path.stem == args.dataset]
    )
    results = []
    total_progress = len(selected_paths) * 3 * args.n_init
    feature_indices_by_path: dict[Path, np.ndarray | None] = {}
    if sys.stdin.isatty():
        for path in selected_paths:
            (
                features,
                _,
                feature_names,
                feature_groups,
            ) = load_csv_file_with_feature_names(
                path,
                target_column=args.target_column,
                has_header=False if args.no_header else None,
                include_target=not args.no_target,
            )
            feature_indices_by_path[path] = prompt_for_feature_subset(
                features,
                feature_names,
                feature_groups=feature_groups,
            )

    progress_started = time.perf_counter()
    show_progress(0, total_progress, selected_paths[0].name, "DCA", progress_started)
    for dataset_index, path in enumerate(selected_paths):
        feature_indices = feature_indices_by_path.get(path)

        def update_progress(
            algorithm: str,
            completed: int,
            _: int,
        ) -> None:
            algorithm_index = {"DCA": 0, "KMeans": 1, "FCM": 2}[algorithm]
            overall_completed = (
                dataset_index * 3 + algorithm_index
            ) * args.n_init + completed
            show_progress(
                overall_completed,
                total_progress,
                path.name,
                algorithm,
                progress_started,
            )

        results.extend(
            evaluate_dataset(
                path,
                target_column=args.target_column,
                has_header=False if args.no_header else None,
                include_target=not args.no_target,
                n_clusters=args.n_clusters,
                n_init=args.n_init,
                t=args.t,
                fuzziness=args.fuzziness,
                max_iter=args.max_iter,
                tol=args.tol,
                random_state=args.random_state,
                vns_init=not args.no_vns,
                progress_callback=update_progress,
                feature_indices=feature_indices,
            )
        )

    print_results(results)
    output_path = args.output or RESULTS_DIR / (
        f"{selected_paths[0].stem}_dca_kmeans_fcm_comparison.csv"
        if len(selected_paths) == 1
        else "dca_kmeans_fcm_comparison.csv"
    )
    save_csv(results, output_path)
    print(f"\nCSV exported to: {output_path}")


if __name__ == "__main__":
    main()

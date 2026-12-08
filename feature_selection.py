from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.decomposition import PCA


def rank_features_by_pca(
    features: np.ndarray,
    *,
    variance_threshold: float = 0.95,
) -> tuple[list[tuple[int, float]], int]:
    """Rank input columns by variance-weighted PCA loading contribution."""
    if features.ndim != 2 or not features.shape[1]:
        raise ValueError("features must be a 2D array with at least one column")
    if not 0 < variance_threshold <= 1:
        raise ValueError("variance_threshold must be in (0, 1]")

    pca = PCA(n_components=min(features.shape), svd_solver="full")
    pca.fit(features)
    component_weights = np.nan_to_num(
        pca.explained_variance_ratio_,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    importance = (pca.components_ ** 2).T @ component_weights
    total_importance = float(importance.sum())
    if not np.isfinite(total_importance) or total_importance <= 0:
        return [], 0

    importance /= total_importance
    ranked_indices = np.argsort(importance)[::-1]
    ranked = [
        (int(index), float(importance[index]))
        for index in ranked_indices
    ]
    cumulative_importance = np.cumsum([score for _, score in ranked])
    selected_count = int(
        np.searchsorted(cumulative_importance, variance_threshold) + 1
    )
    return ranked, selected_count


def prompt_for_feature_subset(
    features: np.ndarray,
    feature_names: Sequence[str],
    *,
    feature_groups: Sequence[int] | np.ndarray | None = None,
    input_func: Callable[[str], str] | None = None,
) -> np.ndarray | None:
    """Show PCA-ranked source columns and return their encoded columns if accepted."""
    if len(feature_names) != features.shape[1]:
        raise ValueError("feature_names must match the number of feature columns")
    if feature_groups is None:
        groups = np.arange(features.shape[1])
    else:
        groups = np.asarray(feature_groups)
        if groups.ndim != 1 or groups.size != features.shape[1]:
            raise ValueError("feature_groups must match the number of feature columns")
    group_ids, group_indices = np.unique(groups, return_inverse=True)
    if len(group_ids) < 2:
        return None

    ranked, _ = rank_features_by_pca(features)
    if not ranked:
        print("PCA không tìm thấy phương sai; sẽ giữ nguyên toàn bộ đặc trưng.")
        return None

    group_importance = np.zeros(len(group_ids), dtype=float)
    for index, importance in ranked:
        group_importance[group_indices[index]] += importance
    ranked_groups = np.argsort(group_importance)[::-1]
    cumulative_importance = np.cumsum(group_importance[ranked_groups])
    selected_count = int(np.searchsorted(cumulative_importance, 0.95) + 1)
    selected_groups = ranked_groups[:selected_count]
    selected_feature_ids = group_ids[selected_groups]

    print("\nCác cột đặc trưng PCA đề xuất (đạt ít nhất 95% mức đóng góp):")
    for rank, group_index in enumerate(selected_groups, start=1):
        source_index = int(np.flatnonzero(group_indices == group_index)[0])
        print(
            f"  {rank}. {feature_names[source_index]} "
            f"({group_importance[group_index]:.2%})"
        )
    print(f"Giữ lại {selected_count}/{len(group_ids)} cột đặc trưng.")

    read_input = input_func or input
    while True:
        answer = read_input("Chỉ dùng các đặc trưng trên? [c/k]: ").strip().casefold()
        if answer in {"c", "co", "có", "y", "yes"}:
            return np.flatnonzero(np.isin(groups, selected_feature_ids))
        if answer in {"k", "khong", "không", "n", "no", ""}:
            return None
        print("Vui lòng nhập 'c' (có) hoặc 'k' (không).")


def apply_feature_subset(
    features: np.ndarray,
    feature_indices: Sequence[int] | np.ndarray | None,
) -> np.ndarray:
    if feature_indices is None:
        return features
    indices = np.asarray(feature_indices)
    if (
        indices.ndim != 1
        or indices.size == 0
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= features.shape[1])
        or np.unique(indices).size != indices.size
    ):
        raise ValueError("feature_indices must be unique valid column indices")
    return features[:, indices]

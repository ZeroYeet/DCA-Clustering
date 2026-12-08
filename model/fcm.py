import numpy as np


def _squared_distances(X, centers):
    sample_count, feature_count = X.shape
    cluster_count = centers.shape[0]
    if feature_count == 0:
        raise ValueError("X must contain at least one feature")
    distances = np.empty((cluster_count, sample_count), dtype=float)
    origin = X[0]
    centered_X = X - origin
    centered_centers = centers - origin
    center_norms = np.einsum("cd,cd->c", centered_centers, centered_centers)
    chunk_size = max(1, min(sample_count, 2_000_000 // feature_count))

    for start in range(0, sample_count, chunk_size):
        end = min(start + chunk_size, sample_count)
        block = centered_centers @ centered_X[start:end].T
        block *= -2.0
        block += center_norms[:, None]
        block += np.einsum(
            "nd,nd->n",
            centered_X[start:end],
            centered_X[start:end],
        )[None, :]
        np.maximum(block, 0.0, out=block)
        distances[:, start:end] = block

    if not np.isfinite(distances).all():
        raise ValueError("Distances overflowed; scale the input features")
    return distances


def _memberships_from_distances(distances, fuzziness):
    zero_distance = distances == 0.0
    zero_counts = zero_distance.sum(axis=0)
    exact_match = zero_counts > 0
    memberships = np.zeros_like(distances)

    memberships[:, exact_match] = (
        zero_distance[:, exact_match] / zero_counts[exact_match]
    )
    nonzero = ~exact_match
    if np.any(nonzero):
        log_weights = -np.log(distances[:, nonzero]) / (fuzziness - 1.0)
        log_weights -= log_weights.max(axis=0, keepdims=True)
        weights = np.exp(log_weights)
        memberships[:, nonzero] = weights / weights.sum(axis=0, keepdims=True)

    return memberships


def _update_centers(X, memberships, fuzziness, previous_centers=None):
    weights = memberships**fuzziness
    weight_sums = weights.sum(axis=1)
    if previous_centers is None:
        centers = np.zeros((len(weights), X.shape[1]), dtype=float)
    else:
        centers = previous_centers.copy()
    np.divide(
        weights @ X,
        weight_sums[:, None],
        out=centers,
        where=weight_sums[:, None] > 0,
    )
    return centers


def fuzzy_c_means(
    X,
    n_clusters,
    *,
    fuzziness=2.0,
    max_iter=1000,
    tol=1e-6,
    random_state=42,
):
    """Cluster samples with fuzzy C-means and return hard labels and memberships."""
    data = np.asarray(X, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array")
    if not np.isfinite(data).all():
        raise ValueError("X must contain only finite values")
    if (
        not isinstance(n_clusters, (int, np.integer))
        or not 2 <= n_clusters <= data.shape[0]
    ):
        raise ValueError("n_clusters must be an integer in [2, n_samples]")
    if not np.isfinite(fuzziness) or fuzziness <= 1.0:
        raise ValueError("fuzziness must be finite and greater than 1")
    if not np.isfinite(1.0 / (fuzziness - 1.0)):
        raise ValueError("fuzziness is too close to 1")
    if not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative")

    rng = np.random.default_rng(random_state)
    memberships = rng.random((n_clusters, len(data)))
    memberships /= memberships.sum(axis=0, keepdims=True)
    centers = _update_centers(data, memberships, fuzziness)

    for iteration in range(1, max_iter + 1):
        distances = _squared_distances(data, centers)
        updated_memberships = _memberships_from_distances(distances, fuzziness)
        difference = np.linalg.norm(updated_memberships - memberships)
        memberships = updated_memberships
        centers = _update_centers(data, memberships, fuzziness, centers)
        if difference <= tol:
            break

    distances = _squared_distances(data, centers)
    objective = float((memberships**fuzziness * distances).sum())
    return {
        "labels": memberships.argmax(axis=0),
        "memberships": memberships,
        "centers": centers,
        "objective": objective,
        "iterations": iteration,
    }

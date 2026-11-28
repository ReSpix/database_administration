"""Метрики сходства, поиска и геометрии эмбеддингов."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


# ─────────────────────────── Базовые расстояния ───────────────────────────


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator == 0:
        return 0.0
    return float(np.dot(first, second) / denominator)


def cosine_matrix(queries: np.ndarray, database: np.ndarray | None = None) -> np.ndarray:
    """Матрица косинусных сходств Q × N (или N × N)."""
    queries = l2_normalize(queries)
    database = queries if database is None else l2_normalize(database)
    return queries @ database.T


def pairwise_cosine(matrix: np.ndarray) -> np.ndarray:
    """Верхний треугольник попарных косинусных сходств (без диагонали)."""
    similarity = cosine_matrix(matrix)
    indices = np.triu_indices(similarity.shape[0], k=1)
    return similarity[indices]


def pairwise_euclidean(matrix: np.ndarray, *, chunk_size: int = 256) -> np.ndarray:
    """Верхний треугольник попарных евклидовых расстояний.

    Считается чанками, чтобы не материализовать N×N×d (для 1000×384 это
    несколько гигабайт).
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    n = matrix.shape[0]
    squared_norms = (matrix**2).sum(axis=1)
    values: list[np.ndarray] = []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        block = (
            squared_norms[start:stop, None]
            + squared_norms[None, :]
            - 2.0 * matrix[start:stop] @ matrix.T
        )
        np.maximum(block, 0.0, out=block)
        block = np.sqrt(block)
        for row in range(stop - start):
            values.append(block[row, start + row + 1 :])
    return np.concatenate(values) if values else np.array([])


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    return 1.0 - cosine_similarity(first, second)


# ─────────────────────────── Поиск соседей ───────────────────────────


def top_k_indices(
    similarities: np.ndarray, k: int, *, exclude: int | None = None
) -> np.ndarray:
    """Индексы TOP-K по убыванию сходства; `exclude` — индекс самого запроса."""
    scores = np.asarray(similarities, dtype=np.float64).copy()
    if exclude is not None:
        scores[exclude] = -np.inf
    k = min(k, scores.size)
    return np.argsort(-scores)[:k]


def nearest_neighbors(
    query: np.ndarray,
    database: np.ndarray,
    k: int = 5,
    *,
    exclude: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    similarities = cosine_matrix(query.reshape(1, -1), database)[0]
    indices = top_k_indices(similarities, k, exclude=exclude)
    return indices, similarities[indices]


# ─────────────────────────── Метрики ранжирования ───────────────────────────


def precision_at_k(relevance: Sequence[bool], k: int) -> float:
    relevance = np.asarray(relevance, dtype=bool)
    if relevance.size == 0 or k <= 0:
        return 0.0
    return float(relevance[:k].sum() / min(k, relevance.size))


def recall_at_k(relevance: Sequence[bool], k: int) -> float:
    relevance = np.asarray(relevance, dtype=bool)
    total = int(relevance.sum())
    if total == 0:
        return 0.0
    return float(relevance[:k].sum() / total)


def ndcg_at_k(relevance: Sequence[bool], k: int) -> float:
    relevance = np.asarray(relevance, dtype=float)[:k]
    if relevance.size == 0 or relevance.sum() == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, relevance.size + 2))
    dcg = float((relevance * discounts).sum())
    ideal = np.ones(int(relevance.sum()))
    idcg = float((ideal * discounts[: ideal.size]).sum())
    return dcg / idcg if idcg else 0.0


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    relevance = np.asarray(relevance, dtype=bool)
    hits = np.flatnonzero(relevance)
    return float(1.0 / (hits[0] + 1)) if hits.size else 0.0


def average_precision(relevance: Sequence[bool]) -> float:
    relevance = np.asarray(relevance, dtype=bool)
    total = int(relevance.sum())
    if total == 0:
        return 0.0
    precisions = []
    hits = 0
    for index, value in enumerate(relevance):
        if value:
            hits += 1
            precisions.append(hits / (index + 1))
    return float(np.mean(precisions))


def topk_overlap(first: Iterable[int], second: Iterable[int], k: int = 10) -> float:
    first_set = set(list(first)[:k])
    second_set = set(list(second)[:k])
    if not first_set and not second_set:
        return 1.0
    return len(first_set & second_set) / len(first_set | second_set)


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(first) < 2:
        return float("nan")
    value = spearmanr(first, second).statistic
    return float(value) if np.isfinite(value) else float("nan")


# ─────────────────────────── Геометрия ───────────────────────────


def distribution_stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "p05": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
    }


def cosine_concentration(values: np.ndarray, threshold: float = 0.1) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    stats = distribution_stats(values)
    stats.update(
        {
            "fraction_abs_lt_threshold": float(np.mean(np.abs(values) < threshold)),
            "fraction_positive": float(np.mean(values > 0)),
            "fraction_gt_0_9": float(np.mean(values > 0.9)),
            "iqr": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
        }
    )
    return stats


def effective_rank(matrix: np.ndarray) -> float:
    """Participation ratio сингулярных чисел — мера реальной размерности."""
    matrix = np.asarray(matrix, dtype=np.float64)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular**2
    if energy.sum() == 0:
        return 0.0
    return float(energy.sum() ** 2 / (energy**2).sum())


def intrinsic_dimension(matrix: np.ndarray, variance: float = 0.9) -> int:
    """Число компонент, объясняющих заданную долю дисперсии.

    Для скорости используется randomized SVD и не более 128 компонент;
    если порог не достигнут, возвращается 128 (нижняя оценка).
    """
    from sklearn.decomposition import PCA

    matrix = np.asarray(matrix, dtype=np.float64)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    max_components = min(centered.shape[0], centered.shape[1]) - 1
    if max_components < 1:
        return 0
    components = min(max_components, 128)
    pca = PCA(n_components=components, random_state=42, svd_solver="randomized")
    pca.fit(centered)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    position = int(np.searchsorted(cumulative, variance) + 1)
    return min(position, components)


def cohens_d(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.size < 2 or second.size < 2:
        return float("nan")
    pooled = np.sqrt(
        ((first.size - 1) * first.var(ddof=1) + (second.size - 1) * second.var(ddof=1))
        / (first.size + second.size - 2)
    )
    if pooled == 0:
        return float("inf") if first.mean() != second.mean() else 0.0
    return float((first.mean() - second.mean()) / pooled)


def silhouette(matrix: np.ndarray, labels: Sequence[str]) -> float:
    from sklearn.metrics import silhouette_score

    labels = np.asarray(labels)
    if len(set(labels)) < 2 or len(labels) <= len(set(labels)):
        return float("nan")
    return float(silhouette_score(l2_normalize(matrix), labels, metric="cosine"))


def label_purity(
    matrix: np.ndarray, labels: Sequence[str], k: int = 5
) -> float:
    """Доля соседей с той же меткой (первый сосед — не сам объект)."""
    labels = np.asarray(labels)
    similarity = cosine_matrix(matrix)
    np.fill_diagonal(similarity, -np.inf)
    neighbours = np.argsort(-similarity, axis=1)[:, :k]
    matches = labels[neighbours] == labels[:, None]
    return float(matches.mean())


def between_group_variance_ratio(matrix: np.ndarray, labels: Sequence[str]) -> float:
    """Доля общей дисперсии, объясняемая группировкой (eta²)."""
    matrix = l2_normalize(matrix)
    labels = np.asarray(labels)
    overall = matrix.mean(axis=0)
    total = float(((matrix - overall) ** 2).sum())
    if total == 0:
        return 0.0
    between = 0.0
    for label in np.unique(labels):
        group = matrix[labels == label]
        between += group.shape[0] * float(((group.mean(axis=0) - overall) ** 2).sum())
    return between / total


# ─────────────────────────── Полный протокол поиска ───────────────────────────


def relevance_by_labels(
    query_labels: Sequence[str], database_labels: Sequence[str]
) -> np.ndarray:
    query_labels = np.asarray(query_labels)
    database_labels = np.asarray(database_labels)
    return query_labels[:, None] == database_labels[None, :]


def relevance_by_true_similarity(
    query_true: np.ndarray, database_true: np.ndarray, *, top_fraction: float = 0.1
) -> np.ndarray:
    similarity = cosine_matrix(query_true, database_true)
    k = max(1, int(round(database_true.shape[0] * top_fraction)))
    relevance = np.zeros_like(similarity, dtype=bool)
    for row in range(similarity.shape[0]):
        threshold = np.partition(similarity[row], -k)[-k]
        relevance[row] = similarity[row] >= threshold
    return relevance


def retrieval_report(
    query_vectors: np.ndarray,
    database_vectors: np.ndarray,
    relevance: np.ndarray,
    *,
    k_values: Sequence[int] = (1, 5, 10),
    query_true: np.ndarray | None = None,
    database_true: np.ndarray | None = None,
) -> dict[str, float]:
    """Усреднённые метрики ранжирования по всем запросам.

    `relevance` — внешняя разметка релевантности (например, совпадение
    архетипа или близость латентных предпочтений), а не производная от
    оцениваемых эмбеддингов.
    """
    similarity = cosine_matrix(query_vectors, database_vectors)
    true_similarity = (
        cosine_matrix(query_true, database_true)
        if query_true is not None and database_true is not None
        else None
    )
    report: dict[str, float] = {}
    for k in k_values:
        precisions, recalls, ndcgs, aps, rrs = [], [], [], [], []
        top_true_similarities: list[float] = []
        for row in range(similarity.shape[0]):
            order = np.argsort(-similarity[row])
            ordered_relevance = relevance[row][order]
            precisions.append(precision_at_k(ordered_relevance, k))
            recalls.append(recall_at_k(ordered_relevance, k))
            ndcgs.append(ndcg_at_k(ordered_relevance, k))
            aps.append(average_precision(ordered_relevance))
            rrs.append(reciprocal_rank(ordered_relevance))
            if true_similarity is not None:
                top_true_similarities.append(
                    float(true_similarity[row, order[:k]].mean())
                )
        report[f"precision@{k}"] = float(np.mean(precisions))
        report[f"recall@{k}"] = float(np.mean(recalls))
        report[f"ndcg@{k}"] = float(np.mean(ndcgs))
        report[f"map@{k}"] = float(np.mean(aps))
        report[f"mrr@{k}"] = float(np.mean(rrs))
        if top_true_similarities:
            report[f"mean_true_similarity@{k}"] = float(
                np.mean(top_true_similarities)
            )
    return report


def random_relevance_baseline(relevance: np.ndarray, k: int = 5) -> float:
    """Ожидаемая precision@k при случайном ранжировании."""
    return float(np.mean(relevance.mean(axis=1)))


def top1_stability(
    full_vectors: np.ndarray,
    subset_vectors: np.ndarray,
    query_vectors: np.ndarray,
    *,
    k: int = 1,
) -> float:
    """Доля запросов, у которых TOP-k не изменился при усечении базы."""
    full = cosine_matrix(query_vectors, full_vectors)
    subset = cosine_matrix(query_vectors, subset_vectors)
    full_top = np.argsort(-full, axis=1)[:, :k]
    subset_top = np.argsort(-subset, axis=1)[:, :k]
    matches = [
        len(set(full_top[row]) & set(subset_top[row])) / k
        for row in range(full_top.shape[0])
    ]
    return float(np.mean(matches))

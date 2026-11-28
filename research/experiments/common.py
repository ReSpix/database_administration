"""Общие данные и протокол оценки для экспериментов."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from research.config import (
    K_VALUES,
    N_DB,
    N_QUERIES,
    N_TRAIN,
    REPORTS_DIR,
    SEED,
)
from research.embedding_models import BaseTextEncoder
from research.metrics import (
    between_group_variance_ratio,
    cohens_d,
    cosine_concentration,
    cosine_matrix,
    distribution_stats,
    effective_rank,
    intrinsic_dimension,
    label_purity,
    pairwise_cosine,
    pairwise_euclidean,
    relevance_by_labels,
    relevance_by_true_similarity,
    retrieval_report,
    silhouette,
)
from research.profiles import UserProfile, generate_dataset, true_weight_matrix


@dataclass
class ExperimentData:
    train: list[UserProfile]
    database: list[UserProfile]
    queries: list[UserProfile]

    @property
    def database_labels(self) -> list[str]:
        return [profile.cohort for profile in self.database]

    @property
    def query_labels(self) -> list[str]:
        return [profile.cohort for profile in self.queries]

    @property
    def database_true(self) -> np.ndarray:
        return true_weight_matrix(self.database)

    @property
    def query_true(self) -> np.ndarray:
        return true_weight_matrix(self.queries)


def build_data(*, extras: bool = False) -> ExperimentData:
    """Одинаковые train/DB/query выборки для всех моделей.

    Диапазоны ID не пересекаются, поэтому запрос никогда не совпадает
    с пользователем из базы.
    """
    return ExperimentData(
        train=generate_dataset(
            N_TRAIN, seed=SEED, start_id=1, extras=extras
        ),
        database=generate_dataset(
            N_DB, seed=SEED, start_id=100_000, extras=extras
        ),
        queries=generate_dataset(
            N_QUERIES, seed=SEED, start_id=200_000, extras=extras
        ),
    )


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_json(payload, name: str) -> Path:
    path = REPORTS_DIR / f"{name}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, ensure_ascii=False, indent=2)
    return path


def load_json(name: str):
    with (REPORTS_DIR / f"{name}.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def save_npz(name: str, **arrays) -> Path:
    path = REPORTS_DIR / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    return path


def load_npz(name: str):
    return np.load(REPORTS_DIR / f"{name}.npz")


def geometry_report(
    matrix: np.ndarray,
    labels: Sequence[str],
    *,
    max_pairs: int = 1000,
    compute_intrinsic: bool = True,
) -> dict[str, float]:
    """Геометрические характеристики выборки эмбеддингов."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[0] > max_pairs:
        indices = np.linspace(0, matrix.shape[0] - 1, max_pairs).astype(int)
        matrix = matrix[indices]
        labels = [labels[index] for index in indices]

    labels = np.asarray(labels)
    similarity = cosine_matrix(matrix)
    upper = np.triu_indices(matrix.shape[0], k=1)
    pair_similarity = similarity[upper]
    same_mask = labels[upper[0]] == labels[upper[1]]
    same = pair_similarity[same_mask]
    different = pair_similarity[~same_mask]

    stats = cosine_concentration(pair_similarity)
    result = {
        "n": int(matrix.shape[0]),
        "cosine_mean": stats["mean"],
        "cosine_std": stats["std"],
        "cosine_p05": stats["p05"],
        "cosine_p95": stats["p95"],
        "cosine_fraction_abs_lt_0.1": stats["fraction_abs_lt_threshold"],
        "cosine_fraction_positive": stats["fraction_positive"],
        "same_cohort_mean": float(same.mean()) if same.size else float("nan"),
        "different_cohort_mean": float(different.mean()) if different.size else float("nan"),
        "same_cohort_std": float(same.std()) if same.size else float("nan"),
        "different_cohort_std": float(different.std()) if different.size else float("nan"),
        "cohort_gap": (
            float(same.mean() - different.mean()) if same.size and different.size else float("nan")
        ),
        "cohort_cohens_d": cohens_d(same, different),
        "silhouette_cohort": silhouette(matrix, labels),
        "purity_cohort@5": label_purity(matrix, labels, k=5),
        "between_group_cohort": between_group_variance_ratio(matrix, labels),
        "effective_rank": effective_rank(matrix),
        "norm_mean": float(np.linalg.norm(matrix, axis=1).mean()),
        "norm_std": float(np.linalg.norm(matrix, axis=1).std()),
    }
    if compute_intrinsic and matrix.shape[1] > 2:
        result["intrinsic_dim_90"] = intrinsic_dimension(matrix, 0.90)
        result["intrinsic_dim_95"] = intrinsic_dimension(matrix, 0.95)
    return result


def evaluate_encoder(
    encoder,
    data: ExperimentData,
    *,
    k_values: Sequence[int] = K_VALUES,
    geometry_sample: int = 500,
) -> dict:
    """Полный отчёт по одной модели на общем протоколе."""
    started = time.perf_counter()
    database_vectors = encoder.encode(data.database)
    query_vectors = encoder.encode(data.queries)
    encode_seconds = time.perf_counter() - started

    started = time.perf_counter()
    similarity = cosine_matrix(query_vectors, database_vectors)
    order = np.argsort(-similarity, axis=1)
    search_seconds = time.perf_counter() - started

    database_labels = data.database_labels
    query_labels = data.query_labels
    relevance_labels = relevance_by_labels(query_labels, database_labels)
    relevance_true = relevance_by_true_similarity(
        data.query_true, data.database_true, top_fraction=0.1
    )

    report = {
        "name": getattr(encoder, "name", encoder.__class__.__name__),
        "kind": getattr(encoder, "kind", "unknown"),
        "dim": int(database_vectors.shape[1]),
        "encode_seconds_per_1000": float(encode_seconds * 1000 / len(data.database)),
        "search_seconds_per_query": float(search_seconds / len(data.queries)),
        "storage_kb_per_1000": float(database_vectors.shape[1] * 4 * 1000 / 1024),
        "random_precision@5_labels": float(relevance_labels.mean()),
        "random_precision@5_true": float(relevance_true.mean()),
        "mean_top5_label_purity": float(
            np.mean([np.mean(relevance_labels[row, order[row, :5]]) for row in range(len(data.queries))])
        ),
        "mean_top5_true_similarity": float(
            np.mean(
                [
                    np.mean(
                        cosine_matrix(
                            data.query_true[row : row + 1], data.database_true[order[row, :5]]
                        )
                    )
                    for row in range(len(data.queries))
                ]
            )
        ),
    }
    report.update(
        retrieval_report(
            query_vectors,
            database_vectors,
            relevance_labels,
            k_values=k_values,
            query_true=data.query_true,
            database_true=data.database_true,
        )
    )
    # Дублируем ключевые метрики с суффиксом, чтобы в таблице было видно,
    # что они посчитаны по внешней разметке архетипов.
    report["precision@5_labels"] = report["precision@5"]
    report["ndcg@5_labels"] = report["ndcg@5"]
    report.update(
        {
            f"true_{key}": value
            for key, value in retrieval_report(
                query_vectors,
                database_vectors,
                relevance_true,
                k_values=k_values,
                query_true=data.query_true,
                database_true=data.database_true,
            ).items()
        }
    )
    report.update(
        geometry_report(
            database_vectors,
            database_labels,
            max_pairs=geometry_sample,
            compute_intrinsic=True,
        )
    )
    explained = getattr(encoder, "explained_variance_ratio", None)
    if explained is not None and np.isfinite(explained):
        report["explained_variance_ratio"] = float(explained)
    if hasattr(encoder, "vocabulary_size"):
        report["vocabulary_size"] = int(encoder.vocabulary_size)
    if hasattr(encoder, "blocks"):
        report["blocks"] = dict(encoder.blocks)
    return report


def distribution_bundle(matrix: np.ndarray, labels: Sequence[str]) -> dict[str, np.ndarray]:
    """Попарные метрики и разбиение по совпадению архетипа."""
    labels = np.asarray(labels)
    cosine = pairwise_cosine(matrix)
    euclidean = pairwise_euclidean(matrix)
    upper = np.triu_indices(len(labels), k=1)
    same_mask = labels[upper[0]] == labels[upper[1]]
    return {
        "cosine": cosine,
        "euclidean": euclidean,
        "cosine_same": cosine[same_mask],
        "cosine_different": cosine[~same_mask],
        "euclidean_same": euclidean[same_mask],
        "euclidean_different": euclidean[~same_mask],
        "norms": np.linalg.norm(np.asarray(matrix, dtype=float), axis=1),
    }


def markdown_table(rows: Iterable[Mapping], columns: Sequence[str]) -> str:
    rows = list(rows)
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, separator]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)

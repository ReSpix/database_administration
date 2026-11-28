"""Cold start: пустой, минимальный и заполненный профиль + fallback-стратегии."""

from __future__ import annotations

import numpy as np

from research.config import SEED
from research.embedding_models import BaseTextEncoder, ExtendedTextEncoder
from research.metrics import (
    cosine_matrix,
    pairwise_cosine,
    relevance_by_labels,
)
from research.profiles import (
    COHORTS,
    cold_start_profiles,
    empty_profiles,
    true_weight_matrix,
)
from research.visualization import plot_cold_start

from research.experiments.common import build_data, save_json


def _centroid(vectors: np.ndarray) -> np.ndarray:
    centroid = vectors.mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm else centroid


def _evaluate_vectors(
    query_vectors: np.ndarray,
    query_labels: list[str],
    query_true: np.ndarray,
    database_vectors: np.ndarray,
    database_labels: list[str],
    database_true: np.ndarray,
    *,
    k: int = 5,
) -> dict[str, float]:
    similarity = cosine_matrix(query_vectors, database_vectors)
    order = np.argsort(-similarity, axis=1)
    precisions = []
    true_values = []
    nearest = []
    centroid_values = []
    for row, label in enumerate(query_labels):
        top = order[row, :k]
        precisions.append(np.mean([database_labels[index] == label for index in top]))
        true_values.append(
            float(cosine_matrix(query_true[row : row + 1], database_true[top])[0].mean())
        )
        nearest.append(float(similarity[row, top[0]]))
        cohort_indices = [
            index for index, db_label in enumerate(database_labels) if db_label == label
        ]
        if cohort_indices:
            centroid = _centroid(database_vectors[cohort_indices])
            centroid_values.append(
                float(cosine_matrix(query_vectors[row : row + 1], centroid.reshape(1, -1))[0, 0])
            )
    relevance = relevance_by_labels(query_labels, database_labels)
    return {
        "precision@5": float(np.mean(precisions)),
        "random_precision@5": float(relevance.mean()),
        "mean_true_similarity@5": float(np.mean(true_values)),
        "mean_nearest_cosine": float(np.mean(nearest)),
        "mean_similarity_to_cohort_centroid": float(np.mean(centroid_values)),
    }


def run() -> dict:
    data = build_data()
    encoder = BaseTextEncoder()
    database_vectors = encoder.encode(data.database)
    database_labels = data.database_labels
    database_true = data.database_true

    variants: dict[str, list] = {}
    for cohort_index, cohort in enumerate(COHORTS):
        profiles = cold_start_profiles(
            cohort, seed=SEED, start_id=8000 + cohort_index * 10
        )
        for name, profile in profiles.items():
            variants.setdefault(name, []).append(profile)

    metrics: dict[str, dict[str, float]] = {}
    vectors_by_variant: dict[str, np.ndarray] = {}
    extras_encoder = ExtendedTextEncoder(include_sensitive=False)
    for name, profiles in variants.items():
        # Пустой профиль с дополнительными характеристиками кодируем
        # расширенным текстом, иначе признаки просто игнорируются.
        encoder_for_variant = extras_encoder if name == "empty_with_extras" else encoder
        vectors = encoder_for_variant.encode(profiles)
        vectors_by_variant[name] = vectors
        labels = [profile.cohort for profile in profiles]
        truth = true_weight_matrix(profiles)
        metrics[name] = _evaluate_vectors(
            vectors, labels, truth, database_vectors, database_labels, database_true
        )
        metrics[name]["norm_mean"] = float(np.linalg.norm(vectors, axis=1).mean())
        print(
            f"{name:>18}: P@5={metrics[name]['precision@5']:.3f} "
            f"(random {metrics[name]['random_precision@5']:.3f}) "
            f"true_sim@5={metrics[name]['mean_true_similarity@5']:.3f}"
        )

    # Коллапс пустых профилей: текст различается только user_id.
    empties = empty_profiles(24, seed=SEED)
    empty_vectors = encoder.encode(empties)
    empty_pairwise = pairwise_cosine(empty_vectors)
    empty_norms = np.linalg.norm(encoder.encode_raw(empties), axis=1)

    # Fallback-стратегии для полностью пустого профиля.
    global_centroid = _centroid(database_vectors)
    fallback_metrics: dict[str, dict[str, float]] = {}

    empty_profiles_all = variants["empty"]
    empty_labels = [profile.cohort for profile in empty_profiles_all]
    empty_true = true_weight_matrix(empty_profiles_all)

    global_vectors = np.tile(global_centroid, (len(empty_profiles_all), 1))
    fallback_metrics["global_popularity"] = _evaluate_vectors(
        global_vectors, empty_labels, empty_true, database_vectors,
        database_labels, database_true,
    )

    cohort_centroids = []
    for profile in empty_profiles_all:
        indices = [
            index for index, label in enumerate(database_labels) if label == profile.cohort
        ]
        cohort_centroids.append(_centroid(database_vectors[indices]))
    cohort_vectors = np.vstack(cohort_centroids)
    fallback_metrics["declared_category_prior"] = _evaluate_vectors(
        cohort_vectors, empty_labels, empty_true, database_vectors,
        database_labels, database_true,
    )

    extras_vectors = extras_encoder.encode(variants["empty_with_extras"])
    fallback_metrics["extras_embedding"] = _evaluate_vectors(
        extras_vectors, empty_labels, empty_true, database_vectors,
        database_labels, database_true,
    )

    hybrid = 0.6 * cohort_vectors + 0.4 * extras_vectors
    fallback_metrics["hybrid_prior_plus_extras"] = _evaluate_vectors(
        hybrid, empty_labels, empty_true, database_vectors,
        database_labels, database_true,
    )

    # Для минимального профиля также проверим добавление категориального prior.
    minimal_profiles = variants["minimal"]
    minimal_labels = [profile.cohort for profile in minimal_profiles]
    minimal_true = true_weight_matrix(minimal_profiles)
    minimal_vectors = vectors_by_variant["minimal"]
    minimal_centroids = []
    for profile in minimal_profiles:
        indices = [
            index for index, label in enumerate(database_labels) if label == profile.cohort
        ]
        minimal_centroids.append(_centroid(database_vectors[indices]))
    fallback_metrics["minimal_plus_prior"] = _evaluate_vectors(
        0.5 * minimal_vectors + 0.5 * np.vstack(minimal_centroids),
        minimal_labels, minimal_true, database_vectors, database_labels, database_true,
    )

    for name, values in fallback_metrics.items():
        print(
            f"fallback {name:>28}: P@5={values['precision@5']:.3f} "
            f"true_sim@5={values['mean_true_similarity@5']:.3f}"
        )

    plot_cold_start(metrics)

    report = {
        "variants": {
            name: {
                "metrics": values,
                "history_size_mean": float(
                    np.mean([profile.history_size for profile in variants[name]])
                ),
            }
            for name, values in metrics.items()
        },
        "empty_collapse": {
            "pairwise_cosine_mean": float(empty_pairwise.mean()),
            "pairwise_cosine_min": float(empty_pairwise.min()),
            "pairwise_cosine_max": float(empty_pairwise.max()),
            "norms_mean": float(empty_norms.mean()),
            "norms_std": float(empty_norms.std()),
        },
        "fallback": fallback_metrics,
    }
    save_json(report, "cold_start")
    return report


if __name__ == "__main__":
    run()

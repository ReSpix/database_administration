"""Поиск похожих пользователей: TOP-K, масштабирование, стабильность."""

from __future__ import annotations

import dataclasses

import numpy as np

from research.embedding_models import BaseTextEncoder, make_encoder
from research.metrics import (
    cosine_matrix,
    pairwise_cosine,
    relevance_by_labels,
    retrieval_report,
    top1_stability,
)
from research.profiles import generate_dataset, generate_profile


def _top5_precision(query_vectors, database_vectors, query_labels, database_labels):
    similarity = cosine_matrix(query_vectors, database_vectors)
    order = np.argsort(-similarity, axis=1)
    return float(
        np.mean(
            [
                np.mean([database_labels[index] == query_labels[row] for index in order[row, :5]])
                for row in range(len(query_labels))
            ]
        )
    )


def test_top5_among_50_users():
    """Новый пользователь должен находить единомышленников среди 50 профилей."""
    cohorts = ["pizza", "burger", "sushi", "healthy", "georgian"]
    database = generate_dataset(50, seed=321, start_id=70_000, cohorts=cohorts)
    query = generate_profile(999_999, "pizza", seed=321)
    encoder = BaseTextEncoder()
    database_vectors = encoder.encode(database)
    query_vector = encoder.encode([query])
    database_labels = [profile.cohort for profile in database]
    precision = _top5_precision(query_vector, database_vectors, ["pizza"], database_labels)
    random_precision = 1.0 / len(cohorts)
    assert precision >= 0.6
    assert precision > 2 * random_precision


def test_similar_preferences_are_closer_than_different(database_vectors, database_labels):
    pairwise = pairwise_cosine(database_vectors)
    labels = np.asarray(database_labels)
    upper = np.triu_indices(len(labels), k=1)
    same = pairwise[labels[upper[0]] == labels[upper[1]]]
    different = pairwise[labels[upper[0]] != labels[upper[1]]]
    assert same.mean() > different.mean() + 0.01
    assert same.mean() - different.mean() < 0.3  # эффект есть, но он не абсолютный


def test_scaling_improves_precision_and_stabilizes(
    database_vectors, query_vectors, database_labels, query_labels
):
    sizes = [20, 40, 80, 120]
    precisions = []
    for size in sizes:
        precisions.append(
            _top5_precision(
                query_vectors,
                database_vectors[:size],
                query_labels,
                database_labels[:size],
            )
        )
    # Больше база — больше шансов найти хорошего соседа; допускаем шум 0.05.
    for previous, current in zip(precisions, precisions[1:]):
        assert current >= previous - 0.05
    assert precisions[-1] > 0.7
    assert top1_stability(database_vectors, database_vectors[:80], query_vectors, k=1) > 0.7
    assert top1_stability(database_vectors, database_vectors, query_vectors, k=1) == 1.0


def test_identical_preferences_with_different_ids():
    """Одинаковая история должна давать почти одинаковый вектор."""
    source = generate_profile(1, "pizza", seed=42)
    copies = [dataclasses.replace(source, user_id=1000 + index) for index in range(6)]
    with_id = BaseTextEncoder().encode(copies)
    without_id = make_encoder("base_no_id").encode(copies)
    assert pairwise_cosine(with_id).mean() > 0.9
    assert pairwise_cosine(without_id).mean() > 0.999


def test_different_preferences_are_less_similar():
    encoder = BaseTextEncoder()
    pizza = generate_profile(1, "pizza", seed=42)
    pizza_copy = dataclasses.replace(pizza, user_id=2)
    sushi = generate_profile(3, "sushi", seed=42)
    vectors = encoder.encode([pizza, pizza_copy, sushi])
    similarity = cosine_matrix(vectors)
    assert similarity[0, 1] > similarity[0, 2] + 0.01


def test_encoding_is_deterministic(database_profiles):
    encoder = BaseTextEncoder()
    first = encoder.encode(database_profiles[:20])
    second = encoder.encode(database_profiles[:20])
    assert np.array_equal(first, second)


def test_search_excludes_self_and_is_stable(database_vectors):
    query = database_vectors[0]
    similarity = cosine_matrix(query.reshape(1, -1), database_vectors)[0]
    assert np.isclose(similarity[0], 1.0, atol=1e-5)
    order = np.argsort(-similarity)
    assert order[0] == 0
    neighbours = np.argsort(-similarity)[1:11]
    repeat = np.argsort(-cosine_matrix(query.reshape(1, -1), database_vectors)[0])[1:11]
    assert np.array_equal(neighbours, repeat)


def test_relevance_report_matches_manual_precision(
    database_vectors, query_vectors, database_labels, query_labels
):
    relevance = relevance_by_labels(query_labels, database_labels)
    report = retrieval_report(query_vectors, database_vectors, relevance, k_values=(5,))
    manual = _top5_precision(query_vectors, database_vectors, query_labels, database_labels)
    assert np.isclose(report["precision@5"], manual, atol=1e-6)
    assert report["precision@5"] > 5 * float(relevance.mean())

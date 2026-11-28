"""Геометрия пространства эмбеддингов: нормы, косинусы, вырождение, треугольник."""

from __future__ import annotations

import numpy as np

from research.config import BASE_DIM, STATED_DIM
from research.metrics import (
    cohens_d,
    cosine_matrix,
    pairwise_cosine,
    pairwise_euclidean,
)
from research.profiles import triangle_profiles


def test_production_dimension_is_384_not_378(database_vectors):
    """Фактическая модель даёт 384 измерения, а не 378 из задания."""
    assert BASE_DIM == 384
    assert STATED_DIM == 378
    assert database_vectors.shape[1] == BASE_DIM
    assert database_vectors.shape[1] != STATED_DIM


def test_vectors_are_finite_and_nonzero(base_encoder, database_profiles):
    raw = base_encoder.encode_raw(database_profiles)
    assert np.isfinite(raw).all()
    norms = np.linalg.norm(raw, axis=1)
    assert (norms > 0).all()
    assert float(norms.mean()) > 0.5


def test_cosine_is_symmetric_and_self_similarity_is_one(database_vectors):
    similarity = cosine_matrix(database_vectors[:20])
    assert np.allclose(similarity, similarity.T, atol=1e-6)
    diagonal = np.diag(similarity)
    assert np.allclose(diagonal, 1.0, atol=1e-5)


def test_l2_normalization_does_not_change_cosine(base_encoder, database_profiles):
    raw = base_encoder.encode_raw(database_profiles[:40])
    normalized = base_encoder.encode(database_profiles[:40])
    delta = np.abs(cosine_matrix(raw) - cosine_matrix(normalized)).max()
    assert delta < 1e-5
    assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0, atol=1e-6)


def test_no_practically_identical_embeddings(database_vectors):
    """Разные пользователи не должны схлопываться в один вектор."""
    rounded = np.round(database_vectors, decimals=5)
    unique = len({tuple(row) for row in rounded})
    assert unique / len(rounded) > 0.98
    pairwise = pairwise_cosine(database_vectors)
    assert float(np.mean(pairwise > 0.999)) < 0.01


def test_norms_are_not_constant(base_encoder, database_profiles):
    norms = np.linalg.norm(base_encoder.encode_raw(database_profiles), axis=1)
    assert float(norms.std()) > 0.01
    assert float(norms.max() - norms.min()) > 0.01


def test_embeddings_are_concentrated_not_orthogonal(database_vectors, database_labels):
    """Проверка гипотезы об ортогональности.

    Ожидание «почти ортогональных» векторов не подтверждается: общий
    шаблон профиля делает векторы коллинеарными. Тест фиксирует это
    свойство, чтобы его нельзя было незаметно «починить» порогом.
    """
    pairwise = pairwise_cosine(database_vectors)
    assert float(np.mean(np.abs(pairwise) < 0.1)) < 0.1
    assert float(pairwise.mean()) > 0.5
    assert float(pairwise.std()) < 0.2

    labels = np.asarray(database_labels)
    upper = np.triu_indices(len(labels), k=1)
    same = pairwise[labels[upper[0]] == labels[upper[1]]]
    different = pairwise[labels[upper[0]] != labels[upper[1]]]
    assert same.mean() > different.mean() + 0.01
    assert cohens_d(same, different) > 0.3


def test_euclidean_distances_are_consistent_with_cosine(database_vectors):
    cosine = pairwise_cosine(database_vectors[:60])
    euclidean = pairwise_euclidean(database_vectors[:60])
    # Для нормированных векторов d² = 2 - 2cos.
    normalized = database_vectors[:60] / np.linalg.norm(
        database_vectors[:60], axis=1, keepdims=True
    )
    expected = np.sqrt(np.maximum(2.0 - 2.0 * cosine, 0.0))
    observed = pairwise_euclidean(normalized)
    assert np.allclose(observed, expected, atol=1e-5)
    assert np.isfinite(euclidean).all()


def test_triangle_is_balanced_and_not_orthogonal():
    """A/B/C делят по одной категории, поэтому пары должны быть равноудалены."""
    from research.embedding_models import BaseTextEncoder

    profiles = triangle_profiles()
    vectors = BaseTextEncoder().encode(profiles)
    similarity = cosine_matrix(vectors)
    pairs = np.array([similarity[0, 1], similarity[1, 2], similarity[0, 2]])
    assert pairs.min() > 0.8
    assert pairs.max() - pairs.min() < 0.1
    assert pairs.std() > 0.001  # модель всё же различает пары, а не выдаёт одно и то же
    distances = 1.0 - similarity
    assert np.isfinite(distances).all()
    assert (distances >= -1e-6).all() and (distances <= 2.0 + 1e-6).all()
    # Угловое расстояние sqrt(2-2cos) — метрика, для неё треугольник обязан
    # выполняться; обычное 1-cos им не является.
    angular = np.sqrt(np.maximum(2.0 - 2.0 * similarity, 0.0))
    assert angular[0, 2] <= angular[0, 1] + angular[1, 2] + 1e-6

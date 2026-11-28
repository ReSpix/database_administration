"""Cold start: пустой, минимальный и заполненный профиль."""

from __future__ import annotations

import numpy as np

from research.embedding_models import BaseTextEncoder, ExtendedTextEncoder
from research.metrics import cosine_matrix, pairwise_cosine
from research.profiles import (
    COHORTS,
    cold_start_profiles,
    empty_profiles,
    profile_text,
)


def _precision_at_5(query_vectors, query_labels, database_vectors, database_labels):
    similarity = cosine_matrix(query_vectors, database_vectors)
    order = np.argsort(-similarity, axis=1)
    return float(
        np.mean(
            [
                np.mean(
                    [database_labels[index] == query_labels[row] for index in order[row, :5]]
                )
                for row in range(len(query_labels))
            ]
        )
    )


def _centroid(vectors):
    centroid = np.asarray(vectors).mean(axis=0)
    return centroid / np.linalg.norm(centroid)


def _collect_variants():
    variants = {}
    for index, cohort in enumerate(COHORTS):
        profiles = cold_start_profiles(cohort, seed=123, start_id=8000 + index * 10)
        for name, profile in profiles.items():
            variants.setdefault(name, []).append(profile)
    return variants


def test_empty_profiles_collapse(base_encoder):
    """Пустой профиль почти неразличим: текст отличается только user_id."""
    empties = empty_profiles(12, seed=123)
    vectors = base_encoder.encode(empties)
    pairwise = pairwise_cosine(vectors)
    assert pairwise.mean() > 0.95
    assert pairwise.min() > 0.9
    assert np.isfinite(vectors).all()
    texts = {profile_text(profile) for profile in empties}
    assert len(texts) == len(empties)


def test_empty_profile_is_not_discriminative(
    base_encoder, database_profiles, database_vectors, database_labels
):
    variants = _collect_variants()
    empty = variants["empty"]
    labels = [profile.cohort for profile in empty]
    vectors = base_encoder.encode(empty)
    precision = _precision_at_5(vectors, labels, database_vectors, database_labels)
    random_precision = 1.0 / len(COHORTS)
    assert precision <= random_precision + 0.2


def test_minimal_and_one_order_profiles_are_usable(
    base_encoder, database_vectors, database_labels
):
    variants = _collect_variants()
    for name, threshold in (("minimal", 0.3), ("one_order", 0.5)):
        profiles = variants[name]
        labels = [profile.cohort for profile in profiles]
        precision = _precision_at_5(
            base_encoder.encode(profiles), labels, database_vectors, database_labels
        )
        assert precision >= threshold, f"{name}: precision@5={precision:.3f}"


def test_category_prior_beats_global_popularity(
    base_encoder, database_profiles, database_vectors, database_labels
):
    variants = _collect_variants()
    empty = variants["empty"]
    labels = [profile.cohort for profile in empty]
    random_precision = 1.0 / len(COHORTS)

    global_centroid = _centroid(database_vectors)
    global_vectors = np.tile(global_centroid, (len(empty), 1))
    global_precision = _precision_at_5(
        global_vectors, labels, database_vectors, database_labels
    )

    centroids = []
    for profile in empty:
        indices = [
            index for index, label in enumerate(database_labels) if label == profile.cohort
        ]
        centroids.append(_centroid(database_vectors[indices]))
    prior_precision = _precision_at_5(
        np.vstack(centroids), labels, database_vectors, database_labels
    )

    assert prior_precision > 0.5
    assert prior_precision > global_precision + 0.2
    assert prior_precision > random_precision + 0.3


def test_history_increases_similarity_to_cohort_centroid(
    base_encoder, database_vectors, database_labels
):
    variants = _collect_variants()
    values = {}
    for name in ("empty", "minimal", "one_order", "few_orders", "full_history"):
        profiles = variants[name]
        vectors = base_encoder.encode(profiles)
        similarities = []
        for row, profile in enumerate(profiles):
            indices = [
                index for index, label in enumerate(database_labels) if label == profile.cohort
            ]
            centroid = _centroid(database_vectors[indices])
            similarities.append(float(cosine_matrix(vectors[row : row + 1], centroid.reshape(1, -1))[0, 0]))
        values[name] = float(np.mean(similarities))

    assert values["one_order"] > values["empty"] + 0.03
    assert values["full_history"] > values["empty"] + 0.05
    assert values["full_history"] > values["minimal"]


def test_extras_make_empty_profile_usable(
    base_encoder, database_vectors, database_labels
):
    variants = _collect_variants()
    empty = variants["empty"]
    extras = variants["empty_with_extras"]
    labels = [profile.cohort for profile in empty]

    empty_precision = _precision_at_5(
        base_encoder.encode(empty), labels, database_vectors, database_labels
    )
    extras_precision = _precision_at_5(
        ExtendedTextEncoder(include_sensitive=False).encode(extras),
        labels,
        database_vectors,
        database_labels,
    )
    assert extras_precision > 0.5
    assert extras_precision > empty_precision + 0.2

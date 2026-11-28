"""Размерности эмбеддингов и информативность признаков."""

from __future__ import annotations

import numpy as np

from research.config import BASE_DIM
from research.embedding_models import (
    ExplicitFeatureEncoder,
    HashEncoder,
    PCABaseEncoder,
    SVDEncoder,
)
from research.metrics import (
    effective_rank,
    intrinsic_dimension,
    relevance_by_labels,
    retrieval_report,
)
from research.profiles import ALL_DISHES, CUISINES


def _precision(encoder, train, database, queries, database_labels, query_labels):
    encoder.fit(train)
    vectors = encoder.encode(database)
    query_vectors = encoder.encode(queries)
    report = retrieval_report(
        query_vectors,
        vectors,
        relevance_by_labels(query_labels, database_labels),
        k_values=(5,),
    )
    return report["precision@5"], vectors


def test_base_dimension_is_384(database_vectors):
    assert database_vectors.shape[1] == BASE_DIM == 384


def test_pca_dimensions(train_profiles, database_profiles):
    explained = []
    for dim in (16, 32, 64, 128):
        encoder = PCABaseEncoder(dim).fit(train_profiles)
        vectors = encoder.encode(database_profiles)
        assert vectors.shape == (len(database_profiles), dim)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
        assert np.isfinite(vectors).all()
        explained.append(encoder.explained_variance_ratio)
    assert explained == sorted(explained)
    assert explained[0] > 0.5
    assert explained[-1] > explained[0]


def test_svd_dimensions_and_feature_saturation(train_profiles, database_profiles):
    for dim in (16, 32, 64):
        encoder = SVDEncoder(dim).fit(train_profiles)
        vectors = encoder.encode(database_profiles)
        assert vectors.shape == (len(database_profiles), dim)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert encoder.vocabulary_size < 150  # структура профиля гораздо беднее 384 признаков

    # 378/384 для SVD — это дополнение нулями: информации больше не становится.
    wide = SVDEncoder(378).fit(train_profiles)
    wide_vectors = wide.encode(database_profiles)
    assert wide_vectors.shape[1] == 378
    zero_columns = int(np.sum(np.abs(wide_vectors).sum(axis=0) == 0))
    assert zero_columns > 0


def test_hash_dimensions(train_profiles, database_profiles):
    for dim in (16, 32, 64, 128):
        encoder = HashEncoder(dim).fit(train_profiles)
        vectors = encoder.encode(database_profiles)
        assert vectors.shape == (len(database_profiles), dim)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)


def test_low_dimension_preserves_retrieval_quality(
    train_profiles, database_profiles, query_profiles, database_labels, query_labels,
    database_vectors, query_vectors,
):
    base_precision = retrieval_report(
        query_vectors,
        database_vectors,
        relevance_by_labels(query_labels, database_labels),
        k_values=(5,),
    )["precision@5"]
    random_precision = float(
        relevance_by_labels(query_labels, database_labels).mean()
    )

    for dim in (16, 64):
        precision, _ = _precision(
            PCABaseEncoder(dim), train_profiles, database_profiles, query_profiles,
            database_labels, query_labels,
        )
        assert precision >= base_precision - 0.1
        assert precision > random_precision + 0.3


def test_intrinsic_dimension_is_far_below_384(database_vectors):
    rank = effective_rank(database_vectors)
    dimension_90 = intrinsic_dimension(database_vectors, 0.90)
    dimension_95 = intrinsic_dimension(database_vectors, 0.95)
    assert rank < 64
    assert dimension_90 <= 32
    assert dimension_95 <= 64
    assert dimension_90 <= dimension_95 < BASE_DIM


def test_storage_is_linear_in_dimension():
    """FP32: 4 байта на измерение, объём растёт линейно."""
    sizes = {dim: dim * 4 for dim in (16, 32, 64, 128, 256, 378, 384)}
    assert sizes[16] == 64
    assert sizes[384] == 1536
    assert sizes[378] == 1512
    assert all(
        sizes[right] == 2 * sizes[left]
        for left, right in ((16, 32), (32, 64), (64, 128), (128, 256))
    )


def test_explicit_feature_dimensions(train_profiles):
    orders = ExplicitFeatureEncoder(with_extras=False).fit(train_profiles)
    privacy = ExplicitFeatureEncoder(
        with_extras=True, include_sensitive=False
    ).fit(train_profiles)
    sensitive = ExplicitFeatureEncoder(
        with_extras=True, include_sensitive=True
    ).fit(train_profiles)
    expected_orders = len(CUISINES) + len(ALL_DISHES)
    assert orders.dim == expected_orders
    assert privacy.dim == expected_orders + 4 + len(CUISINES) + len(ALL_DISHES)
    assert sensitive.dim == privacy.dim + 2 + 5 + 5
    assert orders.dim < privacy.dim < sensitive.dim

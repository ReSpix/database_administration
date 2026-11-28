"""Квантование: FP32, FP16, INT8, INT4."""

from __future__ import annotations

import numpy as np

from research.metrics import cosine_matrix, spearman
from research.quantization import (
    _pack_int4,
    _unpack_int4,
    evaluate_quantization,
    quantize,
)


def test_fp16_preserves_vectors(database_vectors, query_vectors):
    report = evaluate_quantization(
        database_vectors, query_vectors, k=10, schemes=("fp16",)
    )["fp16"]
    assert report["reconstruction_cosine_mean"] > 0.9999
    assert report["top10_overlap_mean"] > 0.99
    assert report["top1_preserved"] > 0.99
    assert report["bytes_per_vector"] == database_vectors.shape[1] * 2


def test_int8_preserves_vectors_and_neighbours(database_vectors, query_vectors):
    report = evaluate_quantization(
        database_vectors, query_vectors, k=10, schemes=("int8",)
    )["int8"]
    assert report["reconstruction_cosine_mean"] > 0.99
    assert report["top10_overlap_mean"] > 0.9
    assert report["top1_preserved"] > 0.95
    assert report["pairwise_cosine_delta_mean"] < 0.01
    assert report["bytes_per_vector"] == database_vectors.shape[1]


def test_int4_is_usable_but_lossy(database_vectors, query_vectors):
    report = evaluate_quantization(
        database_vectors, query_vectors, k=10, schemes=("int4",)
    )["int4"]
    assert report["reconstruction_cosine_mean"] > 0.95
    assert report["top10_overlap_mean"] > 0.8
    assert report["top1_preserved"] > 0.8
    assert report["bytes_per_vector"] == int(np.ceil(database_vectors.shape[1] / 2))


def test_quantization_storage_ratios():
    dim = 384
    expected = {"fp32": 1536, "fp16": 768, "int8": 384, "int4": 192}
    for scheme, size in expected.items():
        assert quantize(np.zeros((2, dim), dtype=np.float32), scheme).bytes_per_vector == size
    assert expected["fp32"] / expected["int8"] == 4
    assert expected["fp32"] / expected["int4"] == 8


def test_int4_pack_roundtrip():
    rng = np.random.default_rng(42)
    values = rng.integers(-7, 8, size=(50, 32), dtype=np.int8)
    packed = _pack_int4(values)
    restored = _unpack_int4(packed, 32)
    assert np.array_equal(values, restored)


def test_quantization_preserves_similarity_order(database_vectors, query_vectors):
    original = cosine_matrix(query_vectors, database_vectors).ravel()
    for scheme, threshold in (("int8", 0.99), ("int4", 0.95)):
        restored = quantize(database_vectors, scheme).vectors
        quantized = cosine_matrix(query_vectors, restored).ravel()
        assert spearman(original, quantized) > threshold


def test_int8_does_not_collapse_users(database_vectors):
    restored = quantize(database_vectors, "int8").vectors
    unique = len({tuple(np.round(row, 6)) for row in restored})
    assert unique / len(restored) > 0.95


def test_fp16_is_visually_indistinguishable(database_vectors, query_vectors):
    restored = quantize(database_vectors, "fp16").vectors
    delta = np.abs(cosine_matrix(query_vectors, database_vectors) - cosine_matrix(query_vectors, restored))
    assert delta.max() < 1e-4


def test_centered_int4_recovers_neighbours(database_vectors, query_vectors):
    """Центрирование перед INT4 возвращает потерянные TOP-10 соседей."""
    report = evaluate_quantization(
        database_vectors, query_vectors, k=10, schemes=("int4", "int4_centered")
    )
    plain = report["int4"]
    centered = report["int4_centered"]
    assert centered["top10_overlap_mean"] > plain["top10_overlap_mean"] + 0.02
    assert centered["top10_overlap_mean"] > 0.9
    assert centered["reconstruction_cosine_mean"] > 0.99
    assert centered["bytes_per_vector"] == plain["bytes_per_vector"]

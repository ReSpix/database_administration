"""Квантование эмбеддингов: FP32 / FP16 / INT8 / INT4.

Все схемы, кроме FP16, используют симметричное по-векторное квантование:
масштаб подбирается отдельно для каждого вектора, что устойчивее к
разным нормам эмбеддингов.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.metrics import cosine_matrix, topk_overlap


@dataclass
class Quantized:
    scheme: str
    vectors: np.ndarray          # восстановленные float32-векторы
    bytes_per_vector: int
    payload_bytes: int           # реальный объём payload (без метаданных)
    scale: np.ndarray | None = None


def _pack_int4(values: np.ndarray) -> np.ndarray:
    """Упаковать int4 (-7…7) по два значения в байт."""
    values = np.asarray(values, dtype=np.int8)
    n, d = values.shape
    if d % 2:
        values = np.pad(values, ((0, 0), (0, 1)))
    low = values[:, 0::2] & 0x0F
    high = (values[:, 1::2] & 0x0F) << 4
    return (low | high).astype(np.uint8)


def _unpack_int4(packed: np.ndarray, dim: int) -> np.ndarray:
    low = (packed & 0x0F).astype(np.int8)
    high = ((packed >> 4) & 0x0F).astype(np.int8)
    low = np.where(low > 7, low - 16, low)
    high = np.where(high > 7, high - 16, high)
    values = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.int8)
    values[:, 0::2] = low
    values[:, 1::2] = high
    return values[:, :dim]


def quantize_fp16(vectors: np.ndarray) -> Quantized:
    values = np.asarray(vectors, dtype=np.float32)
    encoded = values.astype(np.float16)
    return Quantized(
        scheme="fp16",
        vectors=encoded.astype(np.float32),
        bytes_per_vector=int(values.shape[1] * 2),
        payload_bytes=int(encoded.nbytes),
    )


def quantize_int8(vectors: np.ndarray) -> Quantized:
    values = np.asarray(vectors, dtype=np.float32)
    scale = np.max(np.abs(values), axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    encoded = np.clip(np.round(values / scale), -127, 127).astype(np.int8)
    return Quantized(
        scheme="int8",
        vectors=(encoded.astype(np.float32) * scale).astype(np.float32),
        bytes_per_vector=int(values.shape[1]),
        payload_bytes=int(encoded.nbytes + scale.nbytes),
        scale=scale,
    )


def quantize_int4(vectors: np.ndarray) -> Quantized:
    values = np.asarray(vectors, dtype=np.float32)
    scale = np.max(np.abs(values), axis=1, keepdims=True) / 7.0
    scale[scale == 0] = 1.0
    encoded = np.clip(np.round(values / scale), -7, 7).astype(np.int8)
    packed = _pack_int4(encoded)
    restored = _unpack_int4(packed, values.shape[1]).astype(np.float32) * scale
    return Quantized(
        scheme="int4",
        vectors=restored,
        bytes_per_vector=int(np.ceil(values.shape[1] / 2)),
        payload_bytes=int(packed.nbytes + scale.nbytes),
        scale=scale,
    )


def quantize_int4_centered(vectors: np.ndarray) -> Quantized:
    """INT4 после вычитания среднего вектора коллекции.

    У production-эмбеддингов есть большая общая компонента (средний
    вектор). Без центрирования она «съедает» динамический диапазон
    4-битного квантования, и соседи разрушаются. Средний вектор хранится
    один раз на коллекцию.
    """
    values = np.asarray(vectors, dtype=np.float32)
    mean = values.mean(axis=0, keepdims=True)
    quantized = quantize_int4(values - mean)
    quantized.scheme = "int4_centered"
    quantized.vectors = (quantized.vectors + mean).astype(np.float32)
    quantized.payload_bytes += int(mean.nbytes)
    quantized.scale = quantized.scale
    return quantized


def quantize(vectors: np.ndarray, scheme: str) -> Quantized:
    if scheme == "fp32":
        values = np.asarray(vectors, dtype=np.float32)
        return Quantized(
            scheme="fp32",
            vectors=values,
            bytes_per_vector=int(values.shape[1] * 4),
            payload_bytes=int(values.nbytes),
        )
    if scheme == "fp16":
        return quantize_fp16(vectors)
    if scheme == "int8":
        return quantize_int8(vectors)
    if scheme == "int4":
        return quantize_int4(vectors)
    if scheme == "int4_centered":
        return quantize_int4_centered(vectors)
    raise ValueError(f"Unknown quantization scheme: {scheme}")


def evaluate_quantization(
    database: np.ndarray,
    queries: np.ndarray,
    *,
    k: int = 10,
    schemes: tuple[str, ...] = ("fp32", "fp16", "int8", "int4", "int4_centered"),
) -> dict[str, dict[str, float]]:
    """Сравнить схемы квантования по точности и сохранению TOP-K."""
    database = np.asarray(database, dtype=np.float32)
    queries = np.asarray(queries, dtype=np.float32)
    original_similarity = cosine_matrix(queries, database)
    original_top = np.argsort(-original_similarity, axis=1)[:, :k]
    original_cosine = cosine_matrix(database, database)
    upper = np.triu_indices(database.shape[0], k=1)

    results: dict[str, dict[str, float]] = {}
    for scheme in schemes:
        quantized = quantize(database, scheme)
        restored = quantized.vectors
        reconstructed_cosine = np.sum(
            database * restored, axis=1
        ) / (
            np.linalg.norm(database, axis=1) * np.linalg.norm(restored, axis=1)
        )
        error = database - restored
        new_similarity = cosine_matrix(queries, restored)
        new_top = np.argsort(-new_similarity, axis=1)[:, :k]
        overlaps = [
            topk_overlap(original_top[row], new_top[row], k)
            for row in range(queries.shape[0])
        ]
        top1_preserved = float(np.mean(original_top[:, 0] == new_top[:, 0]))
        # Изменение попарных косинусов (на сэмпле, чтобы не считать N×N
        # дважды для больших баз).
        sample_size = min(database.shape[0], 300)
        sample = np.arange(sample_size)
        original_pairs = original_cosine[np.ix_(sample, sample)][
            np.triu_indices(sample_size, k=1)
        ]
        restored_cosine = cosine_matrix(restored[sample], restored[sample])
        restored_pairs = restored_cosine[np.triu_indices(sample_size, k=1)]
        pair_delta = np.abs(original_pairs - restored_pairs)
        results[scheme] = {
            "bytes_per_vector": float(quantized.bytes_per_vector),
            "total_mb_per_100k": float(
                quantized.bytes_per_vector * 100_000 / (1024**2)
            ),
            "compression_ratio_vs_fp32": float(
                (database.shape[1] * 4) / quantized.bytes_per_vector
            ),
            "reconstruction_cosine_mean": float(reconstructed_cosine.mean()),
            "reconstruction_cosine_min": float(reconstructed_cosine.min()),
            "rmse": float(np.sqrt((error**2).mean())),
            "max_abs_error": float(np.abs(error).max()),
            f"top{k}_overlap_mean": float(np.mean(overlaps)),
            f"top{k}_overlap_min": float(np.min(overlaps)),
            "top1_preserved": top1_preserved,
            "pairwise_cosine_delta_mean": float(pair_delta.mean()),
            "pairwise_cosine_delta_p95": float(np.quantile(pair_delta, 0.95)),
        }
    return results

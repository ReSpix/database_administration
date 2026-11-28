"""Эксперименты по квантованию эмбеддингов."""

from __future__ import annotations

import numpy as np

from research.config import QUANTIZATION_SCHEMES
from research.embedding_models import BaseTextEncoder, PCABaseEncoder
from research.quantization import evaluate_quantization
from research.visualization import (
    plot_quantization_comparison,
    plot_quantization_dimension,
)

from research.experiments.common import build_data, save_json


def run() -> dict:
    data = build_data()
    encoder = BaseTextEncoder()
    database = encoder.encode(data.database)
    queries = encoder.encode(data.queries)

    results = evaluate_quantization(
        database, queries, k=10, schemes=QUANTIZATION_SCHEMES
    )
    for scheme, values in results.items():
        print(
            f"{scheme:>5}: bytes={values['bytes_per_vector']:.0f} "
            f"cos={values['reconstruction_cosine_mean']:.5f} "
            f"top10={values['top10_overlap_mean']:.4f} "
            f"top1={values['top1_preserved']:.4f}"
        )

    # Квантование при разных размерностях: полезно понять, где ошибка
    # квантования начинает разрушать соседей.
    dimension_rows = []
    for dim in (16, 32, 64, 128, 256):
        pca = PCABaseEncoder(dim).fit(data.train)
        db_vectors = pca.encode(data.database)
        query_vectors = pca.encode(data.queries)
        for scheme in ("fp16", "int8", "int4", "int4_centered"):
            report = evaluate_quantization(
                db_vectors, query_vectors, k=10, schemes=(scheme,)
            )[scheme]
            dimension_rows.append(
                {
                    "dim": dim,
                    "scheme": scheme,
                    **report,
                }
            )
    # Базовая 384-мерная модель для полноты картины.
    for scheme in ("fp16", "int8", "int4", "int4_centered"):
        report = results[scheme]
        dimension_rows.append({"dim": 384, "scheme": scheme, **report})

    plot_quantization_comparison(results)
    plot_quantization_dimension(dimension_rows)

    report = {
        "base_384": results,
        "by_dimension": dimension_rows,
        "storage_per_100k": {
            scheme: {
                "mb": values["total_mb_per_100k"],
                "compression_ratio_vs_fp32": values["compression_ratio_vs_fp32"],
            }
            for scheme, values in results.items()
        },
    }
    save_json(report, "quantization")
    return report


if __name__ == "__main__":
    run()

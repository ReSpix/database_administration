"""Пересборка всех обязательных графиков из сохранённых результатов.

Скрипт не пересчитывает эмбеддинги: он читает JSON/NPZ из
`research/artifacts/reports` и строит PNG в `research/artifacts/figures`.
"""

from __future__ import annotations

import numpy as np

from research.visualization import (
    plot_cold_start,
    plot_concentration_vs_dim,
    plot_cosine_distribution,
    plot_distance_vs_n,
    plot_euclidean_distribution,
    plot_feature_comparison,
    plot_norm_distribution,
    plot_orthogonality,
    plot_projection_coords,
    plot_quality_vs_dimension,
    plot_quality_vs_n,
    plot_quantization_comparison,
    plot_quantization_dimension,
    plot_topk,
    plot_triangle,
)

from research.experiments.common import load_json, load_npz


def main() -> None:
    model = load_json("model_comparison")
    rows = model["rows"]
    plot_quality_vs_dimension(
        [row for row in rows if row["kind"] in {"pca", "svd", "hash"}],
        metric="precision@5",
        baseline=rows[0]["random_precision@5_labels"],
    )

    distributions = load_npz("base_distributions")
    plot_cosine_distribution(
        distributions["cosine"],
        groups={
            "один архетип": distributions["cosine_same"],
            "разные архетипы": distributions["cosine_different"],
        },
        title="Попарное косинусное сходство production-эмбеддингов",
    )
    plot_euclidean_distribution(distributions["euclidean"])
    plot_norm_distribution(distributions["norms"])

    triangle = load_json("triangle")
    base_triangle = triangle["models"]["base_text_384"]
    plot_triangle(
        np.array(base_triangle["similarity_matrix"]),
        names=["A (роллы+пицца)", "B (пицца+бургер)", "C (бургер+роллы)"],
    )

    topk = load_json("topk")
    plot_topk(
        np.array([item["cosine"] for item in topk["top10"]]),
        [item["cohort"] for item in topk["top10"]],
        query_label=topk["query"]["cohort"],
        title=(
            f"TOP-10 похожих пользователей для запроса "
            f"#{topk['query']['user_id']} (архетип: {topk['query']['cohort']})"
        ),
    )
    coords = load_npz("umap_topk")
    plot_projection_coords(
        coords["coords"],
        [str(label) for label in coords["labels"]],
        title="UMAP: пользователи базы и новый запрос (подвыборка 400)",
        name="umap_topk",
        highlight=[len(coords["coords"]) - 1],
        highlight_labels=["запрос"],
    )
    umap = load_npz("umap_users")
    plot_projection_coords(
        umap["coords"],
        [str(label) for label in umap["labels"]],
        title="UMAP-проекция 500 пользователей (цвет — архетип предпочтений)",
        name="umap_users",
    )

    scaling = load_json("scaling")["rows"]
    plot_quality_vs_n(
        [row["size"] for row in scaling],
        [row["precision@5"] for row in scaling],
        [row["random_precision@5"] for row in scaling],
    )
    plot_distance_vs_n(
        [row["size"] for row in scaling],
        [row["cosine_mean"] for row in scaling],
        [row["cosine_std"] for row in scaling],
    )

    geometry = load_json("dimension_geometry")["rows"]
    plot_concentration_vs_dim(geometry)

    orthogonality = load_npz("orthogonality")
    plot_orthogonality(
        orthogonality["cosine_same"], orthogonality["cosine_different"]
    )

    quantization = load_json("quantization")
    plot_quantization_comparison(quantization["base_384"])
    plot_quantization_dimension(quantization["by_dimension"])

    features = load_json("features")
    plot_feature_comparison(features["variants"])

    cold_start = load_json("cold_start")
    plot_cold_start(
        {name: values["metrics"] for name, values in cold_start["variants"].items()}
    )

    print("Все графики пересобраны в research/artifacts/figures")


if __name__ == "__main__":
    main()

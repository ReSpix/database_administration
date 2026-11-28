"""Полный прогон исследования: модели, геометрия, cold start, признаки, квантование."""

from __future__ import annotations

import csv
import time

from research.config import REPORTS_DIR

from research.experiments import (
    cold_start,
    features,
    model_comparison,
    quantization,
    similarity_analysis,
    visualization,
)
from research.experiments.common import load_json, markdown_table


def _summary_markdown() -> str:
    model = load_json("model_comparison")
    rows = model["rows"]
    triangle = load_json("triangle")
    topk = load_json("topk")
    scaling = load_json("scaling")["rows"]
    cold = load_json("cold_start")
    quant = load_json("quantization")
    feat = load_json("features")
    ortho = load_json("orthogonality")

    key_rows = [
        row for row in rows
        if row["name"] in {
            "base_text_384", "base_truncated_378", "pca_16", "pca_32", "pca_64",
            "pca_128", "pca_256", "svd_16", "svd_32", "svd_64", "svd_128",
            "svd_256", "hash_16", "hash_32", "hash_64", "hash_128",
            "hash_256", "explicit_orders",
        }
    ]
    model_table = markdown_table(
        key_rows,
        [
            "name", "dim", "precision@5", "true_precision@5", "ndcg@5",
            "silhouette_cohort", "cohort_gap", "effective_rank",
            "intrinsic_dim_90", "storage_kb_per_1000", "search_seconds_per_query",
        ],
    )
    quant_table = markdown_table(
        [
            {"scheme": scheme, **values}
            for scheme, values in quant["base_384"].items()
        ],
        [
            "scheme", "bytes_per_vector", "compression_ratio_vs_fp32",
            "reconstruction_cosine_mean", "rmse", "top10_overlap_mean",
            "top1_preserved", "pairwise_cosine_delta_mean",
        ],
    )
    cold_table = markdown_table(
        [
            {"variant": name, **values["metrics"]}
            for name, values in cold["variants"].items()
        ],
        ["variant", "precision@5", "random_precision@5", "mean_true_similarity@5",
         "mean_similarity_to_cohort_centroid", "norm_mean"],
    )
    fallback_table = markdown_table(
        [{"strategy": name, **values} for name, values in cold["fallback"].items()],
        ["strategy", "precision@5", "mean_true_similarity@5"],
    )
    feature_table = markdown_table(
        [
            {
                "variant": name,
                "dim": row["dim"],
                "precision@5": row["precision@5"],
                "silhouette_cohort": row["silhouette_cohort"],
                "purity_cohort@5": row["purity_cohort@5"],
                "purity_gender@5": row["purity_gender@5"],
                "eta2_gender": row["between_group_gender"],
            }
            for name, row in feat["variants"].items()
        ],
        ["variant", "dim", "precision@5", "silhouette_cohort",
         "purity_cohort@5", "purity_gender@5", "eta2_gender"],
    )

    triangle_base = triangle["models"]["base_text_384"]
    scaling_line = "; ".join(
        f"N={row['size']}: P@5={row['precision@5']:.3f}, "
        f"cos={row['cosine_mean']:.3f}±{row['cosine_std']:.3f}"
        for row in scaling
    )
    return f"""# Сводные результаты исследования эмбеддингов

## Параметры

- seed = {model['params']['seed']}
- train = {model['params']['n_train']}, database = {model['params']['n_database']}, queries = {model['params']['n_queries']}
- K = {model['params']['k']}

## Сравнение моделей и размерностей

{model_table}

## Production-модель: ключевые наблюдения

- Фактическая размерность: **{rows[0]['dim']}**, а не 378 из задания.
- Средняя L2-норма до нормализации: {model['normalization']['raw_norm_mean']:.4f} ± {model['normalization']['raw_norm_std']:.4f}.
- Максимальное расхождение косинуса до/после L2-нормализации: {model['normalization']['max_cosine_delta_raw_vs_normalized']:.2e}.
- Доля почти ортогональных пар (|cos| < 0.1): {model['base_distribution_stats']['near_orthogonal_fraction']:.3f}.
- Средний косинус внутри архетипа / между архетипами: {model['base_distribution_stats']['same_cohort_cosine_mean']:.3f} / {model['base_distribution_stats']['different_cohort_cosine_mean']:.3f}.
- Влияние user_id: одинаковый профиль с разными ID даёт средний косинус {model['id_noise']['base_mean_pairwise_cosine']:.4f}; без ID — {model['id_noise']['base_no_id_mean_pairwise_cosine']:.4f}.

## Треугольник A/B/C

- Косинусы: A-B={triangle_base['pairs']['A-B']['cosine']:.3f}, B-C={triangle_base['pairs']['B-C']['cosine']:.3f}, A-C={triangle_base['pairs']['A-C']['cosine']:.3f}.
- Разброс косинусов (std): {triangle_base['cosine_std']:.4f}; минимум: {triangle_base['cosine_min']:.3f}.

## TOP-K для нового пользователя

- TOP-5 precision по архетипу: {topk['top5_precision']:.3f} (случайно {topk['random_precision']:.3f}).
- Средняя истинная близость TOP-5: {topk['mean_true_similarity_top5']:.3f}.

## Масштабирование

{scaling_line}

## Cold start

{cold_table}

### Fallback-стратегии

{fallback_table}

- Коллапс пустых профилей: средний попарный косинус {cold['empty_collapse']['pairwise_cosine_mean']:.4f}, минимум {cold['empty_collapse']['pairwise_cosine_min']:.4f}.

## Дополнительные характеристики

{feature_table}

- Среднее |Δcos| при добавлении признаков: {feat['distance_change']['mean_abs_cosine_delta']:.4f} (p95 {feat['distance_change']['p95_abs_cosine_delta']:.4f}).
- Пол и религия исключены из рекомендуемого варианта; диетические ограничения — hard-фильтр, а не embedding-признак.

## Квантование

{quant_table}

## Ортогональность и нормы

- Косинус: mean={ortho['cosine']['mean']:.3f}, std={ortho['cosine']['std']:.3f}, p05={ortho['cosine']['p05']:.3f}, p95={ortho['cosine']['p95']:.3f}.
- Нормы: mean={ortho['norms']['mean']:.3f}, std={ortho['norms']['std']:.3f}.
- same-cohort cos={ortho['same_cohort_cosine']['mean']:.3f}; different-cohort cos={ortho['different_cohort_cosine']['mean']:.3f}.
- До/после нормализации max |Δcos| = {ortho['normalization_max_cosine_delta']:.2e}.
"""


def main() -> None:
    started = time.perf_counter()
    model_comparison.run()
    similarity_analysis.run()
    cold_start.run()
    features.run()
    quantization.run()
    visualization.main()

    summary = _summary_markdown()
    (REPORTS_DIR / "SUMMARY.md").write_text(summary, encoding="utf-8")

    model = load_json("model_comparison")
    with (REPORTS_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(model["rows"][0]))
        writer.writeheader()
        writer.writerows(model["rows"])

    print(f"\nГотово за {time.perf_counter() - started:.1f} с")
    print(f"Сводка: {REPORTS_DIR / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()

"""Сравнение моделей и размерностей эмбеддингов."""

from __future__ import annotations

import dataclasses
import csv

import numpy as np

from research.config import DIMS, FIGURES_DIR, K, REPORTS_DIR, SEED, STATED_DIM
from research.embedding_models import (
    BaseTextEncoder,
    ExplicitFeatureEncoder,
    HashEncoder,
    PCABaseEncoder,
    SVDEncoder,
    make_encoder,
)
from research.metrics import (
    cosine_concentration,
    cosine_matrix,
    pairwise_cosine,
    pairwise_euclidean,
    retrieval_report,
    relevance_by_labels,
)
from research.profiles import generate_profile, profile_text
from research.visualization import (
    plot_cosine_distribution,
    plot_euclidean_distribution,
    plot_norm_distribution,
    plot_quality_vs_dimension,
)

from research.experiments.common import (
    build_data,
    distribution_bundle,
    evaluate_encoder,
    markdown_table,
    save_json,
    save_npz,
)


def _build_encoders() -> list:
    encoders: list = [
        BaseTextEncoder(),                       # production, 384
        make_encoder("base_no_id"),              # диагностика: без user_id
        make_encoder("base_truncated", dim=STATED_DIM),  # 378 из задания
    ]
    for dim in (16, 32, 64, 128, 256):
        encoders.append(PCABaseEncoder(dim))
    for dim in DIMS:
        encoders.append(SVDEncoder(dim))
        encoders.append(HashEncoder(dim))
    encoders.append(ExplicitFeatureEncoder(with_extras=False))
    return encoders


def _id_noise_report(data) -> dict[str, float]:
    """Одинаковый профиль, разные user_id: сколько различий вносит ID."""
    source = generate_profile(1, "pizza", seed=SEED)
    copies = [
        dataclasses.replace(
            source,
            user_id=1000 + index,
        )
        for index in range(12)
    ]
    base = BaseTextEncoder()
    no_id = make_encoder("base_no_id")
    base_vectors = base.encode(copies)
    no_id_vectors = no_id.encode(copies)
    base_cosine = pairwise_cosine(base_vectors)
    no_id_cosine = pairwise_cosine(no_id_vectors)
    # Насколько разные ID сдвигают вектор от «эталонного» профиля.
    reference = base_vectors[0]
    deviations = [
        float(1.0 - np.dot(reference, vector))
        for vector in base_vectors[1:]
    ]
    return {
        "profiles": len(copies),
        "base_mean_pairwise_cosine": float(base_cosine.mean()),
        "base_min_pairwise_cosine": float(base_cosine.min()),
        "base_mean_cosine_distance": float((1.0 - base_cosine).mean()),
        "base_no_id_mean_pairwise_cosine": float(no_id_cosine.mean()),
        "base_no_id_min_pairwise_cosine": float(no_id_cosine.min()),
        "base_max_cosine_distance_from_first": float(max(deviations)),
        "texts_equal_without_id": len({profile_text(p, include_user_id=False) for p in copies}) == 1,
    }


def run() -> dict:
    data = build_data()
    rows: list[dict] = []
    for encoder in _build_encoders():
        encoder.fit(data.train)
        row = evaluate_encoder(encoder, data)
        rows.append(row)
        print(
            f"{row['name']:>24} d={row['dim']:>3} "
            f"P@5={row['precision@5']:.3f} "
            f"P@5(true)={row['true_precision@5']:.3f} "
            f"silhouette={row['silhouette_cohort']:.3f}"
        )

    # Дополнительная диагностика production-модели.
    base = BaseTextEncoder()
    base_vectors = base.encode(data.database)
    raw = base.encode_raw(data.database)
    raw_norms = np.linalg.norm(raw, axis=1)
    labels = data.database_labels
    bundle = distribution_bundle(base_vectors, labels)
    bundle["norms"] = raw_norms
    save_npz(
        "base_distributions",
        cosine=bundle["cosine"],
        euclidean=bundle["euclidean"],
        cosine_same=bundle["cosine_same"],
        cosine_different=bundle["cosine_different"],
        euclidean_same=bundle["euclidean_same"],
        euclidean_different=bundle["euclidean_different"],
        norms=bundle["norms"],
    )

    normalized = base.encode(data.database)
    raw_cosine = cosine_matrix(raw)
    normalized_cosine = cosine_matrix(normalized)
    normalization_delta = float(np.abs(raw_cosine - normalized_cosine).max())

    id_noise = _id_noise_report(data)

    report = {
        "params": {
            "seed": SEED,
            "n_train": len(data.train),
            "n_database": len(data.database),
            "n_queries": len(data.queries),
            "k": K,
            "dims": list(DIMS),
        },
        "rows": rows,
        "base_distribution_stats": {
            "cosine": cosine_concentration(bundle["cosine"]),
            "euclidean_mean": float(bundle["euclidean"].mean()),
            "euclidean_std": float(bundle["euclidean"].std()),
            "norms_mean": float(raw_norms.mean()),
            "norms_std": float(raw_norms.std()),
            "same_cohort_cosine_mean": float(bundle["cosine_same"].mean()),
            "different_cohort_cosine_mean": float(bundle["cosine_different"].mean()),
            "near_orthogonal_fraction": float(
                np.mean(np.abs(bundle["cosine"]) < 0.1)
            ),
        },
        "normalization": {
            "max_cosine_delta_raw_vs_normalized": normalization_delta,
            "raw_norm_mean": float(np.linalg.norm(raw, axis=1).mean()),
            "raw_norm_std": float(np.linalg.norm(raw, axis=1).std()),
        },
        "id_noise": id_noise,
    }
    save_json(report, "model_comparison")

    # CSV для сводной таблицы.
    columns = [
        "name", "kind", "dim", "precision@5", "recall@5", "ndcg@5", "mrr@5",
        "true_precision@5", "true_ndcg@5", "mean_top5_true_similarity",
        "silhouette_cohort", "cohort_gap", "cohort_cohens_d",
        "cosine_fraction_abs_lt_0.1", "effective_rank", "intrinsic_dim_90",
        "storage_kb_per_1000", "encode_seconds_per_1000",
        "search_seconds_per_query", "explained_variance_ratio",
    ]
    with (REPORTS_DIR / "model_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    (REPORTS_DIR / "model_comparison.md").write_text(
        "# Сравнение моделей\n\n"
        + markdown_table(
            rows,
            ["name", "dim", "precision@5", "true_precision@5", "silhouette_cohort",
             "cohort_gap", "effective_rank", "intrinsic_dim_90"],
        ),
        encoding="utf-8",
    )

    # Графики.
    plot_quality_vs_dimension(
        [row for row in rows if row["kind"] in {"pca", "svd", "hash"}],
        metric="precision@5",
        baseline=rows[0]["random_precision@5_labels"],
    )
    plot_cosine_distribution(
        bundle["cosine"],
        groups={
            "один архетип": bundle["cosine_same"],
            "разные архетипы": bundle["cosine_different"],
        },
        title="Попарное косинусное сходство production-эмбеддингов",
    )
    plot_euclidean_distribution(bundle["euclidean"])
    plot_norm_distribution(bundle["norms"])

    return report


if __name__ == "__main__":
    run()

"""Геометрия пространства: треугольник, TOP-K, масштабирование, ортогональность."""

from __future__ import annotations

import numpy as np

from research.config import K, N_SCALING, SEED
from research.embedding_models import (
    BaseTextEncoder,
    HashEncoder,
    PCABaseEncoder,
    SVDEncoder,
)
from research.metrics import (
    cosine_matrix,
    distribution_stats,
    pairwise_cosine,
    relevance_by_labels,
    relevance_by_true_similarity,
    retrieval_report,
    top1_stability,
)
from research.profiles import triangle_profiles, true_weight_matrix
from research.visualization import (
    plot_concentration_vs_dim,
    plot_distance_vs_n,
    plot_orthogonality,
    plot_quality_vs_n,
    plot_topk,
    plot_triangle,
    plot_umap,
    project_umap,
)

from research.experiments.common import (
    build_data,
    distribution_bundle,
    evaluate_encoder,
    save_json,
    save_npz,
)


def run_triangle() -> dict:
    profiles = triangle_profiles()
    names = ["A (роллы+пицца)", "B (пицца+бургер)", "C (бургер+роллы)"]
    data = build_data()
    encoders = [
        BaseTextEncoder(),
        PCABaseEncoder(32).fit(data.train),
        SVDEncoder(32).fit(data.train),
        HashEncoder(32).fit(data.train),
    ]
    results: dict[str, dict] = {}
    for encoder in encoders:
        vectors = encoder.encode(profiles)
        similarity = cosine_matrix(vectors)
        distance = 1.0 - similarity
        pairs = {
            "A-B": {
                "cosine": float(similarity[0, 1]),
                "euclidean": float(np.linalg.norm(vectors[0] - vectors[1])),
            },
            "B-C": {
                "cosine": float(similarity[1, 2]),
                "euclidean": float(np.linalg.norm(vectors[1] - vectors[2])),
            },
            "A-C": {
                "cosine": float(similarity[0, 2]),
                "euclidean": float(np.linalg.norm(vectors[0] - vectors[2])),
            },
        }
        cosine_values = np.array([value["cosine"] for value in pairs.values()])
        distance_values = np.array([value["euclidean"] for value in pairs.values()])
        results[encoder.name] = {
            "similarity_matrix": similarity.tolist(),
            "distance_matrix": distance.tolist(),
            "pairs": pairs,
            "cosine_min": float(cosine_values.min()),
            "cosine_max": float(cosine_values.max()),
            "cosine_std": float(cosine_values.std()),
            "euclidean_std": float(distance_values.std()),
        }
        if encoder.name == "base_text_384":
            plot_triangle(similarity, names=names, title="Треугольник: production-модель (384d)")

    truth = true_weight_matrix(profiles)
    truth_similarity = cosine_matrix(truth)
    report = {
        "profiles": [profile.as_taste_profile() for profile in profiles],
        "true_similarity": truth_similarity.tolist(),
        "models": results,
    }
    save_json(report, "triangle")
    return report


def run_topk() -> dict:
    data = build_data()
    encoder = BaseTextEncoder()
    database_vectors = encoder.encode(data.database)
    query = data.queries[0]
    query_vector = encoder.encode([query])
    similarity = cosine_matrix(query_vector, database_vectors)[0]
    order = np.argsort(-similarity)[:10]
    labels = [data.database[index].cohort for index in order]
    ids = [data.database[index].user_id for index in order]
    true_similarity = cosine_matrix(
        data.query_true[0:1], data.database_true[order]
    )[0]

    plot_topk(
        similarity[order],
        labels,
        query_label=query.cohort,
        title=(
            f"TOP-10 похожих пользователей для запроса #{query.user_id} "
            f"(архетип: {query.cohort})"
        ),
    )

    # UMAP: база (подвыборка) + запрос.
    sample_size = min(400, len(data.database))
    sample_indices = np.linspace(0, len(data.database) - 1, sample_size).astype(int)
    combined = np.vstack([database_vectors[sample_indices], query_vector])
    combined_labels = [data.database[index].cohort for index in sample_indices] + [
        f"запрос ({query.cohort})"
    ]
    coords = project_umap(combined)
    plot_umap(
        combined,
        combined_labels,
        title="UMAP: пользователи базы и новый запрос (подвыборка 400)",
        name="umap_topk",
        highlight=[len(combined) - 1],
        highlight_labels=["запрос"],
    )
    save_npz("umap_topk", coords=coords, labels=np.array(combined_labels))

    report = {
        "query": {
            "user_id": query.user_id,
            "cohort": query.cohort,
            "profile": query.as_taste_profile(),
        },
        "top10": [
            {
                "user_id": int(user_id),
                "cohort": label,
                "cosine": float(similarity[index]),
                "true_similarity": float(true_similarity[position]),
            }
            for position, (index, user_id, label) in enumerate(zip(order, ids, labels))
        ],
        "top5_precision": float(
            np.mean([label == query.cohort for label in labels[:5]])
        ),
        "random_precision": float(
            np.mean(relevance_by_labels(data.query_labels, data.database_labels))
        ),
        "mean_true_similarity_top5": float(true_similarity[:5].mean()),
    }
    save_json(report, "topk")
    return report


def run_scaling() -> dict:
    data = build_data()
    encoder = BaseTextEncoder()
    database_vectors = encoder.encode(data.database)
    query_vectors = encoder.encode(data.queries)
    full_similarity = cosine_matrix(query_vectors, database_vectors)

    rows = []
    for size in N_SCALING:
        subset = database_vectors[:size]
        subset_labels = data.database_labels[:size]
        subset_true = data.database_true[:size]
        similarity = cosine_matrix(query_vectors, subset)
        order = np.argsort(-similarity, axis=1)
        relevance = relevance_by_labels(data.query_labels, subset_labels)
        relevance_true = relevance_by_true_similarity(
            data.query_true, subset_true, top_fraction=0.1
        )
        labels_report = retrieval_report(
            query_vectors, subset, relevance, k_values=(5,), query_true=data.query_true,
            database_true=subset_true,
        )
        true_report = retrieval_report(
            query_vectors, subset, relevance_true, k_values=(5,),
            query_true=data.query_true, database_true=subset_true,
        )
        pair_values = pairwise_cosine(subset)
        rows.append(
            {
                "size": size,
                "precision@5": labels_report["precision@5"],
                "top1_precision": float(
                    np.mean(
                        [subset_labels[order[row, 0]] == data.query_labels[row]
                         for row in range(len(data.queries))]
                    )
                ),
                "random_precision@5": float(relevance.mean()),
                "true_precision@5": true_report["precision@5"],
                "mean_true_similarity@5": labels_report["mean_true_similarity@5"],
                "mean_top5_true_similarity": true_report["mean_true_similarity@5"],
                "cosine_mean": float(pair_values.mean()),
                "cosine_std": float(pair_values.std()),
                "near_orthogonal_fraction": float(np.mean(np.abs(pair_values) < 0.1)),
                "top1_stability": (
                    top1_stability(database_vectors, subset, query_vectors, k=1)
                    if size < len(database_vectors)
                    else 1.0
                ),
                "top5_stability": (
                    top1_stability(database_vectors, subset, query_vectors, k=5)
                    if size < len(database_vectors)
                    else 1.0
                ),
            }
        )
        print(
            f"N={size:>4} P@5={rows[-1]['precision@5']:.3f} "
            f"(random {rows[-1]['random_precision@5']:.3f}) "
            f"mean cos={rows[-1]['cosine_mean']:.3f} "
            f"top1 stability={rows[-1]['top1_stability']:.3f}"
        )

    plot_quality_vs_n(
        [row["size"] for row in rows],
        [row["precision@5"] for row in rows],
        [row["random_precision@5"] for row in rows],
    )
    plot_distance_vs_n(
        [row["size"] for row in rows],
        [row["cosine_mean"] for row in rows],
        [row["cosine_std"] for row in rows],
    )
    report = {"rows": rows}
    save_json(report, "scaling")
    return report


def run_dimension_geometry() -> dict:
    data = build_data()
    encoders = [BaseTextEncoder()]
    for dim in (16, 32, 64, 128, 256):
        encoders.append(PCABaseEncoder(dim).fit(data.train))
    for dim in (16, 32, 64, 128, 256):
        encoders.append(SVDEncoder(dim).fit(data.train))
        encoders.append(HashEncoder(dim).fit(data.train))

    rows = []
    for encoder in encoders:
        vectors = encoder.encode(data.database)
        sample = vectors[np.linspace(0, len(vectors) - 1, 500).astype(int)]
        labels = [data.database_labels[index] for index in np.linspace(0, len(vectors) - 1, 500).astype(int)]
        bundle = distribution_bundle(sample, labels)
        row = {
            "name": encoder.name,
            "kind": encoder.kind,
            "dim": int(vectors.shape[1]),
            "cosine_mean": float(bundle["cosine"].mean()),
            "cosine_std": float(bundle["cosine"].std()),
            "cosine_fraction_abs_lt_0.1": float(
                np.mean(np.abs(bundle["cosine"]) < 0.1)
            ),
            "same_cohort_mean": float(bundle["cosine_same"].mean()),
            "different_cohort_mean": float(bundle["cosine_different"].mean()),
            "cohort_gap": float(
                bundle["cosine_same"].mean() - bundle["cosine_different"].mean()
            ),
        }
        rows.append(row)
        print(
            f"{encoder.name:>20} d={row['dim']:>3} "
            f"cos={row['cosine_mean']:.3f}±{row['cosine_std']:.3f} "
            f"near-orth={row['cosine_fraction_abs_lt_0.1']:.3f} "
            f"gap={row['cohort_gap']:.3f}"
        )

    plot_concentration_vs_dim(rows)
    report = {"rows": rows}
    save_json(report, "dimension_geometry")
    return report


def run_umap() -> dict:
    data = build_data()
    encoder = BaseTextEncoder()
    vectors = encoder.encode(data.database)
    sample_size = 500
    indices = np.linspace(0, len(vectors) - 1, sample_size).astype(int)
    sample = vectors[indices]
    labels = [data.database[index].cohort for index in indices]
    coords = project_umap(sample)
    plot_umap(
        sample,
        labels,
        title="UMAP-проекция 500 пользователей (цвет — архетип предпочтений)",
        name="umap_users",
    )
    save_npz("umap_users", coords=coords, labels=np.array(labels))
    return {"n": sample_size}


def run_orthogonality() -> dict:
    data = build_data()
    encoder = BaseTextEncoder()
    vectors = encoder.encode(data.database)
    bundle = distribution_bundle(vectors, data.database_labels)
    raw = encoder.encode_raw(data.database)
    raw_norms = np.linalg.norm(raw, axis=1)
    bundle["norms"] = raw_norms
    raw_similarity = cosine_matrix(raw)
    normalized_similarity = cosine_matrix(vectors)
    delta = float(np.abs(raw_similarity - normalized_similarity).max())

    report = {
        "cosine": distribution_stats(bundle["cosine"]),
        "euclidean": distribution_stats(bundle["euclidean"]),
        "norms": distribution_stats(bundle["norms"]),
        "same_cohort_cosine": distribution_stats(bundle["cosine_same"]),
        "different_cohort_cosine": distribution_stats(bundle["cosine_different"]),
        "same_cohort_euclidean": distribution_stats(bundle["euclidean_same"]),
        "different_cohort_euclidean": distribution_stats(bundle["euclidean_different"]),
        "near_orthogonal_fraction": float(np.mean(np.abs(bundle["cosine"]) < 0.1)),
        "normalization_max_cosine_delta": delta,
        "raw_norm_mean": float(np.linalg.norm(raw, axis=1).mean()),
        "normalized_norm_mean": float(np.linalg.norm(vectors, axis=1).mean()),
    }
    plot_orthogonality(
        bundle["cosine_same"],
        bundle["cosine_different"],
    )
    save_npz(
        "orthogonality",
        cosine_same=bundle["cosine_same"],
        cosine_different=bundle["cosine_different"],
        cosine=bundle["cosine"],
        euclidean=bundle["euclidean"],
        norms=bundle["norms"],
    )
    save_json(report, "orthogonality")
    return report


def run() -> dict:
    triangle = run_triangle()
    topk = run_topk()
    scaling = run_scaling()
    geometry = run_dimension_geometry()
    umap = run_umap()
    orthogonality = run_orthogonality()
    return {
        "triangle": triangle,
        "topk": topk,
        "scaling": scaling,
        "dimension_geometry": geometry,
        "umap": umap,
        "orthogonality": orthogonality,
    }


if __name__ == "__main__":
    run()

"""Влияние дополнительных характеристик пользователя."""

from __future__ import annotations

import numpy as np

from research.embedding_models import (
    BaseTextEncoder,
    ExplicitFeatureEncoder,
    ExtendedTextEncoder,
)
from research.metrics import (
    between_group_variance_ratio,
    cohens_d,
    cosine_matrix,
    label_purity,
    silhouette,
)
from research.visualization import plot_feature_comparison

from research.experiments.common import build_data, evaluate_encoder, save_json


def _gender_metrics(vectors: np.ndarray, profiles) -> dict[str, float]:
    labels = [profile.extras.gender if profile.extras else "нет данных" for profile in profiles]
    similarity = cosine_matrix(vectors)
    upper = np.triu_indices(len(labels), k=1)
    labels_array = np.asarray(labels)
    same_mask = labels_array[upper[0]] == labels_array[upper[1]]
    pair = similarity[upper]
    return {
        "purity_gender@5": label_purity(vectors, labels, k=5),
        "between_group_gender": between_group_variance_ratio(vectors, labels),
        "silhouette_gender": silhouette(vectors, labels),
        "cosine_same_gender": float(pair[same_mask].mean()) if same_mask.any() else float("nan"),
        "cosine_different_gender": float(pair[~same_mask].mean()) if (~same_mask).any() else float("nan"),
        "gender_cohens_d": cohens_d(pair[same_mask], pair[~same_mask]),
    }


def run() -> dict:
    orders_data = build_data(extras=False)
    extras_data = build_data(extras=True)

    variants = {
        "orders_only": (BaseTextEncoder(), orders_data),
        "extended_sensitive": (ExtendedTextEncoder(include_sensitive=True), extras_data),
        "extended_privacy_safe": (ExtendedTextEncoder(include_sensitive=False), extras_data),
        "explicit_orders": (ExplicitFeatureEncoder(with_extras=False), orders_data),
        "explicit_with_sensitive": (
            ExplicitFeatureEncoder(with_extras=True, include_sensitive=True),
            extras_data,
        ),
        "explicit_privacy_safe": (
            ExplicitFeatureEncoder(with_extras=True, include_sensitive=False),
            extras_data,
        ),
    }

    rows: dict[str, dict] = {}
    for name, (encoder, data) in variants.items():
        encoder.fit(data.train)
        report = evaluate_encoder(encoder, data)
        # Пол есть только у extras-профилей; для orders-only моделей
        # используем те же истории с приписанными характеристиками.
        gender = _gender_metrics(
            encoder.encode(extras_data.database), extras_data.database
        )
        report.update(gender)
        report["variant"] = name
        rows[name] = report
        print(
            f"{name:>26} d={report['dim']:>3} "
            f"P@5={report['precision@5']:.3f} "
            f"silhouette(cohort)={report['silhouette_cohort']:.3f} "
            f"purity(gender)={report['purity_gender@5']:.3f} "
            f"eta2(gender)={report['between_group_gender']:.3f}"
        )

    # Насколько добавление признаков меняет геометрию одних и тех же историй.
    base_vectors = variants["orders_only"][0].encode(orders_data.database)
    extended_vectors = variants["extended_privacy_safe"][0].encode(extras_data.database)
    base_similarity = cosine_matrix(base_vectors)
    extended_similarity = cosine_matrix(extended_vectors)
    upper = np.triu_indices(len(base_vectors), k=1)
    delta = np.abs(base_similarity[upper] - extended_similarity[upper])

    # Доминирование: сравниваем, насколько пол лучше разделяет пользователей,
    # чем реальный архетип предпочтений.
    dominance = {
        name: {
            "gender_minus_cohort_purity": row["purity_gender@5"] - row["purity_cohort@5"],
            "gender_minus_cohort_eta2": row["between_group_gender"] - row["between_group_cohort"],
            "gender_to_cohort_purity_ratio": (
                row["purity_gender@5"] / row["purity_cohort@5"]
                if row["purity_cohort@5"]
                else float("nan")
            ),
        }
        for name, row in rows.items()
    }

    plot_feature_comparison(rows)
    report = {
        "variants": rows,
        "distance_change": {
            "mean_abs_cosine_delta": float(delta.mean()),
            "p95_abs_cosine_delta": float(np.quantile(delta, 0.95)),
            "max_abs_cosine_delta": float(delta.max()),
        },
        "dominance": dominance,
        "privacy": {
            "sensitive_fields": ["gender", "religion"],
            "recommended_default": "extended_privacy_safe",
            "note": (
                "Пол и религия — специальные категории данных. Их нельзя "
                "использовать в рекомендациях без явного согласия; "
                "диетические ограничения безопаснее применять как hard-фильтр."
            ),
        },
    }
    save_json(report, "features")
    return report


if __name__ == "__main__":
    run()

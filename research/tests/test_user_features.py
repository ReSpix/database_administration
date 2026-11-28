"""Дополнительные характеристики: польза, доминирование, приватность."""

from __future__ import annotations

import numpy as np

from research.embedding_models import (
    BaseTextEncoder,
    ExplicitFeatureEncoder,
    ExtendedTextEncoder,
)
from research.metrics import (
    between_group_variance_ratio,
    cosine_matrix,
    label_purity,
    pairwise_cosine,
)
from research.profiles import (
    ALL_DISHES,
    CUISINES,
    UserExtras,
    extended_text,
    generate_profile,
    profile_from_dishes,
)


def _profile_with_extras():
    profile = profile_from_dishes(
        1, ["Пицца", "Паста"], true_weights={"Пицца": 0.5, "Паста": 0.5}
    )
    profile.extras = UserExtras(
        gender="женский",
        age=31,
        religion="ислам",
        diet=["халяль"],
        liked_dishes=["Пицца"],
        preferred_categories=["Итальянская"],
    )
    return profile


def test_extended_text_contains_declared_features():
    profile = _profile_with_extras()
    text = extended_text(profile, include_sensitive=True)
    assert "Дополнительные характеристики" in text
    assert "Пол:" in text
    assert "Возраст:" in text
    assert "Религиозные предпочтения:" in text
    assert "Диетические ограничения:" in text
    assert "Любимые блюда:" in text
    assert "Предпочитаемые категории:" in text


def test_privacy_safe_text_excludes_sensitive_fields():
    profile = _profile_with_extras()
    text = extended_text(profile, include_sensitive=False)
    assert "Пол:" not in text
    assert "Религиозные предпочтения:" not in text
    assert "Диетические ограничения:" in text
    assert "Предпочитаемые категории:" in text


def test_text_model_dimension_does_not_change_with_extras():
    encoder = BaseTextEncoder()
    extended = ExtendedTextEncoder(include_sensitive=False)
    profile = generate_profile(1, "pizza", seed=42, extras=True)
    assert encoder.encode([profile]).shape[1] == 384
    assert extended.encode([profile]).shape[1] == 384


def test_explicit_feature_dimension_grows(train_profiles):
    orders = ExplicitFeatureEncoder(with_extras=False).fit(train_profiles)
    privacy = ExplicitFeatureEncoder(
        with_extras=True, include_sensitive=False
    ).fit(train_profiles)
    sensitive = ExplicitFeatureEncoder(
        with_extras=True, include_sensitive=True
    ).fit(train_profiles)
    assert sum(size for _, size in orders.blocks) == orders.dim
    assert sum(size for _, size in privacy.blocks) == privacy.dim
    assert sum(size for _, size in sensitive.blocks) == sensitive.dim
    assert privacy.dim == len(CUISINES) + len(ALL_DISHES) + 4 + len(CUISINES) + len(ALL_DISHES)
    assert sensitive.dim == privacy.dim + 12
    assert [name for name, _ in privacy.blocks] == [
        "cuisines", "dishes", "diet", "preferred_categories", "liked_dishes"
    ]


def test_gender_does_not_dominate_order_history(extras_database_profiles):
    profiles = extras_database_profiles
    cohort_labels = [profile.cohort for profile in profiles]
    gender_labels = [profile.extras.gender for profile in profiles]
    vectors = ExtendedTextEncoder(include_sensitive=True).encode(profiles)

    cohort_purity = label_purity(vectors, cohort_labels, k=5)
    gender_purity = label_purity(vectors, gender_labels, k=5)
    cohort_eta = between_group_variance_ratio(vectors, cohort_labels)
    gender_eta = between_group_variance_ratio(vectors, gender_labels)

    assert cohort_purity > gender_purity + 0.1
    assert cohort_eta > gender_eta * 10


def test_adding_extras_changes_geometry_moderately(extras_database_profiles):
    base_vectors = BaseTextEncoder().encode(extras_database_profiles)
    extended_vectors = ExtendedTextEncoder(include_sensitive=False).encode(
        extras_database_profiles
    )
    base_similarity = cosine_matrix(base_vectors)
    extended_similarity = cosine_matrix(extended_vectors)
    upper = np.triu_indices(len(base_vectors), k=1)
    delta = np.abs(base_similarity[upper] - extended_similarity[upper])
    assert 0.001 < float(delta.mean()) < 0.1


def test_order_history_dominates_religion():
    """Религия не должна перевешивать одинаковую историю заказов."""
    history = ["Пицца", "Паста"]
    same_history_muslim = profile_from_dishes(
        1, history, true_weights={"Пицца": 0.5, "Паста": 0.5}
    )
    same_history_muslim.extras = UserExtras(
        gender="мужской", age=30, religion="ислам", diet=["халяль"],
        liked_dishes=["Пицца"], preferred_categories=["Итальянская"],
    )
    same_history_christian = profile_from_dishes(
        2, history, true_weights={"Пицца": 0.5, "Паста": 0.5}
    )
    same_history_christian.extras = UserExtras(
        gender="мужской", age=30, religion="христианство",
        liked_dishes=["Пицца"], preferred_categories=["Итальянская"],
    )
    different_history = profile_from_dishes(
        3, ["Суши", "Роллы"], true_weights={"Суши": 0.5, "Роллы": 0.5}
    )
    different_history.extras = UserExtras(
        gender="мужской", age=30, religion="христианство",
        liked_dishes=["Суши"], preferred_categories=["Японская"],
    )

    encoder = ExtendedTextEncoder(include_sensitive=True)
    vectors = encoder.encode([same_history_muslim, same_history_christian, different_history])
    similarity = cosine_matrix(vectors)
    assert similarity[0, 1] > similarity[0, 2] + 0.02


def test_sensitive_attributes_are_not_default_in_recommendation_text():
    profile = _profile_with_extras()
    safe_text = extended_text(profile, include_sensitive=False)
    assert "мужской" not in safe_text and "женский" not in safe_text
    assert "ислам" not in safe_text and "христианство" not in safe_text

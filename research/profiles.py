"""Генераторы пользовательских профилей и текстов для эмбеддингов.

Профили строятся в том же формате, который возвращает
`backend.recommendations.profiler.get_taste_text`, и прогоняются через
production-шаблон `text_template`. Это позволяет исследовать реальную
модель, не изменяя её код.

Словарь блюд/кухонь опирается на данные проекта (`backend/init_db.py`,
тесты рекомендаций) и расширен типичными категориями доставки еды.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from backend.recommendations.profiler import text_template

# ─────────────────────────── Словарь блюд ───────────────────────────

CUISINES: dict[str, tuple[str, ...]] = {
    "Итальянская": ("Пицца", "Паста", "Ризотто", "Лазанья", "Тирамису"),
    "Американская": ("Бургер", "Картофель фри", "Хот-дог", "Стейк", "Крылышки"),
    "Японская": ("Суши", "Роллы", "Рамен", "Тэрияки", "Мисо-суп"),
    "Китайская": ("Лапша", "Димсамы", "Утка по-пекински", "Рис с овощами"),
    "Грузинская": ("Хачапури", "Хинкали", "Шашлык", "Лобио"),
    "Русская": ("Борщ", "Пельмени", "Блины", "Салат Оливье"),
    "Средиземноморская": ("Шаурма", "Хумус", "Фалафель", "Кебаб"),
    "Мексиканская": ("Тако", "Буррито", "Кесадилья", "Начос"),
    "Здоровая": ("Салат", "Смузи", "Гречка", "Куриная грудка"),
    "Десерты": ("Чизкейк", "Мороженое", "Панна-котта", "Эклер"),
}

# Тип блюда в production-профиле приходит из тегов. Для исследования
# считаем типом само название блюда: это консервативно и не добавляет
# модели скрытой информации.
DISH_TYPE: dict[str, str] = {dish: dish for dishes in CUISINES.values() for dish in dishes}
DISH_CUISINE: dict[str, str] = {
    dish: cuisine for cuisine, dishes in CUISINES.items() for dish in dishes
}
ALL_DISHES: tuple[str, ...] = tuple(DISH_TYPE)
DISH_INDEX = {dish: index for index, dish in enumerate(ALL_DISHES)}

# ─────────────────────────── Архетипы предпочтений ───────────────────────────

COHORT_SPECS: dict[str, dict[str, float]] = {
    "pizza": {"Итальянская": 1.0},
    "burger": {"Американская": 1.0},
    "sushi": {"Японская": 1.0},
    "asian": {"Японская": 0.6, "Китайская": 0.4},
    "georgian": {"Грузинская": 0.7, "Русская": 0.3},
    "russian": {"Русская": 1.0},
    "healthy": {"Здоровая": 0.7, "Средиземноморская": 0.3},
    "meat": {"Американская": 0.6, "Грузинская": 0.4},
    "mexican": {"Мексиканская": 0.7, "Американская": 0.3},
    "mediterranean": {"Средиземноморская": 1.0},
    "dessert": {"Десерты": 0.6, "Итальянская": 0.4},
    "mixed": {cuisine: 1.0 for cuisine in CUISINES},
}
COHORTS: tuple[str, ...] = tuple(COHORT_SPECS)

# ─────────────────────────── Структуры ───────────────────────────


@dataclass
class UserExtras:
    """Дополнительные (в т.ч. потенциально чувствительные) характеристики."""

    gender: str | None = None
    age: int | None = None
    religion: str | None = None
    diet: list[str] = field(default_factory=list)
    liked_dishes: list[str] = field(default_factory=list)
    preferred_categories: list[str] = field(default_factory=list)


@dataclass
class UserProfile:
    user_id: int
    kitchens: list[tuple[str, int]]
    dish_types: list[tuple[str, int]]
    last_orders: list[tuple[str, int]]
    cohort: str = "mixed"
    # Латентные предпочтения по всему словарю блюд — «истина» для оценки
    # семантического сходства, не зависящая ни от одной из моделей.
    true_weights: dict[str, float] = field(default_factory=dict)
    extras: UserExtras | None = None
    declared_categories: list[str] = field(default_factory=list)

    def as_taste_profile(self) -> dict:
        return {
            "user_id": self.user_id,
            "kitchens": list(self.kitchens),
            "dish_types": list(self.dish_types),
            "last_orders": list(self.last_orders),
        }

    @property
    def history_size(self) -> int:
        return sum(amount for _, amount in self.last_orders)

    @property
    def is_empty(self) -> bool:
        return not self.last_orders and not self.kitchens and not self.dish_types


# ─────────────────────────── Текст профиля ───────────────────────────

SENSITIVE_FIELDS = ("gender", "religion")


def profile_text(profile: UserProfile, *, include_user_id: bool = True) -> str:
    """Production-текст профиля.

    `include_user_id=False` — диагностический вариант: убираем строку с
    идентификатором, чтобы измерить вклад случайного ID в геометрию.
    """
    text = text_template(profile.as_taste_profile())
    if include_user_id:
        return text
    _, _, rest = text.partition("\n\n")
    return rest


def extended_text(
    profile: UserProfile,
    *,
    include_user_id: bool = True,
    include_sensitive: bool = True,
    include_age: bool = True,
) -> str:
    """Профиль + дополнительные характеристики.

    По умолчанию чувствительные поля (пол, религия) включаются только
    для исследовательского сравнения. В рекомендательном контуре их
    использовать нельзя без явного согласия (см. README).
    """
    text = profile_text(profile, include_user_id=include_user_id)
    extras = profile.extras or UserExtras()
    lines: list[str] = ["", "Дополнительные характеристики:"]
    if include_sensitive and extras.gender:
        lines.append(f"Пол: {extras.gender}")
    if include_age and extras.age is not None:
        lines.append(f"Возраст: {extras.age}")
    if include_sensitive and extras.religion:
        lines.append(f"Религиозные предпочтения: {extras.religion}")
    if extras.diet:
        lines.append("Диетические ограничения: " + ", ".join(extras.diet))
    if extras.liked_dishes:
        lines.append("Любимые блюда: " + ", ".join(extras.liked_dishes))
    if extras.preferred_categories:
        lines.append(
            "Предпочитаемые категории: " + ", ".join(extras.preferred_categories)
        )
    if profile.declared_categories:
        lines.append(
            "Заявленные категории: " + ", ".join(profile.declared_categories)
        )
    return text + "\n".join(lines) + "\n"


def profile_tokens(profile: UserProfile) -> list[str]:
    """Структурированные токены для альтернативных (не-трансформерных) моделей."""
    tokens: list[str] = []
    for name, amount in profile.kitchens:
        tokens.extend([f"kitchen={name}"] * min(int(amount), 20))
    for name, amount in profile.dish_types:
        tokens.extend([f"type={name}"] * min(int(amount), 20))
    for name, amount in profile.last_orders:
        tokens.extend([f"dish={name}"] * min(int(amount), 20))
    for name in profile.declared_categories:
        tokens.extend([f"declared={name}"] * 3)
    if profile.extras:
        extras = profile.extras
        for diet in extras.diet:
            tokens.extend([f"diet={diet}"] * 2)
        for dish in extras.liked_dishes:
            tokens.extend([f"liked={dish}"] * 2)
        for category in extras.preferred_categories:
            tokens.extend([f"category={category}"] * 2)
        if extras.gender:
            tokens.append(f"gender={extras.gender}")
        if extras.religion:
            tokens.append(f"religion={extras.religion}")
        if extras.age is not None:
            tokens.append(f"age_bucket={extras.age // 10}")
    return tokens


# ─────────────────────────── Генерация ───────────────────────────


def cohort_latent_weights(cohort: str, rng: np.random.Generator | None = None) -> dict[str, float]:
    """Латентное распределение предпочтений по блюдам для архетипа."""
    spec = COHORT_SPECS[cohort]
    weights: dict[str, float] = {}
    for cuisine, cuisine_weight in spec.items():
        dishes = CUISINES[cuisine]
        for dish in dishes:
            noise = 1.0 if rng is None else float(rng.lognormal(0.0, 0.35))
            weights[dish] = cuisine_weight / len(dishes) * noise
    total = sum(weights.values())
    return {dish: value / total for dish, value in weights.items()}


def _aggregate(
    amounts: Counter[str], mapping: dict[str, str]
) -> list[tuple[str, int]]:
    grouped: Counter[str] = Counter()
    for dish, amount in amounts.items():
        grouped[mapping[dish]] += amount
    return sorted(grouped.items(), key=lambda item: (-item[1], item[0]))


def generate_profile(
    user_id: int,
    cohort: str,
    *,
    seed: int = 42,
    n_order_events: int | None = None,
    extras: bool = False,
    declared_categories: bool = False,
) -> UserProfile:
    """Сгенерировать историю заказов, согласованную с архетипом.

    `n_order_events=None` — случайное число от 1 до 8. Явное значение
    используется для сценариев cold start.
    """
    rng = np.random.default_rng([seed, user_id])
    latent = cohort_latent_weights(cohort, rng)
    dishes = list(latent)
    probabilities = np.array([latent[dish] for dish in dishes], dtype=float)
    probabilities /= probabilities.sum()

    events = int(rng.integers(1, 9)) if n_order_events is None else n_order_events
    amounts: Counter[str] = Counter()
    for _ in range(max(events, 0)):
        count = int(rng.integers(1, 4))
        chosen = rng.choice(dishes, size=min(count, len(dishes)), replace=False, p=probabilities)
        for dish in np.atleast_1d(chosen):
            amounts[str(dish)] += int(rng.integers(1, 3))

    last_orders = sorted(amounts.items(), key=lambda item: (-item[1], item[0]))[:10]
    profile = UserProfile(
        user_id=user_id,
        kitchens=_aggregate(amounts, DISH_CUISINE),
        dish_types=_aggregate(amounts, DISH_TYPE),
        last_orders=last_orders,
        cohort=cohort,
        true_weights=latent,
        declared_categories=list(COHORT_SPECS[cohort]) if declared_categories else [],
    )
    if extras:
        profile.extras = generate_extras(profile, seed=seed)
    return profile


def generate_extras(profile: UserProfile, *, seed: int = 42) -> UserExtras:
    """Дополнительные характеристики, частично коррелирующие с архетипом."""
    rng = np.random.default_rng([seed, profile.user_id, 7])
    gender = str(rng.choice(["женский", "мужской"]))
    age = int(rng.integers(18, 66))
    religion = str(
        rng.choice(
            ["нет", "христианство", "ислам", "иудаизм", "индуизм"],
            p=[0.45, 0.35, 0.10, 0.05, 0.05],
        )
    )
    diet: list[str] = []
    if religion == "ислам":
        diet.append("халяль")
    elif religion == "иудаизм":
        diet.append("кошер")
    elif religion == "индуизм":
        diet.append("вегетарианство")
    if profile.cohort == "healthy" and rng.random() < 0.5:
        diet.append("вегетарианство")
    if rng.random() < 0.08:
        diet.append("без глютена")
    if rng.random() < 0.05:
        diet.append("без лактозы")

    latent = profile.true_weights or cohort_latent_weights(profile.cohort)
    dishes = list(latent)
    probabilities = np.array([latent[dish] for dish in dishes], dtype=float)
    probabilities /= probabilities.sum()
    liked = rng.choice(dishes, size=min(3, len(dishes)), replace=False, p=probabilities)
    return UserExtras(
        gender=gender,
        age=age,
        religion=religion,
        diet=sorted(set(diet)),
        liked_dishes=[str(dish) for dish in liked],
        preferred_categories=list(COHORT_SPECS[profile.cohort]),
    )


def generate_dataset(
    n: int,
    *,
    seed: int = 42,
    cohorts: Iterable[str] = COHORTS,
    start_id: int = 1,
    extras: bool = False,
) -> list[UserProfile]:
    """Сбалансированный по архетипам набор пользователей."""
    cohort_list = list(cohorts)
    return [
        generate_profile(
            start_id + index,
            cohort_list[index % len(cohort_list)],
            seed=seed,
            extras=extras,
        )
        for index in range(n)
    ]


# ─────────────────────────── Специальные сценарии ───────────────────────────


def profile_from_dishes(
    user_id: int,
    dishes: Iterable[str],
    *,
    cohort: str = "custom",
    true_weights: dict[str, float] | None = None,
) -> UserProfile:
    """Явный профиль из списка блюд (для треугольника и unit-тестов)."""
    amounts = Counter({dish: 1 for dish in dishes})
    if true_weights is None:
        true_weights = {dish: 1.0 / len(amounts) for dish in amounts}
    return UserProfile(
        user_id=user_id,
        kitchens=_aggregate(amounts, DISH_CUISINE),
        dish_types=_aggregate(amounts, DISH_TYPE),
        last_orders=sorted(amounts.items()),
        cohort=cohort,
        true_weights=true_weights,
    )


def triangle_profiles() -> list[UserProfile]:
    """A: роллы+пицца, B: пицца+бургер, C: бургер+роллы.

    Каждая пара делит ровно одну категорию, поэтому с точки зрения
    семантики все три пары должны быть примерно одинаково близки.
    """
    return [
        profile_from_dishes(
            9001, ["Роллы", "Пицца"], cohort="triangle_a",
            true_weights={"Роллы": 0.5, "Пицца": 0.5},
        ),
        profile_from_dishes(
            9002, ["Пицца", "Бургер"], cohort="triangle_b",
            true_weights={"Пицца": 0.5, "Бургер": 0.5},
        ),
        profile_from_dishes(
            9003, ["Бургер", "Роллы"], cohort="triangle_c",
            true_weights={"Бургер": 0.5, "Роллы": 0.5},
        ),
    ]


def cold_start_profiles(
    cohort: str = "pizza", *, seed: int = 42, start_id: int = 8000
) -> dict[str, UserProfile]:
    """Набор профилей разной степени заполненности для cold start."""
    empty = UserProfile(
        user_id=start_id,
        kitchens=[],
        dish_types=[],
        last_orders=[],
        cohort=cohort,
        true_weights=cohort_latent_weights(cohort),
    )
    minimal = UserProfile(
        user_id=start_id + 1,
        kitchens=[(next(iter(COHORT_SPECS[cohort])), 1)],
        dish_types=[],
        last_orders=[],
        cohort=cohort,
        true_weights=cohort_latent_weights(cohort),
    )
    one = generate_profile(start_id + 2, cohort, seed=seed, n_order_events=1)
    few = generate_profile(start_id + 3, cohort, seed=seed, n_order_events=3)
    full = generate_profile(start_id + 4, cohort, seed=seed, n_order_events=8)
    with_extras = UserProfile(
        user_id=start_id + 5,
        kitchens=[],
        dish_types=[],
        last_orders=[],
        cohort=cohort,
        true_weights=cohort_latent_weights(cohort),
        extras=generate_extras(empty, seed=seed),
        declared_categories=list(COHORT_SPECS[cohort]),
    )
    return {
        "empty": empty,
        "minimal": minimal,
        "one_order": one,
        "few_orders": few,
        "full_history": full,
        "empty_with_extras": with_extras,
    }


def empty_profiles(
    n: int, *, cohort: str = "pizza", seed: int = 42, start_id: int = 7000
) -> list[UserProfile]:
    """Несколько пустых профилей с разными user_id (проверка коллапса)."""
    return [
        UserProfile(
            user_id=start_id + index,
            kitchens=[],
            dish_types=[],
            last_orders=[],
            cohort=cohort,
            true_weights=cohort_latent_weights(cohort),
        )
        for index in range(n)
    ]


# ─────────────────────────── «Истинное» сходство ───────────────────────────


def true_weight_matrix(profiles: Iterable[UserProfile]) -> np.ndarray:
    """Матрица латентных предпочтений (N × число блюд), L2-нормированная."""
    rows = []
    for profile in profiles:
        row = np.zeros(len(ALL_DISHES), dtype=np.float64)
        for dish, weight in profile.true_weights.items():
            if dish in DISH_INDEX:
                row[DISH_INDEX[dish]] = weight
        norm = np.linalg.norm(row)
        rows.append(row / norm if norm else row)
    return np.vstack(rows) if rows else np.zeros((0, len(ALL_DISHES)))

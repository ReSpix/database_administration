"""Модели формирования эмбеддингов для сравнительного исследования.

Базовая модель — production-код (`backend.recommendations.embeddings`).
Альтернативные модели построены только на тех же входных данных
(структура профиля), поэтому сравнение остаётся честным.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from research.config import BASE_DIM, CACHE_DIR, SEED
from research.profiles import (
    DISH_TYPE,
    UserProfile,
    extended_text,
    profile_text,
    profile_tokens,
)

# ─────────────────────────── Кэш текстовых эмбеддингов ───────────────────────────

_TEXT_CACHE_PATH = CACHE_DIR / "base_text_embeddings.pkl"
_TEXT_CACHE: dict[str, np.ndarray] | None = None


def _text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, np.ndarray]:
    global _TEXT_CACHE
    if _TEXT_CACHE is None:
        if _TEXT_CACHE_PATH.exists():
            with _TEXT_CACHE_PATH.open("rb") as handle:
                _TEXT_CACHE = pickle.load(handle)
        else:
            _TEXT_CACHE = {}
    return _TEXT_CACHE


def _save_cache() -> None:
    cache = _load_cache()
    tmp = _TEXT_CACHE_PATH.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(_TEXT_CACHE_PATH)


def encode_texts(texts: Sequence[str], *, batch_size: int = 64) -> np.ndarray:
    """Батчевое кодирование production-моделью с дисковым кэшем."""
    cache = _load_cache()
    keys = [_text_key(text) for text in texts]
    missing_texts: list[str] = []
    missing_keys: list[str] = []
    for key, text in zip(keys, texts):
        if key not in cache and key not in missing_keys:
            missing_keys.append(key)
            missing_texts.append(text)

    if missing_texts:
        # Импорт ленивый: тесты чистой геометрии не обязаны грузить модель.
        from backend.recommendations.embeddings import embedding_model

        vectors = list(embedding_model.embed(missing_texts, batch_size=batch_size))
        for key, vector in zip(missing_keys, vectors):
            cache[key] = np.asarray(vector, dtype=np.float32)
        _save_cache()

    return np.stack([cache[key] for key in keys]).astype(np.float32)


# ─────────────────────────── Метрики/нормализация ───────────────────────────


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _pad_to_dim(matrix: np.ndarray, dim: int) -> np.ndarray:
    if matrix.shape[1] >= dim:
        return matrix[:, :dim]
    padding = np.zeros((matrix.shape[0], dim - matrix.shape[1]), dtype=matrix.dtype)
    return np.hstack([matrix, padding])


# ─────────────────────────── Базовые обёртки ───────────────────────────


class BaseTextEncoder:
    """Production-модель: fastembed → 384-мерный вектор."""

    kind = "base"

    def __init__(self, *, include_user_id: bool = True, truncate_dim: int | None = None):
        self.include_user_id = include_user_id
        self.truncate_dim = truncate_dim
        self.dim = truncate_dim or BASE_DIM
        if truncate_dim is None:
            self.name = "base_text_384" if include_user_id else "base_text_no_id_384"
        else:
            self.name = f"base_truncated_{self.dim}"

    def fit(self, profiles: Iterable[UserProfile]) -> "BaseTextEncoder":
        return self

    def encode_raw(self, profiles: Iterable[UserProfile]) -> np.ndarray:
        profiles = list(profiles)
        texts = [
            profile_text(profile, include_user_id=self.include_user_id)
            for profile in profiles
        ]
        matrix = encode_texts(texts)
        if self.truncate_dim is not None:
            matrix = matrix[:, : self.truncate_dim]
        return matrix

    def encode(self, profiles: Iterable[UserProfile], *, normalize: bool = True) -> np.ndarray:
        matrix = self.encode_raw(profiles)
        return l2_normalize(matrix) if normalize else matrix


class ExtendedTextEncoder(BaseTextEncoder):
    """Production-модель на тексте с дополнительными характеристиками."""

    kind = "extended_text"

    def __init__(self, *, include_sensitive: bool = True, include_age: bool = True):
        super().__init__()
        self.include_sensitive = include_sensitive
        self.include_age = include_age
        suffix = "sensitive" if include_sensitive else "privacy_safe"
        self.name = f"extended_text_{suffix}"

    def encode_raw(self, profiles: Iterable[UserProfile]) -> np.ndarray:
        texts = [
            extended_text(
                profile,
                include_user_id=True,
                include_sensitive=self.include_sensitive,
                include_age=self.include_age,
            )
            for profile in profiles
        ]
        return encode_texts(texts)


# ─────────────────────────── PCA над базовой моделью ───────────────────────────


class PCABaseEncoder:
    """Снижение размерности базовых эмбеддингов через PCA.

    PCA обучается на отдельном train-наборе и не видит ни базу поиска,
    ни запросы. Это позволяет получить 16…256 измерений, сохраняя
    максимум дисперсии исходного представления.
    """

    kind = "pca"

    def __init__(self, dim: int):
        if not 1 <= dim <= BASE_DIM:
            raise ValueError(f"dim must be in [1, {BASE_DIM}]")
        self.dim = dim
        self.name = f"pca_{dim}"
        self._base = BaseTextEncoder()
        self._pca = None
        self._actual_dim = dim

    def fit(self, profiles: Iterable[UserProfile]) -> "PCABaseEncoder":
        from sklearn.decomposition import PCA

        matrix = self._base.encode(profiles, normalize=True)
        self._actual_dim = max(1, min(self.dim, min(matrix.shape)))
        self._pca = PCA(
            n_components=self._actual_dim,
            random_state=SEED,
            svd_solver="randomized",
        )
        self._pca.fit(matrix)
        return self

    def encode(self, profiles: Iterable[UserProfile], *, normalize: bool = True) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("PCABaseEncoder is not fitted")
        matrix = self._pca.transform(self._base.encode(profiles, normalize=True))
        matrix = _pad_to_dim(matrix, self.dim)
        return l2_normalize(matrix) if normalize else matrix

    @property
    def explained_variance_ratio(self) -> float:
        if self._pca is None:
            return float("nan")
        return float(self._pca.explained_variance_ratio_.sum())


# ─────────────────────────── TF-IDF + SVD ───────────────────────────


class SVDEncoder:
    """Альтернативная архитектура: TF-IDF по структуре профиля + SVD.

    Не использует трансформер и не зависит от формулировок шаблона.
    Вектор размерности d получается из разреженной матрицы признаков.
    """

    kind = "svd"

    def __init__(self, dim: int):
        self.requested_dim = dim
        self.dim = dim
        self.name = f"svd_{dim}"
        self._vectorizer = None
        self._svd = None
        self._actual_dim = dim
        self.vocabulary_size = 0

    def fit(self, profiles: Iterable[UserProfile]) -> "SVDEncoder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        documents = [" ".join(profile_tokens(profile)) for profile in profiles]
        self._vectorizer = TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, norm="l2"
        )
        matrix = self._vectorizer.fit_transform(documents)
        self.vocabulary_size = matrix.shape[1]
        # SVD не может дать больше компонент, чем признаков/объектов.
        self._actual_dim = max(1, min(self.requested_dim, matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=self._actual_dim, random_state=SEED)
        self._svd.fit(matrix)
        return self

    def encode(self, profiles: Iterable[UserProfile], *, normalize: bool = True) -> np.ndarray:
        if self._svd is None or self._vectorizer is None:
            raise RuntimeError("SVDEncoder is not fitted")
        documents = [" ".join(profile_tokens(profile)) for profile in profiles]
        matrix = self._vectorizer.transform(documents)
        reduced = self._svd.transform(matrix)
        reduced = _pad_to_dim(reduced, self.requested_dim)
        return l2_normalize(reduced) if normalize else reduced

    @property
    def explained_variance_ratio(self) -> float:
        if self._svd is None:
            return float("nan")
        return float(self._svd.explained_variance_ratio_.sum())


# ─────────────────────────── Feature hashing ───────────────────────────


class HashEncoder:
    """Альтернатива без обучения: signed feature hashing структурных токенов."""

    kind = "hash"

    def __init__(self, dim: int):
        self.dim = dim
        self.name = f"hash_{dim}"
        self._vectorizer = None

    def fit(self, profiles: Iterable[UserProfile]) -> "HashEncoder":
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=self.dim,
            alternate_sign=True,
            norm="l2",
            token_pattern=r"\S+",
            lowercase=False,
        )
        return self

    def encode(self, profiles: Iterable[UserProfile], *, normalize: bool = True) -> np.ndarray:
        if self._vectorizer is None:
            self.fit(profiles)
        documents = [" ".join(profile_tokens(profile)) for profile in profiles]
        matrix = self._vectorizer.transform(documents).toarray()
        return l2_normalize(matrix) if normalize else matrix


# ─────────────────────────── Явные интерпретируемые признаки ───────────────────────────


class ExplicitFeatureEncoder:
    """Явный вектор: кухни, блюда, ограничения и (опционально) доп. признаки.

    Нужен, чтобы показать, как меняется размерность при добавлении
    характеристик и какие блоки начинают доминировать.
    """

    kind = "explicit"

    def __init__(self, *, with_extras: bool = False, include_sensitive: bool = True):
        self.with_extras = with_extras
        self.include_sensitive = include_sensitive
        self.name = "explicit_with_extras" if with_extras else "explicit_orders"
        self.dim = 0
        self.blocks: list[tuple[str, int]] = []

    def _block_sizes(self) -> list[tuple[str, int]]:
        from research.profiles import ALL_DISHES, CUISINES

        blocks = [
            ("cuisines", len(CUISINES)),
            ("dishes", len(ALL_DISHES)),
        ]
        if self.with_extras:
            blocks.append(("diet", 4))
            blocks.append(("preferred_categories", len(CUISINES)))
            blocks.append(("liked_dishes", len(ALL_DISHES)))
            if self.include_sensitive:
                blocks.append(("gender", 2))
                blocks.append(("religion", 5))
                blocks.append(("age_bucket", 5))
        return blocks

    def fit(self, profiles: Iterable[UserProfile]) -> "ExplicitFeatureEncoder":
        self.blocks = self._block_sizes()
        self.dim = sum(size for _, size in self.blocks)
        return self

    def encode(self, profiles: Iterable[UserProfile], *, normalize: bool = True) -> np.ndarray:
        from research.profiles import ALL_DISHES, CUISINES

        if not self.blocks:
            self.fit(profiles)
        rows = []
        cuisine_index = {name: index for index, name in enumerate(CUISINES)}
        dish_index = {name: index for index, name in enumerate(ALL_DISHES)}
        diet_values = ("вегетарианство", "халяль", "кошер", "без глютена")
        religion_values = ("нет", "христианство", "ислам", "иудаизм", "индуизм")
        for profile in profiles:
            vector = np.zeros(self.dim, dtype=np.float64)
            offset = 0
            for name, amount in profile.kitchens:
                if name in cuisine_index:
                    vector[offset + cuisine_index[name]] += amount
            offset += len(CUISINES)
            for name, amount in profile.last_orders:
                if name in dish_index:
                    vector[offset + dish_index[name]] += amount
            offset += len(ALL_DISHES)
            if self.with_extras:
                extras = profile.extras
                if extras is not None:
                    for diet in extras.diet:
                        if diet in diet_values:
                            vector[offset + diet_values.index(diet)] = 1.0
                offset += 4
                categories = (
                    extras.preferred_categories if extras is not None else []
                ) or profile.declared_categories
                for category in categories:
                    if category in cuisine_index:
                        vector[offset + cuisine_index[category]] += 1.0
                offset += len(CUISINES)
                liked = extras.liked_dishes if extras is not None else []
                for dish in liked:
                    if dish in dish_index:
                        vector[offset + dish_index[dish]] += 1.0
                offset += len(ALL_DISHES)
                if self.include_sensitive:
                    if extras is not None and extras.gender:
                        vector[offset + (0 if extras.gender == "женский" else 1)] = 1.0
                    offset += 2
                    if extras is not None and extras.religion in religion_values:
                        vector[offset + religion_values.index(extras.religion)] = 1.0
                    offset += 5
                    if extras is not None and extras.age is not None:
                        # 5 корзин: 18–29, 30–39, 40–49, 50–59, 60+.
                        bucket = min(max(extras.age // 10 - 1, 0), 4)
                        vector[offset + bucket] = 1.0
                    offset += 5
            rows.append(vector)
        matrix = np.vstack(rows) if rows else np.zeros((0, self.dim))
        return l2_normalize(matrix) if normalize else matrix


# ─────────────────────────── Фабрика ───────────────────────────


def make_encoder(kind: str, dim: int | None = None, **kwargs):
    if kind == "base":
        return BaseTextEncoder(**kwargs)
    if kind == "base_no_id":
        return BaseTextEncoder(include_user_id=False, **kwargs)
    if kind == "base_truncated":
        if dim is None:
            raise ValueError("dim is required for base_truncated")
        return BaseTextEncoder(truncate_dim=dim, **kwargs)
    if kind == "extended_text":
        return ExtendedTextEncoder(**kwargs)
    if kind == "pca":
        if dim is None:
            raise ValueError("dim is required for pca")
        return PCABaseEncoder(dim)
    if kind == "svd":
        if dim is None:
            raise ValueError("dim is required for svd")
        return SVDEncoder(dim)
    if kind == "hash":
        if dim is None:
            raise ValueError("dim is required for hash")
        return HashEncoder(dim)
    if kind == "explicit":
        return ExplicitFeatureEncoder(**kwargs)
    raise ValueError(f"Unknown encoder kind: {kind}")


def fit_encoder(encoder, profiles: Iterable[UserProfile]):
    return encoder.fit(profiles)

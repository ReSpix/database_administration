"""FlavorGraph2Vec для списков блюд и исследовательских профилей."""

from collections.abc import Iterable
import csv
import hashlib
import io
from pathlib import Path
import pickle
from tempfile import gettempdir
from urllib.request import urlopen

import numpy as np

from research.dish_ingredients import DISH_INGREDIENTS, ingredient_profile
from research.embedding_models import l2_normalize
from research.profiles import UserProfile


NODES_URL = "https://raw.githubusercontent.com/lamypark/FlavorGraph/master/input/nodes_191120.csv"
WEIGHTS_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1MN2dGr-e8x09XSfj0kG4MahTRFY8GDw4&export=download&confirm=t"
)
NODES_SHA256 = "ea59d1858ae3a41de14aeabda32e6274693ea7897eb6ae1a3b7262bac5526d5a"
WEIGHTS_SHA256 = "36671d66942931f3af436c35db7cab21ecfc0b913ec0654804f3ff3eb9051bb9"


def _asset(path: Path, url: str, expected_hash: str) -> bytes:
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"Контрольная сумма файла FlavorGraph не совпала: {path}")
    if not path.exists():
        path.write_bytes(payload)
    return payload


class FlavorGraphEncoder:
    """Среднее векторов ингредиентов с весами блюд из истории заказов."""

    name = "FlavorGraph2Vec"
    dim = 300

    def __init__(self, ingredient_vectors: dict[str, np.ndarray]):
        self.ingredient_vectors = ingredient_vectors

    @classmethod
    def from_release(cls, *, nodes: Path | None = None, weights: Path | None = None):
        cache = Path(gettempdir())
        node_data = _asset(nodes or cache / "dbms_flavor_nodes.csv", NODES_URL, NODES_SHA256)
        weights_data = _asset(
            weights or cache / "dbms_flavor_official.pkl", WEIGHTS_URL, WEIGHTS_SHA256
        )
        # Десериализуем только опубликованный авторами файл с проверенным SHA-256.
        embeddings = pickle.loads(weights_data)
        catalogue = {item for recipe in DISH_INGREDIENTS.values() for item in recipe}
        vectors = {}
        for node in csv.DictReader(io.StringIO(node_data.decode("utf-8-sig"))):
            if node["node_type"] != "ingredient" or node["name"] not in catalogue:
                continue
            vector = embeddings.get(node["node_id"])
            if vector is not None and np.shape(vector) == (cls.dim,):
                vectors[node["name"]] = np.asarray(vector, dtype=np.float64)
        return cls(vectors)

    def missing_ingredients(self) -> set[str]:
        catalogue = {item for recipe in DISH_INGREDIENTS.values() for item in recipe}
        return catalogue.difference(self.ingredient_vectors)

    def encode_orders(
        self,
        orders: Iterable[str | tuple[str, float]],
        *,
        liked_dishes: Iterable[str] = (),
    ) -> np.ndarray:
        """Построить 300D-вектор, используя любимые блюда при пустой истории."""
        composition = ingredient_profile(orders)
        if not composition:
            favorites = dict.fromkeys(dish.strip().casefold() for dish in liked_dishes if dish.strip())
            composition = ingredient_profile(favorites)
        vector = np.zeros(self.dim)
        for ingredient, weight in composition.items():
            if ingredient in self.ingredient_vectors:
                vector += weight * self.ingredient_vectors[ingredient]
        return l2_normalize(vector[None, :])[0]

    def encode(self, profiles: Iterable[UserProfile]) -> np.ndarray:
        rows = [
            self.encode_orders(
                profile.last_orders,
                liked_dishes=profile.extras.liked_dishes if profile.extras else (),
            )
            for profile in profiles
        ]
        return np.vstack(rows) if rows else np.empty((0, self.dim))


def center_profiles(vectors: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Вычесть среднее train и сохранить нули у профилей без сигнала."""
    present = np.any(vectors != 0, axis=1, keepdims=True)
    return l2_normalize(np.where(present, vectors - mean, 0))

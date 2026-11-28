"""Фикстуры исследовательских тестов (не затрагивают tests/conftest.py)."""

from __future__ import annotations

import pytest

from research.embedding_models import BaseTextEncoder
from research.profiles import generate_dataset

SEED = 123


@pytest.fixture(scope="session")
def train_profiles():
    return generate_dataset(200, seed=SEED, start_id=40_000)


@pytest.fixture(scope="session")
def database_profiles():
    return generate_dataset(120, seed=SEED, start_id=50_000)


@pytest.fixture(scope="session")
def query_profiles():
    return generate_dataset(24, seed=SEED, start_id=60_000)


@pytest.fixture(scope="session")
def extras_database_profiles():
    return generate_dataset(120, seed=SEED, start_id=50_000, extras=True)


@pytest.fixture(scope="session")
def extras_query_profiles():
    return generate_dataset(24, seed=SEED, start_id=60_000, extras=True)


@pytest.fixture(scope="session")
def base_encoder():
    return BaseTextEncoder()


@pytest.fixture(scope="session")
def database_vectors(base_encoder, database_profiles):
    return base_encoder.encode(database_profiles)


@pytest.fixture(scope="session")
def query_vectors(base_encoder, query_profiles):
    return base_encoder.encode(query_profiles)


@pytest.fixture(scope="session")
def database_labels(database_profiles):
    return [profile.cohort for profile in database_profiles]


@pytest.fixture(scope="session")
def query_labels(query_profiles):
    return [profile.cohort for profile in query_profiles]

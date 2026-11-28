"""Единые параметры экспериментов.

Все эксперименты используют эти константы, чтобы сравнение моделей
проводилось на одинаковых данных и одинаковых сценариях.
"""

from __future__ import annotations

from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = RESEARCH_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
CACHE_DIR = ARTIFACTS_DIR / "cache"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

for _directory in (ARTIFACTS_DIR, FIGURES_DIR, CACHE_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# ─────────────────────────── Воспроизводимость ───────────────────────────
SEED = 42

# ─────────────────────────── Размерности ───────────────────────────
# Фактическая размерность production-модели (paraphrase-multilingual-MiniLM-L12-v2).
BASE_DIM = 384
# Размерность, указанная в задании. Проверяем её отдельно, чтобы показать
# расхождение между ожиданием и фактической моделью.
STATED_DIM = 378
DIMS = (16, 32, 64, 128, 256, STATED_DIM, BASE_DIM)

# ─────────────────────────── Метрики поиска ───────────────────────────
K = 5
K_VALUES = (1, 5, 10)

# ─────────────────────────── Размеры выборок ───────────────────────────
N_TRAIN = 1000          # обучение PCA/SVD/IDF (не пересекается с базой поиска)
N_DB = 1000             # «существующие» пользователи в индексе
N_QUERIES = 200         # новые пользователи-запросы
N_SCALING = (50, 100, 500, 1000)
N_PAIRWISE = 1000       # для распределений попарных метрик

# ─────────────────────────── Cold start ───────────────────────────
N_COLD_PER_COHORT = 5

# ─────────────────────────── Квантование ───────────────────────────
QUANTIZATION_SCHEMES = ("fp32", "fp16", "int8", "int4", "int4_centered")

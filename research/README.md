# Исследование качества эмбеддингов рекомендательной системы

Изолированный исследовательский пакет для оценки production-модели эмбеддингов
(`backend/recommendations/embeddings.py`) и сравнения альтернативных подходов.

## Структура

```
research/
├── config.py                    # Единые параметры экспериментов
├── profiles.py                  # Генераторы пользовательских профилей
├── embedding_models.py          # Модели формирования эмбеддингов
├── metrics.py                   # Метрики сходства и ранжирования
├── quantization.py              # Методы квантования (FP32/FP16/INT8/INT4)
├── visualization.py             # Графики (matplotlib + UMAP)
├── experiments/
│   ├── common.py                # Общие данные и протокол оценки
│   ├── model_comparison.py      # Сравнение моделей и размерностей
│   ├── similarity_analysis.py   # Геометрия: треугольник, TOP-K, масштабирование
│   ├── cold_start.py            # Холодный старт и fallback-стратегии
│   ├── features.py              # Дополнительные характеристики
│   ├── quantization.py          # Эксперименты с квантованием
│   ├── visualization.py         # Пересборка всех графиков из кэша
│   └── run_all.py               # Полный прогон + SUMMARY.md
├── tests/
│   ├── conftest.py              # Фикстуры для pytest
│   ├── test_embedding_geometry.py
│   ├── test_user_similarity.py
│   ├── test_cold_start.py
│   ├── test_embedding_dimensions.py
│   ├── test_quantization.py
│   └── test_user_features.py
├── notebooks/
│   └── embedding_analysis.ipynb # Полный воспроизводимый отчёт
└── artifacts/                   # Результаты (создаются автоматически)
    ├── figures/                 # PNG-графики
    ├── cache/                   # Кэш эмбеддингов production-модели
    └── reports/                 # JSON/CSV/NPZ отчёты
```

## Быстрый старт

```bash
# 1. Установка зависимостей (в корне проекта)
cd /home/maks/HW/DBMS_administration
uv sync --group dev
uv pip install numpy scipy scikit-learn matplotlib umap-learn

# 2. Запуск всех экспериментов
uv run python -m research.experiments.run_all

# 3. Только тесты
uv run pytest research/tests -v

# 4. Отдельные эксперименты
uv run python -m research.experiments.model_comparison
uv run python -m research.experiments.similarity_analysis
uv run python -m research.experiments.cold_start
uv run python -m research.experiments.features
uv run python -m research.experiments.quantization

# 5. Пересборка графиков из кэша (без пересчёта эмбеддингов)
uv run python -m research.experiments.visualization
```

## Jupyter Notebook

```bash
cd /home/maks/HW/DBMS_administration
uv run jupyter lab research/notebooks/embedding_analysis.ipynb
```

Ноутбук содержит последовательное исследование с графиками и выводами.

## Ключевые параметры (config.py)

| Параметр | Значение | Описание |
|----------|----------|----------|
| `SEED` | 42 | Воспроизводимость |
| `BASE_DIM` | 384 | Фактическая размерность production-модели |
| `DIMS` | 16, 32, 64, 128, 256, 378, 384 | Сравниваемые размерности |
| `N_TRAIN` | 1000 | Train-набор для PCA/SVD |
| `N_DB` | 1000 | Пользователи в базе поиска |
| `N_QUERIES` | 200 | Запросы для оценки |
| `K` | 5 | TOP-K для метрик |
| `QUANTIZATION_SCHEMES` | fp32, fp16, int8, int4, int4_centered | Схемы квантования |

## Основные выводы (кратко)

### Размерность
- **Фактическая**: 384 (paraphrase-multilingual-MiniLM-L12-v2), не 378
- **Эффективный ранг**: ~9.4
- **Intrinsic dimension (90%)**: 16 компонент
- **Рекомендация**: **PCA 32–64** — потери <2% качества при сжатии в 6–12x

### Геометрия пространства
- Среднее косинусное сходство: **0.925 ± 0.029** (очень высокая концентрация)
- Доля почти ортогональных пар: **~0%**
- Разрыв внутри/между архетипами: **0.054** (Cohen's d ≈ 1.8)
- Причина: общий шаблон текста создаёт сильную общую компоненту

### Треугольник A/B/C
- A(роллы+пицца)–B(пицца+бургер): cos=0.969
- B–C(бургер+роллы): cos=0.950
- A–C: cos=0.916
- Модель слабо различает симметричные пары

### Поиск похожих (TOP-5)
| N пользователей | Precision@5 | Random |
|----------------|-------------|--------|
| 50 | 0.70 | 0.083 |
| 100 | 0.87 | 0.083 |
| 500 | 0.89 | 0.083 |
| 1000 | 0.91 | 0.083 |

### Cold Start
| Профиль | Precision@5 | Стратегия |
|---------|-------------|-----------|
| Пустой | 0.067 | Коллапс (cos≈0.99) |
| Минимальный (1 кухня) | 0.52 | — |
| 1 заказ | 0.75 | — |
| 3 заказа | 0.95 | — |
| Пустой + extras | 0.83 | **Рекомендуется** |
| **Declared category prior** | **1.000** | **Лучший fallback** |
| **Hybrid (0.6 prior + 0.4 extras)** | **0.983** | **Без декларации кохорта** |

### Дополнительные характеристики
- Без чувствительных атрибутов (privacy-safe): **P@5=0.939**, пол не доминирует (purity≈0.5)
- С полом/религией: purity_gender до 0.625, eta² до 0.007 — начинают доминировать
- **Рекомендация**: `ExtendedTextEncoder(include_sensitive=False)` или `ExplicitFeatureEncoder(privacy_safe)`

### Квантование
| Схема | Байт/вектор | Сжатие | TOP10 overlap | TOP1 | Примечание |
|-------|-------------|--------|---------------|------|------------|
| FP32 | 1536 | 1x | 1.000 | 1.000 | Базовая |
| FP16 | 768 | 2x | 0.999 | 1.000 | Без потерь |
| **INT8** | **384** | **4x** | **0.977** | **0.965** | **Рекомендуется** |
| INT4 | 192 | 8x | 0.651 | 0.500 | Наивный — плохо |
| **INT4_centered** | **192** | **8x** | **0.900** | **0.895** | **С центрированием — ок** |

### Сравнение моделей (фрагмент)
| Model | dim | P@5 | P@5(true) | Silhouette | Eff.rank | Storage KB/1k |
|-------|-----|-----|-----------|------------|----------|---------------|
| base_text_384 | 384 | 0.910 | 0.917 | 0.542 | 9.4 | 1500 |
| pca_32 | 32 | 0.891 | 0.903 | 0.608 | 32 | 125 |
| pca_64 | 64 | 0.888 | 0.897 | 0.579 | 64 | 250 |
| svd_32 | 32 | 0.886 | 0.890 | 0.678 | 32 | 125 |
| explicit_orders | 53 | 0.894 | 0.899 | 0.693 | 53 | 207 |

## Артефакты

После запуска `run_all.py` в `research/artifacts/` появятся:

- `reports/SUMMARY.md` — сводный отчёт в Markdown
- `reports/summary.csv` — таблица для Excel/BI
- `reports/model_comparison.json` — полные метрики всех моделей
- `reports/quantization.json` — детали квантования
- `reports/triangle.json` — сценарий треугольника
- `reports/topk.json` — TOP-K для запросов
- `reports/scaling.json` — масштабирование
- `reports/cold_start.json` — cold start и fallback
- `reports/features.json` — дополнительные характеристики
- `reports/orthogonality.json` — распределения расстояний
- `figures/*.png` — все обязательные графики

## Важные ограничения

1. **Не изменяется production-код** (`backend/` только читается)
2. **Тесты в `research/tests/` изолированы** от `tests/test_recommendations.py`
3. **Воспроизводимость**: фиксированный `SEED=42`, одни и те же train/DB/query для всех моделей
4. **UMAP только для визуализации** — выводы строятся на метриках в исходном пространстве
5. **Внешние разметки** (архетипы, латентные веса) используются для оценки качества, а не производные от эмбеддингов метрики

## Лицензия

Часть учебного проекта. Использование production-кода только для чтения.
"""Визуализация результатов исследования.

UMAP используется только как проекция для глаз; все выводы в отчёте
опираются на метрики в исходном пространстве.

Поддерживает два режима:
- Jupyter: возвращает figure object для inline-отображения через plt.show()
- Scripts: сохраняет в файл через save_figure()
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence, Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from research.config import FIGURES_DIR, SEED
from research.metrics import l2_normalize

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.autolayout": True,
    }
)

PALETTE = plt.get_cmap("tab20")


def save_figure(fig, name: str, directory: Path | None = None) -> Path:
    """Сохранить фигуру в файл (для скриптов)."""
    directory = directory or FIGURES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _colors(labels: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    unique = sorted(set(labels))
    mapping = {label: index for index, label in enumerate(unique)}
    return np.array([mapping[label] for label in labels]), unique


def _safe_bins(values: np.ndarray, target: int = 50) -> int:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 10
    if float(finite.max() - finite.min()) < 1e-9:
        return 1
    return min(target, max(10, int(np.sqrt(finite.size))))


# ─────────────────────────── Распределения ───────────────────────────


def plot_cosine_distribution(
    values: np.ndarray,
    *,
    title: str = "Распределение попарного косинусного сходства",
    name: str = "cosine_distribution",
    groups: Mapping[str, np.ndarray] | None = None,
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if groups:
        for label, group in groups.items():
            ax.hist(group, bins=_safe_bins(group), alpha=0.55, density=True, label=label)
        ax.legend()
    else:
        ax.hist(values, bins=_safe_bins(values), color="#3b6ea5", alpha=0.85, density=True)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1, label="ортогональность")
    ax.set_xlabel("Косинусное сходство")
    ax.set_ylabel("Плотность")
    ax.set_title(title)
    if save:
        return save_figure(fig, name)
    return fig


def plot_euclidean_distribution(
    values: np.ndarray,
    *,
    title: str = "Распределение попарных евклидовых расстояний",
    name: str = "euclidean_distribution",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=_safe_bins(values), color="#b5651d", alpha=0.85, density=True)
    ax.set_xlabel("Евклидово расстояние")
    ax.set_ylabel("Плотность")
    ax.set_title(title)
    if save:
        return save_figure(fig, name)
    return fig


def plot_norm_distribution(
    norms: np.ndarray,
    *,
    title: str = "Распределение норм эмбеддингов",
    name: str = "norm_distribution",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(norms, bins=_safe_bins(norms), color="#4c8c4a", alpha=0.85)
    ax.axvline(float(np.mean(norms)), color="black", linestyle="--", label="среднее")
    ax.set_xlabel("L2-норма вектора")
    ax.set_ylabel("Количество пользователей")
    ax.set_title(title)
    ax.legend()
    if save:
        return save_figure(fig, name)
    return fig


# ─────────────────────────── UMAP ───────────────────────────


def project_umap(
    matrix: np.ndarray,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = SEED,
) -> np.ndarray:
    try:
        import umap

        reducer = umap.UMAP(
            n_neighbors=min(n_neighbors, max(2, matrix.shape[0] - 1)),
            min_dist=min_dist,
            metric="cosine",
            random_state=seed,
        )
        return reducer.fit_transform(l2_normalize(matrix))
    except Exception:
        from sklearn.decomposition import PCA

        return PCA(n_components=2, random_state=seed).fit_transform(matrix)


def plot_umap(
    matrix: np.ndarray,
    labels: Sequence[str],
    *,
    title: str = "UMAP-проекция пользовательских эмбеддингов",
    name: str = "umap_users",
    highlight: Sequence[int] | None = None,
    highlight_labels: Sequence[str] | None = None,
    save: bool = False,
) -> Union[plt.Figure, Path]:
    coords = project_umap(matrix)
    return plot_projection_coords(
        coords,
        labels,
        title=title,
        name=name,
        highlight=highlight,
        highlight_labels=highlight_labels,
        save=save,
    )


def plot_projection_coords(
    coords: np.ndarray,
    labels: Sequence[str],
    *,
    title: str = "UMAP-проекция пользовательских эмбеддингов",
    name: str = "umap_users",
    highlight: Sequence[int] | None = None,
    highlight_labels: Sequence[str] | None = None,
    save: bool = False,
) -> Union[plt.Figure, Path]:
    colors, unique = _colors(labels)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for index, label in enumerate(unique):
        mask = np.array(labels) == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=18,
            alpha=0.5,
            color=PALETTE(index % 20),
            label=label,
        )
    if highlight is not None:
        indices = np.asarray(highlight)
        ax.scatter(
            coords[indices, 0],
            coords[indices, 1],
            s=140,
            facecolors="none",
            edgecolors="red",
            linewidths=1.8,
            label="TOP-K / запрос",
            zorder=5,
        )
        if highlight_labels:
            for index, text in zip(indices, highlight_labels):
                ax.annotate(
                    text,
                    (coords[index, 0], coords[index, 1]),
                    fontsize=8,
                    xytext=(4, 4),
                    textcoords="offset points",
                )
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=7, ncol=2)
    if save:
        return save_figure(fig, name)
    return fig


# ─────────────────────────── Треугольник ───────────────────────────


def plot_triangle(
    similarities: np.ndarray,
    names: Sequence[str] = ("A (роллы+пицца)", "B (пицца+бургер)", "C (бургер+роллы)"),
    *,
    title: str = "Геометрия трёх пользователей с пересекающимися предпочтениями",
    name: str = "triangle",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    from sklearn.manifold import MDS

    distances = 1.0 - np.asarray(similarities, dtype=float)
    np.fill_diagonal(distances, 0.0)
    coords = MDS(
        n_components=2,
        dissimilarity="precomputed",
        random_state=SEED,
        normalized_stress="auto",
    ).fit_transform(distances)
    coords = coords - coords.mean(axis=0)
    if coords[0, 1] < coords[1, 1]:
        coords[[0, 1]] = coords[[1, 0]]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    pairs = [(0, 1), (1, 2), (0, 2)]
    for i, j in pairs:
        ax.plot(
            [coords[i, 0], coords[j, 0]],
            [coords[i, 1], coords[j, 1]],
            color="#555555",
            linewidth=2,
        )
        midpoint = (coords[i] + coords[j]) / 2
        ax.text(
            midpoint[0],
            midpoint[1],
            f"cos={similarities[i, j]:.3f}\nd={distances[i, j]:.3f}",
            fontsize=9,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#999999"),
        )
    ax.scatter(coords[:, 0], coords[:, 1], s=180, color="#3b6ea5", zorder=5)
    for index, text in enumerate(names):
        ax.annotate(
            text,
            (coords[index, 0], coords[index, 1]),
            fontsize=10,
            fontweight="bold",
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    ax.text(
        0.01,
        0.01,
        "Координаты — MDS по косинусным расстояниям (2D-проекция)",
        transform=ax.transAxes,
        fontsize=8,
        color="#666666",
    )
    if save:
        return save_figure(fig, name)
    return fig


# ─────────────────────────── TOP-K ───────────────────────────


def plot_topk(
    similarities: np.ndarray,
    labels: Sequence[str],
    *,
    query_label: str,
    title: str = "TOP-K похожих пользователей для нового профиля",
    name: str = "topk_similar_users",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    order = np.argsort(-similarities)
    values = similarities[order]
    names = [labels[index] for index in order]
    colors = ["#4c8c4a" if label == query_label else "#a55b3b" for label in names]
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.38 * len(order))))
    positions = np.arange(len(order))
    ax.barh(positions, values, color=colors, alpha=0.85)
    ax.set_yticks(positions)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Косинусное сходство с новым пользователем")
    ax.set_title(title)
    ax.axvline(0, color="black", linewidth=0.8)
    for position, value in zip(positions, values):
        ax.text(value + 0.005, position, f"{value:.3f}", va="center", fontsize=8)
    ax.text(
        0.99,
        0.01,
        "зелёный — тот же архетип предпочтений",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#4c8c4a",
    )
    if save:
        return save_figure(fig, name)
    return fig


# ─────────────────────────── Сравнение моделей ───────────────────────────


def plot_quality_vs_dimension(
    rows: Sequence[Mapping],
    metric: str = "precision@5",
    *,
    baseline: float | None = None,
    title: str = "Качество поиска похожих пользователей в зависимости от размерности",
    name: str = "quality_vs_dimension",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    kinds = sorted({row["kind"] for row in rows})
    for index, kind in enumerate(kinds):
        subset = sorted(
            [row for row in rows if row["kind"] == kind], key=lambda row: row["dim"]
        )
        xs = [row["dim"] for row in subset]
        ys = [row[metric] for row in subset]
        ax.plot(xs, ys, marker="o", label=kind, color=PALETTE(index % 20))
    if baseline is not None:
        ax.axhline(
            baseline,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"случайное ранжирование ({baseline:.3f})",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 384])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "384"])
    ax.set_xlabel("Размерность эмбеддинга")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(fontsize=8)
    if save:
        return save_figure(fig, name)
    return fig


def plot_quality_vs_n(
    sizes: Sequence[int],
    precision: Sequence[float],
    baseline: Sequence[float],
    *,
    metric: str = "precision@5",
    title: str = "Качество поиска при росте базы пользователей",
    name: str = "quality_vs_n",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sizes, precision, marker="o", label="модель", color="#4c8c4a")
    ax.plot(sizes, baseline, marker="s", linestyle="--", label="случайно", color="#999999")
    ax.set_xscale("log")
    ax.set_xlabel("Количество пользователей в базе")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    if save:
        return save_figure(fig, name)
    return fig


def plot_concentration_vs_dim(
    rows: Sequence[Mapping],
    *,
    title: str = "Концентрация попарных косинусов и размерность",
    name: str = "concentration_vs_dim",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    kinds = sorted({row["kind"] for row in rows})
    for index, kind in enumerate(kinds):
        subset = sorted(
            [row for row in rows if row["kind"] == kind], key=lambda row: row["dim"]
        )
        xs = [row["dim"] for row in subset]
        axes[0].plot(
            xs,
            [row["cosine_mean"] for row in subset],
            marker="o",
            label=kind,
            color=PALETTE(index % 20),
        )
        axes[1].plot(
            xs,
            [row["cosine_fraction_abs_lt_0.1"] for row in subset],
            marker="o",
            label=kind,
            color=PALETTE(index % 20),
        )
    axes[0].set_title("Среднее косинусное сходство")
    axes[0].set_ylabel("mean cos")
    axes[1].set_title("Доля почти ортогональных пар (|cos| < 0.1)")
    axes[1].set_ylabel("доля пар")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Размерность")
        ax.legend(fontsize=7)
    fig.suptitle(title)
    if save:
        return save_figure(fig, name)
    return fig


def plot_quantization_comparison(
    results: Mapping[str, Mapping[str, float]],
    *,
    k: int = 10,
    title: str = "Влияние квантования на хранение и сохранение соседей",
    name: str = "quantization_comparison",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    schemes = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    storage = [results[scheme]["bytes_per_vector"] for scheme in schemes]
    ax.bar(schemes, storage, color="#3b6ea5", alpha=0.85)
    ax.set_ylabel("Байт на вектор")
    ax.set_title("Объём хранения")
    for index, value in enumerate(storage):
        ax.text(index, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    overlap = [results[scheme][f"top{k}_overlap_mean"] for scheme in schemes]
    cosine = [results[scheme]["reconstruction_cosine_mean"] for scheme in schemes]
    positions = np.arange(len(schemes))
    ax.bar(positions - 0.2, overlap, width=0.4, label=f"TOP-{k} overlap", color="#4c8c4a")
    ax.bar(positions + 0.2, cosine, width=0.4, label="косинус восстановления", color="#b5651d")
    ax.set_xticks(positions)
    ax.set_xticklabels(schemes)
    ax.set_ylim(0, 1.05)
    ax.set_title("Точность и сохранение соседей")
    ax.legend(fontsize=8)
    fig.suptitle(title)
    if save:
        return save_figure(fig, name)
    return fig


def plot_quantization_dimension(
    rows: Sequence[Mapping],
    *,
    title: str = "Квантование при разных размерностях эмбеддинга",
    name: str = "quantization_dimension",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    schemes = sorted({row["scheme"] for row in rows})
    for index, scheme in enumerate(schemes):
        subset = sorted(
            [row for row in rows if row["scheme"] == scheme], key=lambda row: row["dim"]
        )
        axes[0].plot(
            [row["dim"] for row in subset],
            [row["top10_overlap_mean"] for row in subset],
            marker="o",
            label=scheme,
            color=PALETTE(index % 20),
        )
        axes[1].plot(
            [row["dim"] for row in subset],
            [row["reconstruction_cosine_mean"] for row in subset],
            marker="o",
            label=scheme,
            color=PALETTE(index % 20),
        )
    axes[0].set_title("Сохранение TOP-10 соседей")
    axes[0].set_ylabel("overlap")
    axes[1].set_title("Косинус восстановления")
    axes[1].set_ylabel("cosine")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Размерность")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    if save:
        return save_figure(fig, name)
    return fig


def plot_feature_comparison(
    metrics: Mapping[str, Mapping[str, float]],
    *,
    title: str = "История заказов vs история + дополнительные характеристики",
    name: str = "feature_comparison",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    variants = list(metrics)
    metric_names = [
        ("silhouette_cohort", "silhouette (архетип)"),
        ("purity_cohort@5", "purity@5 (архетип)"),
        ("purity_gender@5", "purity@5 (пол)"),
        ("between_group_cohort", "eta² (архетип)"),
        ("between_group_gender", "eta² (пол)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    positions = np.arange(len(metric_names))
    width = 0.8 / max(len(variants), 1)
    for index, variant in enumerate(variants):
        values = [metrics[variant].get(metric, np.nan) for metric, _ in metric_names]
        axes[0].bar(
            positions + index * width - 0.4 + width / 2,
            values,
            width=width,
            label=variant,
        )
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels([label for _, label in metric_names], rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Разделимость и «доминирование» признаков")
    axes[0].legend(fontsize=8)

    same = [metrics[variant].get("cosine_same_cohort", np.nan) for variant in variants]
    different = [metrics[variant].get("cosine_different_cohort", np.nan) for variant in variants]
    x = np.arange(len(variants))
    axes[1].bar(x - 0.2, same, width=0.4, label="один архетип", color="#4c8c4a")
    axes[1].bar(x + 0.2, different, width=0.4, label="разные архетипы", color="#a55b3b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(variants, rotation=15, ha="right")
    axes[1].set_ylabel("Среднее косинусное сходство")
    axes[1].set_title("Сходство внутри/между архетипами")
    axes[1].legend(fontsize=8)
    fig.suptitle(title)
    if save:
        return save_figure(fig, name)
    return fig


def plot_distance_vs_n(
    sizes: Sequence[int],
    mean_cosine: Sequence[float],
    std_cosine: Sequence[float],
    *,
    title: str = "Распределение расстояний при росте числа пользователей",
    name: str = "distance_vs_n",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(sizes, mean_cosine, yerr=std_cosine, marker="o", capsize=4, color="#3b6ea5")
    ax.set_xscale("log")
    ax.set_xlabel("Количество пользователей в базе")
    ax.set_ylabel("Попарное косинусное сходство (mean ± std)")
    ax.set_title(title)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    if save:
        return save_figure(fig, name)
    return fig


def plot_cold_start(
    metrics: Mapping[str, Mapping[str, float]],
    *,
    title: str = "Cold start: качество TOP-5 при разной заполненности профиля",
    name: str = "cold_start",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    variants = list(metrics)
    precision = [metrics[variant]["precision@5"] for variant in variants]
    random_baseline = [metrics[variant]["random_precision@5"] for variant in variants]
    positions = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(positions - 0.2, precision, width=0.4, label="precision@5", color="#4c8c4a")
    ax.bar(
        positions + 0.2,
        random_baseline,
        width=0.4,
        label="случайное ранжирование",
        color="#999999",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(variants, rotation=15, ha="right")
    ax.set_ylabel("precision@5")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    if save:
        return save_figure(fig, name)
    return fig


def plot_orthogonality(
    same_cohort: np.ndarray,
    different_cohort: np.ndarray,
    *,
    title: str = "Косинусное сходство: похожие и различающиеся профили",
    name: str = "orthogonality",
    save: bool = False,
) -> Union[plt.Figure, Path]:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.hist(
        different_cohort,
        bins=_safe_bins(different_cohort),
        alpha=0.55,
        density=True,
        label=f"разные архетипы (n={len(different_cohort)})",
        color="#a55b3b",
    )
    ax.hist(
        same_cohort,
        bins=_safe_bins(same_cohort),
        alpha=0.55,
        density=True,
        label=f"один архетип (n={len(same_cohort)})",
        color="#4c8c4a",
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Косинусное сходство")
    ax.set_ylabel("Плотность")
    ax.set_title(title)
    ax.legend(fontsize=8)
    if save:
        return save_figure(fig, name)
    return fig


# ─────────────────────────── Type hint import ───────────────────────────

from typing import Union
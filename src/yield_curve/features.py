"""Каузальные признаки и хронологические выборки."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yield_curve.config import Config


@dataclass(frozen=True)
class Split:
    """Позиции дат формирования прогноза для трёх выборок."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def curve_features(curves: pd.DataFrame, lags: tuple[int, ...]) -> pd.DataFrame:
    """Строит текущую и лаговые кривые.

    Args:
        curves: Панель CMT.
        lags: Сдвиги по торговым наблюдениям.

    Returns:
        Таблица из N * (1 + len(lags)) признаков.
    """
    base = curves.rename(columns=lambda t: f"cmt_{t}m")

    return pd.concat(
        [base.shift(lag).add_suffix(f"_lag{lag}") for lag in (0, *lags)], axis=1
    )


def make_split(dates: pd.DatetimeIndex, horizon: int, cfg: Config) -> Split:
    """Разделяет пары (t, t+h) без пересечения границ обучения и прогноза.

    Args:
        dates: Отсортированные даты с полными кривыми.
        horizon: Горизонт в торговых наблюдениях.
        cfg: Временные границы и лаги.

    Returns:
        Позиции начала прогноза для каждой выборки.

    Raises:
        ValueError: Если одной из выборок недостаточно для эксперимента.
    """
    origins = np.arange(max(cfg.lags), len(dates) - horizon)
    origin_dates, target_dates = dates[origins], dates[origins + horizon]
    train_end = pd.Timestamp(cfg.train_end)
    val_end = pd.Timestamp(cfg.validation_end)

    split = Split(
        train=origins[target_dates <= train_end],
        validation=origins[(origin_dates > train_end) & (target_dates <= val_end)],
        test=origins[
            (origin_dates > val_end) & (target_dates <= pd.Timestamp(cfg.end))
        ],
    )

    if min(len(split.train), len(split.validation), len(split.test)) < 2:
        raise ValueError(f"Недостаточно наблюдений для горизонта {horizon}")

    return split


def refit_indices(dates: pd.DatetimeIndex, horizon: int, cfg: Config) -> np.ndarray:
    """Возвращает все пары с известным таргетом к концу валидации.

    Args:
        dates: Даты полного ряда.
        horizon: Горизонт прогноза.
        cfg: Границы и лаги.

    Returns:
        Позиции начала прогноза, включая ранее исключённые пограничные пары.
    """
    origins = np.arange(max(cfg.lags), len(dates) - horizon)

    return origins[dates[origins + horizon] <= pd.Timestamp(cfg.validation_end)]


@dataclass(frozen=True)
class Fold:
    """Внутреннее временное разбиение без тестового периода."""

    train: np.ndarray
    validation: np.ndarray


def inner_folds(dates: pd.DatetimeIndex, horizon: int, cfg: Config) -> list[Fold]:
    """Создаёт расширяющиеся окна внутри исходного train.

    Args:
        dates: Даты полных кривых.
        horizon: Горизонт прогноза.
        cfg: Границы выборок и число фолдов.

    Returns:
        Непересекающиеся проверочные окна и доступные на их начало пары.
    """
    eligible = np.arange(max(cfg.lags), len(dates) - horizon)
    eligible = eligible[dates[eligible] <= pd.Timestamp(cfg.train_end)]
    # Первая половина — начальная история; остальные блоки — проверки.
    blocks = np.array_split(eligible[len(eligible) // 2 :], cfg.cv_folds)
    folds = []

    for block in blocks:

        if not len(block):
            raise ValueError("Недостаточно дат для внутренних фолдов")

        train = eligible[eligible + horizon < block[0]]
        validation = block[block + horizon <= block[-1]]

        if min(len(train), len(validation)) < 2:
            raise ValueError(
                "Слишком короткие внутренние окна: уменьшите cv_folds или расширьте train"
            )

        folds.append(Fold(train, validation))
    return folds


def rich_curve_features(curves: pd.DataFrame, lags: tuple[int, ...]) -> pd.DataFrame:
    """Добавляет компактные характеристики формы и динамики кривой.

    Args:
        curves: Панель ставок в процентах.
        lags: Лаги по полным торговым наблюдениям.

    Returns:
        Таблица каузальных признаков без внешних рядов.
    """
    base = curve_features(curves, lags)

    shape = pd.DataFrame(
        {"curve_mean": curves.mean(axis=1), "curve_std": curves.std(axis=1)}
    )

    for a, b in ((120, 24), (120, 3), (360, 60), (24, 3)):
        if a in curves and b in curves:
            shape[f"spread_{a}_{b}"] = curves[a] - curves[b]

    if all(t in curves for t in (12, 60, 120)):
        shape["butterfly_12_60_120"] = 2 * curves[60] - curves[12] - curves[120]

    blocks = [base, shape]

    for lag in lags:
        blocks.append(curves.diff(lag).add_prefix(f"diff{lag}_"))
    # Волатильность изменений и тренд только для репрезентативных сроков.
    anchors = curves.loc[:, [t for t in (3, 24, 120, 360) if t in curves]]
    changes = anchors.diff()

    for window in (5, 20, 60):
        blocks.extend(
            [
                changes.rolling(window).std().add_prefix(f"vol{window}_"),
                changes.rolling(window).mean().add_prefix(f"trend{window}_"),
                shape.diff(window).add_prefix(f"shape_diff{window}_"),
            ]
        )

    result = pd.concat(blocks, axis=1)
    result.columns = result.columns.astype(str)

    return result


def add_external_features(
    base: pd.DataFrame, curves: pd.DataFrame, external: pd.DataFrame
) -> pd.DataFrame:
    """Расширяет базовые признаки доступными внешними рядами.

    Args:
        base: Признаки кривой.
        curves: Наблюдаемые ставки.
        external: Ряды, сдвинутые на задержку публикации.

    Returns:
        Базовые признаки, внешние уровни, изменения и спреды.
    """
    blocks = [base, external.add_suffix("_available")]

    for lag in (5, 20, 60):
        blocks.append(external.diff(lag).add_suffix(f"_diff{lag}"))

    if "DFF" in external and 3 in curves:
        blocks.append((external["DFF"] - curves[3]).rename("dff_minus_3m"))

    return pd.concat(blocks, axis=1)


def long_features(features: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """Разворачивает признаки по парам (дата, срок), сохраняя порядок.

    Args:
        features: Общие признаки кривой и внешней среды.
        curves: Панель CMT с тем же индексом.

    Returns:
        Таблица T*N строк с локальными признаками срока.
    """
    n = curves.shape[1]
    result = features.iloc[np.repeat(np.arange(len(features)), n)].reset_index(
        drop=True
    )
    result["tenor_months"] = np.tile(curves.columns.to_numpy(dtype=float), len(curves))
    result["local_rate"] = curves.to_numpy().ravel()

    for lag in (5, 20, 60, 252):
        result[f"local_diff{lag}"] = curves.diff(lag).to_numpy().ravel()

    return result

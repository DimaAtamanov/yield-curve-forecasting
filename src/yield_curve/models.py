"""Факторная модель Diebold–Li и многовыходная регрессия CatBoost."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yield_curve.config import CURVATURE_PEAK, Config
from yield_curve.features import Fold


def ns_basis(tenors: tuple[int, ...], decay: float) -> np.ndarray:
    """Вычисляет матрицу нагрузок Нельсона — Зигеля.

    Args:
        tenors: Сроки погашения в месяцах.
        decay: Параметр затухания в обратных месяцах.

    Returns:
        Матрица размера N x 3 (уровень, наклон, кривизна).
    """
    x = decay * np.asarray(tenors, dtype=float)
    slope = -np.expm1(-x) / x

    return np.column_stack((np.ones_like(x), slope, slope - np.exp(-x)))


def ns_factors(curves: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Оценивает факторы каждой кривой независимым МНК.

    Args:
        curves: Матрица наблюдений T x N.
        basis: Матрица нагрузок N x 3.

    Returns:
        Матрица факторов T x 3.
    """
    return np.linalg.lstsq(basis, curves.T, rcond=None)[0].T


@dataclass
class DNSModel:
    """Прямая авторегрессия трёх факторов для одного горизонта."""

    basis: np.ndarray
    intercept: np.ndarray
    coefficient: np.ndarray
    decay: float

    @classmethod
    def fit(
        cls,
        curves: np.ndarray,
        indices: np.ndarray,
        horizon: int,
        tenors: tuple[int, ...],
        decay: float,
    ) -> "DNSModel":
        """Оценивает авторегрессии факторов на исторических парах.

        Args:
            curves: Матрица ставок.
            indices: Разрешённые индексы начала прогноза.
            horizon: Горизонт прогноза.
            tenors: Сроки погашения в месяцах.
            decay: Фиксированный параметр затухания.

        Returns:
            Обученная модель DNS.
        """
        basis = ns_basis(tenors, decay)
        # Факторы зависят только от одной поперечной секции, не от будущих дат.
        x = ns_factors(curves[indices], basis)
        y = ns_factors(curves[indices + horizon], basis)
        coefficients = np.empty((3, 2))

        for i in range(3):
            design = np.column_stack((np.ones(len(x)), x[:, i]))
            coefficients[i] = np.linalg.lstsq(design, y[:, i], rcond=None)[0]

        return cls(basis, coefficients[:, 0], coefficients[:, 1], decay)

    def predict(self, curves: np.ndarray) -> np.ndarray:
        """Прогнозирует всю будущую кривую по текущим наблюдениям.

        Args:
            curves: Текущие кривые размерности T x N.

        Returns:
            Прогнозы ставок размерности T x N.
        """
        factors = ns_factors(curves, self.basis)
        return (self.intercept + self.coefficient * factors) @ self.basis.T


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Возвращает агрегированную RMSE в базисных пунктах.

    Args:
        actual: Фактические ставки в процентах.
        predicted: Прогнозы ставок в процентах.

    Returns:
        Среднеквадратичная ошибка в базисных пунктах.
    """
    return float(100 * np.sqrt(np.mean(np.square(actual - predicted))))


def tune_decay(
    curves: np.ndarray, folds: list[Fold], horizon: int, cfg: Config
) -> tuple[float, pd.DataFrame]:
    """Выбирает λ по объединённой RMSE внутренних временных фолдов.

    Args:
        curves: Матрица наблюдений.
        folds: Внутренние пары обучающих и проверочных индексов.
        horizon: Горизонт прогноза.
        cfg: Сетка λ и порог обусловленности.

    Returns:
        Оптимальное λ и диагностика всех кандидатов.
    """
    rows = []

    for decay in sorted(set((*cfg.decay_grid, cfg.decay))):
        basis = ns_basis(cfg.tenors, decay)
        condition = float(np.linalg.cond(basis))
        errors = []

        if condition <= cfg.max_condition or decay == cfg.decay:
            for fold in folds:
                model = DNSModel.fit(curves, fold.train, horizon, cfg.tenors, decay)
                errors.append(
                    curves[fold.validation + horizon]
                    - model.predict(curves[fold.validation])
                )

        row = {
            "decay": decay,
            "curvature_peak_months": CURVATURE_PEAK / decay,
            "condition": condition,
            "max_condition": cfg.max_condition,
            "is_fixed": decay == cfg.decay,
            "eligible": bool(errors),
            "cv_rmse_bp": (
                100 * np.sqrt(np.mean(np.concatenate(errors) ** 2))
                if errors
                else np.nan
            ),
        }

        row.update(
            {
                f"fold_{i+1}_rmse_bp": 100 * np.sqrt(np.mean(e**2))
                for i, e in enumerate(errors)
            }
        )

        rows.append(row)

    scores = pd.DataFrame(rows).sort_values("cv_rmse_bp", ignore_index=True)
    best = float(scores.loc[0, "decay"])
    scores["selected"] = scores.decay == best

    return best, scores

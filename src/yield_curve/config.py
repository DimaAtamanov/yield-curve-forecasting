"""Параметры эксперимента и источники данных."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# Положительный корень e^x = 1 + x + x²: максимум нагрузки кривизны.
CURVATURE_PEAK = 1.793282132900761


@dataclass(frozen=True)
class ExternalSeries:
    """Внешний ряд и консервативная задержка доступности в календарных днях."""

    code: str
    delay_days: int
    max_age_days: int = 30

    def __post_init__(self) -> None:
        """Проверяет параметры доступности внешнего ряда."""

        if not self.code or self.delay_days < 0 or self.max_age_days < 0:
            raise ValueError("Некорректная спецификация внешнего ряда")


@dataclass(frozen=True)
class Config:
    """Единая конфигурация загрузки, обучения и оценки."""

    data_dir: Path = Path("data")
    output_dir: Path = Path("results")
    start: str = "2007-01-03"
    train_end: str = "2018-12-31"
    validation_end: str = "2022-12-30"
    end: str = "2025-12-31"
    tenors: tuple[int, ...] = (3, 6, 12, 24, 36, 60, 84, 120, 240, 360)
    series: tuple[str, ...] = (
        "DGS3MO",
        "DGS6MO",
        "DGS1",
        "DGS2",
        "DGS3",
        "DGS5",
        "DGS7",
        "DGS10",
        "DGS20",
        "DGS30",
    )
    horizons: tuple[int, ...] = (1, 5, 20, 60, 252)
    lags: tuple[int, ...] = (1, 5, 20, 60, 252)
    decay: float = 0.0609
    tune_dns: bool = True
    decay_grid: tuple[float, ...] = ()  # Пустой кортеж: автоматическая сетка.
    external: bool = True
    external_series: tuple[ExternalSeries, ...] = field(
        default_factory=lambda: (
            ExternalSeries("VIXCLS", 2),  # волатильность фондового рынка
            ExternalSeries("DFF", 3),  # эффективная ставка федеральных фондов
            ExternalSeries("DEXUSEU", 10),  # USD за EUR, недельный релиз H.10
            ExternalSeries("DCOILWTICO", 10),  # спотовая цена нефти WTI
        )
    )
    n_trials: int = 30
    min_features: int = 8
    rfe_fraction: float = 0.1
    rfe_tolerance: float = 0.005
    shap_max_dates: int = 128
    cv_folds: int = 3
    rank_iterations: int = 100
    max_condition: float = 30.0
    max_iterations: int = 1000
    early_stopping: int = 75
    threads: int = 4
    seed: int = 42
    checkpoints: bool = True

    def __post_init__(self) -> None:
        """Проверяет согласованность параметров."""

        if not self.start < self.train_end < self.validation_end < self.end:
            raise ValueError("Границы периодов должны строго возрастать")

        if len(self.tenors) != len(self.series) or len(self.tenors) < 3:
            raise ValueError("Необходимы одинаковые размеры tenors и series (>=3)")

        if tuple(sorted(set(self.tenors))) != self.tenors or min(self.tenors) <= 0:
            raise ValueError("Сроки должны быть положительными и возрастающими")

        if len(set(self.series)) != len(self.series):
            raise ValueError("Коды рядов не должны повторяться")

        for values in (self.horizons, self.lags):
            if not values or min(values) <= 0 or len(set(values)) != len(values):
                raise ValueError("Горизонты и лаги должны быть уникальными и >0")

        if not np.isfinite(self.decay) or self.decay <= 0:
            raise ValueError("Параметр затухания должен быть положительным")

        if self.decay_grid:
            candidates = self.decay_grid

        else:
            # Максимум нагрузки кривизны варьируется от первого до последнего срока.
            peaks = np.geomspace(self.tenors[0], self.tenors[-1], num=100)
            candidates = tuple(float(value) for value in CURVATURE_PEAK / peaks)

        if any(not np.isfinite(value) or value <= 0 for value in candidates):
            raise ValueError("Кандидаты λ должны быть конечными и положительными")
        object.__setattr__(
            self, "decay_grid", tuple(sorted(set((*candidates, self.decay))))
        )

        if min(
            self.min_features,
            self.shap_max_dates,
            self.cv_folds,
            self.rank_iterations,
            self.max_iterations,
        ) < 1:
            raise ValueError("Некорректные параметры RFECV или CV")

        if not 0 < self.rfe_fraction <= 1 or self.rfe_tolerance < 0:
            raise ValueError("Некорректный шаг RFE или допуск RMSE")

        if self.max_condition <= 1:
            raise ValueError("max_condition должен быть >1")

        if self.external and not self.external_series:
            raise ValueError("Не заданы внешние ряды")

        if len({s.code for s in self.external_series}) != len(self.external_series):
            raise ValueError("Коды внешних рядов не должны повторяться")

        if self.n_trials < 1 or self.threads < 1 or self.early_stopping < 1:
            raise ValueError("n_trials, threads и early_stopping должны быть >0")

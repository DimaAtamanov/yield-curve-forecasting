"""Рекурсивный отбор, настройка и обучение регрессоров изменений кривой."""

import logging
from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from yield_curve.config import Config
from yield_curve.features import Fold
from yield_curve.models import rmse

LOGGER = logging.getLogger(__name__)

ARCHITECTURES = ("CatBoost_multi", "CatBoost_long", "Ridge")
Estimator = CatBoostRegressor | Pipeline


@dataclass
class Design:
    """Признаки и матричные изменения ставок для заданного горизонта."""

    features: pd.DataFrame
    delta: np.ndarray
    architecture: str

    def rows(self, indices: np.ndarray) -> np.ndarray:
        """Преобразует индексы дат в позиции строк обучающей таблицы.

        Args:
            indices: Индексы дат.

        Returns:
            Индексы строк с сохранением порядка сроков.
        """
        if self.architecture == "CatBoost_long":
            n = self.delta.shape[1]
            return (indices[:, None] * n + np.arange(n)).ravel()

        return indices

    def xy(
        self, indices: np.ndarray, columns: list[str]
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Возвращает признаки и таргет разрешённых дат.

        Args:
            indices: Индексы дат формирования прогноза.
            columns: Выбранные признаки.

        Returns:
            Признаки и матричный либо одномерный таргет.
        """
        y = self.delta[indices]

        return self.features.iloc[self.rows(indices)][columns], (
            y.ravel() if self.architecture == "CatBoost_long" else y
        )

    def prediction(
        self, estimator: Estimator, indices: np.ndarray, columns: list[str]
    ) -> np.ndarray:
        """Восстанавливает матрицу прогнозов изменений для указанных дат.

        Args:
            estimator: Обученный регрессор.
            indices: Индексы дат.
            columns: Порядок отобранных признаков.

        Returns:
            Матрица прогнозов T x N.
        """
        x = self.features.iloc[self.rows(indices)][columns]

        return np.asarray(estimator.predict(x)).reshape(
            len(indices), self.delta.shape[1]
        )


@dataclass
class Specification:
    """Зафиксированные настройки модели после внутренней валидации."""

    architecture: str
    columns: list[str]
    params: dict[str, Any]
    cv_rmse_bp: float

    def fit(self, design: Design, indices: np.ndarray, cfg: Config) -> Estimator:
        """Обучает модель без подбора на заданных исторических парах.

        Args:
            design: Признаки и изменения ставок.
            indices: Разрешённые обучающие даты.
            cfg: Настройки вычислений.

        Returns:
            Обученный регрессор.
        """
        x, y = design.xy(indices, self.columns)

        return make_estimator(self.architecture, self.params, cfg).fit(x, y)


def make_estimator(architecture: str, params: dict[str, Any], cfg: Config) -> Estimator:
    """Создаёт регрессор с требуемой функцией потерь и предобработкой.

    Args:
        architecture: Название архитектуры.
        params: Гиперпараметры.
        cfg: Параметры воспроизводимости.

    Returns:
        Необученный регрессор.
    """
    if architecture == "Ridge":

        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(**params),
        )

    if architecture not in ARCHITECTURES:
        raise ValueError(f"Неизвестная архитектура: {architecture}")

    return CatBoostRegressor(
        **params,
        loss_function="MultiRMSE" if architecture == "CatBoost_multi" else "RMSE",
        random_seed=cfg.seed,
        thread_count=cfg.threads,
        allow_writing_files=False,
        verbose=False,
        has_time=True,
        task_type="CPU",
    )


def ranking_params(architecture: str, cfg: Config) -> dict[str, Any]:
    """Возвращает фиксированные настройки модели для ранжирования.

    Args:
        architecture: Архитектура регрессора.
        cfg: Число деревьев для рекурсивного отбора.

    Returns:
        Настройки, не зависящие от результатов теста.
    """
    if architecture == "Ridge":
        return {"alpha": 10.0}

    return {
        "iterations": cfg.rank_iterations,
        "depth": 3,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10.0,
        "random_strength": 1.0,
    }


def feature_importance(
    model: Estimator,
    design: Design,
    indices: np.ndarray,
    columns: list[str],
    cfg: Config,
) -> np.ndarray:
    """Вычисляет важность признаков только по обучающим наблюдениям.

    Args:
        model: Обученная модель текущего шага RFE.
        design: Признаки и таргет.
        indices: Обучающие даты.
        columns: Текущий набор признаков.
        cfg: Лимит дат для SHAP и число потоков.

    Returns:
        Вектор важности в порядке columns.
    """
    if isinstance(model, Pipeline):
        return np.linalg.norm(model[-1].coef_, axis=0)
    # Равномерная детерминированная подвыборка дат, не отдельных строк long.
    positions = np.linspace(
        0, len(indices) - 1, min(len(indices), cfg.shap_max_dates), dtype=int
    )

    sample = design.features.iloc[design.rows(indices[positions])][columns]

    values = np.asarray(
        model.get_feature_importance(
            Pool(sample),
            type="ShapValues",
            thread_count=cfg.threads,
        )
    )

    # Последний столбец — базовое значение, а не вклад признака.

    if values.shape[-1] != len(columns) + 1:
        raise ValueError(f"Неожиданная размерность SHAP: {values.shape}")

    if design.architecture == "CatBoost_multi":

        if values.shape != (len(sample), design.delta.shape[1], len(columns) + 1):

            raise ValueError(
                f"Неожиданная размерность multi-output SHAP: {values.shape}"
            )

        return np.abs(values[..., :-1]).mean(axis=(0, 1))

    if values.shape != (len(sample), len(columns) + 1):
        raise ValueError(f"Неожиданная размерность SHAP: {values.shape}")

    return np.abs(values[:, :-1]).mean(axis=0)


def remove_features(
    columns: list[str],
    importance: np.ndarray,
    count: int,
    architecture: str,
) -> list[str]:
    """Исключает слабейшие признаки, сохраняя обязательный срок погашения.

    Args:
        columns: Текущий набор в порядке входа модели.
        importance: Важность каждого признака.
        count: Размер следующего набора.
        architecture: Тип регрессора.

    Returns:
        Оставшиеся признаки в исходном порядке.
    """
    if not np.isfinite(importance).all() or len(importance) != len(columns):
        raise ValueError("Некорректный вектор важности")

    weakest = [
        columns[i]
        for i in np.argsort(importance, kind="stable")
        if not (architecture == "CatBoost_long" and columns[i] == "tenor_months")
    ]

    removed = set(weakest[: len(columns) - count])

    return [column for column in columns if column not in removed]


def rfe_sizes(total: int, minimum: int, fraction: float) -> list[int]:
    """Строит убывающую траекторию размеров с дробным шагом исключения.

    Args:
        total: Исходное число признаков.
        minimum: Минимальный размер набора.
        fraction: Доля удаляемых на каждом шаге признаков.

    Returns:
        Размеры от полного набора до минимума включительно.
    """
    sizes = [total]

    while sizes[-1] > minimum:
        current = sizes[-1]
        sizes.append(max(minimum, current - max(1, ceil(current * fraction))))

    return sizes


def rfe_path(
    design: Design,
    train: np.ndarray,
    columns: list[str],
    sizes: list[int],
    cfg: Config,
    validation: np.ndarray | None = None,
) -> tuple[dict[int, list[str]], dict[int, np.ndarray]]:
    """Строит независимую траекторию RFE на одном обучающем окне.

    Args:
        design: Признаки и таргет одной архитектуры.
        train: Допустимые даты обучения.
        columns: Исходный набор признаков.
        sizes: Размеры проверяемых наборов.
        cfg: Настройки RFE.
        validation: Даты для оценки ошибки, не участвующие в ранжировании.

    Returns:
        Наборы признаков и ошибки прогнозов по размерам.
    """
    subsets, errors = {}, {}
    current = list(columns)
    params = ranking_params(design.architecture, cfg)

    for step, count in enumerate(sizes):
        subsets[count] = current
        # Последний набор при восстановлении на полном train не надо обучать.

        if validation is None and step == len(sizes) - 1:
            break

        x, y = design.xy(train, current)
        model = make_estimator(design.architecture, params, cfg).fit(x, y)

        if validation is not None:
            errors[count] = design.delta[validation] - design.prediction(
                model,
                validation,
                current,
            )
        if step + 1 < len(sizes):
            importance = feature_importance(model, design, train, current, cfg)
            current = remove_features(
                current, importance, sizes[step + 1], design.architecture
            )

    return subsets, errors


def choose_size(scores: dict[int, float], tolerance: float) -> int:
    """Выбирает минимальный размер в пределах допуска к минимуму RMSE.

    Args:
        scores: Объединённая RMSE по каждому размеру.
        tolerance: Относительный допуск, например 0.005.

    Returns:
        Размер набора признаков.
    """
    limit = min(scores.values()) * (1 + tolerance)

    return min(count for count, score in scores.items() if score <= limit)


def score_folds(
    design: Design,
    folds: list[Fold],
    subsets: list[list[str]],
    params: dict[str, Any],
    cfg: Config,
) -> tuple[float, list[int]]:
    """Оценивает гиперпараметры на локальных наборах временных фолдов.

    Args:
        design: Признаки и таргет.
        folds: Внутренние разбиения.
        subsets: Набор признаков каждого обучающего фолда.
        params: Настройки регрессора.
        cfg: Конфигурация.

    Returns:
        Объединённая RMSE в б.п. и число деревьев по фолдам.
    """
    errors, iterations = [], []

    for fold, columns in zip(folds, subsets):
        x, y = design.xy(fold.train, columns)
        model = make_estimator(design.architecture, params, cfg)

        if isinstance(model, CatBoostRegressor):
            x_val, y_val = design.xy(fold.validation, columns)
            model.fit(
                x,
                y,
                eval_set=(x_val, y_val),
                early_stopping_rounds=cfg.early_stopping,
                use_best_model=True,
            )
            iterations.append(int(model.tree_count_))

        else:
            model.fit(x, y)

        errors.append(
            design.delta[fold.validation]
            - design.prediction(
                model,
                fold.validation,
                columns,
            )
        )

    combined = np.concatenate(errors)

    return rmse(combined, np.zeros_like(combined)), iterations


def tune_model(
    design: Design,
    folds: list[Fold],
    subsets: list[list[str]],
    columns: list[str],
    cfg: Config,
) -> tuple[Specification, pd.DataFrame]:
    """Подбирает параметры для одной спецификации признакового пространства.

    Args:
        design: Признаки и таргет.
        folds: Внутренние временные фолды.
        subsets: Локальные наборы признаков на фолдах.
        columns: Итоговые признаки исходного train.
        cfg: Настройки Optuna.

    Returns:
        Спецификация модели и история подбора параметров.
    """

    def objective(trial: optuna.Trial) -> float:
        """Оценивает один набор гиперпараметров на внутренних фолдах."""
        if design.architecture == "Ridge":
            params = {"alpha": trial.suggest_float("alpha", 0.01, 1e5, log=True)}

        else:
            params = {
                "iterations": cfg.max_iterations,
                "depth": trial.suggest_int("depth", 2, 6),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.005, 0.1, log=True
                ),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 100.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            }

        value, iterations = score_folds(design, folds, subsets, params, cfg)

        if iterations:
            trial.set_user_attr("iterations", max(1, int(np.median(iterations))))
            trial.set_user_attr("fold_iterations", iterations)

        return value

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.seed)
    )

    initial_params = ranking_params(design.architecture, cfg)
    initial_params.pop("iterations", None)
    study.enqueue_trial(initial_params)
    study.optimize(objective, n_trials=cfg.n_trials)
    best = study.best_trial
    params = dict(best.params)

    if design.architecture != "Ridge":
        params["iterations"] = best.user_attrs["iterations"]

    return (
        Specification(design.architecture, columns, params, float(best.value)),
        study.trials_dataframe(),
    )


def select_and_tune(
    design: Design,
    folds: list[Fold],
    train: np.ndarray,
    cfg: Config,
) -> tuple[dict[str, Specification], pd.DataFrame, dict[str, pd.DataFrame]]:
    """Выполняет RFECV и независимый HPO с отбором и без него.

    Args:
        design: Признаки и таргет одной архитектуры.
        folds: Внутренние разбиения исходного train.
        train: Полный исходный train до внешней валидации.
        cfg: Параметры отбора и Optuna.

    Returns:
        Спецификации full/rfecv, история RFE и истории HPO.
    """
    initial = design.features.iloc[design.rows(folds[0].train)]
    columns = initial.columns[initial.nunique(dropna=True) > 1].tolist()

    if not columns:
        raise ValueError("Все признаки постоянны на первом обучающем окне")

    if design.architecture == "CatBoost_long" and "tenor_months" not in columns:
        raise ValueError("В Long format требуется признак срока погашения")

    sizes = rfe_sizes(
        len(columns), min(cfg.min_features, len(columns)), cfg.rfe_fraction
    )

    paths, fold_errors = [], []

    for number, fold in enumerate(folds, 1):
        LOGGER.info(
            "RFECV %s: фолд %s/%s, %s шагов",
            design.architecture,
            number,
            len(folds),
            len(sizes),
        )

        subsets, errors = rfe_path(
            design, fold.train, columns, sizes, cfg, fold.validation
        )

        paths.append(subsets)
        fold_errors.append(errors)

    scores = {}

    for count in sizes:
        error = np.concatenate([errors[count] for errors in fold_errors])
        scores[count] = rmse(error, np.zeros_like(error))

    selected_count = choose_size(scores, cfg.rfe_tolerance)
    best_count = min(scores, key=lambda count: (scores[count], count))
    limit = scores[best_count] * (1 + cfg.rfe_tolerance)

    trace = pd.DataFrame(
        [
            {
                "n_features": count,
                "cv_rmse_bp": scores[count],
                "selected": count == selected_count,
                "absolute_best": count == best_count,
                "within_tolerance": scores[count] <= limit,
                "threshold_rmse_bp": limit,
                **{
                    f"fold_{i}_rmse_bp": rmse(
                        errors[count], np.zeros_like(errors[count])
                    )
                    for i, errors in enumerate(fold_errors, 1)
                },
            }
            for count in sizes
        ]
    )

    full_count = len(columns)

    selected_path, _ = rfe_path(
        design, train, columns, sizes[: sizes.index(selected_count) + 1], cfg
    )

    specs, trials = {}, {}

    for name, count in (("full", full_count), ("rfecv", selected_count)):

        if name == "rfecv" and count == full_count:
            specs[name], trials[name] = specs["full"], trials["full"].copy()
            continue

        final_columns = columns if name == "full" else selected_path[count]

        specs[name], trials[name] = tune_model(
            design,
            folds,
            [path[count] for path in paths],
            final_columns,
            cfg,
        )

    return specs, trace, trials


def hybrid_weight(actual_delta: np.ndarray, predicted_delta: np.ndarray) -> float:
    """Находит вес ML в гибриде с RW по валидационной квадратичной ошибке.

    Args:
        actual_delta: Фактические изменения ставок на валидации.
        predicted_delta: Прогноз изменений.

    Returns:
        Коэффициент в диапазоне [0, 1].
    """
    denominator = float(np.sum(predicted_delta**2))

    if denominator == 0:
        return 0.0

    return float(np.clip(np.sum(actual_delta * predicted_delta) / denominator, 0, 1))

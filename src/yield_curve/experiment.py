"""Воспроизводимый цикл настройки, обучения и тестирования."""

import hashlib
import json
import logging
import platform
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from typing import Callable, TypeVar, cast

import joblib
import numpy as np
import pandas as pd

from yield_curve.checkpoint import (
    CheckpointStore,
    artifact_paths,
    clear_artifacts,
    fingerprint,
)
from yield_curve.config import Config
from yield_curve.data import load_curves, load_external
from yield_curve.features import (
    Fold,
    Split,
    add_external_features,
    inner_folds,
    long_features,
    make_split,
    refit_indices,
    rich_curve_features,
)
from yield_curve.metrics import dm_comparisons, metric_tables
from yield_curve.ml import (
    ARCHITECTURES,
    Design,
    Specification,
    hybrid_weight,
    select_and_tune,
)
from yield_curve.models import DNSModel, ns_basis, ns_factors, rmse, tune_decay

LOGGER = logging.getLogger(__name__)


def prediction_frame(
    curves: pd.DataFrame,
    indices: np.ndarray,
    horizon: int,
    model: str,
    prediction: np.ndarray,
) -> pd.DataFrame:
    """Формирует таблицу прогнозов с датами начала и цели.

    Args:
        curves: Панель наблюдаемых доходностей.
        indices: Позиции начала прогноза.
        horizon: Горизонт.
        model: Наименование метода.
        prediction: Матрица прогнозов N_dates x N_tenors.

    Returns:
        Таблица в длинном формате.
    """
    n = len(curves.columns)

    if prediction.shape != (len(indices), n) or not np.isfinite(prediction).all():
        raise ValueError(f"Некорректная матрица прогнозов {model}, h={horizon}")

    return pd.DataFrame(
        {
            "model": model,
            "horizon": horizon,
            "origin_date": np.repeat(curves.index[indices], n),
            "target_date": np.repeat(curves.index[indices + horizon], n),
            "tenor_months": np.tile(curves.columns, len(indices)),
            "current": curves.iloc[indices].to_numpy().ravel(),
            "actual": curves.iloc[indices + horizon].to_numpy().ravel(),
            "prediction": prediction.ravel(),
        }
    )


def save_json(path: Path, payload: dict) -> None:
    """Сохраняет параметры и метаданные в читаемом JSON.

    Args:
        path: Путь выходного файла.
        payload: Сериализуемые параметры.
    """
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


@dataclass
class Candidate:
    """Спецификация ML и прогноз изменений на внешней валидации."""

    spec: Specification
    design: Design
    change: np.ndarray
    score: float
    variant: str


@dataclass
class HorizonState:
    """Разбиения и выбранные спецификации одного горизонта."""

    split: Split
    refit: np.ndarray
    folds: list[Fold]
    delta: np.ndarray
    decays: dict[str, float]
    basic: Candidate | None = None
    winner: Candidate | None = None
    extra: Candidate | None = None
    alpha: float = 0.0


T = TypeVar("T")


def cached_stage(number: int) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Оборачивает этап общим механизмом кеширования и восстановления."""

    def decorate(method: Callable[..., T]) -> Callable[..., T]:
        @wraps(method)
        def execute(self: "Experiment", force: bool = False) -> T:
            return self._execute(number, method, force)

        return execute

    return decorate


class Experiment:
    """Поэтапный эксперимент с фиксированным тестом и кешем этапов."""

    def __init__(self, cfg: Config) -> None:
        """Инициализирует состояние эксперимента.

        Args:
            cfg: Единая конфигурация всех этапов.
        """
        self.cfg = cfg
        self.out = cfg.output_dir
        self._store = CheckpointStore(self.out)
        self._identity: dict | None = None
        self._cache: dict[int, object] = {}
        self._history: dict[int, dict] = {}
        self._reset()

    def _reset(self) -> None:
        """Инициализирует вычислительное состояние до первого этапа."""
        self.stage = 0
        self.states: dict[int, HorizonState] = {}
        self.validation_rows: list[dict] = []
        self.validation_forecasts: list[pd.DataFrame] = []
        self.all_params: dict[str, dict] = {}
        self.selections: list[dict] = []

    def _snapshot(self) -> dict:
        """Формирует снимок вычислительного состояния и результатов этапов."""
        return {
            key: value
            for key, value in vars(self).items()
            if key not in {"cfg", "out", "_store", "_identity", "_history"}
        }

    def _apply(self, state: dict) -> None:
        """Восстанавливает снимок без замены конфигурации и хранилища."""
        for key in self._snapshot():
            delattr(self, key)

        vars(self).update(state)

    def _check_identity(self) -> None:
        """Запрещает продолжать эксперимент после изменения входов."""
        current = fingerprint(self.cfg)

        if self._identity is not None and current != self._identity:
            raise RuntimeError(
                "Изменились конфигурация, данные или код. "
                "Используйте новый каталог результатов."
            )

        self._identity = current

    def restore(self) -> int:
        """Восстанавливает последний завершённый этап из локального кеша.

        Returns:
            Номер последнего завершённого этапа, от 0 до 7.
        """
        if self.stage or not self.cfg.checkpoints or not self._store.manifest.exists():
            return self.stage

        self._check_identity()
        assert self._identity is not None
        stage = self._store.read(self._identity)

        if stage < 7:
            self._rollback(stage)

        else:
            self._apply(self._store.load(stage))

        return self.stage

    def _rollback(self, stage: int) -> None:
        """Возвращает состояние этапа и удаляет зависимые результаты."""
        assert self._identity is not None

        if stage:
            state = (
                self._store.load(stage)
                if self.cfg.checkpoints
                else deepcopy(self._history[stage])
            )

            self._apply(state)

        else:
            self._apply({"_cache": {}})
            self._reset()

        if self.cfg.checkpoints:
            self._store.truncate(stage, self._identity)

        else:
            self._history = {
                key: value for key, value in self._history.items() if key <= stage
            }

        clear_artifacts(self.out, stage)

        # Тест дополняет parameters.json параметрами финального refit.
        if stage == 6:
            save_json(self.out / "parameters.json", self.all_params)

    def _execute(self, number: int, method: Callable[..., T], force: bool) -> T:
        """Выполняет этап или возвращает его сохранённый результат."""
        if self.stage < number - 1:
            raise RuntimeError(
                f"Ожидался этап {number - 1}, текущий этап {self.stage}."
            )

        self._check_identity()
        assert self._identity is not None

        if self.stage >= number:

            if not force:
                return cast(T, self._cache[number])

            self._rollback(number - 1)

        elif self.stage == 0:

            if self._store.manifest.exists():
                if self.cfg.checkpoints and self._store.read(self._identity) == 0:
                    self._rollback(0)

                else:
                    raise RuntimeError("Вызовите restore() или задайте новый каталог.")

            elif artifact_paths(self.out, 0) or list(
                (self.out / "figures").glob("*.png")
            ):
                raise RuntimeError("Для нового эксперимента нужен пустой каталог.")

            if self.cfg.checkpoints:
                self._store.commit(0, self._identity)

        try:
            result = method(self)

            if self.stage != number:
                raise RuntimeError("Этап не завершён корректно")

            self._cache[number] = result
            snapshot = self._snapshot()

            if self.cfg.checkpoints:
                self._store.save(number, snapshot, self._identity)

            else:
                self._history[number] = deepcopy(snapshot)

        except BaseException:
            self._rollback(number - 1)
            raise

        return result

    @cached_stage(1)
    def prepare_data(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """Загружает панель CMT и строит признаки без использования будущего.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Панель, статистика пропусков и признаковые таблицы.
        """
        cfg, out = self.cfg, self.out

        for folder in (out, out / "models", out / "tuning"):
            folder.mkdir(parents=True, exist_ok=True)

        curves, missing = load_curves(cfg)
        start_gap = (curves.index[0] - pd.Timestamp(cfg.start)).days
        end_gap = (pd.Timestamp(cfg.end) - curves.index[-1]).days

        if max(start_gap, end_gap) > 10:
            raise ValueError(
                "История CMT не покрывает заданный период; "
                "проверьте кеш или используйте --refresh"
            )

        self.curves = curves
        self.y = curves.to_numpy()
        self.base = rich_curve_features(curves, cfg.lags)
        self.base_long = long_features(self.base, curves)
        curves.to_csv(out / "curves.csv")
        missing.to_csv(out / "missing.csv", index=False)
        curves.describe().T.to_csv(out / "descriptive_stats.csv")
        curves.corr().to_csv(out / "correlation.csv")
        self.stage = 1

        return {
            "curves": curves,
            "missing": missing,
            "base": self.base,
            "base_long": self.base_long,
        }

    @cached_stage(2)
    def prepare_splits(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """Формирует временные разбиения и матрицы таргетов.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Таблицы границ основных выборок и внутренних фолдов.
        """
        cfg, curves, y = self.cfg, self.curves, self.y
        split_rows, cv_rows = [], []

        for h in cfg.horizons:
            split = make_split(curves.index, h, cfg)
            refit = refit_indices(curves.index, h, cfg)
            folds = inner_folds(curves.index, h, cfg)
            delta = np.full_like(y, np.nan)
            delta[:-h] = y[h:] - y[:-h]
            self.states[h] = HorizonState(split, refit, folds, delta, {})
            self.all_params[str(h)] = {}

            for k, fold in enumerate(folds, 1):

                for part, idx in (
                    ("train", fold.train),
                    ("validation", fold.validation),
                ):
                    cv_rows.append(
                        {
                            "horizon": h,
                            "fold": k,
                            "split": part,
                            "n_origins": len(idx),
                            "first_origin": curves.index[idx[0]],
                            "last_origin": curves.index[idx[-1]],
                            "last_target": curves.index[idx[-1] + h],
                        }
                    )

            for name, idx in (
                ("train", split.train),
                ("validation", split.validation),
                ("refit", refit),
                ("test", split.test),
            ):

                split_rows.append(
                    {
                        "horizon": h,
                        "split": name,
                        "n_origins": len(idx),
                        "first_origin": curves.index[idx[0]],
                        "last_origin": curves.index[idx[-1]],
                        "first_target": curves.index[idx[0] + h],
                        "last_target": curves.index[idx[-1] + h],
                    }
                )

        self.splits = pd.DataFrame(split_rows)
        self.inner_splits = pd.DataFrame(cv_rows)
        self.splits.to_csv(self.out / "splits.csv", index=False)
        self.inner_splits.to_csv(self.out / "inner_splits.csv", index=False)
        self.stage = 2
        return {"splits": self.splits, "inner_splits": self.inner_splits}

    def _record_validation(
        self, h: int, name: str, prediction: np.ndarray, **details: float
    ) -> None:
        """Сохраняет прогноз уровней и RMSE внешней валидации."""
        idx = self.states[h].split.validation

        self.validation_rows.append(
            {
                "horizon": h,
                "model": name,
                "rmse_bp": rmse(self.y[idx + h], prediction),
                **details,
            }
        )

        self.validation_forecasts.append(
            prediction_frame(self.curves, idx, h, name, prediction)
        )

    def validation_table(self) -> pd.DataFrame:
        """Возвращает накопленные метрики внешней валидации."""
        return pd.DataFrame(self.validation_rows)

    @cached_stage(3)
    def fit_baselines(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """Оценивает RW и DNS на валидации; подбирает λ на внутренних фолдах.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Метрики валидации и диагностическая таблица перебора λ.
        """
        cfg, out, curves, y = self.cfg, self.out, self.curves, self.y
        basis = ns_basis(cfg.tenors, cfg.decay)
        factors = ns_factors(y, basis)
        fitted = factors @ basis.T

        pd.DataFrame(
            factors, index=curves.index, columns=["level", "slope", "curvature"]
        ).to_csv(out / "dns_factors.csv")

        pd.DataFrame(
            100 * (y - fitted), index=curves.index, columns=curves.columns
        ).to_csv(out / "dns_fit_errors_bp.csv")

        pd.DataFrame(
            {
                "tenor_months": cfg.tenors,
                "mae_bp": np.mean(np.abs(100 * (y - fitted)), axis=0),
                "rmse_bp": np.sqrt(np.mean((100 * (y - fitted)) ** 2, axis=0)),
            }
        ).to_csv(out / "dns_fit_metrics.csv", index=False)

        traces = []

        for h, state in self.states.items():
            idx = state.split.validation
            self._record_validation(h, "RW", y[idx])
            state.decays = {"DNS": cfg.decay}

            if cfg.tune_dns:
                decay, scores = tune_decay(y, state.folds, h, cfg)
                state.decays["DNS_tuned"] = decay
                scores.to_csv(out / "tuning" / f"dns_h{h}.csv", index=False)
                traces.append(scores.assign(horizon=h, selected=scores.decay == decay))

            for name, decay in state.decays.items():
                model = DNSModel.fit(y, state.split.train, h, cfg.tenors, decay)
                self._record_validation(h, name, model.predict(y[idx]))

        self.stage = 3

        return {
            "validation_metrics": self.validation_table(),
            "decay": pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(),
        }

    def _candidate(self, h: int, architecture: str, use_external: bool) -> Candidate:
        """Настраивает архитектуру на фолдах и выбирает вариант на валидации."""
        cfg, out, state = self.cfg, self.out, self.states[h]
        name = architecture + ("_external" if use_external else "")
        LOGGER.info("Подбор %s, h=%s", name, h)

        if architecture == "CatBoost_long":
            features = self.extended_long if use_external else self.base_long

        else:
            features = self.extended if use_external else self.base

        design = Design(features, state.delta, architecture)

        specs, trace, trials = select_and_tune(
            design, state.folds, state.split.train, cfg
        )

        trace.to_csv(out / "tuning" / f"{name}_h{h}_rfecv.csv", index=False)
        candidates = []
        idx = state.split.validation

        for variant, spec in specs.items():
            label = f"{name}_{variant}"
            trials[variant].to_csv(
                out / "tuning" / f"{label}_h{h}_trials.csv", index=False
            )

            estimator = spec.fit(design, state.split.train, cfg)
            change = design.prediction(estimator, idx, spec.columns)
            score = rmse(state.delta[idx], change)

            self._record_validation(
                h,
                label,
                self.y[idx] + change,
                cv_rmse_bp=spec.cv_rmse_bp,
                n_features=len(spec.columns),
            )

            self.all_params[str(h)][label] = {
                **asdict(spec),
                "external": use_external,
                "validation_rmse_bp": score,
                "target_mode": "delta",
                "feature_selection": variant,
            }
            candidates.append(Candidate(spec, design, change, score, variant))

        return min(candidates, key=lambda item: (item.score, len(item.spec.columns)))

    @cached_stage(4)
    def fit_base_ml(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """Сравнивает три архитектуры с RFECV и без него на признаках CMT.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Метрики валидации и победитель каждого горизонта.
        """
        rows = []

        for h, state in self.states.items():

            state.basic = min(
                [self._candidate(h, arch, False) for arch in ARCHITECTURES],
                key=lambda item: item.score,
            )

            state.winner = state.basic

            rows.append(
                {
                    "horizon": h,
                    "architecture": state.basic.spec.architecture,
                    "feature_selection": state.basic.variant,
                    "rmse_bp": state.basic.score,
                    "n_features": len(state.basic.spec.columns),
                }
            )

        self.stage = 4

        return {
            "validation_metrics": self.validation_table(),
            "base_winners": pd.DataFrame(rows),
        }

    @cached_stage(5)
    def fit_external_ml(self, force: bool = False) -> pd.DataFrame:
        """Проверяет внешние признаки только для победившей архитектуры.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Сопоставление базового и расширенного вариантов на валидации.
        """

        if self.cfg.external:
            external = load_external(self.cfg, self.curves.index)
            self.extended = add_external_features(self.base, self.curves, external)
            self.extended_long = long_features(self.extended, self.curves)
            external.to_csv(self.out / "external_aligned.csv")

            external.isna().mean().rename("missing_fraction").to_csv(
                self.out / "external_missing.csv"
            )

        rows = []

        for h, state in self.states.items():
            basic = state.basic
            assert basic is not None

            if self.cfg.external:
                state.extra = self._candidate(h, basic.spec.architecture, True)

                if state.extra.score < basic.score:
                    state.winner = state.extra

            assert state.winner is not None

            rows.append(
                {
                    "horizon": h,
                    "architecture": basic.spec.architecture,
                    "base_rmse_bp": basic.score,
                    "external_rmse_bp": state.extra.score if state.extra else np.nan,
                    "external": state.extra is not None and state.winner is state.extra,
                    "feature_selection": state.winner.variant,
                    "n_features": len(state.winner.spec.columns),
                }
            )

        self.stage = 5

        return pd.DataFrame(rows)

    @cached_stage(6)
    def fit_hybrid(self, force: bool = False) -> pd.DataFrame:
        """Фиксирует лучший ML и аналитический вес гибрида по валидации.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Спецификации победителей и веса по горизонтам.
        """

        for h, state in self.states.items():
            basic, winner, extra = state.basic, state.winner, state.extra
            assert basic is not None and winner is not None
            spec = winner.spec
            idx = state.split.validation
            state.alpha = hybrid_weight(state.delta[idx], winner.change)

            for name, weight in (("ML_best", 1.0), ("ML_hybrid", state.alpha)):
                self._record_validation(h, name, self.y[idx] + weight * winner.change)

            use_external = extra is not None and winner is extra

            external_selected = (
                sum(
                    c not in self.base.columns and c in self.extended.columns
                    for c in extra.spec.columns
                )
                if extra
                else 0
            )

            self.selections.append(
                {
                    "horizon": h,
                    "architecture": spec.architecture,
                    "external": use_external,
                    "n_features": len(spec.columns),
                    "feature_selection": winner.variant,
                    "base_feature_selection": basic.variant,
                    "base_rmse_bp": basic.score,
                    "external_rmse_bp": extra.score if extra else None,
                    "validation_rmse_bp": winner.score,
                    "alpha": state.alpha,
                    "external_candidate_n_external": external_selected,
                    "selected_n_external": external_selected if use_external else 0,
                }
            )

        selection = pd.DataFrame(self.selections)
        selection.to_csv(self.out / "selection.csv", index=False)
        self.validation_table().to_csv(self.out / "validation_metrics.csv", index=False)

        pd.concat(self.validation_forecasts, ignore_index=True).to_csv(
            self.out / "validation_predictions.csv", index=False
        )

        save_json(self.out / "parameters.json", self.all_params)
        self.stage = 6

        return selection

    @cached_stage(7)
    def evaluate_test(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """Переобучает фиксированные спецификации и единожды оценивает тест.

        Args:
            force: Пересчитать этап и сбросить зависимые результаты.

        Returns:
            Прогнозы, метрики, разбиения и диагностика эксперимента.
        """
        cfg, out, curves, y = self.cfg, self.out, self.curves, self.y
        forecasts = []

        for h, state in self.states.items():
            idx = state.split.test
            forecasts.append(prediction_frame(curves, idx, h, "RW", y[idx]))

            for name, decay in state.decays.items():
                model = DNSModel.fit(y, state.refit, h, cfg.tenors, decay)

                forecasts.append(
                    prediction_frame(curves, idx, h, name, model.predict(y[idx]))
                )

                params = {
                    "decay": decay,
                    "intercept": model.intercept.tolist(),
                    "coefficient": model.coefficient.tolist(),
                    "tenors": list(cfg.tenors),
                }

                save_json(out / "models" / f"{name}_h{h}.json", params)
                self.all_params[str(h)][name] = params

            winner = state.winner
            assert winner is not None
            spec, design = winner.spec, winner.design
            estimator = spec.fit(design, state.refit, cfg)
            change = design.prediction(estimator, idx, spec.columns)

            for name, weight in (("ML_best", 1.0), ("ML_hybrid", state.alpha)):

                forecasts.append(
                    prediction_frame(curves, idx, h, name, y[idx] + weight * change)
                )

            if spec.architecture == "Ridge":
                joblib.dump(estimator, out / "models" / f"ML_best_h{h}.joblib")

            else:
                estimator.save_model(str(out / "models" / f"ML_best_h{h}.cbm"))

            metadata = {
                **asdict(spec),
                "external": state.extra is not None and winner is state.extra,
                "alpha": state.alpha,
                "target_mode": "delta",
                "validation_rmse_bp": winner.score,
                "feature_selection": winner.variant,
            }

            save_json(out / "models" / f"ML_best_h{h}.json", metadata)
            self.all_params[str(h)]["ML_best"] = metadata

        predictions = pd.concat(forecasts, ignore_index=True)
        overall, per_tenor = metric_tables(predictions)

        annual_metrics = pd.concat(
            [
                metric_tables(group)[0].assign(target_year=int(year))
                for year, group in predictions.groupby(predictions.target_date.dt.year)
            ],
            ignore_index=True,
        )

        tables = {
            "predictions": predictions,
            "metrics": overall,
            "metrics_by_tenor": per_tenor,
            "dm_hac": dm_comparisons(predictions),
            "metrics_by_year": annual_metrics,
            "splits": self.splits,
            "validation_metrics": self.validation_table(),
            "validation_predictions": pd.concat(
                self.validation_forecasts, ignore_index=True
            ),
            "selection": pd.DataFrame(self.selections),
            "inner_splits": self.inner_splits,
        }

        for name in (
            "predictions", "metrics", "metrics_by_tenor", "dm_hac", "metrics_by_year"
        ):
            tables[name].to_csv(out / f"{name}.csv", index=False)

        save_json(out / "parameters.json", self.all_params)

        hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((cfg.data_dir / "raw").glob("*.csv"))
        }

        save_json(
            out / "run_metadata.json",
            {
                "config": asdict(cfg),
                "python": platform.python_version(),
                "versions": {
                    p: version(p)
                    for p in (
                        "numpy",
                        "pandas",
                        "scipy",
                        "catboost",
                        "optuna",
                        "matplotlib",
                        "scikit-learn",
                    )
                },
                "raw_sha256": hashes,
                "n_complete_dates": len(curves),
                "first_date": str(curves.index[0].date()),
                "last_date": str(curves.index[-1].date()),
            },
        )

        self.stage = 7

        return {"curves": curves, **tables}


def run_experiment(cfg: Config, resume: bool = False) -> dict[str, pd.DataFrame]:
    """Последовательно запускает те же этапы, что и исследовательский ноутбук.

    Args:
        cfg: Конфигурация проекта.
        resume: Восстановить ранее завершённые этапы.

    Returns:
        Итоговые таблицы эксперимента.
    """
    experiment = Experiment(cfg)

    if resume:
        experiment.restore()

    experiment.prepare_data()
    experiment.prepare_splits()
    experiment.fit_baselines()
    experiment.fit_base_ml()
    experiment.fit_external_ml()
    experiment.fit_hybrid()

    return experiment.evaluate_test()

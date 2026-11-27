"""Сохранение этапов эксперимента и очистка устаревших результатов."""

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib

from yield_curve.config import Config

STAGES = (
    "data",
    "splits",
    "baselines",
    "base_ml",
    "external_ml",
    "hybrid",
    "test",
)

ARTIFACTS = (
    ("curves.csv", "missing.csv", "descriptive_stats.csv", "correlation.csv"),
    ("splits.csv", "inner_splits.csv"),
    (
        "dns_factors.csv",
        "dns_fit_errors_bp.csv",
        "dns_fit_metrics.csv",
        "tuning/dns_h*.csv",
    ),
    tuple(
        f"tuning/{arch}_{suffix}"
        for arch in ("CatBoost_multi", "CatBoost_long", "Ridge")
        for suffix in ("h*_rfecv.csv", "full_h*_trials.csv", "rfecv_h*_trials.csv")
    ),
    ("external_aligned.csv", "external_missing.csv", "tuning/*_external_*.csv"),
    (
        "selection.csv",
        "validation_metrics.csv",
        "validation_predictions.csv",
        "parameters.json",
    ),
    (
        "predictions.csv",
        "metrics.csv",
        "metrics_by_tenor.csv",
        "metrics_by_year.csv",
        "dm_hac.csv",
        "run_metadata.json",
        "models/DNS*_h*.json",
        "models/ML_best_h*.*",
    ),
)


def fingerprint(cfg: Config) -> dict:
    """Фиксирует конфигурацию, исходные CSV, код и версии библиотек."""
    config = asdict(cfg)
    config["data_dir"] = str(cfg.data_dir.resolve())
    config["output_dir"] = str(cfg.output_dir.resolve())
    codes = list(cfg.series)

    if cfg.external:
        codes.extend(item.code for item in cfg.external_series)

    raw = cfg.data_dir / "raw"
    sources = sorted(Path(__file__).parent.glob("*.py"))

    return {
        "config": json.loads(json.dumps(config, default=str)),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "catboost",
                "optuna",
                "scikit-learn",
                "joblib",
                "matplotlib",
            )
        },
        "raw_sha256": {
            code: hashlib.sha256((raw / f"{code}.csv").read_bytes()).hexdigest()
            for code in sorted(set(codes))
        },
        "code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        },
    }


def artifact_paths(out: Path, completed: int) -> set[Path]:
    """Возвращает только файлы, принадлежащие незавершённым этапам."""
    paths = {
        path
        for patterns in ARTIFACTS[completed:]
        for pattern in patterns
        for path in out.glob(pattern)
        if path.is_file()
    }

    return paths


def clear_artifacts(out: Path, completed: int) -> None:
    """Удаляет устаревшие выходные файлы и отчётные PNG."""
    for path in artifact_paths(out, completed):
        path.unlink(missing_ok=True)

    for path in (out / "figures").glob("*.png"):
        path.unlink()


class CheckpointStore:
    """Атомарно фиксирует завершённые этапы локального эксперимента."""

    def __init__(self, out: Path) -> None:
        self.folder = out / "checkpoints"
        self.manifest = self.folder / "manifest.json"

    def path(self, stage: int) -> Path:
        """Возвращает путь снимка завершённого этапа."""
        return self.folder / f"{stage:02d}_{STAGES[stage - 1]}.joblib"

    def read(self, identity: dict) -> int:
        """Проверяет совместимость и возвращает последний завершённый этап."""
        if not self.manifest.exists():
            return 0

        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        mismatches = [
            key for key, value in identity.items() if manifest.get(key) != value
        ]

        if manifest.get("schema") != 1 or mismatches:
            raise RuntimeError(
                "Несовместимый чекпоинт: "
                + ", ".join(mismatches or ["schema"])
                + ". Используйте новый каталог результатов."
            )

        stage = manifest["stage"]

        if not isinstance(stage, int) or not 0 <= stage <= len(STAGES):
            raise RuntimeError("Некорректный номер этапа в manifest.json")

        if any(not self.path(i).is_file() for i in range(1, stage + 1)):
            raise RuntimeError("Отсутствует файл сохранённого этапа")

        return stage

    def commit(self, stage: int, identity: dict) -> None:
        """Атомарно обновляет указатель последнего завершённого этапа."""
        self.folder.mkdir(parents=True, exist_ok=True)
        temp = self.manifest.with_suffix(".tmp")
        temp.write_text(
            json.dumps({**identity, "schema": 1, "stage": stage}, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.manifest)

    def save(self, stage: int, state: dict[str, Any], identity: dict) -> None:
        """Сохраняет снимок, затем обновляет манифест."""
        path = self.path(stage)
        temp = path.with_suffix(".tmp")
        joblib.dump(state, temp, compress=3)
        temp.replace(path)
        self.commit(stage, identity)

    def load(self, stage: int) -> dict[str, Any]:
        """Читает локальный доверенный снимок этапа."""
        return joblib.load(self.path(stage))

    def truncate(self, stage: int, identity: dict) -> None:
        """Инвалидирует снимки после указанного этапа."""
        self.commit(stage, identity)

        for i in range(stage + 1, len(STAGES) + 1):
            self.path(i).unlink(missing_ok=True)
            self.path(i).with_suffix(".tmp").unlink(missing_ok=True)

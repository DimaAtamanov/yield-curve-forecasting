"""Загрузка и подготовка рядов FRED без интерполяции целевых ставок."""

import hashlib
import json
import logging
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from yield_curve.config import Config, ExternalSeries

LOGGER = logging.getLogger(__name__)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def read_series(path: Path, code: str) -> pd.Series:
    """Читает CSV одного ряда FRED.

    Args:
        path: Путь к исходному CSV.
        code: Идентификатор ряда FRED.

    Returns:
        Числовой ряд с отсортированным индексом дат.

    Raises:
        ValueError: Если формат или содержимое файла некорректны.
    """
    frame = pd.read_csv(path, na_values=["."])
    date_col = next(
        (c for c in ("observation_date", "DATE", "date") if c in frame), None
    )

    if date_col is None or code not in frame:
        raise ValueError(f"Некорректный CSV {path}: ожидаются дата и {code}")

    index = pd.DatetimeIndex(
        pd.to_datetime(frame[date_col], errors="raise"), name="date"
    )

    series = pd.Series(
        pd.to_numeric(frame[code], errors="raise").to_numpy(),
        index=index,
        name=code,
    )

    if index.hasnans or index.has_duplicates or series.dropna().empty:
        raise ValueError(f"Пустые данные или повторяющиеся даты: {path}")

    if not np.isfinite(series.dropna()).all():
        raise ValueError(f"Неконечные значения: {path}")

    return series.sort_index()


def download_data(cfg: Config, refresh: bool = False) -> None:
    """Скачивает CSV каждого ряда и фиксирует контрольные суммы.

    Args:
        cfg: Конфигурация эксперимента.
        refresh: Перезаписать существующие файлы.
    """
    raw = cfg.data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    codes = list(cfg.series)

    if cfg.external:
        codes.extend(s.code for s in cfg.external_series)

    # Запас для задержанных внешних наблюдений в начале периода.
    start = str((pd.Timestamp(cfg.start) - pd.Timedelta(days=45)).date())

    retry = Retry(
        total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
    )

    manifest = []

    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))

        for code in dict.fromkeys(codes):
            path = raw / f"{code}.csv"

            url = (
                requests.Request(
                    "GET",
                    FRED_URL,
                    params={"id": code, "cosd": start, "coed": cfg.end},
                )
                .prepare()
                .url
            )

            if refresh or not path.exists():
                LOGGER.info("Загрузка %s", code)
                response = session.get(url, timeout=(10, 60))
                response.raise_for_status()
                # Проверка ответа до замены кеша.
                frame = pd.read_csv(StringIO(response.text))

                if code not in frame or frame.empty:
                    raise ValueError(f"FRED не вернул ожидаемый ряд {code}")

                tmp = path.with_suffix(".tmp")
                tmp.write_text(response.text, encoding="utf-8")

                try:
                    read_series(tmp, code)
                    tmp.replace(path)

                finally:
                    tmp.unlink(missing_ok=True)

            series = read_series(path, code)

            manifest.append(
                {
                    "series": code,
                    "url": url,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "first_date": str(series.index.min().date()),
                    "last_date": str(series.index.max().date()),
                }
            )

    (cfg.data_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def load_curves(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Формирует полную панель CMT и статистику пропусков.

    Args:
        cfg: Конфигурация эксперимента.

    Returns:
        Панель ставок (% годовых) и число пропусков по каждому ряду.
    """
    raw = cfg.data_dir / "raw"

    panel = (
        pd.concat(
            [read_series(raw / f"{code}.csv", code) for code in cfg.series],
            axis=1,
        )
        .sort_index()
        .loc[cfg.start : cfg.end]
    )

    # Календарные строки, где нет ни одной CMT, не являются наблюдениями.
    panel = panel.dropna(how="all")

    missing = pd.DataFrame(
        {
            "series": panel.columns,
            "missing": panel.isna().sum().to_numpy(),
            "observed": panel.notna().sum().to_numpy(),
        }
    )

    curves = panel.dropna().astype(float)

    curves.columns = pd.Index(cfg.tenors, name="tenor_months")

    if curves.empty:
        raise ValueError("Нет дат с полным набором CMT")

    return curves, missing


def align_external(
    series: pd.Series, dates: pd.DatetimeIndex, spec: ExternalSeries
) -> pd.Series:
    """Сопоставляет внешний ряд с датами прогноза по доступности.

    Args:
        series: Исходные наблюдения с датами экономического периода.
        dates: Торговые даты CMT.
        spec: Задержка публикации и максимально допустимая давность.

    Returns:
        Последнее условно доступное значение; старые значения заменены NaN.
    """
    available = series.dropna().sort_index().copy()

    available.index = available.index + pd.Timedelta(days=spec.delay_days)

    return available.reindex(
        dates,
        method="ffill",
        tolerance=pd.Timedelta(days=spec.max_age_days),
    ).rename(spec.code)


def load_external(cfg: Config, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Загружает внешние признаки с учётом заданных задержек.

    Args:
        cfg: Конфигурация источников.
        dates: Индекс торговых дат.

    Returns:
        Таблица выровненных внешних наблюдений.
    """
    if not cfg.external:
        return pd.DataFrame(index=dates)

    return pd.concat(
        [
            align_external(
                read_series(cfg.data_dir / "raw" / f"{s.code}.csv", s.code),
                dates,
                s,
            )
            for s in cfg.external_series
        ],
        axis=1,
    )

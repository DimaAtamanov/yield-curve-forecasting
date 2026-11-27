"""Метрики ошибок и сравнение с контрольным прогнозом."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def metric_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Рассчитывает MAE, RMSE, смещение и относительное качество.

    Args:
        predictions: Прогнозы в длинном формате, ставки в процентах.

    Returns:
        Общие метрики по горизонтам и метрики по срокам погашения.
    """
    frame = predictions.assign(
        error_bp=100 * (predictions.prediction - predictions.actual)
    )

    frame = frame.assign(
        abs_error=frame.error_bp.abs(), squared_error=frame.error_bp.pow(2)
    )

    def aggregate(keys: list[str]) -> pd.DataFrame:
        """Агрегирует ошибки по заданным ключам."""
        out = (
            frame.groupby(keys, sort=True)
            .agg(
                n_origins=("origin_date", "nunique"),
                n_values=("error_bp", "size"),
                mae_bp=("abs_error", "mean"),
                mse_bp2=("squared_error", "mean"),
                bias_bp=("error_bp", "mean"),
            )
            .reset_index()
        )

        out["rmse_bp"] = np.sqrt(out.pop("mse_bp2"))
        join_keys = [key for key in keys if key != "model"]

        rw = out.loc[
            out.model == "RW",
            join_keys + ["mae_bp", "rmse_bp"],
        ].rename(columns={"mae_bp": "rw_mae", "rmse_bp": "rw_rmse"})

        out = out.merge(rw, on=join_keys, validate="many_to_one")

        for name in ("mae", "rmse"):
            denominator = out.pop(f"rw_{name}").replace(0, np.nan)
            out[f"{name}_skill_pct"] = 100 * (1 - out[f"{name}_bp"] / denominator)

        return out

    return aggregate(["horizon", "model"]), aggregate(
        ["horizon", "model", "tenor_months"]
    )


def dm_comparisons(predictions: pd.DataFrame) -> pd.DataFrame:
    """Сравнивает ошибки моделей с DNS и RW с поправкой HAC.

    Для каждой даты используется средний квадрат ошибки по срокам.
    Положительное значение статистики означает преимущество модели.
    При слишком малом числе неперекрывающихся горизонтов p-value не выводится.

    Args:
        predictions: Общие тестовые прогнозы всех моделей.

    Returns:
        Таблица асимптотических парных сравнений, без поправки множественности.
    """
    data = predictions.assign(
        loss=(100 * (predictions.actual - predictions.prediction)) ** 2
    )
    losses = (
        data.groupby(["horizon", "origin_date", "model"]).loss.mean().unstack("model")
    )
    rows = []
    for horizon, values in losses.groupby(level="horizon"):
        values = values.droplevel("horizon").sort_index()
        for reference in ("RW", "DNS"):
            for model in values.columns:
                if model == reference:
                    continue
                diff = (values[reference] - values[model]).dropna().to_numpy()
                n = len(diff)
                if n == 0:
                    continue
                # Минимум 1 лаг; учитываем перекрытие h-шаговых прогнозов.
                bandwidth = min(n - 1, max(horizon - 1, int(4 * (n / 100) ** (2 / 9))))
                centered = diff - diff.mean()
                variance = np.dot(centered, centered) / n
                for lag in range(1, bandwidth + 1):
                    variance += (
                        2
                        * (1 - lag / (bandwidth + 1))
                        * np.dot(centered[lag:], centered[:-lag])
                        / n
                    )
                sufficient = n / horizon >= 10 and variance > 0
                statistic = (
                    float(diff.mean() / np.sqrt(variance / n)) if sufficient else np.nan
                )
                rows.append(
                    {
                        "horizon": horizon,
                        "model": model,
                        "reference": reference,
                        "n_origins": n,
                        "hac_lags": bandwidth,
                        "mean_loss_advantage_bp2": diff.mean(),
                        "dm_hac": statistic,
                        "p_value_two_sided": (
                            2 * norm.sf(abs(statistic)) if sufficient else np.nan
                        ),
                        "status": (
                            "exploratory"
                            if sufficient
                            else "insufficient_effective_sample"
                        ),
                    }
                )
    return pd.DataFrame(rows)

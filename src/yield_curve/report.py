"""Графики для анализа данных и результатов курсовой работы."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = ("RW", "DNS", "DNS_tuned", "ML_best", "ML_hybrid")


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Сохраняет и закрывает фигуру.

    Args:
        fig: Фигура Matplotlib.
        path: Путь выходного PNG.
    """
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def heatmap(
    frame: pd.DataFrame, title: str, path: Path, center_zero: bool = False
) -> None:
    """Строит тепловую карту с численными подписями.

    Args:
        frame: Матрица значений.
        title: Заголовок графика.
        path: Путь PNG.
        center_zero: Использовать расходящуюся шкалу с центром в нуле.
    """
    fig, ax = plt.subplots(
        figsize=(max(8, len(frame.columns) * 0.88), max(3, len(frame) * 0.55))
    )

    values = frame.to_numpy(dtype=float)

    if center_zero:
        bound = max(float(np.nanmax(np.abs(values))), 1e-9)
        image = ax.imshow(values, cmap="RdBu", aspect="auto", vmin=-bound, vmax=bound)

    else:
        image = ax.imshow(values, cmap="viridis", aspect="auto")

    ax.set_xticks(range(len(frame.columns)), frame.columns)
    ax.set_yticks(range(len(frame)), frame.index)

    for i, j in np.ndindex(values.shape):
        if np.isfinite(values[i, j]):
            shade = image.cmap(image.norm(values[i, j]))[:3]
            brightness = np.dot(shade, [0.299, 0.587, 0.114])
            ax.text(
                j,
                i,
                f"{values[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if brightness > 0.52 else "white",
            )

    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8)
    save_figure(fig, path)


def plot_decay_diagnostics(table: pd.DataFrame, horizon: int) -> plt.Figure:
    """Строит ошибки по фолдам и обусловленность для кандидатов λ.

    Args:
        table: Диагностика подбора λ для одного горизонта.
        horizon: Горизонт в торговых наблюдениях.

    Returns:
        Фигура с двумя панелями на общей логарифмической шкале λ.
    """
    table = table.sort_values("decay")
    valid = table.loc[table.eligible]
    best = valid.loc[valid.cv_rmse_bp.idxmin()]
    fig, (ax, cond) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    for column in valid.filter(regex=r"^fold_\d+_rmse_bp$"):
        number = column.split("_")[1]
        ax.plot(valid.decay, valid[column], "--", alpha=0.7, label=f"Фолд {number}")

    ax.plot(valid.decay, valid.cv_rmse_bp, linewidth=2.2, label="Объединённая RMSE")
    ax.scatter(
        best.decay,
        best.cv_rmse_bp,
        marker="x",
        s=75,
        label=f"Выбрано: {best.decay:.5f}",
        zorder=4,
    )

    if "is_fixed" in table:
        fixed = table.loc[table.is_fixed]
        ax.scatter(
            fixed.decay,
            fixed.cv_rmse_bp,
            marker="D",
            s=35,
            label="Исходная λ",
            zorder=4,
        )
    ax.set(title=f"Подбор λ: внутренние фолды, h={horizon}", ylabel="RMSE, б.п.")
    ax.legend(fontsize=8, ncol=2)
    cond.plot(table.decay, table.condition, label="cond(B)")
    rejected = table.loc[~table.eligible]

    if not rejected.empty:
        cond.scatter(rejected.decay, rejected.condition, s=12, label="Исключены")

    if "max_condition" in table:
        cond.axhline(table.max_condition.iloc[0], linestyle=":", label="Порог")

    cond.axvline(best.decay, linestyle="--", alpha=0.5)
    cond.set(xscale="log", xlabel="λ, месяц⁻¹", ylabel="Число обусловленности")
    cond.legend(fontsize=8)
    fig.tight_layout()

    return fig


def build_report(output_dir: Path) -> list[Path]:
    """Формирует графики из сохранённых CSV без повторного обучения.

    Args:
        output_dir: Каталог результатов эксперимента.

    Returns:
        Пути сформированных PNG.
    """
    folder = output_dir / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(output_dir / "curves.csv", index_col=0, parse_dates=True)
    curves.columns = curves.columns.astype(int)
    factors = pd.read_csv(output_dir / "dns_factors.csv", index_col=0, parse_dates=True)
    metrics = pd.read_csv(output_dir / "metrics.csv")
    per_tenor = pd.read_csv(output_dir / "metrics_by_tenor.csv")

    pred = pd.read_csv(
        output_dir / "predictions.csv", parse_dates=["origin_date", "target_date"]
    )

    models = [model for model in MODEL_ORDER if model in metrics.model.unique()]

    fig, ax = plt.subplots(figsize=(11, 5))
    curves.plot(ax=ax, linewidth=1, alpha=0.85)
    ax.set(title="Динамика доходностей CMT", xlabel="Дата", ylabel="% годовых")
    ax.legend(title="Срок, мес.", ncol=2, fontsize=8)
    save_figure(fig, folder / "yield_history.png")

    fig, ax = plt.subplots(figsize=(9, 5))

    for index in np.linspace(0, len(curves) - 1, 5, dtype=int):
        ax.plot(
            curves.columns,
            curves.iloc[index],
            "o-",
            label=str(curves.index[index].date()),
        )

    ax.set(
        title="Наблюдаемые кривые в разные даты",
        xlabel="Срок погашения, мес.",
        ylabel="% годовых",
        xscale="log",
    )

    ax.set_xticks(curves.columns, [str(x) for x in curves.columns])
    ax.legend()
    save_figure(fig, folder / "curve_examples.png")

    heatmap(
        curves.corr() * 100,
        "Корреляции доходностей, %",
        folder / "correlations.png",
        True,
    )

    fig, ax = plt.subplots(figsize=(11, 4))
    factors.plot(ax=ax, linewidth=1)

    ax.set(
        title="Динамика факторов Nelson–Siegel",
        ylabel="Процентные пункты",
        xlabel="Дата",
    )

    save_figure(fig, folder / "dns_factors.png")

    fit = pd.read_csv(output_dir / "dns_fit_metrics.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(fit.tenor_months, fit.rmse_bp, "o-", label="RMSE")
    ax.plot(fit.tenor_months, fit.mae_bp, "o-", label="MAE")

    ax.set(
        title="Ошибка статической аппроксимации DNS",
        xlabel="Срок, мес.",
        ylabel="Базисные пункты",
        xscale="log",
    )

    ax.set_xticks(fit.tenor_months, [str(x) for x in fit.tenor_months])
    ax.legend()
    save_figure(fig, folder / "dns_fit.png")

    for metric in ("mae_bp", "rmse_bp"):
        fig, ax = plt.subplots(figsize=(10, 5))
        pivot = metrics.pivot(index="horizon", columns="model", values=metric)[models]
        pivot.plot(kind="bar", ax=ax, rot=0)

        ax.set(
            title=f"Сравнение моделей: {metric[:-3].upper()}",
            xlabel="Горизонт, торговых дней",
            ylabel="Базисные пункты",
        )

        ax.legend(fontsize=8)
        save_figure(fig, folder / f"{metric}_by_horizon.png")

    for model in models:
        frame = per_tenor.loc[per_tenor.model == model].pivot(
            index="horizon",
            columns="tenor_months",
            values="rmse_bp",
        )

        heatmap(
            frame,
            f"{model}: RMSE, б.п. (строки — горизонт, столбцы — срок в мес.)",
            folder / f"rmse_{model}.png",
        )

        if model != "RW":

            skill = per_tenor.loc[per_tenor.model == model].pivot(
                index="horizon",
                columns="tenor_months",
                values="rmse_skill_pct",
            )

            if np.isfinite(skill.to_numpy()).any():

                heatmap(
                    skill,
                    f"{model}: улучшение RMSE к RW, %",
                    folder / f"skill_{model}.png",
                    True,
                )

    for horizon, subset in pred.groupby("horizon"):
        # Последняя доступная целевая дата одинакова для всех моделей.
        last = subset.loc[subset.target_date == subset.target_date.max()]
        actual = last.drop_duplicates("tenor_months").sort_values("tenor_months")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(actual.tenor_months, actual.actual, "ko-", linewidth=2, label="Факт")

        for model in models:
            group = last.loc[last.model == model].sort_values("tenor_months")
            ax.plot(
                group.tenor_months, group.prediction, "o--", markersize=4, label=model
            )

        ax.set(
            title=f"Прогноз кривой: h={horizon}, цель {actual.target_date.iloc[0].date()}",
            xlabel="Срок, мес.",
            ylabel="% годовых",
            xscale="log",
        )

        ax.set_xticks(actual.tenor_months, [str(x) for x in actual.tenor_months])
        ax.legend(fontsize=8)
        save_figure(fig, folder / f"forecast_curve_h{horizon}.png")

        tenor = (
            120 if 120 in subset.tenor_months.values else int(subset.tenor_months.max())
        )

        selected = subset.loc[subset.tenor_months == tenor].sort_values("target_date")
        fig, ax = plt.subplots(figsize=(11, 4))
        actual = selected.drop_duplicates("target_date")

        ax.plot(
            actual.target_date, actual.actual, color="black", label="Факт", linewidth=2
        )

        for model in models:
            group = selected.loc[selected.model == model]

            ax.plot(
                group.target_date,
                group.prediction,
                label=model,
                linewidth=1,
                alpha=0.85,
            )

        ax.set(
            title=f"Ставка {tenor} мес.: прогноз на h={horizon}",
            xlabel="Целевая дата",
            ylabel="% годовых",
        )

        ax.legend(ncol=3, fontsize=8)
        save_figure(fig, folder / f"forecast_series_h{horizon}.png")

    # Диагностика выбора модели и гиперпараметров по данным до теста.
    selection_path = output_dir / "selection.csv"

    if selection_path.exists():
        selection = pd.read_csv(selection_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(selection.horizon.astype(str), selection.alpha)

        ax.set(
            title="Вес ML в гибриде (валидация)",
            xlabel="Горизонт, дней",
            ylabel="α",
            ylim=(0, 1.05),
        )

        save_figure(fig, folder / "hybrid_weights.png")
        fig, ax = plt.subplots(figsize=(10, 4))
        validation = pd.read_csv(output_dir / "validation_metrics.csv")

        validation.pivot(index="horizon", columns="model", values="rmse_bp").plot(
            kind="bar", ax=ax, rot=0
        )

        ax.set(
            title="Сравнение кандидатов на внешней валидации",
            ylabel="RMSE, б.п.",
            xlabel="Горизонт, дней",
        )

        ax.legend(ncol=3, fontsize=7)
        save_figure(fig, folder / "validation_models.png")

        for h in selection.horizon:
            paths = sorted((output_dir / "tuning").glob(f"*_h{h}_rfecv.csv"))

            if paths:
                fig, ax = plt.subplots(figsize=(9, 4))

                for path in paths:
                    table = pd.read_csv(path).sort_values("n_features")
                    label = path.stem.removesuffix(f"_h{h}_rfecv")

                    (line,) = ax.plot(
                        table.n_features, table.cv_rmse_bp, ".-", label=label
                    )

                    best = table.loc[table.selected]

                    ax.scatter(
                        best.n_features, best.cv_rmse_bp, color=line.get_color(), s=50
                    )

                    minimum = table.loc[table.absolute_best]

                    ax.scatter(
                        minimum.n_features,
                        minimum.cv_rmse_bp,
                        color=line.get_color(),
                        marker="x",
                        s=65,
                    )

                    ax.axhline(
                        table.threshold_rmse_bp.iloc[0],
                        color=line.get_color(),
                        linestyle=":",
                        alpha=0.45,
                    )

                ax.set(
                    title=f"RFECV: внутренние фолды, h={h}",
                    xlabel="Число признаков",
                    ylabel="RMSE, б.п.",
                )

                ax.legend(fontsize=8)
                save_figure(fig, folder / f"rfecv_h{h}.png")

            path = output_dir / "tuning" / f"dns_h{h}.csv"

            if path.exists():
                table = pd.read_csv(path)
                fig = plot_decay_diagnostics(table, h)
                save_figure(fig, folder / f"decay_h{h}.png")

    return sorted(folder.glob("*.png"))

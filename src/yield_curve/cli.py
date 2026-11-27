"""Командный интерфейс исследовательского проекта."""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import optuna

from yield_curve.config import Config
from yield_curve.data import download_data
from yield_curve.experiment import run_experiment
from yield_curve.report import build_report


def main() -> None:
    """Обрабатывает аргументы CLI и запускает выбранные этапы."""
    parser = argparse.ArgumentParser(description="Прогнозирование кривой CMT")
    parser.add_argument("command", choices=["download", "run", "report", "all"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--min-features", type=int, default=8)
    parser.add_argument(
        "--rfe-fraction",
        type=float,
        default=0.1,
        help="Доля удаляемых признаков",
    )
    parser.add_argument(
        "--rfe-tolerance",
        type=float,
        default=0.005,
        help="Относительный допуск RMSE",
    )
    parser.add_argument(
        "--shap-max-dates",
        type=int,
        default=128,
        help="Лимит обучающих дат для SHAP",
    )
    parser.add_argument("--cv-folds", type=int, default=Config().cv_folds)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument(
        "--no-external",
        action="store_true",
        help="Только признаки, вычисленные из кривой CMT",
    )
    parser.add_argument(
        "--fixed-dns-only",
        action="store_true",
        help="Не подбирать lambda",
    )
    parser.add_argument("--resume", action="store_true", help="Продолжить эксперимент")
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Только кеш в памяти",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Перескачать исходные данные",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Проверочный запуск, не итоговый эксперимент",
    )
    args = parser.parse_args()


    if args.resume and (
        args.refresh or args.no_checkpoints or args.command not in ("run", "all")
    ):
        parser.error("--resume доступен для run/all без --refresh и --no-checkpoints")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        n_trials=args.trials,
        min_features=args.min_features,
        rfe_fraction=args.rfe_fraction,
        rfe_tolerance=args.rfe_tolerance,
        shap_max_dates=args.shap_max_dates,
        cv_folds=args.cv_folds,
        threads=args.threads,
        seed=args.seed,
        external=not args.no_external,
        tune_dns=not args.fixed_dns_only,
        checkpoints=not args.no_checkpoints,
    )

    if args.horizons:
        cfg = replace(cfg, horizons=tuple(args.horizons))

    if args.quick:
        cfg = replace(
            cfg,
            n_trials=2,
            rank_iterations=20,
            max_iterations=60,
            early_stopping=15,
            rfe_fraction=0.75,
            shap_max_dates=16,
        )

    if args.command in ("download", "all"):
        download_data(cfg, refresh=args.refresh)

    if args.command in ("run", "all"):
        results = run_experiment(cfg, resume=args.resume)
        print(results["metrics"].round(3).to_string(index=False))

    if args.command in ("report", "all"):
        paths = build_report(cfg.output_dir)
        print(f"Графики: {len(paths)}, каталог {cfg.output_dir / 'figures'}")


if __name__ == "__main__":
    main()

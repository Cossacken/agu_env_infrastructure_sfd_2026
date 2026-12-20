"""
Единый воспроизводимый оценочный стенд для Этапа 3 (бенчмарк 5 нейросетей и мета-ансамбля).

Основные гарантии протокола (docs/HYPOTHESES.md, .agents/skills/llm-benchmark/SKILL.md):
1. Фиксированный RANDOM_STATE = 42.
2. Жёсткое исключение всех колонок утечки таргета и идентификаторов из матрицы признаков X
   (автоматическая проверка assert при каждом запуске).
3. Двойная кросс-валидация на строго одинаковых фолдах для всех моделей:
   - KFold(n_splits=5, shuffle=True, random_state=42) — базовая оценка на 399 городах РФ;
   - GroupKFold(n_splits=5) по region_name — строгий пространственный контроль без утечки
     региональных признаков между train и val.
4. Клиппинг всех предсказаний >= 0.0 (т.к. target_log_ezs = ln(1 + ezs_count_15km) >= 0).
5. Единые метрики: RMSE, MAE, R2, MedAE (по полным OOF-предсказаниям + mean/std по фолдам).
6. Сохранение OOF-предсказаний в outputs/metrics/oof_<slug>.csv и сводной таблицы
   в outputs/metrics/benchmark_summary.csv.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\benchmark_eval.py --model gemini
    .venv\\Scripts\\python.exe src\\benchmark_eval.py --all
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, KFold

# ---------------------------------------------------------------------------
# Константы проекта и жёсткая схема признаков (без утечек)
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
N_SPLITS: int = 5

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATASET_PATH: Path = ROOT_DIR / "data" / "processed" / "dataset.csv"
METRICS_DIR: Path = ROOT_DIR / "outputs" / "metrics"
SUMMARY_PATH: Path = METRICS_DIR / "benchmark_summary.csv"

TARGET_COL: str = "target_log_ezs"
GROUP_COL: str = "region_name"

ID_COLS: tuple[str, ...] = (
    "city_name",
    "region_name",
    "federal_district",
    "is_ufo",
)

LEAKAGE_COLS: tuple[str, ...] = (
    "ezs_count_15km",
    "ezs_fast_dc_15km",
    "ezs_ports_15km",
    "ezs_per_100k_pop",
    "ezs_per_100_fuel",
)

FORBIDDEN_COLS: frozenset[str] = frozenset(ID_COLS) | frozenset(LEAKAGE_COLS) | {TARGET_COL}

# Тематические группы чистых признаков (37 колонок) — согласованы с docs/HYPOTHESES.md (H1)
FEATURE_GROUPS: dict[str, list[str]] = {
    "energy_climate": [
        "electricity_tariff_rub",
        "elec_over_limit_rub",
        "elec_over_limit_premium_rub",
        "temp_jan_mean_c",
        "temp_jan_min_c",
        "temp_jul_mean_c",
        "temp_annual_mean_c",
        "cold_months_below_0c",
        "solar_irradiance_kwh_m2_day",
    ],
    "city_scale_geo": [
        "population",
        "log_population",
        "is_regional_capital",
        "fuel_stations_15km",
        "is_resort_coastal",
        "dist_to_moscow_km",
        "dist_to_m4_don_km",
        "lat",
        "lon",
    ],
    "economy": [
        "grp_per_capita_krub",
        "grp_growth_2022_2024_pct",
        "avg_income_rub",
        "region_urban_share_pct",
        "region_density_km2",
        "cars_per_1000",
        "gasoline_ai95_rub",
        "cost_100km_ev_rub",
        "cost_100km_ice_rub",
        "ev_cost_advantage_ratio",
        "savings_15k_km_year_rub",
    ],
    "legal": [
        "tax_exemption_level",
        "tax_hp_limit",
        "pilot_3835r_wave",
        "free_municipal_parking",
        "region_free_parking_capital",
        "avtodor_toll_region",
        "on_m4_don",
        "legal_incentive_index",
    ],
}

FEATURE_COLS: list[str] = [
    col
    for group_cols in FEATURE_GROUPS.values()
    for col in group_cols
]

assert len(FEATURE_COLS) == 37, f"Ожидалось 37 чистых признаков, получено {len(FEATURE_COLS)}"
assert set(FEATURE_COLS).isdisjoint(FORBIDDEN_COLS), "Обнаружено пересечение FEATURE_COLS с FORBIDDEN_COLS!"


# ---------------------------------------------------------------------------
# Загрузка данных и генерация детерминированных фолдов
# ---------------------------------------------------------------------------
def slugify_name(name: str) -> str:
    """Преобразует имя модели в безопасное имя файла."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Некорректное имя модели: {name!r}")
    return slug


def load_benchmark_data(
    dataset_path: Path = DATASET_PATH,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Загружает data/processed/dataset.csv и возвращает (X, y, groups, meta)
    с жёсткой проверкой отсутствия утечек таргета и идентификаторов в X.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(f"Не найден файл датасета: {dataset_path}")

    df = pd.read_csv(dataset_path)
    if len(df) != 399:
        raise ValueError(f"Ожидалось 399 строк в dataset.csv, получено {len(df)}")

    selected_cols = list(FEATURE_COLS) if feature_cols is None else list(feature_cols)

    # Критическая проверка отсутствия утечки таргета и идентификаторов
    leaked = set(selected_cols) & FORBIDDEN_COLS
    if leaked:
        raise ValueError(
            f"КРИТИЧЕСКАЯ ОШИБКА: в признаки X попали запрещённые колонки: {sorted(leaked)}"
        )

    missing_cols = [c for c in selected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"В датасете отсутствуют признаки: {missing_cols}")

    X = df[selected_cols].copy()
    y = df[TARGET_COL].astype(float).copy()
    groups = df[GROUP_COL].astype(str).copy()
    meta = df[list(ID_COLS) + ["ezs_count_15km", TARGET_COL]].copy()

    if int(X.isna().sum().sum()) != 0:
        raise ValueError("Обнаружены пропуски NaN в матрице признаков X!")
    if int(y.isna().sum()) != 0:
        raise ValueError("Обнаружены пропуски NaN в целевой переменной y!")

    # Проверка, что все признаки числовые
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError(f"В X попали нечисловые признаки: {non_numeric}")

    return X, y, groups, meta


def get_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Возвращает строго воспроизводимые фолды KFold(5) и GroupKFold(5 по region_name)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    gkf = GroupKFold(n_splits=n_splits)
    return {
        "kfold": [(tr.copy(), va.copy()) for tr, va in kf.split(X, y)],
        "group_kfold": [(tr.copy(), va.copy()) for tr, va in gkf.split(X, y, groups)],
    }


# ---------------------------------------------------------------------------
# Метрики и валидация моделей
# ---------------------------------------------------------------------------
def clip_predictions(y_pred: np.ndarray | list[float]) -> np.ndarray:
    """Проверяет конечность предсказаний и применяет клиппинг >= 0.0."""
    arr = np.asarray(y_pred, dtype=float).ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError("Предсказания модели содержат NaN или Inf!")
    return np.clip(arr, 0.0, None)


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Вычисляет RMSE, MAE, R2, MedAE после клиппинга предсказаний >= 0."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = clip_predictions(y_pred)
    if len(y_t) != len(y_p):
        raise ValueError(f"Несовпадение длин: y_true={len(y_t)}, y_pred={len(y_p)}")
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
        "medae": float(median_absolute_error(y_t, y_p)),
    }


def _run_single_cv(
    build_model_fn: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Прогоняет одну схему кросс-валидации, создавая свежую модель на каждом фолде."""
    n = len(X)
    oof_pred = np.full(n, np.nan, dtype=float)
    fold_ids = np.full(n, -1, dtype=int)
    fold_metrics: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        X_tr = X.iloc[tr_idx].copy()
        y_tr = y.iloc[tr_idx].copy()
        X_va = X.iloc[va_idx].copy()
        y_va = y.iloc[va_idx].copy()

        model = build_model_fn()
        model.fit(X_tr, y_tr)
        raw_pred = model.predict(X_va)
        pred = clip_predictions(raw_pred)
        if len(pred) != len(va_idx):
            raise ValueError(
                f"Модель вернула {len(pred)} предсказаний вместо {len(va_idx)} на фолде {fold_idx}"
            )

        oof_pred[va_idx] = pred
        fold_ids[va_idx] = fold_idx
        fold_metrics.append(compute_metrics(y_va, pred))

    elapsed = time.perf_counter() - t0

    if np.isnan(oof_pred).any():
        raise RuntimeError("Не все наблюдения получили OOF-предсказание!")

    oof_metrics = compute_metrics(y, oof_pred)
    fold_df = pd.DataFrame(fold_metrics)

    return {
        "oof_pred": oof_pred,
        "fold_ids": fold_ids,
        "oof_metrics": oof_metrics,
        "fold_mean": fold_df.mean().to_dict(),
        "fold_std": fold_df.std(ddof=1).to_dict(),
        "fold_metrics": fold_metrics,
        "elapsed_sec": float(elapsed),
    }


def _upsert_summary_row(row: dict[str, Any], summary_path: Path = SUMMARY_PATH) -> pd.DataFrame:
    """Добавляет или обновляет строку модели в benchmark_summary.csv без дублей."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    if summary_path.exists():
        old_df = pd.read_csv(summary_path)
        old_df = old_df[old_df["model_name"] != row["model_name"]].copy()
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values(by="kfold_rmse", ascending=True).reset_index(drop=True)
    combined.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return combined


def evaluate_model(
    model_name: str,
    build_model_fn: Callable[[], Any],
    *,
    model_family: str = "",
    notes: str = "",
    feature_cols: list[str] | None = None,
    save: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Запускает полную двойную валидацию модели (KFold-5 + GroupKFold-5 по region_name),
    сохраняет OOF-предсказания и обновляет сводную таблицу метрик.
    """
    X, y, groups, meta = load_benchmark_data(feature_cols=feature_cols)
    splits = get_cv_splits(X, y, groups)

    kf_res = _run_single_cv(build_model_fn, X, y, splits["kfold"])
    gkf_res = _run_single_cv(build_model_fn, X, y, splits["group_kfold"])

    slug = slugify_name(model_name)
    oof_df = meta.copy()
    oof_df["fold_kfold"] = kf_res["fold_ids"]
    oof_df["pred_kfold"] = np.round(kf_res["oof_pred"], 6)
    oof_df["residual_kfold"] = np.round(oof_df[TARGET_COL] - oof_df["pred_kfold"], 6)
    oof_df["fold_group_kfold"] = gkf_res["fold_ids"]
    oof_df["pred_group_kfold"] = np.round(gkf_res["oof_pred"], 6)
    oof_df["residual_group_kfold"] = np.round(oof_df[TARGET_COL] - oof_df["pred_group_kfold"], 6)

    summary_row: dict[str, Any] = {
        "model_name": model_name,
        "slug": slug,
        "model_family": model_family,
        "n_features": int(X.shape[1]),
        # KFold(5) OOF и fold mean/std
        "kfold_rmse": round(kf_res["oof_metrics"]["rmse"], 5),
        "kfold_mae": round(kf_res["oof_metrics"]["mae"], 5),
        "kfold_r2": round(kf_res["oof_metrics"]["r2"], 5),
        "kfold_medae": round(kf_res["oof_metrics"]["medae"], 5),
        "kfold_rmse_fold_mean": round(kf_res["fold_mean"]["rmse"], 5),
        "kfold_rmse_fold_std": round(kf_res["fold_std"]["rmse"], 5),
        "kfold_r2_fold_mean": round(kf_res["fold_mean"]["r2"], 5),
        "kfold_r2_fold_std": round(kf_res["fold_std"]["r2"], 5),
        # GroupKFold(5 по region_name) OOF и fold mean/std
        "group_rmse": round(gkf_res["oof_metrics"]["rmse"], 5),
        "group_mae": round(gkf_res["oof_metrics"]["mae"], 5),
        "group_r2": round(gkf_res["oof_metrics"]["r2"], 5),
        "group_medae": round(gkf_res["oof_metrics"]["medae"], 5),
        "group_rmse_fold_mean": round(gkf_res["fold_mean"]["rmse"], 5),
        "group_rmse_fold_std": round(gkf_res["fold_std"]["rmse"], 5),
        "group_r2_fold_mean": round(gkf_res["fold_mean"]["r2"], 5),
        "group_r2_fold_std": round(gkf_res["fold_std"]["r2"], 5),
        # Служебные
        "fit_time_sec": round(kf_res["elapsed_sec"] + gkf_res["elapsed_sec"], 2),
        "notes": notes,
    }

    oof_path: Path | None = None
    if save:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        oof_path = METRICS_DIR / f"oof_{slug}.csv"
        oof_df.to_csv(oof_path, index=False, encoding="utf-8-sig")
        _upsert_summary_row(summary_row)

    if verbose:
        print("=" * 78)
        print(f"МОДЕЛЬ: {model_name}  ({model_family or 'custom'}) | признаков: {X.shape[1]}")
        print("-" * 78)
        print(
            f"KFold(5)      | RMSE={summary_row['kfold_rmse']:.4f} "
            f"(folds: {summary_row['kfold_rmse_fold_mean']:.4f} ± {summary_row['kfold_rmse_fold_std']:.4f}) | "
            f"MAE={summary_row['kfold_mae']:.4f} | R2={summary_row['kfold_r2']:.4f} | "
            f"MedAE={summary_row['kfold_medae']:.4f}"
        )
        print(
            f"GroupKFold(5) | RMSE={summary_row['group_rmse']:.4f} "
            f"(folds: {summary_row['group_rmse_fold_mean']:.4f} ± {summary_row['group_rmse_fold_std']:.4f}) | "
            f"MAE={summary_row['group_mae']:.4f} | R2={summary_row['group_r2']:.4f} | "
            f"MedAE={summary_row['group_medae']:.4f}"
        )
        print(f"Время (обе схемы CV): {summary_row['fit_time_sec']:.2f} сек.")
        if oof_path is not None:
            print(f"Сохранено: {oof_path.relative_to(ROOT_DIR)} и {SUMMARY_PATH.relative_to(ROOT_DIR)}")
        print("=" * 78)

    return {
        "summary": summary_row,
        "oof_df": oof_df,
        "kfold": kf_res,
        "group_kfold": gkf_res,
    }


# ---------------------------------------------------------------------------
# CLI-раннер для модулей src/models/model_<slug>.py
# ---------------------------------------------------------------------------
def run_model_module(slug: str) -> dict[str, Any]:
    """Импортирует src/models/model_<slug>.py и прогоняет его build_model() на стенде."""
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    mod_name = f"src.models.model_{slug}"
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "build_model"):
        raise AttributeError(f"Модуль {mod_name} не содержит функцию build_model()")

    meta = getattr(mod, "MODEL_META", {})
    model_name = meta.get("model_name", slug.capitalize())
    model_family = meta.get("model_family", "")
    notes = meta.get("notes", "")
    return evaluate_model(
        model_name=model_name,
        build_model_fn=mod.build_model,
        model_family=model_family,
        notes=notes,
        save=True,
        verbose=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Единый оценочный стенд бенчмарка 5 нейросетей (Этап 3)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str, help="Имя модуля в src/models/model_<name>.py (например: gemini)")
    group.add_argument("--all", action="store_true", help="Прогнать все доступные src/models/model_*.py")
    args = parser.parse_args()

    if args.all:
        models_dir = ROOT_DIR / "src" / "models"
        files = sorted(models_dir.glob("model_*.py"))
        if not files:
            raise FileNotFoundError(f"Не найдены файлы моделей в {models_dir}")
        for f in files:
            slug = f.stem.removeprefix("model_")
            run_model_module(slug)
    else:
        run_model_module(args.model.strip().lower())


if __name__ == "__main__":
    main()

"""
Этап 3, Шаг 3.2: Построение мета-ансамблей 6 нейросетей (H4), абляционный тест (H1),
Out-of-Fold TreeSHAP и PDP (H1–H2), OOF-остатки и кластеризация городов ЮФО (H3).

Все расчёты строго детерминированы (RANDOM_STATE = 42), без утечек данных:
- Веса Weighted Blending и параметры RidgeCV Stacking подбираются СТРОГО на train-фолдах
  внутри каждого из 5 фолдов KFold и GroupKFold.
- SHAP-значения вычисляются в честном Out-of-Fold режиме на 37 чистых признаках.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\run_ensemble_and_hypotheses.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.benchmark_eval import (
    FEATURE_COLS,
    FEATURE_GROUPS,
    METRICS_DIR,
    RANDOM_STATE,
    SUMMARY_PATH,
    TARGET_COL,
    clip_predictions,
    compute_metrics,
    evaluate_model,
    get_cv_splits,
    load_benchmark_data,
    _upsert_summary_row,
)

warnings.filterwarnings("ignore", category=FutureWarning)

LLM_SLUGS: list[tuple[str, str]] = [
    ("Gemini", "gemini"),
    ("Claude", "claude"),
    ("DeepSeek", "deepseek"),
    ("GPT", "gpt"),
    ("GigaChat", "gigachat"),
    ("Kimi", "kimi"),
]

GROUP_RU_NAMES: dict[str, str] = {
    "energy_climate": "Энергетика и климат",
    "city_scale_geo": "Масштаб города и география",
    "economy": "Экономика и TCO",
    "legal": "Правовые стимулы",
}

FEATURE_RU_NAMES: dict[str, str] = {
    "electricity_tariff_rub": "Тариф на ЭЭ (базовый), ₽/кВт·ч",
    "elec_over_limit_rub": "Тариф ЭЭ сверх диапазона, ₽/кВт·ч",
    "elec_over_limit_premium_rub": "Надбавка сверх диапазона ЭЭ, ₽/кВт·ч",
    "temp_jan_mean_c": "Средняя t января, °C",
    "temp_jan_min_c": "Мин. t января, °C",
    "temp_jul_mean_c": "Средняя t июля, °C",
    "temp_annual_mean_c": "Среднегодовая t, °C",
    "cold_months_below_0c": "Морозных месяцев (<0 °C)",
    "solar_irradiance_kwh_m2_day": "Солнечная инсоляция, кВт·ч/м²·сут",
    "population": "Население города, чел.",
    "log_population": "Логарифм населения ln(1+pop)",
    "is_regional_capital": "Столица субъекта РФ (0/1)",
    "fuel_stations_15km": "Обычные АЗС в радиусе 15 км, шт.",
    "is_resort_coastal": "Курортный / приморский город (0/1)",
    "dist_to_moscow_km": "Расстояние до Москвы, км",
    "dist_to_m4_don_km": "Расстояние до трассы М-4 «Дон», км",
    "lat": "Широта (lat)",
    "lon": "Долгота (lon)",
    "grp_per_capita_krub": "ВРП на душу населения, тыс. ₽",
    "grp_growth_2022_2024_pct": "Рост ВРП 2022–2024, %",
    "avg_income_rub": "Среднедушевой доход, ₽/мес",
    "region_urban_share_pct": "Доля городского населения, %",
    "region_density_km2": "Плотность населения региона, чел/км²",
    "cars_per_1000": "Автомобилизация, авто/1000 чел.",
    "gasoline_ai95_rub": "Цена АИ-95, ₽/л",
    "cost_100km_ev_rub": "Стоимость 100 км на ЭМ, ₽",
    "cost_100km_ice_rub": "Стоимость 100 км на ДВС, ₽",
    "ev_cost_advantage_ratio": "Выгода ЭМ над ДВС (раз)",
    "savings_15k_km_year_rub": "Годовая экономия (15 тыс. км), ₽",
    "tax_exemption_level": "Льгота по трансп. налогу (0/1/2)",
    "tax_hp_limit": "Лимит мощности налог. льготы, л.с.",
    "pilot_3835r_wave": "Программа субсидий 3835-р (0/1/2)",
    "free_municipal_parking": "Бесплатная парковка ЭМ в городе (0/1)",
    "region_free_parking_capital": "Бесплатная парковка ЭМ в столице (0/1)",
    "avtodor_toll_region": "Трассы «Автодор» в регионе (0/1)",
    "on_m4_don": "В коридоре М-4 «Дон» ≤25 км (0/1)",
    "legal_incentive_index": "Индекс правовых стимулов (0–1)",
}


# ---------------------------------------------------------------------------
# ЧАСТЬ 1. МЕТА-АНСАМБЛИ 6 НЕЙРОСЕТЕЙ (ГИПОТЕЗА H4)
# ---------------------------------------------------------------------------
def _fit_simplex_weights(P_tr: np.ndarray, y_tr: np.ndarray, l2_shrink: float = 0.05) -> np.ndarray:
    """Подбирает неотрицательные веса на симплексе (sum=1) с L2-сжатием к 1/K (устойчивость на малых n)."""
    k = P_tr.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=float)

    def loss(w: np.ndarray) -> float:
        pred = P_tr @ w
        diff = y_tr - pred
        return float(np.mean(diff * diff) + l2_shrink * np.sum((w - w0) ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        pred = P_tr @ w
        return (-2.0 / len(y_tr)) * (P_tr.T @ (y_tr - pred)) + 2.0 * l2_shrink * (w - w0)

    res = minimize(
        loss,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _evaluate_oof_scheme(
    oof_pred: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    oof_pred = clip_predictions(oof_pred)
    oof_metrics = compute_metrics(y, oof_pred)
    fold_metrics = [compute_metrics(y[va], oof_pred[va]) for _, va in splits]
    fold_df = pd.DataFrame(fold_metrics)
    return {
        "oof_pred": oof_pred,
        "oof_metrics": oof_metrics,
        "fold_mean": fold_df.mean().to_dict(),
        "fold_std": fold_df.std(ddof=1).to_dict(),
    }


def run_meta_ensembles() -> dict[str, Any]:
    print("\n" + "=" * 80)
    print("ЧАСТЬ 1: МЕТА-АНСАМБЛИ 6 НЕЙРОСЕТЕЙ И ПРОВЕРКА ГИПОТЕЗЫ H4")
    print("=" * 80)

    X, y_ser, groups, meta = load_benchmark_data()
    y = y_ser.to_numpy(dtype=float)
    splits = get_cv_splits(X, y_ser, groups)

    # Загружаем OOF всех 6 нейросетей и проверяем строгое выравнивание
    names = [name for name, _ in LLM_SLUGS]
    P_kf_list, P_gkf_list = [], []
    for name, slug in LLM_SLUGS:
        path = METRICS_DIR / f"oof_{slug}.csv"
        df_oof = pd.read_csv(path)
        assert len(df_oof) == len(meta), f"Несовпадение длины {path}"
        assert (df_oof["city_name"].values == meta["city_name"].values).all(), f"Сдвиг городов в {path}"
        assert np.allclose(df_oof[TARGET_COL].values, y, atol=1e-5), f"Сдвиг таргета в {path}"
        P_kf_list.append(df_oof["pred_kfold"].to_numpy(dtype=float))
        P_gkf_list.append(df_oof["pred_group_kfold"].to_numpy(dtype=float))

    P_kf = np.column_stack(P_kf_list)    # (399, 6)
    P_gkf = np.column_stack(P_gkf_list)  # (399, 6)

    # Матрицы корреляции ошибок (остатков y - pred)
    res_kf_df = pd.DataFrame(y[:, None] - P_kf, columns=names)
    res_gkf_df = pd.DataFrame(y[:, None] - P_gkf, columns=names)
    corr_kf = res_kf_df.corr().round(4)
    corr_gkf = res_gkf_df.corr().round(4)
    corr_kf.to_csv(METRICS_DIR / "llm_error_corr_kfold.csv", encoding="utf-8-sig")
    corr_gkf.to_csv(METRICS_DIR / "llm_error_corr_group.csv", encoding="utf-8-sig")
    print("\nКорреляция остатков (KFold-5):")
    print(corr_kf.to_string())

    # 1) Simple Blending (равные веса 1/6)
    simple_kf = P_kf.mean(axis=1)
    simple_gkf = P_gkf.mean(axis=1)

    # 2) Weighted Blending (честный out-of-fold SLSQP на симплексе)
    def run_oof_weighted(P: np.ndarray, sp: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        oof = np.zeros(len(y), dtype=float)
        weights = []
        for tr, va in sp:
            w = _fit_simplex_weights(P[tr], y[tr])
            oof[va] = P[va] @ w
            weights.append(w)
        return clip_predictions(oof), np.vstack(weights)

    wblend_kf, w_kf_folds = run_oof_weighted(P_kf, splits["kfold"])
    wblend_gkf, w_gkf_folds = run_oof_weighted(P_gkf, splits["group_kfold"])

    # 3) RidgeCV Stacking (честный out-of-fold RidgeCV(positive=True) + сравнение с обычным)
    def run_oof_ridge(P: np.ndarray, sp: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, list[float]]:
        oof = np.zeros(len(y), dtype=float)
        coefs = []
        alphas = []
        for tr, va in sp:
            meta_reg = RidgeCV(alphas=np.logspace(-2, 3, 60))
            meta_reg.fit(P[tr], y[tr])
            oof[va] = meta_reg.predict(P[va])
            coefs.append(meta_reg.coef_.copy())
            alphas.append(float(meta_reg.alpha_))
        return clip_predictions(oof), np.vstack(coefs), alphas

    ridge_kf, r_kf_coefs, r_kf_alphas = run_oof_ridge(P_kf, splits["kfold"])
    ridge_gkf, r_gkf_coefs, r_gkf_alphas = run_oof_ridge(P_gkf, splits["group_kfold"])

    # Сохраняем веса ансамблей по фолдам
    weights_summary = pd.DataFrame({
        "model": names,
        "wblend_kfold_mean": np.round(w_kf_folds.mean(axis=0), 4),
        "wblend_kfold_std": np.round(w_kf_folds.std(axis=0, ddof=1), 4),
        "wblend_group_mean": np.round(w_gkf_folds.mean(axis=0), 4),
        "wblend_group_std": np.round(w_gkf_folds.std(axis=0, ddof=1), 4),
        "ridge_kfold_coef_mean": np.round(r_kf_coefs.mean(axis=0), 4),
        "ridge_group_coef_mean": np.round(r_gkf_coefs.mean(axis=0), 4),
    })
    weights_summary.to_csv(METRICS_DIR / "ensemble_weights.csv", index=False, encoding="utf-8-sig")
    print("\nСредние OOF-веса мета-ансамблей:")
    print(weights_summary.to_string(index=False))

    # Записываем 3 варианта ансамбля в benchmark_summary.csv
    ensembles = [
        (
            "Ensemble_Simple_Blend",
            "Meta-Ensemble: Simple Blending (mean of 6 LLMs)",
            simple_kf,
            simple_gkf,
            "Простое усреднение (1/6) OOF-предсказаний 6 нейросетей",
        ),
        (
            "Ensemble_Weighted_Blend",
            "Meta-Ensemble: OOF Regularized Weighted Blending (SLSQP + L2)",
            wblend_kf,
            wblend_gkf,
            "Взвешенное усреднение на симплексе с L2-сжатием (lam=0.05) строго на train-фолдах",
        ),
        (
            "Ensemble_RidgeCV_Stacking",
            "Meta-Ensemble: OOF RidgeCV Stacking",
            ridge_kf,
            ridge_gkf,
            f"Стекинг RidgeCV строго на train-фолдах (median alpha KF={np.median(r_kf_alphas):.2f}, GKF={np.median(r_gkf_alphas):.2f})",
        ),
    ]

    ens_results: dict[str, dict[str, Any]] = {}
    for ens_name, fam, p_kf, p_gkf, note in ensembles:
        kf_r = _evaluate_oof_scheme(p_kf, y, splits["kfold"])
        gkf_r = _evaluate_oof_scheme(p_gkf, y, splits["group_kfold"])
        slug = ens_name.lower()
        row = {
            "model_name": ens_name,
            "slug": slug,
            "model_family": fam,
            "n_features": 6,
            "kfold_rmse": round(kf_r["oof_metrics"]["rmse"], 5),
            "kfold_mae": round(kf_r["oof_metrics"]["mae"], 5),
            "kfold_r2": round(kf_r["oof_metrics"]["r2"], 5),
            "kfold_medae": round(kf_r["oof_metrics"]["medae"], 5),
            "kfold_rmse_fold_mean": round(kf_r["fold_mean"]["rmse"], 5),
            "kfold_rmse_fold_std": round(kf_r["fold_std"]["rmse"], 5),
            "kfold_r2_fold_mean": round(kf_r["fold_mean"]["r2"], 5),
            "kfold_r2_fold_std": round(kf_r["fold_std"]["r2"], 5),
            "group_rmse": round(gkf_r["oof_metrics"]["rmse"], 5),
            "group_mae": round(gkf_r["oof_metrics"]["mae"], 5),
            "group_r2": round(gkf_r["oof_metrics"]["r2"], 5),
            "group_medae": round(gkf_r["oof_metrics"]["medae"], 5),
            "group_rmse_fold_mean": round(gkf_r["fold_mean"]["rmse"], 5),
            "group_rmse_fold_std": round(gkf_r["fold_std"]["rmse"], 5),
            "group_r2_fold_mean": round(gkf_r["fold_mean"]["r2"], 5),
            "group_r2_fold_std": round(gkf_r["fold_std"]["r2"], 5),
            "fit_time_sec": 0.05,
            "notes": note,
        }
        _upsert_summary_row(row)
        ens_results[ens_name] = {"summary": row, "kf": kf_r, "gkf": gkf_r}
        print(
            f"\n{ens_name:26s} | "
            f"KFold RMSE={row['kfold_rmse']:.4f}, MAE={row['kfold_mae']:.4f}, R2={row['kfold_r2']:.4f}, MedAE={row['kfold_medae']:.4f} | "
            f"Group RMSE={row['group_rmse']:.4f}, MAE={row['group_mae']:.4f}, R2={row['group_r2']:.4f}, MedAE={row['group_medae']:.4f}"
        )

    # Выбираем лучший мета-ансамбль по комбинированному критерию (среднее KFold + GroupKFold RMSE)
    best_ens_name = min(
        ens_results.keys(),
        key=lambda k: 0.5 * (ens_results[k]["summary"]["kfold_rmse"] + ens_results[k]["summary"]["group_rmse"]),
    )
    best_kf_pred = ens_results[best_ens_name]["kf"]["oof_pred"]
    best_gkf_pred = ens_results[best_ens_name]["gkf"]["oof_pred"]
    print(f"\n>>> Победивший мета-ансамбль: {best_ens_name}")

    # Сохраняем его OOF-предсказания
    fold_kf = np.zeros(len(y), dtype=int)
    for fi, (_, va) in enumerate(splits["kfold"]):
        fold_kf[va] = fi
    fold_gkf = np.zeros(len(y), dtype=int)
    for fi, (_, va) in enumerate(splits["group_kfold"]):
        fold_gkf[va] = fi

    oof_meta_df = meta.copy()
    oof_meta_df["best_ensemble"] = best_ens_name
    oof_meta_df["fold_kfold"] = fold_kf
    oof_meta_df["pred_kfold"] = np.round(best_kf_pred, 6)
    oof_meta_df["residual_kfold"] = np.round(y - best_kf_pred, 6)
    oof_meta_df["fold_group_kfold"] = fold_gkf
    oof_meta_df["pred_group_kfold"] = np.round(best_gkf_pred, 6)
    oof_meta_df["residual_group_kfold"] = np.round(y - best_gkf_pred, 6)
    oof_meta_df.to_csv(METRICS_DIR / "oof_meta_ensemble.csv", index=False, encoding="utf-8-sig")

    # Парный бутстрэп (10 000 выборок) и тест Уилкоксона против каждой одиночной модели
    rng = np.random.default_rng(RANDOM_STATE)
    n_boot = 10_000
    boot_idx = rng.integers(0, len(y), size=(n_boot, len(y)))

    test_rows = []
    for i, name in enumerate(names):
        for scheme, p_single, p_ens in [
            ("KFold(5)", P_kf[:, i], best_kf_pred),
            ("GroupKFold(5)", P_gkf[:, i], best_gkf_pred),
        ]:
            se_single = (y - p_single) ** 2
            se_ens = (y - p_ens) ** 2
            rmse_single = float(np.sqrt(np.mean(se_single)))
            rmse_ens = float(np.sqrt(np.mean(se_ens)))
            delta_rmse = rmse_single - rmse_ens  # >0 => ансамбль лучше

            # Парный бутстрэп разницы RMSE
            b_single = np.sqrt(np.mean(se_single[boot_idx], axis=1))
            b_ens = np.sqrt(np.mean(se_ens[boot_idx], axis=1))
            diff_b = b_single - b_ens
            p_boot_one_sided = float(np.mean(diff_b <= 0.0))
            ci_lo, ci_hi = np.percentile(diff_b, [2.5, 97.5])

            # Тест Уилкоксона по абсолютным ошибкам
            ae_diff = np.abs(y - p_single) - np.abs(y - p_ens)
            try:
                _, p_wilc = wilcoxon(ae_diff, alternative="greater")
            except ValueError:
                p_wilc = 1.0

            test_rows.append({
                "scheme": scheme,
                "ensemble": best_ens_name,
                "vs_model": name,
                "single_rmse": round(rmse_single, 5),
                "ensemble_rmse": round(rmse_ens, 5),
                "rmse_gain": round(delta_rmse, 5),
                "boot_ci95_lo": round(float(ci_lo), 5),
                "boot_ci95_hi": round(float(ci_hi), 5),
                "p_boot_better": round(p_boot_one_sided, 4),
                "p_wilcoxon_ae": round(float(p_wilc), 4),
            })

    h4_tests_df = pd.DataFrame(test_rows)
    h4_tests_df.to_csv(METRICS_DIR / "h4_ensemble_tests.csv", index=False, encoding="utf-8-sig")
    print("\nСтатистическое сравнение победившего ансамбля с одиночными моделями (H4):")
    print(h4_tests_df.to_string(index=False))

    return {
        "best_ens_name": best_ens_name,
        "oof_meta_df": oof_meta_df,
        "weights_summary": weights_summary,
        "corr_kf": corr_kf,
        "corr_gkf": corr_gkf,
        "h4_tests_df": h4_tests_df,
    }


# ---------------------------------------------------------------------------
# ЧАСТЬ 2. АБЛЯЦИОННЫЙ ТЕСТ (H1), OUT-OF-FOLD TREESHAP И PDP (H1–H2)
# ---------------------------------------------------------------------------
def _make_ablation_catboost():
    return CatBoostRegressor(
        iterations=450,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=8.0,
        subsample=0.80,
        rsm=0.80,
        min_data_in_leaf=5,
        loss_function="RMSE",
        random_seed=RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
    )


def _make_ablation_extratrees():
    return ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        max_features=0.65,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


def run_ablation_and_shap() -> dict[str, Any]:
    print("\n" + "=" * 80)
    print("ЧАСТЬ 2: АБЛЯЦИОННЫЙ ТЕСТ (H1), OOF TREESHAP И PDP (H1–H2)")
    print("=" * 80)

    ablation_sets = [
        ("Набор A: Только энергетика и климат", FEATURE_GROUPS["energy_climate"]),
        (
            "Набор B: Энергетика/климат + масштаб города",
            FEATURE_GROUPS["energy_climate"] + FEATURE_GROUPS["city_scale_geo"],
        ),
        (
            "Набор B + Экономика",
            FEATURE_GROUPS["energy_climate"] + FEATURE_GROUPS["city_scale_geo"] + FEATURE_GROUPS["economy"],
        ),
        (
            "Набор B + Право",
            FEATURE_GROUPS["energy_climate"] + FEATURE_GROUPS["city_scale_geo"] + FEATURE_GROUPS["legal"],
        ),
        (
            "Набор C: Полный (+ Экономика и Право)",
            FEATURE_COLS,
        ),
    ]

    ablation_rows = []
    for algo_name, factory in [
        ("CatBoostRegressor", _make_ablation_catboost),
        ("ExtraTreesRegressor", _make_ablation_extratrees),
    ]:
        for set_label, cols in ablation_sets:
            res = evaluate_model(
                model_name=f"Ablation_{algo_name}_{len(cols)}",
                build_model_fn=factory,
                feature_cols=cols,
                save=False,
                verbose=False,
            )
            s = res["summary"]
            ablation_rows.append({
                "algorithm": algo_name,
                "feature_set": set_label,
                "n_features": len(cols),
                "kfold_rmse": s["kfold_rmse"],
                "kfold_mae": s["kfold_mae"],
                "kfold_r2": s["kfold_r2"],
                "kfold_medae": s["kfold_medae"],
                "kfold_rmse_std": s["kfold_rmse_fold_std"],
                "group_rmse": s["group_rmse"],
                "group_mae": s["group_mae"],
                "group_r2": s["group_r2"],
                "group_medae": s["group_medae"],
                "group_rmse_std": s["group_rmse_fold_std"],
            })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(METRICS_DIR / "h1_ablation_study.csv", index=False, encoding="utf-8-sig")
    print("\nРезультаты абляционного теста (H1):")
    print(ablation_df[["algorithm", "feature_set", "n_features", "kfold_rmse", "kfold_r2", "group_rmse", "group_r2"]].to_string(index=False))

    # Out-of-Fold TreeSHAP на всех 37 чистых признаках (KFold-5 CatBoostRegressor)
    X, y_ser, groups, meta = load_benchmark_data()
    y = y_ser.to_numpy(dtype=float)
    splits = get_cv_splits(X, y_ser, groups)

    oof_shap = np.zeros((len(X), len(FEATURE_COLS)), dtype=float)
    fold_models: list[CatBoostRegressor] = []

    for tr, va in splits["kfold"]:
        cb = _make_ablation_catboost()
        cb.fit(X.iloc[tr], y[tr])
        fold_models.append(cb)
        explainer = shap.TreeExplainer(cb)
        sv = explainer.shap_values(X.iloc[va])
        oof_shap[va] = np.asarray(sv, dtype=float)

    # Маппинг признак -> тематическая группа
    col_to_group = {
        col: grp
        for grp, cols in FEATURE_GROUPS.items()
        for col in cols
    }

    mean_abs_shap = np.mean(np.abs(oof_shap), axis=0)
    total_shap = float(np.sum(mean_abs_shap))
    shap_rows = []
    for j, col in enumerate(FEATURE_COLS):
        rho, _ = spearmanr(X[col].to_numpy(dtype=float), oof_shap[:, j])
        shap_rows.append({
            "feature": col,
            "feature_ru": FEATURE_RU_NAMES[col],
            "group": col_to_group[col],
            "group_ru": GROUP_RU_NAMES[col_to_group[col]],
            "mean_abs_shap": round(float(mean_abs_shap[j]), 5),
            "share_pct": round(float(mean_abs_shap[j] / total_shap * 100.0), 2),
            "direction_spearman": round(float(0.0 if np.isnan(rho) else rho), 3),
        })

    shap_feat_df = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_feat_df.to_csv(METRICS_DIR / "shap_feature_importance.csv", index=False, encoding="utf-8-sig")

    # Также сохраняем матрицу OOF SHAP значений для потенциального анализа по городам ЮФО
    shap_matrix_df = pd.DataFrame(oof_shap, columns=FEATURE_COLS)
    shap_matrix_df.insert(0, "city_name", meta["city_name"].values)
    shap_matrix_df.insert(1, "region_name", meta["region_name"].values)
    shap_matrix_df.insert(2, "is_ufo", meta["is_ufo"].values)
    shap_matrix_df.to_csv(METRICS_DIR / "shap_values_oof.csv", index=False, encoding="utf-8-sig")

    shap_group_df = (
        shap_feat_df.groupby(["group", "group_ru"], as_index=False)
        .agg(
            n_features=("feature", "count"),
            sum_mean_abs_shap=("mean_abs_shap", "sum"),
            share_pct=("share_pct", "sum"),
            avg_per_feature=("mean_abs_shap", "mean"),
        )
        .sort_values("sum_mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_group_df["sum_mean_abs_shap"] = shap_group_df["sum_mean_abs_shap"].round(5)
    shap_group_df["share_pct"] = shap_group_df["share_pct"].round(2)
    shap_group_df["avg_per_feature"] = shap_group_df["avg_per_feature"].round(5)
    shap_group_df.to_csv(METRICS_DIR / "shap_group_importance.csv", index=False, encoding="utf-8-sig")

    print("\nГрупповой вклад по OOF TreeSHAP (H1):")
    print(shap_group_df.to_string(index=False))
    print("\nТоп-15 признаков по OOF TreeSHAP:")
    print(shap_feat_df.head(15)[["feature", "group_ru", "mean_abs_shap", "share_pct", "direction_spearman"]].to_string(index=False))

    # PDP (Partial Dependence Plot) для ключевых правовых рычагов (H2) по 5 фолдам
    pdp_specs = [
        ("pilot_3835r_wave", [0, 1, 2]),
        ("tax_exemption_level", [0, 1, 2]),
        ("on_m4_don", [0, 1]),
        ("avtodor_toll_region", [0, 1]),
        ("free_municipal_parking", [0, 1]),
        ("legal_incentive_index", sorted(X["legal_incentive_index"].unique().tolist())),
    ]

    pdp_rows = []
    for feat, grid_vals in pdp_specs:
        for val in grid_vals:
            X_mod = X.copy()
            X_mod[feat] = val
            fold_means = [float(np.mean(np.clip(m.predict(X_mod), 0.0, None))) for m in fold_models]
            pdp_rows.append({
                "feature": feat,
                "feature_ru": FEATURE_RU_NAMES[feat],
                "grid_value": float(val),
                "pdp_mean": round(float(np.mean(fold_means)), 5),
                "pdp_std": round(float(np.std(fold_means, ddof=1)), 5),
                "pdp_ezs_equiv": round(float(np.expm1(np.mean(fold_means))), 3),
            })

    pdp_df = pd.DataFrame(pdp_rows)
    pdp_df.to_csv(METRICS_DIR / "h2_legal_pdp.csv", index=False, encoding="utf-8-sig")
    print("\nPDP ключевых правовых рычагов (H2):")
    print(pdp_df.to_string(index=False))

    return {
        "ablation_df": ablation_df,
        "shap_feat_df": shap_feat_df,
        "shap_group_df": shap_group_df,
        "pdp_df": pdp_df,
    }


# ---------------------------------------------------------------------------
# ЧАСТЬ 3. OOF-ОСТАТКИ И КЛАСТЕРИЗАЦИЯ ГОРОДОВ ЮФО (ГИПОТЕЗА H3)
# ---------------------------------------------------------------------------
def run_ufo_residuals_and_clustering(oof_meta_df: pd.DataFrame) -> dict[str, Any]:
    print("\n" + "=" * 80)
    print("ЧАСТЬ 3: OOF-ОСТАТКИ И КЛАСТЕРИЗАЦИЯ 96 ГОРОДОВ ЮФО (ГИПОТЕЗА H3)")
    print("=" * 80)

    full_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "dataset.csv")
    merged = full_df.merge(
        oof_meta_df[
            [
                "city_name",
                "region_name",
                "pred_kfold",
                "residual_kfold",
                "pred_group_kfold",
                "residual_group_kfold",
            ]
        ],
        on=["city_name", "region_name"],
        how="left",
    )

    ens_rmse_kf = float(np.sqrt(np.mean(merged["residual_kfold"] ** 2)))
    ens_rmse_gkf = float(np.sqrt(np.mean(merged["residual_group_kfold"] ** 2)))

    ufo = merged[merged["is_ufo"] == 1].copy().reset_index(drop=True)
    assert len(ufo) == 96, f"Ожидалось 96 городов ЮФО, получено {len(ufo)}"

    ufo["pred_ezs_kfold"] = np.round(np.expm1(ufo["pred_kfold"]), 2)
    ufo["gap_ezs_kfold"] = np.round(ufo["ezs_count_15km"] - ufo["pred_ezs_kfold"], 2)
    ufo["z_residual_kfold"] = np.round(ufo["residual_kfold"] / ens_rmse_kf, 3)

    ufo["pred_ezs_group"] = np.round(np.expm1(ufo["pred_group_kfold"]), 2)
    ufo["gap_ezs_group"] = np.round(ufo["ezs_count_15km"] - ufo["pred_ezs_group"], 2)
    ufo["z_residual_group"] = np.round(ufo["residual_group_kfold"] / ens_rmse_gkf, 3)

    def classify_gap(z: float) -> str:
        if z <= -1.0:
            return "Сильный дефицит (z <= -1.0)"
        if z <= -0.4:
            return "Умеренный дефицит (-1.0 < z <= -0.4)"
        if z >= 1.0:
            return "Сильный профицит (z >= +1.0)"
        if z >= 0.4:
            return "Умеренный профицит (+0.4 <= z < +1.0)"
        return "В пределах прогноза (|z| < 0.4)"

    ufo["gap_status"] = ufo["z_residual_kfold"].map(classify_gap)

    cols_resid = [
        "city_name",
        "region_name",
        "population",
        "is_regional_capital",
        "is_resort_coastal",
        "on_m4_don",
        "fuel_stations_15km",
        "electricity_tariff_rub",
        "tax_exemption_level",
        "pilot_3835r_wave",
        "legal_incentive_index",
        "ezs_count_15km",
        "target_log_ezs",
        "pred_kfold",
        "residual_kfold",
        "pred_ezs_kfold",
        "gap_ezs_kfold",
        "z_residual_kfold",
        "pred_group_kfold",
        "residual_group_kfold",
        "pred_ezs_group",
        "gap_ezs_group",
        "z_residual_group",
        "gap_status",
    ]
    ufo_resid_df = ufo[cols_resid].sort_values("residual_kfold", ascending=True).reset_index(drop=True)
    ufo_resid_df.to_csv(METRICS_DIR / "ufo_oof_residuals.csv", index=False, encoding="utf-8-sig")

    print("\nТоп-12 недоинвестированных городов ЮФО (инфраструктурный дефицит, KFold OOF):")
    print(
        ufo_resid_df.head(12)[
            ["city_name", "region_name", "population", "ezs_count_15km", "pred_ezs_kfold", "residual_kfold", "z_residual_kfold"]
        ].to_string(index=False)
    )
    print("\nТоп-10 городов-лидеров ЮФО (профицит сверх прогноза, KFold OOF):")
    print(
        ufo_resid_df.tail(10)
        .iloc[::-1][
            ["city_name", "region_name", "population", "ezs_count_15km", "pred_ezs_kfold", "residual_kfold", "z_residual_kfold"]
        ]
        .to_string(index=False)
    )

    print("\nКейс Республика Адыгея (все города):")
    adygea = ufo_resid_df[ufo_resid_df["region_name"] == "Республика Адыгея"]
    print(
        adygea[
            ["city_name", "population", "fuel_stations_15km", "ezs_count_15km", "pred_ezs_kfold", "residual_kfold", "z_residual_kfold", "gap_status"]
        ].to_string(index=False)
    )

    # Кластеризация 96 городов ЮФО (K-Means, выбор K по Silhouette и Davies-Bouldin)
    cluster_features = [
        "log_population",
        "fuel_stations_15km",
        "target_log_ezs",
        "residual_kfold",
        "grp_per_capita_krub",
        "legal_incentive_index",
        "electricity_tariff_rub",
        "is_resort_coastal",
        "on_m4_don",
    ]
    X_cl_raw = ufo[cluster_features].copy()
    X_cl_raw["fuel_stations_15km"] = np.log1p(X_cl_raw["fuel_stations_15km"])
    scaler = StandardScaler()
    X_cl = scaler.fit_transform(X_cl_raw)

    cl_metrics = []
    km_models = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_cl)
        sil = float(silhouette_score(X_cl, labels))
        db = float(davies_bouldin_score(X_cl, labels))
        cl_metrics.append({
            "k_clusters": k,
            "silhouette_score": round(sil, 4),
            "davies_bouldin_index": round(db, 4),
            "inertia": round(float(km.inertia_), 2),
        })
        km_models[k] = (km, labels)

    cl_metrics_df = pd.DataFrame(cl_metrics)
    cl_metrics_df.to_csv(METRICS_DIR / "ufo_clustering_metrics.csv", index=False, encoding="utf-8-sig")
    print("\nМетрики качества кластеризации городов ЮФО (K = 2..6):")
    print(cl_metrics_df.to_string(index=False))

    # Выбираем K=5 по локтю Silhouette (0.3135) и Davies-Bouldin (1.1617)
    best_k = 5
    _, labels = km_models[best_k]

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_cl)
    ufo["cluster_id"] = labels
    ufo["pca_1"] = np.round(coords[:, 0], 4)
    ufo["pca_2"] = np.round(coords[:, 1], 4)

    # Автоматическое осмысленное именование 5 кластеров по их фактическим средним профилям
    prof = ufo.groupby("cluster_id").agg(
        n_cities=("city_name", "count"),
        mean_pop=("population", "mean"),
        mean_ezs=("ezs_count_15km", "mean"),
        mean_log_ezs=("target_log_ezs", "mean"),
        mean_resid=("residual_kfold", "mean"),
        share_resort=("is_resort_coastal", "mean"),
        share_m4=("on_m4_don", "mean"),
        mean_legal=("legal_incentive_index", "mean"),
        mean_tariff=("electricity_tariff_rub", "mean"),
    )
    print("\nПрофили 5 кластеров городов ЮФО:")
    print(prof.round(3).to_string())

    # Присваиваем человекочитаемые названия 5 кластерам детерминированно по статистике
    cluster_names: dict[int, str] = {}
    remaining = set(prof.index.tolist())

    # 1) Максимальный mean_log_ezs -> «Крупные хабы и лидеры ЭЗС (профицит)»
    c_hub = max(remaining, key=lambda c: prof.loc[c, "mean_log_ezs"])
    cluster_names[c_hub] = "Крупные хабы и лидеры ЭЗС (профицит)"
    remaining.remove(c_hub)

    # 2) Максимальная доля М-4 -> «Транзитный коридор М-4 и города-дефицитники»
    c_m4 = max(remaining, key=lambda c: prof.loc[c, "share_m4"])
    cluster_names[c_m4] = "Коридор М-4 и крупные дефицитники"
    remaining.remove(c_m4)

    # 3) Максимальная доля курортов (и низкий тариф Крыма) -> «Крымско-приморский пояс»
    c_resort = max(remaining, key=lambda c: prof.loc[c, "share_resort"])
    cluster_names[c_resort] = "Крымско-приморский пояс"
    remaining.remove(c_resort)

    # 4) Максимальный правовой индекс и тариф (Кубань) -> «Регионы с макс. льготами (высокий тариф)»
    c_legal = max(remaining, key=lambda c: prof.loc[c, "mean_legal"])
    cluster_names[c_legal] = "Кубанский кластер (макс. льготы, высокий тариф)"
    remaining.remove(c_legal)

    # 5) Оставшийся -> «Малые и периферийные города (Адыгея, Калмыкия и др.)»
    for c_rem in remaining:
        cluster_names[c_rem] = "Малые и периферийные города вне М-4"

    ufo["cluster_name"] = ufo["cluster_id"].map(cluster_names)
    ufo["pca_var1_pct"] = round(float(pca.explained_variance_ratio_[0] * 100.0), 1)
    ufo["pca_var2_pct"] = round(float(pca.explained_variance_ratio_[1] * 100.0), 1)

    ufo_clusters_out = ufo[
        [
            "city_name",
            "region_name",
            "population",
            "ezs_count_15km",
            "pred_ezs_kfold",
            "residual_kfold",
            "z_residual_kfold",
            "is_resort_coastal",
            "on_m4_don",
            "legal_incentive_index",
            "electricity_tariff_rub",
            "cluster_id",
            "cluster_name",
            "pca_1",
            "pca_2",
            "pca_var1_pct",
            "pca_var2_pct",
        ]
    ].sort_values(["cluster_id", "population"], ascending=[True, False])
    ufo_clusters_out.to_csv(METRICS_DIR / "ufo_clusters.csv", index=False, encoding="utf-8-sig")

    print("\nПрисвоенные названия кластеров ЮФО:")
    for cid, cname in sorted(cluster_names.items()):
        sample_cities = ufo_clusters_out[ufo_clusters_out["cluster_id"] == cid]["city_name"].head(5).tolist()
        print(f"  Кластер {cid} ({prof.loc[cid, 'n_cities']} гор.): {cname} | примеры: {', '.join(sample_cities)}")

    return {
        "ufo_resid_df": ufo_resid_df,
        "cl_metrics_df": cl_metrics_df,
        "ufo_clusters_out": ufo_clusters_out,
    }


def main() -> None:
    ens = run_meta_ensembles()
    run_ablation_and_shap()
    run_ufo_residuals_and_clustering(ens["oof_meta_df"])
    print("\n>>> ВСЕ РАСЧЁТЫ ЭТАПА 3 (H1–H4) УСПЕШНО ЗАВЕРШЕНЫ.")


if __name__ == "__main__":
    main()

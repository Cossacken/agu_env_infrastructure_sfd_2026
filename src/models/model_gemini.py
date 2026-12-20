"""
Модель участника №1 — Gemini (Этап 3, бенчмарк 5 нейросетей).

Архитектура:
1. EVDomainFeatureBuilder — детерминированный внутрифолдовый Feature Engineering
   без утечки данных: логарифмирование тяжелохвостых масштабов (АЗС, расстояния до
   Москвы и М-4, ВРП на душу, плотность региона), удельная интенсивность дорожной
   сети (АЗС на 10 тыс. жит.), континентальность климата и синергия экономики/права.
2. GeminiHurdleCatBoostRegressor — гибрид двух регуляризованных CatBoost-моделей
   с симметричными (oblivious) деревьями малой глубины (depth=4, сильная L2):
   - прямая регрессия CatBoostRegressor на всей выборке (низкая дисперсия на хвосте);
   - двухэтапная hurdle-ветка P(y > 0 | x) * E[y | y > 0, x] (учёт 54,4% нулей
     в target_log_ezs и снижение ложных положительных срабатываний на малых городах).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42

MODEL_META = {
    "model_name": "Gemini",
    "model_family": "Hurdle-Hybrid CatBoost + Domain FE",
    "notes": "Участник №1: симметричные деревья CatBoost (depth=4, L2) + двухэтапная hurdle-ветка для 54,4% нулей + лог/удельные доменные признаки",
}


class EVDomainFeatureBuilder(BaseEstimator, TransformerMixin):
    """Создаёт доменные и логарифмические признаки строго без утечки таргета."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["log_fuel_stations_15km"] = np.log1p(np.maximum(df["fuel_stations_15km"], 0.0))
        df["log_dist_to_moscow_km"] = np.log1p(np.maximum(df["dist_to_moscow_km"], 0.0))
        df["log_dist_to_m4_don_km"] = np.log1p(np.maximum(df["dist_to_m4_don_km"], 0.0))
        df["log_grp_per_capita"] = np.log1p(np.maximum(df["grp_per_capita_krub"], 0.0))
        df["log_region_density"] = np.log1p(np.maximum(df["region_density_km2"], 0.0))
        df["log_avg_income"] = np.log1p(np.maximum(df["avg_income_rub"], 0.0))

        # Удельная насыщенность дорожной/топливной сетью (АЗС на 10 тыс. жителей)
        pop_10k = np.maximum(df["population"] / 10_000.0, 0.1)
        df["fuel_per_10k_pop"] = np.log1p(np.maximum(df["fuel_stations_15km"] / pop_10k, 0.0))

        # Континентальность климата и комбинированные городские/правовые факторы
        df["temp_range_c"] = df["temp_jul_mean_c"] - df["temp_jan_mean_c"]
        df["capital_or_resort"] = np.maximum(df["is_regional_capital"], df["is_resort_coastal"])
        df["econ_legal_synergy"] = df["log_grp_per_capita"] * df["legal_incentive_index"]
        df["fuel_x_pilot"] = df["log_fuel_stations_15km"] * (1.0 + 0.5 * df["pilot_3835r_wave"])
        df["moscow_agglom_flag"] = (df["dist_to_moscow_km"] <= 40.0).astype(float)
        return df


class GeminiHurdleCatBoostRegressor(BaseEstimator, RegressorMixin):
    """Гибрид прямой CatBoost-регрессии и двухэтапной hurdle-модели для zero-inflated таргета."""

    def __init__(
        self,
        hurdle_weight: float = 0.40,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hurdle_weight = hurdle_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y, dtype=float).ravel()
        y_pos_mask = y_arr > 0.0

        # 1. Прямая регуляризованная регрессия на всей выборке
        self.direct_reg_ = CatBoostRegressor(
            iterations=450,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=8.0,
            subsample=0.80,
            rsm=0.80,
            min_data_in_leaf=5,
            loss_function="RMSE",
            random_seed=self.random_state,
            verbose=0,
            allow_writing_files=False,
        )
        self.direct_reg_.fit(X, y_arr)

        # 2. Hurdle Stage 1: вероятность наличия хотя бы 1 ЭЗС P(y > 0 | x)
        self.clf_ = CatBoostClassifier(
            iterations=350,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=8.0,
            subsample=0.80,
            rsm=0.80,
            min_data_in_leaf=5,
            loss_function="Logloss",
            random_seed=self.random_state + 1,
            verbose=0,
            allow_writing_files=False,
        )
        self.clf_.fit(X, y_pos_mask.astype(int))

        # 3. Hurdle Stage 2: условная регрессия E[y | y > 0, x] на ненулевых городах
        self.pos_reg_ = CatBoostRegressor(
            iterations=350,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=10.0,
            subsample=0.80,
            rsm=0.80,
            min_data_in_leaf=4,
            loss_function="RMSE",
            random_seed=self.random_state + 2,
            verbose=0,
            allow_writing_files=False,
        )
        self.pos_reg_.fit(X.iloc[y_pos_mask], y_arr[y_pos_mask])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred_direct = np.clip(self.direct_reg_.predict(X), 0.0, None)
        prob_pos = self.clf_.predict_proba(X)[:, 1]
        pred_pos = np.clip(self.pos_reg_.predict(X), 0.0, None)
        pred_hurdle = prob_pos * pred_pos
        pred = (1.0 - self.hurdle_weight) * pred_direct + self.hurdle_weight * pred_hurdle
        return np.clip(np.asarray(pred, dtype=float).ravel(), 0.0, None)


def build_model() -> Pipeline:
    """Возвращает свежий необученный пайплайн участника Gemini."""
    return Pipeline(
        steps=[
            ("fe", EVDomainFeatureBuilder()),
            ("model", GeminiHurdleCatBoostRegressor(hurdle_weight=0.40, random_state=RANDOM_STATE)),
        ]
    )

"""
Модель участника №4 — Kimi (Этап 3, бенчмарк 5 нейросетей).

Код модели и инженерии признаков сохранён в точности по ответу Kimi;
стандартизировано только поле MODEL_META["model_name"] = "Kimi" для единого
именования файлов outputs/metrics/oof_kimi.csv.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LogisticRegression, Ridge, HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from catboost import CatBoostRegressor

RANDOM_STATE = 42
MAX_Y = 5.7  # чуть выше max(y)=5.609; стенд всё равно делает clip(y, 0, None)

# Мультиколлинеарные / чисто-координатные колонки, дропаем до обучения всех сабмоделей.
# lat/lon удаляются намеренно: они главный канал запоминания региона и ломают GroupKFold.
DROP_COLS = [
    "population",                  # ~ log_population
    "elec_over_limit_premium_rub", # линейно связан с elec_over_limit_rub
    "temp_jul_mean_c",             # ~ temp_annual_mean_c
    "temp_annual_mean_c",          # почти линейная комбинация январских признаков
    "cost_100km_ice_rub",          # связан с ev_cost_advantage_ratio и savings
    "savings_15k_km_year_rub",     # производная от cost_ice/cost_ev
    "lat", "lon",
]


class EVEnsembleRegressor(BaseEstimator, RegressorMixin):
    """
    Hurdle-модель (LogisticRegression * Ridge на y>0) + бленд
    LightGBM / CatBoost / HuberRegressor. Весь FE внутри объекта.
    """

    def _transform(self, X):
        """Единый препроцессинг для fit и predict: FE + дроп колонок -> float64 ndarray."""
        X = X.copy()
        X["log_dist_to_moscow_km"] = np.log1p(X["dist_to_moscow_km"])
        X["log_dist_to_m4_don_km"] = np.log1p(X["dist_to_m4_don_km"])
        X = X.drop(columns=["dist_to_moscow_km", "dist_to_m4_don_km"])
        X = X.drop(columns=DROP_COLS)
        return X.to_numpy(dtype=np.float64)

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64).ravel()
        Xf = self._transform(X)
        pos = y > 0

        # --- Hurdle: шаг 1 — вероятность наличия ЭЗС ---
        self.clf_ = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, random_state=RANDOM_STATE, max_iter=2000)),
        ])
        self.clf_.fit(Xf, pos.astype(int))

        # --- Hurdle: шаг 2 — уровень насыщенности только среди y>0 ---
        self.ridge_pos_ = Pipeline([
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=5.0)),
        ])
        self.ridge_pos_.fit(Xf[pos], y[pos])

        # --- Robust-линейная модель на всей выборке (стабильна в GroupKFold) ---
        self.huber_all_ = Pipeline([
            ("sc", StandardScaler()),
            ("reg", HuberRegressor(epsilon=1.35, alpha=0.01, max_iter=3000)),
        ])
        self.huber_all_.fit(Xf, y)

        # --- Регуляризованные бустинги ---
        self.lgbm_ = lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.03,
            num_leaves=15, max_depth=4, min_child_samples=12,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.5, reg_lambda=5.0,
            random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
        )
        self.lgbm_.fit(Xf, y)

        self.cat_ = CatBoostRegressor(
            iterations=400, learning_rate=0.045, depth=5, l2_leaf_reg=10,
            random_strength=1.0, bagging_temperature=1.0,
            random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False,
        )
        self.cat_.fit(Xf, y)
        return self

    def predict(self, X):
        Xf = self._transform(X)

        p_pos = self.clf_.predict_proba(Xf)[:, 1]
        m_pos = np.clip(self.ridge_pos_.predict(Xf), 0.0, None)
        hurdle = p_pos * m_pos  # E[y] = P(y>0) * E[y|y>0]

        p_lgb = self.lgbm_.predict(Xf)
        p_cat = self.cat_.predict(Xf)
        p_hub = self.huber_all_.predict(Xf)
        raw = 0.4 * p_lgb + 0.35 * p_cat + 0.25 * p_hub

        pred = 0.5 * hurdle + 0.5 * raw
        pred = np.nan_to_num(pred, nan=0.0, posinf=MAX_Y, neginf=0.0)
        return np.clip(pred, 0.0, MAX_Y)


def build_model():
    return EVEnsembleRegressor()


MODEL_META = {
    "model_name": "Kimi",
    "model_family": "EVHurdleBlend (LogReg*Ridge + LGBM + CatBoost + Huber)",
    "notes": (
        "Участник №4 (EVHurdleBlend): 50% Hurdle (LogisticRegression * Ridge на y>0) + "
        "50% (0.4*LGBM + 0.35*CatBoost + 0.25*Huber). FE: log1p расстояний, "
        "удаление lat/lon и 6 мультиколлинеарных колонок для устойчивости к GroupKFold."
    ),
}

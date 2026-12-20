"""
Модель участника №5 — Claude (Этап 3, бенчмарк нейросетей).

Код модели и инженерии признаков сохранён в точности по ответу Claude;
стандартизировано только поле MODEL_META["model_name"] = "Claude" для единого
именования файлов outputs/metrics/oof_claude.csv.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor

RANDOM_STATE = 42

MODEL_META = {
    "model_name": "Claude",
    "model_family": "HurdleBlend (CatBoost + ExtraTrees + Hurdle(ET/Logit x ET/RidgeCV) + RidgeCV)",
    "notes": (
        "Участник №5 (HurdleBlend_CB_ET_Ridge): компактный FE (логи, fuel_per_capita, "
        "без сырых lat/lon), винзоризация 1-99% для линейных моделей, hurdle с нижней границей "
        "ln(2) для y>0, бленд 0.30*CB + 0.20*ET + 0.30*Hurdle + 0.20*RidgeCV."
    ),
}

# Признаки, которые удаляются (дубли / риск переобучения на регион и координаты)
DROP_COLS = [
    "population", "lat", "lon",
    "temp_jan_min_c", "temp_jul_mean_c",
    "elec_over_limit_rub", "elec_over_limit_premium_rub",
    "cost_100km_ev_rub", "cost_100km_ice_rub", "savings_15k_km_year_rub",
]


def _col(X, name, default=0.0):
    if name in X.columns:
        return X[name].astype(float)
    return pd.Series(default, index=X.index, dtype=float)


def make_features(X):
    X = pd.DataFrame(X).copy()
    F = X.copy()

    log_pop = _col(X, "log_population")
    fuel = _col(X, "fuel_stations_15km").clip(lower=0)

    F["log_fuel"] = np.log1p(fuel)
    F["fuel_per_capita"] = F["log_fuel"] - log_pop
    F["log_dist_moscow"] = np.log1p(_col(X, "dist_to_moscow_km").clip(lower=0))
    F["log_dist_m4"] = np.log1p(_col(X, "dist_to_m4_don_km").clip(lower=0))
    F["log_density"] = np.log1p(_col(X, "region_density_km2").clip(lower=0))
    F["log_grp"] = np.log1p(_col(X, "grp_per_capita_krub").clip(lower=0))
    F["log_income"] = np.log(_col(X, "avg_income_rub").clip(lower=1))
    F["pop_x_income"] = log_pop * F["log_income"]
    F["pop_x_capital"] = log_pop * _col(X, "is_regional_capital")
    F["fuel_x_income"] = F["log_fuel"] * F["log_income"]

    F = F.drop(columns=[c for c in DROP_COLS if c in F.columns])
    F = F.replace([np.inf, -np.inf], np.nan)
    return F


class HurdleBlendRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, w_cb=0.30, w_et=0.20, w_hurdle=0.30, w_ridge=0.20,
                 random_state=RANDOM_STATE):
        self.w_cb = w_cb
        self.w_et = w_et
        self.w_hurdle = w_hurdle
        self.w_ridge = w_ridge
        self.random_state = random_state

    # ---------- вспомогательные ----------
    def _prep_tree(self, X):
        F = make_features(X).reindex(columns=self.cols_)
        return F.fillna(self.medians_).to_numpy(dtype=float)

    def _prep_lin(self, X):
        F = make_features(X).reindex(columns=self.cols_)
        F = F.fillna(self.medians_)
        A = F.to_numpy(dtype=float)
        return np.clip(A, self.lo_, self.hi_)

    # ---------- fit ----------
    def fit(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        rs = self.random_state

        F = make_features(X)
        self.cols_ = list(F.columns)
        self.medians_ = F.median().fillna(0.0)
        A = F.fillna(self.medians_).to_numpy(dtype=float)
        self.lo_ = np.percentile(A, 1, axis=0)
        self.hi_ = np.percentile(A, 99, axis=0)
        A_lin = np.clip(A, self.lo_, self.hi_)

        pos = y > 0
        self.pos_mean_ = float(y[pos].mean()) if pos.any() else 0.0
        self.has_hurdle_ = bool(pos.sum() >= 15 and (~pos).sum() >= 15)

        # 1) CatBoost (прямая регрессия)
        self.cb_ = CatBoostRegressor(
            iterations=400, depth=4, learning_rate=0.03, l2_leaf_reg=10,
            loss_function="RMSE", random_seed=rs, verbose=0,
            allow_writing_files=False, thread_count=1,
        ).fit(A, y)

        # 2) ExtraTrees (прямая регрессия)
        self.et_ = ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.5,
            random_state=rs, n_jobs=1,
        ).fit(A, y)

        # 3) Ridge (прямая регрессия)
        self.ridge_ = make_pipeline(
            StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))
        ).fit(A_lin, y)

        # 4) Hurdle: P(y>0) * E[y | y>0]
        if self.has_hurdle_:
            z = pos.astype(int)
            self.clf_et_ = ExtraTreesClassifier(
                n_estimators=300, min_samples_leaf=3, max_features=0.5,
                random_state=rs, n_jobs=1,
            ).fit(A, z)
            self.clf_lr_ = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.3, max_iter=2000, random_state=rs),
            ).fit(A_lin, z)
            self.pos_et_ = ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=3, max_features=0.5,
                random_state=rs, n_jobs=1,
            ).fit(A[pos], y[pos])
            self.pos_ridge_ = make_pipeline(
                StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))
            ).fit(A_lin[pos], y[pos])
        return self

    # ---------- predict ----------
    def predict(self, X):
        A = self._prep_tree(X)
        A_lin = self._prep_lin(X)

        p_cb = self.cb_.predict(A)
        p_et = self.et_.predict(A)
        p_rg = self.ridge_.predict(A_lin)

        if self.has_hurdle_:
            prob = 0.5 * self.clf_et_.predict_proba(A)[:, 1] \
                 + 0.5 * self.clf_lr_.predict_proba(A_lin)[:, 1]
            mu = 0.5 * self.pos_et_.predict(A) + 0.5 * self.pos_ridge_.predict(A_lin)
            mu = np.clip(mu, np.log(2.0), None)  # y>0 => y >= ln(2)
            p_h = prob * mu
        else:
            p_h = 0.5 * (p_cb + p_et)

        w = np.array([self.w_cb, self.w_et, self.w_hurdle, self.w_ridge], dtype=float)
        w = w / w.sum()
        pred = w[0] * p_cb + w[1] * p_et + w[2] * p_h + w[3] * p_rg
        pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(pred, 0.0, None).astype(float)


def build_model():
    return HurdleBlendRegressor()

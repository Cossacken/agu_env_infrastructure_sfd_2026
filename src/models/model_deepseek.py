"""
Модель участника №2 — DeepSeek (Этап 3, бенчмарк 5 нейросетей).

Код модели и инженерии признаков сохранён в точности по ответу DeepSeek;
стандартизировано только поле MODEL_META["model_name"] = "DeepSeek" для единого
именования файлов outputs/metrics/oof_deepseek.csv.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge

import lightgbm as lgb

RANDOM_STATE = 42


def _engineer_features(X: pd.DataFrame) -> np.ndarray:
    """Детерминированный feature engineering без использования y."""
    df = X
    out = pd.DataFrame(index=df.index)

    # Логарифмы скошенных признаков
    out["log_population"] = df["log_population"].astype(float)
    out["log_fuel_stations"] = np.log1p(
        np.clip(df["fuel_stations_15km"].astype(float), 0.0, None)
    )
    out["log_dist_moscow"] = np.log1p(
        np.clip(df["dist_to_moscow_km"].astype(float), 0.0, None)
    )
    out["log_dist_m4"] = np.log1p(
        np.clip(df["dist_to_m4_don_km"].astype(float), 0.0, None)
    )
    out["log_grp"] = np.log1p(
        np.clip(df["grp_per_capita_krub"].astype(float), 0.0, None)
    )
    out["log_income"] = np.log1p(
        np.clip(df["avg_income_rub"].astype(float), 0.0, None)
    )
    out["log_density"] = np.log1p(
        np.clip(df["region_density_km2"].astype(float), 0.0, None)
    )

    # Отобранные сырые признаки
    raw_cols = [
        "is_regional_capital",
        "is_resort_coastal",
        "on_m4_don",
        "avtodor_toll_region",
        "free_municipal_parking",
        "region_free_parking_capital",
        "tax_exemption_level",
        "tax_hp_limit",
        "pilot_3835r_wave",
        "legal_incentive_index",
        "cars_per_1000",
        "gasoline_ai95_rub",
        "electricity_tariff_rub",
        "elec_over_limit_rub",
        "elec_over_limit_premium_rub",
        "temp_jan_mean_c",
        "temp_jan_min_c",
        "temp_jul_mean_c",
        "temp_annual_mean_c",
        "cold_months_below_0c",
        "solar_irradiance_kwh_m2_day",
        "region_urban_share_pct",
        "grp_growth_2022_2024_pct",
        "ev_cost_advantage_ratio",
        "cost_100km_ev_rub",
        "cost_100km_ice_rub",
        "savings_15k_km_year_rub",
    ]
    for c in raw_cols:
        out[c] = df[c].astype(float)

    # Компактные взаимодействия
    cap = df["is_regional_capital"].astype(float)
    out["fuel_x_capital"] = out["log_fuel_stations"] * cap
    out["pop_x_capital"] = out["log_population"] * cap
    out["legal_x_capital"] = df["legal_incentive_index"].astype(float) * cap
    out["fuel_per_logpop"] = out["log_fuel_stations"] / (
        df["log_population"].astype(float) + 1e-6
    )
    out["fuel_x_pop"] = out["log_fuel_stations"] * df["log_population"].astype(float)
    out["income_x_ev_adv"] = (
        out["log_income"] * df["ev_cost_advantage_ratio"].astype(float)
    )
    out["moscow_inv"] = 1.0 / (1.0 + out["log_dist_moscow"])
    out["m4_inv"] = 1.0 / (1.0 + out["log_dist_m4"])
    out["cold_x_tariff"] = (
        df["cold_months_below_0c"].astype(float)
        * df["electricity_tariff_rub"].astype(float)
    )

    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.to_numpy(dtype=np.float64)


class HurdleEnsemble(BaseEstimator, RegressorMixin):
    """
    Двухэтапная hurdle-модель:
      1) P(y > 0) — блендинг LogisticRegression + LightGBMClassifier;
      2) E[y | y > 0] — блендинг Ridge + LightGBMRegressor.
    Итог: p_pos * y_pos, с клиппингом снизу в 0.
    """

    def __init__(
        self,
        random_state: int = RANDOM_STATE,
        clf_weight_log: float = 0.65,
        reg_weight_ridge: float = 0.65,
    ):
        self.random_state = random_state
        self.clf_weight_log = clf_weight_log
        self.reg_weight_ridge = reg_weight_ridge

    def fit(self, X, y):
        Xf = _engineer_features(X)
        y = np.asarray(y, dtype=float).ravel()
        pos = y > 0.0

        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(Xf)

        # Классификатор: y > 0
        self.clf_log_ = LogisticRegression(
            C=0.5,
            max_iter=2000,
            solver="lbfgs",
            random_state=self.random_state,
        )
        self.clf_log_.fit(Xs, pos.astype(int))

        self.clf_lgb_ = lgb.LGBMClassifier(
            n_estimators=180,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=4,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=2.0,
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
            force_col_wise=True,
        )
        self.clf_lgb_.fit(Xf, pos.astype(int))

        # Регрессор только на положительных y
        if int(pos.sum()) >= 10:
            self.fallback_ = False

            self.reg_ridge_ = Ridge(alpha=5.0)
            self.reg_ridge_.fit(Xs[pos], y[pos])

            self.reg_lgb_ = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=7,
                max_depth=4,
                min_child_samples=15,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=2.0,
                random_state=self.random_state,
                n_jobs=1,
                verbose=-1,
                force_col_wise=True,
            )
            self.reg_lgb_.fit(Xf[pos], y[pos])
        else:
            self.fallback_ = True
            self.pos_mean_ = float(np.mean(y[pos])) if pos.any() else 0.0

        return self

    def predict(self, X):
        Xf = _engineer_features(X)
        Xs = self.scaler_.transform(Xf)

        p_log = self.clf_log_.predict_proba(Xs)[:, 1]
        p_lgb = self.clf_lgb_.predict_proba(Xf)[:, 1]
        p_pos = (
            self.clf_weight_log * p_log
            + (1.0 - self.clf_weight_log) * p_lgb
        )

        if self.fallback_:
            y_pos = np.full(len(Xf), self.pos_mean_, dtype=float)
        else:
            r_ridge = self.reg_ridge_.predict(Xs)
            r_lgb = self.reg_lgb_.predict(Xf)
            y_pos = (
                self.reg_weight_ridge * r_ridge
                + (1.0 - self.reg_weight_ridge) * r_lgb
            )

        y_pos = np.clip(y_pos, 0.0, None)
        pred = np.clip(p_pos * y_pos, 0.0, None)
        pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        return pred.astype(float).ravel()


def build_model():
    return HurdleEnsemble(
        random_state=RANDOM_STATE,
        clf_weight_log=0.65,
        reg_weight_ridge=0.65,
    )


MODEL_META = {
    "model_name": "DeepSeek",
    "model_family": "HurdleEnsemble (LogReg/Ridge + LightGBM)",
    "notes": (
        "Участник №2 (HurdleEnsemble_LogRegRidge_LGBM): двухэтапная hurdle-модель "
        "P(y>0) * E[y|y>0] с блендингом линейных (LogReg/Ridge) и LightGBM, "
        "без сырых lat/lon для устойчивости к GroupKFold."
    ),
}

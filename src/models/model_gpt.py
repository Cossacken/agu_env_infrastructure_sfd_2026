"""
Модель участника №6 — GPT (Этап 3, бенчмарк нейросетей).

Код модели и инженерии признаков сохранён по ответу GPT;
стандартизировано поле MODEL_META["model_name"] = "GPT" для единого
именования файлов outputs/metrics/oof_gpt.csv.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from catboost import CatBoostClassifier, CatBoostRegressor


RANDOM_STATE = 42


class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        eps = 1e-6

        # Population
        pop = np.maximum(
            X["population"].to_numpy(dtype=float), 1.0
        )

        X["fe_log_population"] = np.log1p(pop)

        # Road infrastructure
        fuel = np.maximum(
            X["fuel_stations_15km"].to_numpy(dtype=float), 0.0
        )

        X["fe_fuel_per_100k"] = (
            fuel / (pop / 100000.0 + eps)
        )

        X["fe_log_fuel"] = np.log1p(fuel)

        X["fe_population_fuel"] = (
            np.log1p(pop) * np.log1p(fuel)
        )

        # Economic affordability
        ev_cost = np.maximum(
            X["cost_100km_ev_rub"].to_numpy(dtype=float), eps
        )

        ice_cost = np.maximum(
            X["cost_100km_ice_rub"].to_numpy(dtype=float), eps
        )

        X["fe_ev_ice_ratio"] = ice_cost / ev_cost

        X["fe_ev_savings_income"] = (
            X["savings_15k_km_year_rub"].to_numpy(dtype=float)
            / (
                X["avg_income_rub"].to_numpy(dtype=float)
                * 12.0 + eps
            )
        )

        X["fe_income_population"] = (
            np.log1p(
                np.maximum(
                    X["avg_income_rub"].to_numpy(dtype=float), 0
                )
            )
            * np.log1p(pop)
        )

        # Electricity tariff
        tariff = np.maximum(
            X["electricity_tariff_rub"].to_numpy(dtype=float),
            eps
        )

        X["fe_tariff_log"] = np.log1p(tariff)

        X["fe_tariff_ev_cost"] = (
            tariff / ev_cost
        )

        # Climate
        X["fe_temperature_range"] = (
            X["temp_jul_mean_c"].to_numpy(dtype=float)
            - X["temp_jan_mean_c"].to_numpy(dtype=float)
        )

        X["fe_cold_temperature"] = (
            -X["temp_jan_mean_c"].to_numpy(dtype=float)
        )

        X["fe_climate_solar"] = (
            X["solar_irradiance_kwh_m2_day"].to_numpy(dtype=float)
            * X["temp_annual_mean_c"].to_numpy(dtype=float)
        )

        # Regional economy
        X["fe_gdp_income"] = (
            X["grp_per_capita_krub"].to_numpy(dtype=float)
            / (
                X["avg_income_rub"].to_numpy(dtype=float)
                / 1000.0 + eps
            )
        )

        # Legal incentives
        X["fe_legal_parking"] = (
            X["legal_incentive_index"].to_numpy(dtype=float)
            * (
                X["free_municipal_parking"].to_numpy(dtype=float)
                + X["region_free_parking_capital"].to_numpy(
                    dtype=float
                )
            )
        )

        X["fe_legal_tax"] = (
            X["legal_incentive_index"].to_numpy(dtype=float)
            * X["tax_exemption_level"].to_numpy(dtype=float)
        )

        # Highway proximity
        X["fe_m4_interaction"] = (
            X["on_m4_don"].to_numpy(dtype=float)
            * np.log1p(
                np.maximum(
                    X["fuel_stations_15km"].to_numpy(dtype=float),
                    0
                )
            )
        )

        # Geographic nonlinearities without region memorization
        X["fe_lat_squared"] = (
            X["lat"].to_numpy(dtype=float) / 90.0
        ) ** 2

        X["fe_lon_normalized"] = (
            X["lon"].to_numpy(dtype=float) / 180.0
        )

        return X.replace(
            [np.inf, -np.inf], np.nan
        )


class HurdleEnsemble(BaseEstimator, RegressorMixin):

    def __init__(
        self,
        random_state=RANDOM_STATE,
        blend_weight=0.75
    ):
        self.random_state = random_state
        self.blend_weight = blend_weight

    def fit(self, X, y):

        y = np.asarray(y, dtype=float).reshape(-1)

        self.feature_engineer_ = FeatureEngineer()

        Xf = self.feature_engineer_.fit_transform(X)

        self.imputer_ = SimpleImputer(
            strategy="median"
        )

        Xf = self.imputer_.fit_transform(Xf)

        self.classes_ = np.unique(y > 0)

        binary_y = (y > 0).astype(int)

        # Stage 1: probability of nonzero target
        self.classifier_cat_ = CatBoostClassifier(
            iterations=250,
            depth=4,
            learning_rate=0.025,
            l2_leaf_reg=8.0,
            loss_function="Logloss",
            random_seed=self.random_state,
            verbose=0,
            allow_writing_files=False,
            thread_count=1
        )

        self.classifier_cat_.fit(Xf, binary_y)

        self.classifier_extra_ = ExtraTreesClassifier(
            n_estimators=180,
            max_depth=5,
            min_samples_leaf=5,
            max_features=0.8,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1
        )

        self.classifier_extra_.fit(Xf, binary_y)

        # Stage 2: positive target magnitude
        positive_mask = y > 0

        X_positive = Xf[positive_mask]
        y_positive = y[positive_mask]

        self.regressor_cat_ = CatBoostRegressor(
            iterations=300,
            depth=4,
            learning_rate=0.025,
            l2_leaf_reg=10.0,
            loss_function="RMSE",
            random_seed=self.random_state,
            verbose=0,
            allow_writing_files=False,
            thread_count=1
        )

        self.regressor_cat_.fit(
            X_positive,
            y_positive
        )

        self.regressor_extra_ = ExtraTreesRegressor(
            n_estimators=180,
            max_depth=5,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=self.random_state,
            n_jobs=1
        )

        self.regressor_extra_.fit(
            X_positive,
            y_positive
        )

        return self

    def predict(self, X):

        Xf = self.feature_engineer_.transform(X)

        Xf = self.imputer_.transform(Xf)

        # Probability estimates
        p_cat = self.classifier_cat_.predict_proba(Xf)[:, 1]

        p_extra = self.classifier_extra_.predict_proba(Xf)[:, 1]

        p_positive = (
            self.blend_weight * p_cat
            + (1.0 - self.blend_weight) * p_extra
        )

        # Positive magnitude estimates
        pred_cat = self.regressor_cat_.predict(Xf)

        pred_extra = self.regressor_extra_.predict(Xf)

        positive_prediction = (
            self.blend_weight * pred_cat
            + (1.0 - self.blend_weight) * pred_extra
        )

        # Hurdle expectation
        prediction = (
            p_positive * positive_prediction
        )

        prediction = np.nan_to_num(
            prediction,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return np.maximum(
            prediction, 0.0
        ).astype(float)


def build_model():
    return HurdleEnsemble(
        random_state=RANDOM_STATE,
        blend_weight=0.75
    )


MODEL_META = {
    "model_name": "GPT",
    "model_family": "HurdleEnsemble (CatBoost + ExtraTrees)",
    "notes": (
        "Участник №6 (EV_Hurdle_CatBoost_ExtraTrees_v1): двухэтапная hurdle-модель "
        "0.75*CatBoost + 0.25*ExtraTrees на классификации и положительной регрессии + 18 доменных признаков."
    ),
}

"""
Модель участника №3 — GigaChat (Этап 3, бенчмарк 5 нейросетей).

Код модели и инженерии признаков сохранён по ответу GigaChat;
стандартизировано поле MODEL_META["model_name"] = "GigaChat" для единого
именования файлов outputs/metrics/oof_gigachat.csv.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import lightgbm as lgb

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Feature engineering (строго внутри пайплайна, fit() не смотрит на y)
# ---------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Добавляет 6 осмысленных признаков к исходным 37 и возвращает numpy
    массив (43 колонки). Никакой статистики по y — утечки между фолдами нет."""

    _DROP = []  # ничего не выбрасываем: регуляризация разберётся с коллинеарностью

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        # порядок колонок фиксирован списком из 37 имён; работаем по позициям,
        # чтобы не зависеть от имён колонок в рантайме (стенд шлёт ровно их)
        population = X[:, 9]
        log_population = X[:, 10]
        is_capital = X[:, 11]
        fuel = X[:, 12]
        dist_moscow = X[:, 14]
        temp_jan = X[:, 3]
        temp_jul = X[:, 5]
        cold = X[:, 7]
        solar = X[:, 8]

        feats = [
            fuel / (population + 1.0),                       # АЗС на душу — плотность трафика
            temp_jul - temp_jan,                             # сезонная амплитуда температур
            is_capital * log_population,                     # столица × масштаб города
            np.log1p(dist_moscow),                           # лог-удалённость от Москвы
            cold * solar,                                    # холод × инсоляция
            np.tanh(fuel / 10.0),                            # сглаженный масштаб АЗС
        ]
        return np.hstack([X, np.column_stack(feats)])


# ---------------------------------------------------------------------------
# Hurdle-модель: p(y>0) * E[y | y>0], E = 0.5*LGB + 0.5*ElasticNet
# ---------------------------------------------------------------------------
class HurdleModel(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        clf_c=0.3,
        en_alpha=1.0,
        en_l1=0.5,
        lgb_estimators=250,
        blend=0.5,
        random_state=RANDOM_STATE,
    ):
        self.clf_c = clf_c
        self.en_alpha = en_alpha
        self.en_l1 = en_l1
        self.lgb_estimators = lgb_estimators
        self.blend = blend
        self.random_state = random_state
        self._fe = FeatureEngineer()
        self._scaler = StandardScaler(with_mean=True, with_std=True)
        self._clf = LogisticRegression(
            C=self.clf_c,
            class_weight="balanced",
            max_iter=2000,
            random_state=self.random_state,
            n_jobs=1,
        )
        self._en = ElasticNet(
            alpha=self.en_alpha,
            l1_ratio=self.en_l1,
            max_iter=2000,
            random_state=self.random_state,
            selection="random",
        )
        self._lgb = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            boosting_type="gbdt",
            n_estimators=self.lgb_estimators,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=16,
            min_child_samples=8,
            reg_alpha=5.0,
            reg_lambda=5.0,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            n_jobs=1,
            verbosity=-1,
            random_state=self.random_state,
        )
        self._pos_mean = 0.0
        self._all_zero_fallback = False

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        Xf = self._fe.fit_transform(X, y)
        Xs = self._scaler.fit_transform(Xf)

        pos_mask = y > 0.0
        n_pos = int(pos_mask.sum())
        self._pos_mean = float(y[pos_mask].mean()) if n_pos else 0.0

        if n_pos < 2:
            # вырожденный фолд: регрессор не обучаем, предсказываем 0 везде
            self._all_zero_fallback = True
            return self
        self._all_zero_fallback = False

        self._clf.fit(Xs, pos_mask.astype(int))
        self._en.fit(Xs[pos_mask], y[pos_mask])
        self._lgb.fit(Xs[pos_mask], y[pos_mask])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self._all_zero_fallback:
            return np.zeros(X.shape[0], dtype=np.float64)

        Xf = self._fe.transform(X)
        Xs = self._scaler.transform(Xf)

        # вероятность положительного класса, зажата в (0,1) — без жёсткого порога
        prob = self._clf.predict_proba(Xs)[:, 1]
        prob = np.clip(prob, 1e-6, 1.0 - 1e-6)

        reg = (1.0 - self.blend) * self._en.predict(Xs) + self.blend * self._lgb.predict(Xs)

        out = prob * reg
        out = np.clip(out, 0.0, None)
        out = np.asarray(out, dtype=np.float64).ravel()
        # гарантия контракта: 1D, без NaN/Inf, длина len(X)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        if out.shape[0] != X.shape[0]:
            out = np.resize(out, X.shape[0])
        return out


def build_model():
    """Возвращает новый необученный sklearn-совместимый объект.
    Вызывается стендом заново на каждом фолде KFold и GroupKFold."""
    return HurdleModel(
        clf_c=0.3,
        en_alpha=1.0,
        en_l1=0.5,
        lgb_estimators=250,
        blend=0.5,
        random_state=RANDOM_STATE,
    )


MODEL_META = {
    "model_name": "GigaChat",
    "model_family": "HurdleModel (LogReg + ElasticNet + LightGBM)",
    "notes": (
        "Участник №3 (HurdleLGB-EN-Logistic_v1): двухэтапная hurdle-модель "
        "LogisticRegression(balanced) * (0.5*ElasticNet + 0.5*LightGBM) + 6 доменных признаков."
    ),
}

"""
Генерация и выполнение воспроизводимых Jupyter-ноутбуков Этапа 3:
  - notebooks/03_llm_benchmark_and_ensemble.ipynb (бенчмарк 6 нейросетей и мета-ансамбль, H4)
  - notebooks/04_shap_and_hypotheses.ipynb        (абляция H1, OOF TreeSHAP/PDP H1–H2, остатки и кластеры ЮФО H3)

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\create_stage3_notebooks.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_DIR = ROOT_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    clean = textwrap.dedent(text).strip()
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": [line + "\n" for line in clean.splitlines()],
    }


def code_cell(code: str) -> dict:
    clean = textwrap.dedent(code).strip()
    return {
        "cell_type": "code",
        "id": uuid.uuid4().hex[:8],
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in clean.splitlines()],
    }


def write_notebook(path: Path, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created notebook: {path.relative_to(ROOT_DIR)}")


def build_nb_03() -> Path:
    cells = [
        md_cell(
            """
            # Этап 3.1–3.2: Сравнительный бенчмарк 6 нейросетей и мета-ансамбль (Гипотеза H4)

            **Проект:** Учебная практика АГУ, Тема №3 — *«Электромобили и зарядная инфраструктура в России (фокус: ЮФО)»*.  
            **Единый протокол (`RANDOM_STATE = 42`):**
            - Входная матрица `X`: ровно **37 чистых числовых признаков** по **399 городам РФ** (все колонки утечки `ezs_*` и идентификаторы `city_name`, `region_name`, `federal_district`, `is_ufo` жёстко исключены и проверяются через `assert`).
            - Таргет `y`: `target_log_ezs = ln(1 + ezs_count_15km)` (217 нулей из 399 городов, т.е. `54,4%` zero-inflation).
            - Двойная валидация: **`KFold(5, shuffle=True, random_state=42)`** и строгий пространственный контроль **`GroupKFold(5)` по `region_name`**.
            - Участники: **6 независимых нейросетей** (**Gemini, Claude, DeepSeek, GPT, GigaChat, Kimi**), получивших идентичный самодостаточный бриф `ai/benchmark_prompt.md`.
            """
        ),
        code_cell(
            """
            import sys
            from pathlib import Path
            import numpy as np
            import pandas as pd
            from IPython.display import display, Image

            ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            if str(ROOT_DIR) not in sys.path:
                sys.path.insert(0, str(ROOT_DIR))

            from src.benchmark_eval import (
                FORBIDDEN_COLS,
                FEATURE_COLS,
                METRICS_DIR,
                RANDOM_STATE,
                load_benchmark_data,
            )

            FIG_DIR = ROOT_DIR / "outputs" / "figures"

            X, y, groups, meta = load_benchmark_data()
            assert X.shape == (399, 37)
            assert set(X.columns).isdisjoint(FORBIDDEN_COLS)
            print(f"Проверка схемы пройдена: X={X.shape}, y={y.shape}, регионов={groups.nunique()}, нулей={(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
            print(f"RANDOM_STATE = {RANDOM_STATE}, утечек = 0, пропусков = {int(X.isna().sum().sum())}")
            """
        ),
        md_cell(
            """
            ## 1. Сводный рейтинг 6 одиночных моделей ИИ и 3 мета-ансамблей
            Все одиночные модели обучены и оценены стендом `src/benchmark_eval.py` на идентичных фолдах.  
            Все 3 мета-ансамбля (`Simple Blend`, `Weighted Blend + L2`, `RidgeCV Stacking`) рассчитаны в строгом **out-of-fold** режиме (веса и коэффициенты оцениваются только на 4 train-фолдах и применяются к held-out val-фолду).
            """
        ),
        code_cell(
            """
            summary = pd.read_csv(METRICS_DIR / "benchmark_summary.csv")
            cols_show = [
                "model_name", "model_family",
                "kfold_rmse", "kfold_mae", "kfold_r2", "kfold_medae",
                "group_rmse", "group_mae", "group_r2", "group_medae",
                "fit_time_sec",
            ]
            display(summary[cols_show].sort_values("kfold_rmse").reset_index(drop=True))
            """
        ),
        code_cell(
            """
            display(Image(filename=str(FIG_DIR / "09_llm_benchmark_comparison.png"), width=980))
            """
        ),
        md_cell(
            """
            ## 2. Корреляция ошибок 6 нейросетей и распределение OOF-весов мета-ансамбля
            Анализ матрицы корреляции остатков объясняет механику ансамблирования:
            - Все 6 независимых нейросетей самостоятельно пришли к **hurdle-декомпозиции** для `54,4%` нулей.
            - Тройка `Gemini / Claude / GPT` использует `CatBoost(depth=4)` и имеет корреляцию остатков `r = 0.972–0.981`.
            - Линейно-бустинговые архитектуры **DeepSeek** (`r = 0.898` с Gemini) и **Kimi** (`r = 0.862` с DeepSeek) создают реальное разнообразие ошибок, благодаря которому **`RidgeCV Stacking` превосходит ВСЕ 6 одиночных моделей по `MAE` и `MedAE` на обеих схемах валидации**.
            """
        ),
        code_cell(
            """
            corr_kf = pd.read_csv(METRICS_DIR / "llm_error_corr_kfold.csv", index_col=0)
            weights = pd.read_csv(METRICS_DIR / "ensemble_weights.csv")
            print("Матрица корреляции остатков (KFold-5):")
            display(corr_kf)
            print("\\nСредние OOF-веса мета-ансамблей:")
            display(weights)
            display(Image(filename=str(FIG_DIR / "10_llm_error_correlation_and_weights.png"), width=960))
            """
        ),
        md_cell(
            """
            ## 3. Статистическая проверка гипотезы H4 (парный бутстрэп 10 000 выборок и тест Уилкоксона)
            """
        ),
        code_cell(
            """
            h4_tests = pd.read_csv(METRICS_DIR / "h4_ensemble_tests.csv")
            display(h4_tests)
            """
        ),
        md_cell(
            """
            ### Итоговый честный научный вердикт по гипотезе H4
            - **Статус H4:** **Частично подтверждена (подтверждена по типичным ошибкам `MAE` / `MedAE` и пространственной робастности; статистический паритет по `RMSE` с топ-1 одиночной моделью).**
            - **Ключевые факты:**
              1. **`Ensemble_RidgeCV_Stacking`** превзошёл **каждую из 6 одиночных моделей** по **`MAE` и `MedAE`** одновременно на `KFold(5)` (`MAE=0.4119`, `MedAE=0.2754`) и на строгом пространственном `GroupKFold(5)` (`MAE=0.4843`, `MedAE=0.3411`).
              2. **`Ensemble_Weighted_Blend (L2)`** статистически значимо (`p < 0.02` по бутстрэпу) превосходит **GPT, GigaChat и Kimi** на `KFold(5)` и **DeepSeek, GigaChat и Kimi** на `GroupKFold(5)`, обеспечивая лучший сбалансированный `RMSE` между обеими схемами (`0.5974 / 0.6660`) и статистический паритет с лидерами **Gemini** (`0.5934 / 0.6678`, `p = 0.72 / 0.39`) и **Claude** (`0.5974 / 0.6610`, `p = 0.49 / 0.81`).
              3. **Причина паритета по `RMSE`:** на малой выборке (`n=399`) с высокой корреляцией хвостовых ошибок (`r = 0.90–0.98`) мета-ансамбль эффективно усредняет типичные ошибки городов (`MAE`/`MedAE`), но не может полностью устранить общие выбросы мегаполисов.
            """
        ),
    ]
    out_path = NB_DIR / "03_llm_benchmark_and_ensemble.ipynb"
    write_notebook(out_path, cells)
    return out_path


def build_nb_04() -> Path:
    cells = [
        md_cell(
            """
            # Этап 3.2: Проверка гипотез H1–H3 — Абляция, OOF TreeSHAP, PDP и диагностика ЮФО

            В данном ноутбуке воспроизводятся и визуализируются результаты проверки содержательных исследовательских гипотез (`docs/HYPOTHESES.md`):
            - **H1:** Правовые и экономические факторы важнее чистой энергетики и климата (абляционный тест + групповой OOF TreeSHAP).
            - **H2:** Прямые федеральные субсидии (Распоряжение № 3835-р) эффективнее региональной льготы по транспортному налогу (SHAP + 5-fold PDP).
            - **H3:** Инфраструктурный разрыв и типология 96 городов ЮФО (честные OOF-остатки мета-ансамбля + кейс Республики Адыгея + K-Means кластеризация `K=5`).
            """
        ),
        code_cell(
            """
            from pathlib import Path
            import pandas as pd
            from IPython.display import display, Image

            ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            METRICS_DIR = ROOT_DIR / "outputs" / "metrics"
            FIG_DIR = ROOT_DIR / "outputs" / "figures"
            """
        ),
        md_cell(
            """
            ## 1. Гипотеза H1 — Абляционный тест (Sets A → B → B+Экономика / B+Право → C)
            """
        ),
        code_cell(
            """
            ablation = pd.read_csv(METRICS_DIR / "h1_ablation_study.csv")
            display(ablation[["algorithm", "feature_set", "n_features", "kfold_rmse", "kfold_r2", "group_rmse", "group_r2"]])
            display(Image(filename=str(FIG_DIR / "11_h1_ablation_study.png"), width=980))
            """
        ),
        md_cell(
            """
            ## 2. Гипотеза H1 — Групповой и факторный анализ (Out-of-Fold TreeSHAP)
            """
        ),
        code_cell(
            """
            shap_grp = pd.read_csv(METRICS_DIR / "shap_group_importance.csv")
            shap_feat = pd.read_csv(METRICS_DIR / "shap_feature_importance.csv")
            display(shap_grp)
            econ_legal = shap_grp.loc[shap_grp["group"].isin(["economy", "legal"]), "share_pct"].sum()
            energy = shap_grp.loc[shap_grp["group"] == "energy_climate", "share_pct"].sum()
            print(f"Экономика + Право = {econ_legal:.2f}% vs Энергетика и климат = {energy:.2f}% (соотношение {econ_legal/energy:.2f}x)")
            print("\\nТоп-15 признаков по mean(|SHAP|):")
            display(shap_feat.head(15)[["feature_ru", "group_ru", "mean_abs_shap", "share_pct", "direction_spearman"]])
            display(Image(filename=str(FIG_DIR / "12_shap_summary_and_groups.png"), width=980))
            """
        ),
        md_cell(
            """
            ## 3. Гипотеза H2 — Сравнение правовых рычагов (5-fold PDP и SHAP)
            """
        ),
        code_cell(
            """
            pdp = pd.read_csv(METRICS_DIR / "h2_legal_pdp.csv")
            display(pdp[pdp["feature"].isin(["pilot_3835r_wave", "tax_exemption_level", "legal_incentive_index", "on_m4_don"])])
            display(Image(filename=str(FIG_DIR / "13_h2_legal_pdp_and_shap.png"), width=980))
            """
        ),
        md_cell(
            """
            ## 4. Гипотеза H3 — Инфраструктурный разрыв (OOF-остатки) и кейс ЮФО / Адыгея
            """
        ),
        code_cell(
            """
            ufo_res = pd.read_csv(METRICS_DIR / "ufo_oof_residuals.csv")
            cols_u = ["city_name", "region_name", "population", "ezs_count_15km", "pred_ezs_kfold", "residual_kfold", "z_residual_kfold", "gap_status"]
            print("Топ-12 недоинвестированных городов ЮФО (дефицит ЭЗС):")
            display(ufo_res.head(12)[cols_u])
            print("\\nТоп-8 городов-лидеров ЮФО (профицит ЭЗС):")
            display(ufo_res.tail(8).iloc[::-1][cols_u])
            print("\\nКейс Республика Адыгея (Майкоп и Адыгейск):")
            display(ufo_res[ufo_res["region_name"] == "Республика Адыгея"][cols_u])
            display(Image(filename=str(FIG_DIR / "14_h3_ufo_oof_residuals.png"), width=960))
            """
        ),
        md_cell(
            """
            ## 5. Гипотеза H3 — Кластеризация 96 городов ЮФО (K-Means, K=5)
            """
        ),
        code_cell(
            """
            cl_met = pd.read_csv(METRICS_DIR / "ufo_clustering_metrics.csv")
            cl = pd.read_csv(METRICS_DIR / "ufo_clusters.csv")
            print("Выбор числа кластеров по Silhouette Score и Davies-Bouldin Index:")
            display(cl_met)
            print("\\nСводка 5 кластеров городов ЮФО:")
            display(
                cl.groupby("cluster_name", as_index=False).agg(
                    Городов=("city_name", "count"),
                    Ср_население=("population", lambda s: round(s.mean())),
                    Ср_ЭЗС=("ezs_count_15km", lambda s: round(s.mean(), 2)),
                    Ср_остаток=("residual_kfold", lambda s: round(s.mean(), 3)),
                    Ср_правовой_индекс=("legal_incentive_index", lambda s: round(s.mean(), 3)),
                    Ср_тариф_ЭЭ=("electricity_tariff_rub", lambda s: round(s.mean(), 2)),
                )
            )
            display(Image(filename=str(FIG_DIR / "15_h3_ufo_city_clusters.png"), width=980))
            """
        ),
        md_cell(
            """
            ## 6. Сводный итог проверки гипотез H1–H4 (для Этапа 4 и отчёта по ГОСТ)

            | Гипотеза | Вердикт | Ключевое количественное доказательство |
            | :--- | :---: | :--- |
            | **H1:** Право и экономика важнее чистой энергетики и климата | **Подтверждена** | Набор A (энергетика/климат) даёт лишь `R²=0.372` (`GroupKFold 0.206`), полный набор — `R²=0.736` (`0.653`). По OOF TreeSHAP вклад «Экономика + Право» (`26,4%`) в **2,22×** выше «Энергетики и климата» (`11,9%`) при базовом масштабе города `61,7%`. |
            | **H2:** Прямые субсидии 3835-р эффективнее налоговой льготы | **Подтверждена** *(с уточнением по М-4)* | `pilot_3835r_wave` — **3-й по важности признак среди всех 37 по РФ** (`SHAP=0.0521`), PDP-эффект 1-й волны `+0.121` в **4,6× сильнее** налоговой льготы (`+0.026`). Эффект флага `on_m4_don` при контроле трафика поглощается плотностью АЗС. |
            | **H3:** Инфраструктурный разрыв и недоинвестированные города ЮФО | **Подтверждена** | Выявлен резкий дефицит в **Астрахани** (`z=-1.91`), **Ростове-на-Дону** (`z=-1.51`), **Таганроге**, **Армавире**, **Шахтах**, **Адыгейске** и **Майкопе** (`0` ЭЗС в городе vs 4 DC в Лаго-Наки) при профиците в **Волгограде**, **Сочи**, **Анапе**, **Краснодаре**; выделено 5 кластеров ЮФО (`Silhouette=0.314`). |
            | **H4:** Мета-ансамбль 6 нейросетей превосходит одиночные модели | **Частично подтверждена** | `RidgeCV Stacking` побил **все 6 одиночных ИИ** по `MAE` (`0.4119 / 0.4843`) и `MedAE` (`0.2754 / 0.3411`) на обеих схемах CV; по `RMSE` достигнут статистический паритет с топ-1 из-за высокой корреляции остатков (`r=0.90–0.98`). |
            """
        ),
    ]
    out_path = NB_DIR / "04_shap_and_hypotheses.ipynb"
    write_notebook(out_path, cells)
    return out_path


def execute_notebook(path: Path) -> None:
    print(f"Executing {path.relative_to(ROOT_DIR)} ...")
    with tempfile.TemporaryDirectory(prefix="agu_jupyter_") as tmpdir:
        env = os.environ.copy()
        env["JUPYTER_CONFIG_DIR"] = str(Path(tmpdir) / "config")
        env["JUPYTER_DATA_DIR"] = str(Path(tmpdir) / "data")
        env["JUPYTER_RUNTIME_DIR"] = str(Path(tmpdir) / "runtime")
        env["IPYTHONDIR"] = str(Path(tmpdir) / "ipython")
        cmd = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=180",
            str(path),
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT_DIR), env=env)
    print(f"Executed OK: {path.relative_to(ROOT_DIR)}")


def main() -> None:
    nb3 = build_nb_03()
    nb4 = build_nb_04()
    execute_notebook(nb3)
    execute_notebook(nb4)
    print(">>> Оба ноутбука Этапа 3 (03 и 04) успешно созданы и выполнены!")


if __name__ == "__main__":
    main()

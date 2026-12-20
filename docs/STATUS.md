# Дорожная карта и статус проекта (Спринт до 25 декабря 2026)

> **Правило обновления:** после завершения любого этапа или крупной задачи в любом чате обновляйте статусы и список готовых артефактов здесь.

## График спринта (19–25 декабря 2026)

| Дата | Этап | Рекомендуемый чат | Статус | Ключевые результаты |
| :--- | :--- | :--- | :--- | :--- |
| **19 дек (Сб)** | **Этап 0:** Инициализация, Git, `.venv`, структура, `GEMINI.md`, скилы | Менеджер проекта | Выполнен | Структура репозитория, `.venv` готова, репозиторий связан и отправлен на GitHub (`main`) |
| **19–20 дек (Сб–Вс)** | **Этап 1:** Сбор данных по регионам РФ и паспортизация источников | Сбор и анализ данных (EDA) | Выполнен | `docs/DATASET_ARCHITECTURE.md`, `docs/HYPOTHESES.md` (гипотезы H1–H4 утверждены), `data/raw/*` (10+ реальных открытых файлов: Росстат 11.2026, 399 городов, 1 702 ЭЗС OSM, 399 NASA POWER климат, 85 регионов право/льготы + профиль ЮФО), `data/sources.md`, `src/*` |
| **20–21 дек (Вс–Пн)** | **Этап 2:** Очистка, Feature Engineering, EDA и графики | Сбор и анализ данных (EDA) | Выполнен | `src/build_processed_datasets.py`, `data/processed/{dataset.csv, regions_rf_summary.csv, ufo_profile.csv, ezs_points_ufo.csv}` (399 городов × 47 колонок, 0 пропусков, 0 утечек), `notebooks/01_preprocessing_and_fe.ipynb`, `notebooks/02_eda_and_ufo_analysis.ipynb`, `outputs/metrics/eda_hypothesis_tests.csv`, 8 графиков 300 DPI в `outputs/figures/01–08_*.png` |
| **21–22 дек (Пн–Вт)** | **Этап 3:** Единый бенчмарк 6 нейросетей (Gemini, Claude, DeepSeek, GPT, GigaChat, Kimi) + Ансамбль + SHAP | ML и мульти-ИИ ансамбль | Выполнен | `src/benchmark_eval.py`, `ai/benchmark_prompt.md`, `src/models/model_{gemini,claude,deepseek,gpt,gigachat,kimi}.py`, `src/run_ensemble_and_hypotheses.py`, `src/plot_stage3_figures.py`, `src/create_stage3_notebooks.py`, `notebooks/03_llm_benchmark_and_ensemble.ipynb`, `notebooks/04_shap_and_hypotheses.ipynb`, `outputs/metrics/*` (benchmark_summary, oof_*, h1_ablation, shap_*, h2_pdp, ufo_oof_residuals, ufo_clusters K=5, h4_ensemble_tests), 7 графиков 300 DPI `outputs/figures/09–15_*.png`. Итоги H1–H4 зафиксированы |
| **22–23 дек (Вт–Ср)** | **Этап 4:** Формулировка выводов (право/экономика/энергетика + кейс ЮФО/Адыгея) | Менеджер проекта | Выполнен | `docs/CONCLUSIONS.md` (сводка по H1–H4, 6 ИИ + ансамбли, типология 96 городов ЮФО, кейс Адыгеи и рекомендации), обновлён `README.md` и `ai/prompt-log.md` |
| **23–24 дек (Ср–Чт)** | **Этап 5:** Оформление отчёта в LaTeX по ГОСТ и сборка PDF | Отчёт LaTeX и ГОСТ | Выполнен | Скил `gost-latex-report` (`.agents/skills/` и `ai/skills/`), модульный LaTeX-проект `report/latex/{gost_preamble.tex, title_content.tex, TitleReport.tex, Work.tex, sections/00..06_*.tex}`, собранный PDF `report/report.pdf` (43 с., 15 рис., 10 табл., 3 листинга, 19 источников по ГОСТ 7.32-2017 и ГОСТ Р 7.0.100-2018) |
| **24 дек (Чт)** | **Этап 6:** Стильный сайт-презентация в оформлении АГУ + GitHub Pages | Сайт-презентация АГУ | В работе (следующий шаг) | `report/presentation/*` |
| **25 дек (Пт)** | **Этап 7:** Финальный аудит, проверка воспроизводимости, сдача | Менеджер проекта | Не начат | Финальный релиз на GitHub, готовность к защите |

## Текущие заметки и открытые решения
- **Географический фокус:** Южный федеральный округ (ЮФО — 8 субъектов РФ, включая Республику Адыгея, Краснодарский край, Ростовскую, Волгоградскую, Астраханскую области, Калмыкию, Крым, Севастополь). Для полноценного ML и ансамбля на Этапе 1 важно обеспечить достаточный объём наблюдений (например: панель «регионы × годы», общероссийская выборка с фокус-анализом ЮФО и/или детальный датасет ЭЗС и городов/муниципалитетов ЮФО).
- **GitHub:** создан репозиторий `https://github.com/Cossacken/agu_env_infrastructure_sfd_2026.git` (`origin` привязан, первый `git push -u origin main` выполнен).
- Python 3.11.9 и Git 2.54.0 установлены и настроены (`Cossacken`).
- Установлен **TeX Live 2026** (`D:\Programming\texlive\2026\bin\windows\xelatex.exe`, `pdftoppm.exe`) и системные шрифты Windows (`Times New Roman`, `Consolas`); итоговый отчёт `report/report.pdf` (43 с.) успешно скомпилирован и прошёл визуальный аудит.
- Титульный лист (`report/latex/TitleReport.tex`, `title_content.tex`) заполнен: выполнил **В. А. Вощетинский** (гр. `3ИВТ_ТИИ`), руководитель **П. Ю. Бучацкий**.

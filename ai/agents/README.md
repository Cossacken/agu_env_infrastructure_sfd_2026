# Спецификация агентов и ролей чатов

В проекте используется ролевое разделение ИИ-агентов (отдельные чаты в Antigravity) с общей файловой памятью через `GEMINI.md` и `docs/STATUS.md`.

| Роль чата / агента | Зона ответственности | Используемые скилы | Основные артефакты |
| :--- | :--- | :--- | :--- |
| **Менеджер проекта** | Стратегия, дорожная карта, контроль сроков, аудит качества, координация этапов и GitHub | `prompt-logger` | `GEMINI.md`, `docs/STATUS.md`, `README.md` |
| **Инженер данных и аналитик (EDA)** | Сбор открытых данных по РФ, паспортизация, очистка, Feature Engineering, визуализация | `eda-chart-style`, `prompt-logger` | `data/raw/*`, `data/processed/dataset.csv`, `data/sources.md`, `notebooks/01-02_*`, `outputs/figures/*` |
| **ML-исследователь (Мульти-ИИ)** | Единый протокол валидации, промпт-бриф для 5 нейросетей (Gemini, DeepSeek, Qwen, GigaChat, Kimi), запуск моделей в VS Code, мета-ансамбль и SHAP-интерпретация | `llm-benchmark`, `eda-chart-style`, `prompt-logger` | `ai/benchmark_prompt.md`, `notebooks/03-04_*`, `outputs/metrics/*` |
| **Технический писатель (LaTeX + ГОСТ)** | Оформление отчёта по шаблонам АГУ и требованиям ГОСТ, библиография, сборка PDF | `gost-latex-report` *(будет добавлен)* | `report/latex/*.tex`, `report/report.pdf` |
| **Веб-разработчик (Презентация АГУ)** | Интерактивный сайт-презентация в фирменном стиле АГУ, публикация на GitHub Pages | `prompt-logger` | `report/presentation/*` |

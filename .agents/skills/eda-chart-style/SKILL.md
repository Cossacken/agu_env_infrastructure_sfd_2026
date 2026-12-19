---
name: eda-chart-style
description: >-
  Use this skill whenever generating matplotlib, seaborn, or plotly charts for
  EDA, feature importance, clustering, or model comparison so all exported plots
  in outputs/figures/ follow a unified Russian academic publication style.
---

# Единый академический стиль графиков (`eda-chart-style`)

Этот навык обеспечивает единое, читаемое и готовое к вставке в LaTeX-отчёт и презентацию оформление всех графиков проекта.

## Требования к графикам
1. **Язык:** все заголовки, подписи осей, легенды и аннотации строго на русском языке, с указанием единиц измерения (например: `шт.`, `руб./кВт·ч`, `тыс. руб.`, `%`).
2. **Цветовая палитра (академическая, совместимая со стилем АГУ):**
   - Основной синий: `#1B365D`
   - Акцентный бирюзовый / электрический (тема EV): `#008B8B` или `#0EA5E9`
   - Тёплый акцент / предупреждение: `#D97706`
   - Нейтральный серый для сетки и подписей: `#64748B`
3. **Типографика и читаемость:**
   - Шрифт с поддержкой кириллицы (`DejaVu Sans`).
   - Заголовок 13–14 pt (жирный), подписи осей 11 pt, метки делений 10 pt.
   - Лёгкая сетка (`alpha=0.3`, `linestyle='--'`), убрать верхнюю и правую рамки (`spines['top']`, `spines['right']`).
4. **Экспорт:**
   - Сохранять в `outputs/figures/` с осмысленным префиксом этапа: `01_ev_by_region.png`, `02_corr_heatmap.png`, `03_llm_benchmark.png`, `04_shap_summary.png`.
   - Параметры сохранения: `dpi=300`, `bbox_inches='tight'`, `facecolor='white'`.

## Шаблон настройки Matplotlib
```python
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
```

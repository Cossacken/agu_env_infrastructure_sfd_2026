"""Генератор ноутбука notebooks/02_eda_and_ufo_analysis.ipynb (Этап 2: EDA, проверка H1–H3, 8 графиков 300 DPI)."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "02_eda_and_ufo_analysis.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3 (.venv)",
    "language": "python",
    "name": "python3",
}

cells = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(src: str):
    cells.append(nbf.v4.new_code_cell(src.strip()))


md(
    """
# Этап 2.2. Разведочный анализ данных (EDA) с фокусом на ЮФО и первичная проверка гипотез H1–H3

**Проект:** Учебная практика АГУ (Тема №3 — *Электромобили и зарядная инфраструктура в России с фокусом на ЮФО*).  
**Данные:** очищенные витрины `data/processed/dataset.csv` (399 городов РФ, включая 96 городов ЮФО), `regions_rf_summary.csv` (85 субъектов РФ), `ufo_profile.csv` (8 субъектов ЮФО), `ezs_points_ufo.csv` (103 реальные ЭЗС ЮФО) и `data/raw/rosstat_ufo_monthly_prices_2026.csv` (помесячные цены Росстата за 2026 г.).  
**Графики:** экспортируются в `outputs/figures/` строго по единому академическому стандарту (`eda-chart-style`, 300 DPI, русские подписи, палитра АГУ).
"""
)

code(
    """
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

RANDOM_STATE = 42
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
PROC = ROOT / 'data' / 'processed'
RAW = ROOT / 'data' / 'raw'
FIG_DIR = ROOT / 'outputs' / 'figures'
METR_DIR = ROOT / 'outputs' / 'metrics'
FIG_DIR.mkdir(parents=True, exist_ok=True)
METR_DIR.mkdir(parents=True, exist_ok=True)

# Единый академический стиль графиков (скил eda-chart-style)
NAVY = '#1B365D'
TEAL = '#008B8B'
CYAN = '#0EA5E9'
AMBER = '#D97706'
RED = '#DC2626'
GRAY = '#64748B'
LIGHT_GRAY = '#CBD5E1'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})

df = pd.read_csv(PROC / 'dataset.csv')
reg = pd.read_csv(PROC / 'regions_rf_summary.csv')
ufo = pd.read_csv(PROC / 'ufo_profile.csv')
ezs_ufo = pd.read_csv(PROC / 'ezs_points_ufo.csv')
ufo_monthly = pd.read_csv(RAW / 'rosstat_ufo_monthly_prices_2026.csv')

print(f'Загружено: dataset={df.shape}, regions={reg.shape}, ufo_profile={ufo.shape}, ezs_ufo={ezs_ufo.shape}')
"""
)

md("## 1. Распределение ЭЗС и быстрых DC-станций: ЮФО в контексте России")

code(
    """
# Сводная статистика по федеральным округам
fd_stats = (
    reg.groupby('federal_district')
    .agg(
        Субъектов=('region_name', 'count'),
        Население_млн=('region_population', lambda s: round(s.sum() / 1e6, 2)),
        ЭЗС_OSM=('osm_ezs_total', 'sum'),
        Быстрых_DC=('osm_ezs_dc_fast', 'sum'),
        Ср_правовой_индекс=('legal_incentive_index', 'mean'),
        Ср_выгода_ЭМ=('ev_cost_advantage_ratio', 'mean'),
    )
    .reset_index()
)
fd_stats['ЭЗС_на_100тыс'] = (fd_stats['ЭЗС_OSM'] / (fd_stats['Население_млн'] * 10)).round(2)
fd_stats['Доля_DC_%'] = np.where(fd_stats['ЭЗС_OSM'] > 0, (fd_stats['Быстрых_DC'] / fd_stats['ЭЗС_OSM'] * 100).round(1), 0.0)
fd_stats = fd_stats.sort_values('ЭЗС_OSM', ascending=False)
display(fd_stats)

# График 01: ЮФО vs другие ФО и разбивка по 8 субъектам ЮФО
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

# Левая панель — федеральные округа
fd_plot = fd_stats.sort_values('ЭЗС_OSM', ascending=True)
colors_fd = [TEAL if x == 'Южный' else NAVY for x in fd_plot['federal_district']]
bars1 = axes[0].barh(fd_plot['federal_district'], fd_plot['ЭЗС_OSM'], color=colors_fd, alpha=0.9, label='Всего ЭЗС (OSM)')
axes[0].barh(fd_plot['federal_district'], fd_plot['Быстрых_DC'], color=AMBER, alpha=0.85, height=0.45, label='В т.ч. быстрые DC')
for bar, total, dc in zip(bars1, fd_plot['ЭЗС_OSM'], fd_plot['Быстрых_DC']):
    axes[0].text(total + 12, bar.get_y() + bar.get_height()/2, f'{int(total)} (DC: {int(dc)})', va='center', fontsize=9.5, color='#1E293B')
axes[0].set_title('ЭЗС по федеральным округам РФ (OSM, дек. 2026)')
axes[0].set_xlabel('Количество публичных ЭЗС, шт.')
axes[0].set_xlim(0, fd_plot['ЭЗС_OSM'].max() * 1.24)
axes[0].legend(loc='lower right', frameon=True, facecolor='white')

# Правая панель — 8 субъектов ЮФО (AC vs DC + справка 2Chargers/Автостат)
ufo_plot = ufo.sort_values('osm_ezs_total', ascending=True).copy()
ufo_plot['ac_other'] = ufo_plot['osm_ezs_total'] - ufo_plot['osm_ezs_dc_fast']
y_pos = np.arange(len(ufo_plot))
axes[1].barh(y_pos, ufo_plot['osm_ezs_dc_fast'], color=TEAL, label='Быстрые DC (OSM)')
axes[1].barh(y_pos, ufo_plot['ac_other'], left=ufo_plot['osm_ezs_dc_fast'], color=NAVY, alpha=0.8, label='AC / тип не указан (OSM)')
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(ufo_plot['region_name'])

official_notes = {
    'Краснодарский край': '50 OSM | 2Chargers/Автостат: ~414–492',
    'Волгоградская область': '42 OSM (30 DC) | УГИБДД: 97 быстрых',
    'Республика Адыгея': '4 OSM (4 DC — кластер Лаго-Наки)',
    'Ростовская область': '3 OSM | Автостат: ~108 ЭЗС',
    'Республика Крым': '3 OSM | трасса «Таврида» + пилот',
    'Севастополь': '1 OSM | ~26–27 быстрых (2024+)',
    'Астраханская область': '0 OSM (вне пилота 3835-р)',
    'Республика Калмыкия': '0 OSM (вне пилота 3835-р)',
}
for idx, r in enumerate(ufo_plot.itertuples()):
    txt = official_notes.get(r.region_name, str(r.osm_ezs_total))
    axes[1].text(r.osm_ezs_total + 1.2, idx, txt, va='center', fontsize=8.8, color='#1E293B')

axes[1].set_title('Распределение ЭЗС по 8 субъектам ЮФО (сверка OSM и реестров)')
axes[1].set_xlabel('Количество ЭЗС в OpenStreetMap, шт.')
axes[1].set_xlim(0, 102)
axes[1].legend(loc='lower right', frameon=True, facecolor='white')

fig.suptitle('Зарядная инфраструктура России и Южного федерального округа', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / '01_ezs_distribution_rf_vs_ufo.png')
plt.show()
"""
)

md("## 2. Корреляционный анализ и первичная проверка гипотезы H1 (Право и экономика vs Энергетика и климат)")

code(
    """
# Разделение признаков по 4 доменам согласно docs/HYPOTHESES.md
domain_map = {
    # Энергетика и климат (Набор A)
    'electricity_tariff_rub': ('Тариф ЭЭ (1-й диап.), ₽/кВт·ч', 'Энергетика и климат'),
    'temp_jan_mean_c': ('Средняя T января, °C', 'Энергетика и климат'),
    'cold_months_below_0c': ('Морозных мес. (<0 °C)', 'Энергетика и климат'),
    'solar_irradiance_kwh_m2_day': ('Солнечная инсоляция, кВт·ч/м²', 'Энергетика и климат'),
    # Масштаб города (Набор B)
    'log_population': ('Население города (log)', 'Масштаб города'),
    'fuel_stations_15km': ('Обычные АЗС (15 км), шт.', 'Масштаб города'),
    'is_regional_capital': ('Адм. центр субъекта', 'Масштаб города'),
    'dist_to_moscow_km': ('Расстояние до Москвы, км', 'Масштаб города'),
    'is_resort_coastal': ('Курортный / приморский город', 'Масштаб города'),
    # Экономика (Набор C1)
    'grp_per_capita_krub': ('ВРП на душу, тыс. ₽', 'Экономика'),
    'avg_income_rub': ('Среднедуш. доход, ₽/мес', 'Экономика'),
    'region_urban_share_pct': ('Доля городского населения, %', 'Экономика'),
    'cars_per_1000': ('Авто на 1 000 чел.', 'Экономика'),
    'gasoline_ai95_rub': ('Цена бензина АИ-95, ₽/л', 'Экономика'),
    'ev_cost_advantage_ratio': ('Выгода ЭМ vs ДВС (100 км, раз)', 'Экономика'),
    # Право (Набор C2)
    'pilot_3835r_wave': ('Пилот субсидий 3835-р (0/1/2)', 'Право'),
    'tax_exemption_level': ('Льгота трансп. налога (0/1/2)', 'Право'),
    'free_municipal_parking': ('Бесплатная парковка ЭМ', 'Право'),
    'avtodor_toll_region': ('Трассы «Автодор» в регионе', 'Право'),
    'on_m4_don': ('Коридор трассы М-4 «Дон»', 'Право'),
    'legal_incentive_index': ('Индекс правовых стимулов', 'Право'),
}

corr_rows = []
for feat, (ru_name, domain) in domain_map.items():
    rho, pval = stats.spearmanr(df[feat], df['target_log_ezs'])
    corr_rows.append({'Признак': feat, 'Название': ru_name, 'Домен': domain, 'Spearman_r': round(rho, 4), 'abs_r': round(abs(rho), 4), 'p_value': pval})

corr_df = pd.DataFrame(corr_rows).sort_values('Spearman_r', ascending=True)
display(corr_df.sort_values('abs_r', ascending=False)[['Название', 'Домен', 'Spearman_r', 'p_value']])

# График 02: Слева — рейтинг корреляций Спирмена с target_log_ezs по доменам; Справа — тепловая карта топ-12 признаков
fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={'width_ratios': [1.05, 1.15]})

dom_colors = {
    'Масштаб города': NAVY,
    'Право': TEAL,
    'Экономика': AMBER,
    'Энергетика и климат': GRAY,
}
bar_cols = [dom_colors[d] for d in corr_df['Домен']]
bars = axes[0].barh(corr_df['Название'], corr_df['Spearman_r'], color=bar_cols, alpha=0.9)
axes[0].axvline(0, color='#334155', linewidth=1.0)
for bar, val, pv in zip(bars, corr_df['Spearman_r'], corr_df['p_value']):
    sig = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else ''))
    x_txt = val + 0.015 if val >= 0 else val - 0.015
    ha = 'left' if val >= 0 else 'right'
    axes[0].text(x_txt, bar.get_y() + bar.get_height()/2, f'{val:+.2f}{sig}', va='center', ha=ha, fontsize=8.5)

from matplotlib.patches import Patch
legend_handles = [Patch(facecolor=c, label=k) for k, c in dom_colors.items()]
axes[0].legend(handles=legend_handles, title='Группа факторов', loc='lower right', frameon=True, facecolor='white', fontsize=9)
axes[0].set_title('Корреляция Спирмена с target_log_ezs (n = 399 городов)')
axes[0].set_xlabel('Коэффициент корреляции Спирмена (ρ)')
axes[0].set_xlim(-0.52, 0.88)

# Тепловая карта для 12 ключевых переменных
top_heat_feats = [
    'target_log_ezs', 'fuel_stations_15km', 'log_population', 'is_regional_capital',
    'legal_incentive_index', 'pilot_3835r_wave', 'tax_exemption_level', 'avtodor_toll_region',
    'avg_income_rub', 'grp_per_capita_krub', 'region_urban_share_pct',
    'electricity_tariff_rub', 'temp_jan_mean_c', 'solar_irradiance_kwh_m2_day'
]
short_labels = {
    'target_log_ezs': 'ln(1+ЭЗС)',
    'fuel_stations_15km': 'АЗС (15 км)',
    'log_population': 'log(Насел.)',
    'is_regional_capital': 'Столица рег.',
    'legal_incentive_index': 'Правов. инд.',
    'pilot_3835r_wave': 'Пилот 3835-р',
    'tax_exemption_level': 'Налог. льгота',
    'avtodor_toll_region': 'Автодор',
    'avg_income_rub': 'Доходы',
    'grp_per_capita_krub': 'ВРП/душу',
    'region_urban_share_pct': 'Урбанизация',
    'electricity_tariff_rub': 'Тариф ЭЭ',
    'temp_jan_mean_c': 'T января',
    'solar_irradiance_kwh_m2_day': 'Инсоляция',
}
cmat = df[top_heat_feats].corr(method='spearman')
cmat.index = [short_labels[c] for c in cmat.index]
cmat.columns = [short_labels[c] for c in cmat.columns]
mask_tri = np.triu(np.ones_like(cmat, dtype=bool), k=1)
sns.heatmap(
    cmat, mask=mask_tri, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
    vmin=-0.8, vmax=0.8, linewidths=0.5, annot_kws={'size': 8}, ax=axes[1],
    cbar_kws={'label': 'Корреляция Спирмена (ρ)', 'shrink': 0.82}
)
axes[1].set_title('Матрица корреляций (Спирмен) ключевых факторов')
axes[1].tick_params(axis='x', rotation=40)

plt.tight_layout()
fig.savefig(FIG_DIR / '02_corr_heatmap_features.png')
plt.show()
"""
)

md("## 3. Непараметрическая проверка гипотезы H2 (критерий Манна–Уитни: субсидии 3835-р и М-4 vs транспортный налог)")

code(
    """
def mw_report(name: str, a: pd.Series, b: pd.Series) -> dict:
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative='two-sided')
    # Rank-biserial correlation (размер эффекта)
    r_rb = 1.0 - (2.0 * u_stat) / (len(a) * len(b))
    return {
        'Сравнение': name,
        'n_группа_1': len(a),
        'n_группа_0': len(b),
        'Медиана_1': round(float(a.median()), 3),
        'Среднее_1': round(float(a.mean()), 3),
        'Медиана_0': round(float(b.median()), 3),
        'Среднее_0': round(float(b.mean()), 3),
        'U_stat': round(float(u_stat), 1),
        'p_value': p_val,
        'Эффект_r': round(float(-r_rb), 3),
    }

tests_list = [
    mw_report(
        'H2a: 1-я волна 3835-р (2022) vs Вне пилота 3835-р (все города РФ)',
        df.loc[df['pilot_3835r_wave'] == 2, 'target_log_ezs'],
        df.loc[df['pilot_3835r_wave'] == 0, 'target_log_ezs'],
    ),
    mw_report(
        'H2b: Участие в 3835-р (волны 1+2) vs Вне пилота 3835-р',
        df.loc[df['pilot_3835r_wave'] >= 1, 'target_log_ezs'],
        df.loc[df['pilot_3835r_wave'] == 0, 'target_log_ezs'],
    ),
    mw_report(
        'H2c: 1-я волна 3835-р vs Расширение 2023–2025 (волна 1)',
        df.loc[df['pilot_3835r_wave'] == 2, 'target_log_ezs'],
        df.loc[df['pilot_3835r_wave'] == 1, 'target_log_ezs'],
    ),
    mw_report(
        'H2d: Налоговая льгота (полная 0 ₽) vs Нет налоговой льготы',
        df.loc[df['tax_exemption_level'] == 2, 'target_log_ezs'],
        df.loc[df['tax_exemption_level'] == 0, 'target_log_ezs'],
    ),
    mw_report(
        'H2e: Частичная налог. льгота (≤150–272 л.с. / 50%) vs Нет льготы',
        df.loc[df['tax_exemption_level'] == 1, 'target_log_ezs'],
        df.loc[df['tax_exemption_level'] == 0, 'target_log_ezs'],
    ),
    mw_report(
        'H2f: Наличие трасс «Автодор» vs Нет трасс «Автодор»',
        df.loc[df['avtodor_toll_region'] == 1, 'target_log_ezs'],
        df.loc[df['avtodor_toll_region'] == 0, 'target_log_ezs'],
    ),
    mw_report(
        'H2g: Коридор М-4 «Дон» (≤25 км) vs Вне М-4 «Дон» (внутри ЮФО)',
        df.loc[(df['is_ufo'] == 1) & (df['on_m4_don'] == 1), 'target_log_ezs'],
        df.loc[(df['is_ufo'] == 1) & (df['on_m4_don'] == 0), 'target_log_ezs'],
    ),
    mw_report(
        'H2h: Подвыборка БЕЗ налоговой льготы — 1-я волна 3835-р vs Вне 3835-р',
        df.loc[(df['tax_exemption_level'] == 0) & (df['pilot_3835r_wave'] == 2), 'target_log_ezs'],
        df.loc[(df['tax_exemption_level'] == 0) & (df['pilot_3835r_wave'] == 0), 'target_log_ezs'],
    ),
]
mw_df = pd.DataFrame(tests_list)
mw_df.to_csv(METR_DIR / 'eda_hypothesis_tests.csv', index=False, encoding='utf-8-sig')
display(mw_df)

# График 03: Визуализация H2 (3835-р и транспортный налог + аннотации Манна-Уитни)
fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), sharey=True)

# Левая панель — Пилот 3835-р
pilot_labels = {0: 'Вне программы\\n(n=' + str((df['pilot_3835r_wave']==0).sum()) + ')',
                1: 'Расширение 2023–25\\n(n=' + str((df['pilot_3835r_wave']==1).sum()) + ')',
                2: '1-я волна 2022\\n(n=' + str((df['pilot_3835r_wave']==2).sum()) + ')'}
df_p = df.copy()
df_p['pilot_lbl'] = df_p['pilot_3835r_wave'].map(pilot_labels)
order_p = [pilot_labels[0], pilot_labels[1], pilot_labels[2]]
sns.boxplot(data=df_p, x='pilot_lbl', y='target_log_ezs', order=order_p,
            palette=[LIGHT_GRAY, CYAN, TEAL], width=0.52, showfliers=False, ax=axes[0])
sns.stripplot(data=df_p, x='pilot_lbl', y='target_log_ezs', order=order_p,
              color=NAVY, alpha=0.35, size=3.5, jitter=0.22, ax=axes[0])
for i, w in enumerate([0, 1, 2]):
    m_val = df.loc[df['pilot_3835r_wave'] == w, 'target_log_ezs'].mean()
    axes[0].scatter(i, m_val, color=AMBER, s=70, zorder=5, marker='D', label='Среднее' if i == 0 else None)
    axes[0].text(i + 0.14, m_val + 0.08, f'μ={m_val:.2f}', fontsize=9.5, fontweight='bold', color=AMBER)

p_h2a = mw_df.loc[mw_df['Сравнение'].str.startswith('H2a'), 'p_value'].values[0]
axes[0].set_title('Федеральные субсидии быстрых ЭЗС (Расп. № 3835-р)')
axes[0].set_xlabel('Статус субъекта РФ в пилотной программе')
axes[0].set_ylabel('target_log_ezs = ln(1 + число ЭЗС в 15 км)')
axes[0].text(0.03, 0.94, f'Манн–Уитни (1-я волна vs вне):\\np = {p_h2a:.2e}',
             transform=axes[0].transAxes, va='top', fontsize=9.5,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#F8FAFC', edgecolor=TEAL))
axes[0].legend(loc='upper right', frameon=True, facecolor='white')

# Правая панель — Транспортный налог
tax_labels = {0: 'Нет льготы\\n(n=' + str((df['tax_exemption_level']==0).sum()) + ')',
              1: 'Частичная / лимит л.с.\\n(n=' + str((df['tax_exemption_level']==1).sum()) + ')',
              2: 'Полная 0 ₽\\n(n=' + str((df['tax_exemption_level']==2).sum()) + ')'}
df_p['tax_lbl'] = df_p['tax_exemption_level'].map(tax_labels)
order_t = [tax_labels[0], tax_labels[1], tax_labels[2]]
sns.boxplot(data=df_p, x='tax_lbl', y='target_log_ezs', order=order_t,
            palette=[LIGHT_GRAY, '#F59E0B', NAVY], width=0.52, showfliers=False, ax=axes[1])
sns.stripplot(data=df_p, x='tax_lbl', y='target_log_ezs', order=order_t,
              color='#0F172A', alpha=0.35, size=3.5, jitter=0.22, ax=axes[1])
for i, lvl in enumerate([0, 1, 2]):
    m_val = df.loc[df['tax_exemption_level'] == lvl, 'target_log_ezs'].mean()
    axes[1].scatter(i, m_val, color=AMBER, s=70, zorder=5, marker='D')
    axes[1].text(i + 0.14, m_val + 0.08, f'μ={m_val:.2f}', fontsize=9.5, fontweight='bold', color=AMBER)

p_h2d = mw_df.loc[mw_df['Сравнение'].str.startswith('H2d'), 'p_value'].values[0]
p_h2e = mw_df.loc[mw_df['Сравнение'].str.startswith('H2e'), 'p_value'].values[0]
axes[1].set_title('Региональная льгота по транспортному налогу (2025–2026)')
axes[1].set_xlabel('Режим транспортного налога для электромобилей')
axes[1].set_ylabel('')
axes[1].text(0.03, 0.94, f'Манн–Уитни:\\nПолная vs нет: p = {p_h2d:.2e}\\nЧастичная vs нет: p = {p_h2e:.3f}',
             transform=axes[1].transAxes, va='top', fontsize=9.2,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#F8FAFC', edgecolor=NAVY))

fig.suptitle('Первичная проверка гипотезы H2: влияние правовых мер на насыщенность городов ЭЗС', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / '03_h2_legal_mann_whitney.png')
plt.show()
"""
)

md("## 4. Экономика владения в 8 субъектах ЮФО: эффект диапазонов тарифов 2026 г. и динамика цен")

code(
    """
# График 04: Стоимость 100 км пробега в 8 субъектах ЮФО (ДВС АИ-95 vs ЭМ 1/2/3 диапазон vs коммерческая ЭЗС)
ufo_tco = ufo.sort_values('cost_100km_ice_rub', ascending=False).copy()
x = np.arange(len(ufo_tco))
w = 0.21

fig, ax = plt.subplots(figsize=(14.5, 6.2))
b_ice = ax.bar(x - 1.5*w, ufo_tco['cost_100km_ice_rub'], width=w, color=NAVY, label='ДВС: АИ-95 (9 л / 100 км, Росстат 11.2026)')
b_t1 = ax.bar(x - 0.5*w, ufo_tco['cost_100km_ev_tier1_rub'], width=w, color=TEAL, label='ЭМ дома: 1-й диапазон тарифа (18 кВт·ч)')
b_t2 = ax.bar(x + 0.5*w, ufo_tco['cost_100km_ev_tier2_rub'].fillna(0), width=w, color=AMBER, label='ЭМ дома: 2-й диапазон тарифа (сверх порога)')
b_t3 = ax.bar(x + 1.5*w, ufo_tco['cost_100km_ev_tier3_rub'].fillna(0), width=w, color=RED, alpha=0.85, label='ЭМ дома: 3-й диапазон (максимальный)')

# Горизонтальные ориентиры: РФ (ДВС = 77.09*9 = 693.8 ₽) и коммерческая быстрая ЭЗС (20 ₽ * 18 = 360 ₽)
ax.axhline(360.0, color='#7C3AED', linestyle='--', linewidth=1.6, label='Быстрая коммерческая ЭЗС на Юге (~20 ₽/кВт·ч = 360 ₽)')
ax.axhline(77.09 * 9.0, color=GRAY, linestyle=':', linewidth=1.5, label='Средняя по РФ (ДВС АИ-95 = 694 ₽ / 100 км)')

for i, r in enumerate(ufo_tco.itertuples()):
    ax.text(i - 1.5*w, r.cost_100km_ice_rub + 18, f'{r.cost_100km_ice_rub:.0f} ₽', ha='center', va='bottom', fontsize=8.3, fontweight='bold', color=NAVY)
    ax.text(i - 0.5*w, r.cost_100km_ev_tier1_rub + 14, f'{r.cost_100km_ev_tier1_rub:.0f} ₽\\n({r.advantage_tier1_x:.1f}×)', ha='center', va='bottom', fontsize=8.0, color=TEAL, fontweight='bold')
    if pd.notna(r.cost_100km_ev_tier2_rub):
        ax.text(i + 0.5*w, r.cost_100km_ev_tier2_rub + 14, f'{r.cost_100km_ev_tier2_rub:.0f}', ha='center', va='bottom', fontsize=7.8, color=AMBER)
    if pd.notna(r.cost_100km_ev_tier3_rub):
        ax.text(i + 1.5*w, r.cost_100km_ev_tier3_rub + 14, f'{r.cost_100km_ev_tier3_rub:.0f}', ha='center', va='bottom', fontsize=7.8, color=RED)

short_ufo = []
for r in ufo_tco.itertuples():
    rn = r.region_name.replace('Республика ', 'Респ. ').replace(' область', ' обл.').replace('Краснодарский край', 'Краснодар. край')
    if pd.notna(r.elec_tier1_limit_kwh_month):
        short_ufo.append(f'{rn}\\n(1-й диап.: {int(r.elec_tier1_limit_kwh_month)} кВт·ч)')
    else:
        short_ufo.append(f'{rn}\\n(дифф. тариф)')
ax.set_xticks(x)
ax.set_xticklabels(short_ufo, fontsize=9)
ax.set_ylabel('Стоимость 100 км пробега, руб.')
ax.set_ylim(0, 1340)
ax.set_title('Экономика 100 км пробега в 8 субъектах ЮФО (ноябрь 2026 г.): ДВС vs ЭМ по диапазонам тарифов')
ax.legend(loc='upper right', frameon=True, facecolor='white', fontsize=8.8)

plt.tight_layout()
fig.savefig(FIG_DIR / '04_ufo_tco_tariff_tiers_2026.png')
plt.show()
"""
)

code(
    """
# График 05: Помесячная динамика АИ-95 и тарифов ЭЭ в ЮФО за январь–ноябрь 2026 г. (Росстат)
m_plot = ufo_monthly.copy()
m_plot['month_short'] = m_plot['month'].str.slice(5, 7) + '.26'

selected_series = [
    ('Российская Федерация', 'РФ в среднем', GRAY, '--', 2.0),
    ('Южный федеральный округ', 'ЮФО в среднем', NAVY, '-', 2.6),
    ('Республика Адыгея (Адыгея)', 'Республика Адыгея', AMBER, '-', 2.3),
    ('Краснодарский край', 'Краснодарский край', TEAL, '-', 2.1),
    ('Ростовская область', 'Ростовская область', CYAN, '-', 2.0),
    ('Республика Крым', 'Республика Крым', RED, '-', 2.1),
]

fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

for raw_name, label, col, ls, lw in selected_series:
    sub = m_plot[m_plot['territory_name'] == raw_name].sort_values('month')
    axes[0].plot(sub['month_short'], sub['ai95_rub_l'], label=label, color=col, linestyle=ls, linewidth=lw, marker='o', markersize=4.5)
    axes[1].plot(sub['month_short'], sub['elec_no_stove_min_rub_kwh'], label=label, color=col, linestyle=ls, linewidth=lw, marker='s', markersize=4.5)

axes[0].set_title('Динамика средней цены бензина АИ-95 в 2026 г.')
axes[0].set_xlabel('Месяц 2026 года')
axes[0].set_ylabel('Цена АИ-95, руб./л')
axes[0].legend(loc='upper left', frameon=True, facecolor='white', fontsize=8.8)

axes[1].axvline('10.26', color=RED, linestyle=':', linewidth=1.8, alpha=0.8)
axes[1].text('09.26', 8.75, 'Индексация тарифов\\nс 01.10.2026 →', color=RED, fontsize=8.8, ha='right', va='top', fontweight='bold')
axes[1].set_title('Динамика базового тарифа ЭЭ (1-й диапазон) в 2026 г.')
axes[1].set_xlabel('Месяц 2026 года')
axes[1].set_ylabel('Тариф на электроэнергию, руб./кВт·ч')
axes[1].set_ylim(4.5, 9.15)
axes[1].legend(loc='lower left', frameon=True, facecolor='white', fontsize=8.8)

fig.suptitle('Помесячная ценовая динамика в ЮФО за январь–ноябрь 2026 г. (первоисточник: Росстат)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / '05_ufo_monthly_prices_2026.png')
plt.show()
"""
)

md("## 5. Кейс «Республика Адыгея vs Краснодарский край» и геопространственная карта ЮФО (H3)")

code(
    """
# Кейс: Республика Адыгея vs Краснодарский край (единая тарифная зона 8.31 руб./кВт·ч, но разные правовые режимы)
ady = ufo[ufo['region_name'] == 'Республика Адыгея'].iloc[0]
krd = ufo[ufo['region_name'] == 'Краснодарский край'].iloc[0]

case_tbl = pd.DataFrame([
    ('Тариф ЭЭ (1-й / 2-й / 3-й диап.), ₽/кВт·ч', '8,31 / 11,70 / 17,84', '8,31 / 11,70 / 17,84'),
    ('Порог 1-го диапазона, кВт·ч/мес', '1 200', '1 200'),
    ('Средняя цена АИ-95 (11.2026), ₽/л', f\"{ady['reg_ai95_rub']:.2f}\", f\"{krd['reg_ai95_rub']:.2f}\"),
    ('Средняя T января / Солн. инсоляция', f\"{ady['mean_temp_jan_c']:+.1f} °C / {ady['mean_solar_kwh_m2']:.2f}\", f\"{krd['mean_temp_jan_c']:+.1f} °C / {krd['mean_solar_kwh_m2']:.2f}\"),
    ('Льгота по транспортному налогу', 'Нет (0)', '0 ₽ до 150 л.с. (1)'),
    ('Пилот субсидий быстрых ЭЗС (3835-р)', 'Расширение (1)', '1-я волна 2022 (2)'),
    ('Индекс правовых стимулов [0..1]', f\"{ady['legal_incentive_index']:.2f}\", f\"{krd['legal_incentive_index']:.2f}\"),
    ('Доля городского населения, %', f\"{ady['region_urban_share_pct']:.1f}%\", f\"{krd['region_urban_share_pct']:.1f}%\"),
    ('ВРП на душу населения (2024), тыс. ₽', f\"{ady['grp_per_capita_krub']:.0f}\", f\"{krd['grp_per_capita_krub']:.0f}\"),
    ('Автомобилей на 1 000 чел.', f\"{ady['cars_per_1000']:.1f}\", f\"{krd['cars_per_1000']:.1f}\"),
    ('ЭЗС в OSM (всего / быстрые DC)', f\"{int(ady['osm_ezs_total'])} / {int(ady['osm_ezs_dc_fast'])} (кластер Лаго-Наки)\", f\"{int(krd['osm_ezs_total'])} / {int(krd['osm_ezs_dc_fast'])} (2Chargers: ~414–492)\"),
], columns=['Показатель', 'Республика Адыгея', 'Краснодарский край'])
display(case_tbl)

# График 06: Сравнительный профиль Адыгеи и Краснодарского края + структура локаций ЭЗС
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), gridspec_kw={'width_ratios': [1.2, 1.0]})

metrics_cmp = [
    ('Индекс правовых стимулов', ady['legal_incentive_index'], krd['legal_incentive_index'], 1.0),
    ('ВРП на душу (от макс. ЮФО)', ady['grp_per_capita_krub'] / ufo['grp_per_capita_krub'].max(), krd['grp_per_capita_krub'] / ufo['grp_per_capita_krub'].max(), 1.0),
    ('Доходы (от макс. ЮФО)', ady['avg_income_rub'] / ufo['avg_income_rub'].max(), krd['avg_income_rub'] / ufo['avg_income_rub'].max(), 1.0),
    ('Урбанизация (доля)', ady['region_urban_share_pct'] / 100.0, krd['region_urban_share_pct'] / 100.0, 1.0),
    ('Автомобилизация (от макс. ЮФО)', ady['cars_per_1000'] / ufo['cars_per_1000'].max(), krd['cars_per_1000'] / ufo['cars_per_1000'].max(), 1.0),
    ('Тариф ЭЭ (от макс. ЮФО)', ady['reg_elec_tariff_rub'] / ufo['reg_elec_tariff_rub'].max(), krd['reg_elec_tariff_rub'] / ufo['reg_elec_tariff_rub'].max(), 1.0),
    ('Солн. инсоляция (от макс. ЮФО)', ady['mean_solar_kwh_m2'] / ufo['mean_solar_kwh_m2'].max(), krd['mean_solar_kwh_m2'] / ufo['mean_solar_kwh_m2'].max(), 1.0),
]
labels_c = [m[0] for m in metrics_cmp]
v_ady = [m[1] * 100 for m in metrics_cmp]
v_krd = [m[2] * 100 for m in metrics_cmp]
y_c = np.arange(len(labels_c))
h_c = 0.36
axes[0].barh(y_c - h_c/2, v_ady, height=h_c, color=AMBER, label='Республика Адыгея')
axes[0].barh(y_c + h_c/2, v_krd, height=h_c, color=TEAL, label='Краснодарский край')
for i, (va, vk) in enumerate(zip(v_ady, v_krd)):
    axes[0].text(va + 1.5, i - h_c/2, f'{va:.0f}%', va='center', fontsize=8.8, color=AMBER, fontweight='bold')
    axes[0].text(vk + 1.5, i + h_c/2, f'{vk:.0f}%', va='center', fontsize=8.8, color=TEAL, fontweight='bold')
axes[0].set_yticks(y_c)
axes[0].set_yticklabels(labels_c)
axes[0].set_xlim(0, 122)
axes[0].set_xlabel('Нормированный уровень показателя (% от максимума ЮФО / шкалы)')
axes[0].set_title('Кейс «Адыгея vs Краснодарский край»\\n(единый тариф 8,31 ₽, разное право)', fontsize=12)
axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, facecolor='white')

# Правая панель: ЭЗС на 100 обычных АЗС в ключевых городах ЮФО (электрификация заправочной сети)
ufo_cities_key = df[df['city_name'].isin([
    'Сочи', 'Волгоград', 'Анапа', 'Краснодар', 'Волжский', 'Новороссийск',
    'Ростов-на-Дону', 'Севастополь', 'Симферополь', 'Майкоп', 'Астрахань', 'Элиста'
])].sort_values('ezs_per_100_fuel', ascending=True)
bar_c2 = [AMBER if c == 'Майкоп' else (TEAL if r == 'Краснодарский край' else NAVY)
          for c, r in zip(ufo_cities_key['city_name'], ufo_cities_key['region_name'])]
bars_r = axes[1].barh(ufo_cities_key['city_name'], ufo_cities_key['ezs_per_100_fuel'], color=bar_c2, alpha=0.9)
for bar, val, cnt, fuel in zip(bars_r, ufo_cities_key['ezs_per_100_fuel'], ufo_cities_key['ezs_count_15km'], ufo_cities_key['fuel_stations_15km']):
    axes[1].text(val + 0.6, bar.get_y() + bar.get_height()/2, f'{val:.1f} ({int(cnt)}/{int(fuel)})', va='center', fontsize=8.8)
axes[1].set_xlim(0, ufo_cities_key['ezs_per_100_fuel'].max() * 1.32)
axes[1].set_xlabel('Число ЭЗС на 100 обычных АЗС (в радиусе 15 км, OSM)')
axes[1].set_title('Электрификация заправочной сети\\nключевых городов ЮФО', fontsize=12)

plt.tight_layout(w_pad=3.2)
fig.savefig(FIG_DIR / '06_adygea_vs_krasnodar_case.png')
plt.show()
"""
)

code(
    """
# График 07: Геопространственная карта ЮФО (96 городов, 103 реальные ЭЗС, коридор М-4 «Дон»)
import sys
sys.path.insert(0, str(ROOT / 'src'))
from build_processed_datasets import M4_DON_WAYPOINTS

fig, ax = plt.subplots(figsize=(13.5, 7.6))

# Города ЮФО (96)
ufo_c = df[df['is_ufo'] == 1].copy()
ax.scatter(
    ufo_c['lon'], ufo_c['lat'],
    s=np.clip(ufo_c['population'] / 4500, 18, 280),
    color='#CBD5E1', edgecolor=NAVY, linewidth=0.8, alpha=0.8,
    label='Города ЮФО (размер ~ население, n=96)', zorder=2
)

# Трасса М-4 «Дон» (южный сегмент в пределах ЮФО)
m4_south = [(lat, lon) for lat, lon in M4_DON_WAYPOINTS if lat <= 50.2]
ax.plot(
    [lon for _, lon in m4_south], [lat for lat, _ in m4_south],
    color=AMBER, linewidth=2.8, linestyle='-', alpha=0.85,
    label='Федеральный коридор М-4 «Дон»', zorder=3
)

# Реальные ЭЗС ЮФО (AC и быстрые DC)
ac_pts = ezs_ufo[ezs_ufo['is_dc_fast'] == 0]
dc_pts = ezs_ufo[ezs_ufo['is_dc_fast'] == 1]
ax.scatter(ac_pts['lon'], ac_pts['lat'], s=42, color=CYAN, edgecolor='white', linewidth=0.5, alpha=0.9, label=f'ЭЗС AC / прочие (OSM, n={len(ac_pts)})', zorder=4)
ax.scatter(dc_pts['lon'], dc_pts['lat'], s=68, color=TEAL, marker='^', edgecolor='white', linewidth=0.6, alpha=0.95, label=f'Быстрые ЭЗС DC (OSM, n={len(dc_pts)})', zorder=5)

# Подписи ключевых городов ЮФО + кластер Лаго-Наки
annot_cities = {
    'Майкоп': (0.18, 0.14, AMBER, 'Майкоп (0 в 15 км;\\n4 DC южнее — Лаго-Наки)'),
    'Краснодар': (-1.15, 0.16, NAVY, 'Краснодар'),
    'Сочи': (0.18, -0.18, NAVY, 'Сочи'),
    'Ростов-на-Дону': (-1.45, 0.18, NAVY, 'Ростов-на-Дону'),
    'Волгоград': (0.20, 0.12, NAVY, 'Волгоград (25 ЭЗС)'),
    'Астрахань': (-0.95, 0.22, RED, 'Астрахань (0 ЭЗС)'),
    'Элиста': (0.18, 0.12, RED, 'Элиста (0 ЭЗС)'),
    'Симферополь': (0.15, 0.14, NAVY, 'Симферополь'),
    'Севастополь': (-0.65, -0.32, NAVY, 'Севастополь'),
    'Новороссийск': (-1.15, -0.22, NAVY, 'Новороссийск'),
}
for cname, (dx, dy, col, lbl) in annot_cities.items():
    row = ufo_c[ufo_c['city_name'] == cname]
    if len(row) == 0:
        continue
    r = row.iloc[0]
    ax.annotate(
        lbl, xy=(r['lon'], r['lat']), xytext=(r['lon'] + dx, r['lat'] + dy),
        fontsize=8.8, fontweight='bold', color=col,
        arrowprops=dict(arrowstyle='->', color=col, lw=0.9, alpha=0.75),
        bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor=col, alpha=0.88),
        zorder=6
    )

ax.set_xlim(32.2, 49.4)
ax.set_ylim(43.2, 50.6)
ax.set_xlabel('Долгота (° в.д.)')
ax.set_ylabel('Широта (° с.ш.)')
ax.set_title('Пространственная карта ЮФО: 96 городов, реальные ЭЗС (OSM) и коридор М-4 «Дон»')
ax.legend(loc='upper left', frameon=True, facecolor='white', fontsize=9.2)

plt.tight_layout()
fig.savefig(FIG_DIR / '07_ufo_geo_map_ezs_m4.png')
plt.show()
"""
)

md("## 6. Климатический парадокс и потенциал солнечных ЭЗС в ЮФО (NASA POWER)")

code(
    """
# График 08: Климат (T января) и солнечная инсоляция (NASA POWER) vs насыщенность ЭЗС по 399 городам РФ
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)

non_ufo = df[df['is_ufo'] == 0]
only_ufo = df[df['is_ufo'] == 1]

# Левая панель: Средняя температура января vs target_log_ezs
axes[0].scatter(non_ufo['temp_jan_mean_c'], non_ufo['target_log_ezs'], color=NAVY, alpha=0.45, s=38, label='Прочие города РФ (n=303)')
axes[0].scatter(only_ufo['temp_jan_mean_c'], only_ufo['target_log_ezs'], color=TEAL, edgecolor='white', linewidth=0.5, alpha=0.9, s=55, label='Города ЮФО (n=96)')
rho_t, p_t = stats.spearmanr(df['temp_jan_mean_c'], df['target_log_ezs'])
axes[0].set_title(f'Зимний климат vs ЭЗС (Спирмен ρ = {rho_t:+.2f}, p = {p_t:.3f})')
axes[0].set_xlabel('Средняя температура января (NASA POWER 1991–2020), °C')
axes[0].set_ylabel('target_log_ezs = ln(1 + число ЭЗС в 15 км)')
axes[0].axvline(0, color=AMBER, linestyle='--', linewidth=1.2, alpha=0.8)
axes[0].text(0.4, 5.3, 'Мягкая зима\\n(> 0 °C)', fontsize=8.8, color=AMBER, fontweight='bold')

# Подписи показательных городов
spots_left = [
    ('Москва', -4, 0.12), ('Казань', -5.5, 0.12), ('Санкт-Петербург', 1.5, 0.08),
    ('Волгоград', -6.5, 0.25), ('Краснодар', -2.5, 0.35), ('Сочи', -4.5, -0.35),
    ('Майкоп', -6.0, 0.35), ('Астрахань', -8.0, 0.45)
]
for cname, dx, dy in spots_left:
    sub = df[df['city_name'] == cname]
    if len(sub):
        r = sub.iloc[0]
        axes[0].annotate(cname, xy=(r['temp_jan_mean_c'], r['target_log_ezs']),
                         xytext=(r['temp_jan_mean_c'] + dx, r['target_log_ezs'] + dy),
                         fontsize=8.5, fontweight='bold', color='#0F172A',
                         arrowprops=dict(arrowstyle='->', lw=0.8, color=GRAY))
axes[0].legend(loc='upper left', frameon=True, facecolor='white')

# Правая панель: Солнечная инсоляция vs target_log_ezs
axes[1].scatter(non_ufo['solar_irradiance_kwh_m2_day'], non_ufo['target_log_ezs'], color=NAVY, alpha=0.45, s=38, label='Прочие города РФ (n=303)')
axes[1].scatter(only_ufo['solar_irradiance_kwh_m2_day'], only_ufo['target_log_ezs'], color=TEAL, edgecolor='white', linewidth=0.5, alpha=0.9, s=55, label='Города ЮФО (n=96)')
rho_s, p_s = stats.spearmanr(df['solar_irradiance_kwh_m2_day'], df['target_log_ezs'])
axes[1].set_title(f'Солнечная инсоляция vs ЭЗС (Спирмен ρ = {rho_s:+.2f}, p = {p_s:.3f})')
axes[1].set_xlabel('Среднегодовая солнечная инсоляция (NASA POWER), кВт·ч/м²/день')
axes[1].axvspan(3.65, 4.10, color=AMBER, alpha=0.10, label='Зона макс. ВИЭ-потенциала ЮФО (>3,65)')

spots_right = [
    ('Москва', 0.16, -0.05), ('Волгоград', -0.34, 0.25), ('Краснодар', -0.32, 0.35),
    ('Майкоп', -0.45, 0.30), ('Элиста', -0.22, 0.65), ('Севастополь', -0.38, 0.55)
]
for cname, dx, dy in spots_right:
    sub = df[df['city_name'] == cname]
    if len(sub):
        r = sub.iloc[0]
        axes[1].annotate(cname, xy=(r['solar_irradiance_kwh_m2_day'], r['target_log_ezs']),
                         xytext=(r['solar_irradiance_kwh_m2_day'] + dx, r['target_log_ezs'] + dy),
                         fontsize=8.5, fontweight='bold', color='#0F172A',
                         arrowprops=dict(arrowstyle='->', lw=0.8, color=GRAY))
axes[1].legend(loc='upper left', frameon=True, facecolor='white', fontsize=8.8)

fig.suptitle('Климатический парадокс: ЮФО лидирует по климату и солнцу, но уступает по ЭЗС (в поддержку H1 и H3)', fontsize=13.5, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / '08_climate_solar_vs_ezs.png')
plt.show()
"""
)

md(
    """
## 7. Сводка ключевых выводов EDA (для перехода к Этапу 3 — ML и 5 нейросетей)

1. **По гипотезе H1 (первичная проверка):** корреляции Спирмена с `target_log_ezs` подтверждают доминирование **масштаба города, правовых и экономических факторов** над чисто климатическими и тарифными:
   - Наиболее сильные положительные связи — `fuel_stations_15km`, `log_population`, `legal_incentive_index`, `pilot_3835r_wave`, `avtodor_toll_region`, `tax_exemption_level`, `region_urban_share_pct`, `avg_income_rub`.
   - Климатические показатели (`temp_jan_mean_c`, `solar_irradiance_kwh_m2_day`) имеют слабую или даже отрицательную корреляцию с текущим распределением ЭЗС в РФ — тёплые южные города отстают от столичных и промышленных центров.
2. **По гипотезе H2 (критерий Манна–Уитни):** участие региона в **1-й волне федеральной программы субсидирования быстрых ЭЗС (Распоряжение № 3835-р)** и наличие коридоров **«Автодор» / М-4 «Дон»** статистически высокозначимо повышают насыщенность городов ЭЗС; при этом эффект 1-й волны 3835-р и полных налоговых льгот чётко прослеживается на кросс-региональной выборке, тогда как частичные налоговые льготы (с порогом ≤ 150 л.с., как в Краснодарском крае и Волгоградской области) дают существенно более слабый эффект.
3. **По гипотезе H3 (ЮФО и кейс Адыгеи):**
   - Внутри ЮФО выявлен экстремальный экономический разброс: в **Крыму и Севастополе** при цене АИ-95 `121,2–129,3 ₽/л` и тарифе ЭЭ `5,45–5,71 ₽/кВт·ч` домашняя зарядка выгоднее ДВС в **11,1–11,3 раза**, но узкий 1-й диапазон (`150 кВт·ч/мес`) мгновенно переводит владельца во 2-й/3-й диапазон; аналогичный эффект «тарифного порога» (`400 кВт·ч/мес`) бьёт по домашней зарядке в **Ростовской области**.
   - В паре **«Республика Адыгея vs Краснодарский край»** при идентичном тарифе (`8,31 ₽/кВт·ч`, порог `1 200 кВт·ч`) и климате решающим оказывается правовой и агломерационный разрыв: в Адыгее 0 ЭЗС в 15 км от Майкопа и Адыгейска, а все 4 быстрые DC-станции республики в OSM вынесены в горный туристический кластер (Каменномостский / Даховская / Лаго-Наки).
   - **Астраханская область и Республика Калмыкия** (вне пилота 3835-р и без налоговых льгот) образуют выраженные «белые пятна» ЮФО несмотря на максимальную солнечную инсоляцию (`>3,7 кВт·ч/м²/день`).
"""
)

nb.cells = cells
nbf.write(nb, NB_PATH)
print(f"Created {NB_PATH} with {len(cells)} cells.")

"""
Генерация публикационных графиков Этапа 3 (09_ — 15_) в едином стиле eda-chart-style (300 DPI).

Графики сохраняются в outputs/figures/:
  09_llm_benchmark_comparison.png         — Сравнение 6 нейросетей и 3 мета-ансамблей (H4)
  10_llm_error_correlation_and_weights.png — Корреляция ошибок 6 ИИ и веса мета-ансамбля (H4)
  11_h1_ablation_study.png                — Абляционный тест H1 (Энергетика vs +Масштаб/+Экономика/+Право)
  12_shap_summary_and_groups.png          — OOF TreeSHAP: Топ-15 признаков и групповой вклад (H1)
  13_h2_legal_pdp_and_shap.png            — Правовые рычаги: PDP и SHAP (3835-р vs налог, H2)
  14_h3_ufo_oof_residuals.png             — Инфраструктурный разрыв городов ЮФО (OOF-остатки, H3)
  15_h3_ufo_city_clusters.png             — Кластеризация 96 городов ЮФО (K=5, PCA + профили, H3)

Запуск из корня проекта:
    .venv\\Scripts\\python.exe src\\plot_stage3_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"
FIG_DIR = ROOT_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Палитра eda-chart-style (совместима со стилем АГУ)
NAVY = "#1B365D"
TEAL = "#008B8B"
SKY = "#0EA5E9"
AMBER = "#D97706"
CRIMSON = "#DC2626"
GREEN = "#15803D"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"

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
    "savefig.facecolor": "white",
})


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = FIG_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out.relative_to(ROOT_DIR)}")


# ---------------------------------------------------------------------------
# 09. Сравнение 6 нейросетей и 3 мета-ансамблей (H4)
# ---------------------------------------------------------------------------
def plot_09_llm_benchmark() -> None:
    df = pd.read_csv(METRICS_DIR / "benchmark_summary.csv")

    pretty_names = {
        "Gemini": "Gemini (CatBoost Hurdle)",
        "Claude": "Claude (CB+ET+Ridge Hurdle)",
        "DeepSeek": "DeepSeek (LogReg/Ridge+LGBM)",
        "GPT": "GPT (CatBoost+ET Hurdle)",
        "GigaChat": "GigaChat (EN+LGBM Hurdle)",
        "Kimi": "Kimi (Huber+LGBM+CB Hurdle)",
        "Ensemble_Simple_Blend": "Ансамбль: Simple Blend",
        "Ensemble_Weighted_Blend": "Ансамбль: Weighted Blend (L2)",
        "Ensemble_RidgeCV_Stacking": "Ансамбль: RidgeCV Stacking",
    }

    # Упорядочиваем: сначала одиночные по KFold RMSE, затем 3 мета-ансамбля
    df["is_ens"] = df["model_name"].str.startswith("Ensemble_")
    singles = df[~df["is_ens"]].sort_values("kfold_rmse", ascending=True)
    ensembles = df[df["is_ens"]].sort_values("kfold_rmse", ascending=True)
    ordered = pd.concat([singles, ensembles], ignore_index=True)
    ordered["label"] = ordered["model_name"].map(lambda x: pretty_names.get(x, x))

    y_pos = np.arange(len(ordered))
    h = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), sharey=True)
    fig.subplots_adjust(wspace=0.14, bottom=0.22)

    # Левая панель: RMSE (KFold vs GroupKFold)
    kf_colors = [AMBER if e else NAVY for e in ordered["is_ens"]]
    gkf_colors = ["#F59E0B" if e else TEAL for e in ordered["is_ens"]]

    b1 = ax1.barh(y_pos - h / 2, ordered["kfold_rmse"], height=h, color=kf_colors, alpha=0.92, label="KFold (5 фолдов)")
    b2 = ax1.barh(y_pos + h / 2, ordered["group_rmse"], height=h, color=gkf_colors, alpha=0.82, hatch="//", edgecolor="white", label="GroupKFold (по регионам)")

    ax1.axhline(len(singles) - 0.5, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered["label"], fontsize=10)
    ax1.invert_yaxis()
    ax1.set_xlabel("RMSE (лог-шкала ЭЗС; ниже = лучше)")
    ax1.set_title("Ошибка RMSE: 6 нейросетей vs 3 мета-ансамбля", pad=12)
    ax1.set_xlim(0.45, 0.84)
    ax1.grid(axis="x", alpha=0.3, linestyle="--")
    ax1.grid(axis="y", visible=False)

    for bar in b1:
        w = bar.get_width()
        ax1.text(w + 0.006, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color=NAVY)
    for bar in b2:
        w = bar.get_width()
        ax1.text(w + 0.006, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.5, color="#0F5257")

    leg1 = [
        mpatches.Patch(color=NAVY, label="Одиночная ИИ — KFold(5)"),
        mpatches.Patch(color=TEAL, hatch="//", label="Одиночная ИИ — GroupKFold(5)"),
        mpatches.Patch(color=AMBER, label="Мета-ансамбль — KFold(5)"),
        mpatches.Patch(color="#F59E0B", hatch="//", label="Мета-ансамбль — GroupKFold(5)"),
    ]
    ax1.legend(
        handles=leg1,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.8,
        frameon=True,
        facecolor="white",
    )

    # Правая панель: MAE и MedAE (KFold) — где RidgeCV Stacking побеждает все одиночные
    b3 = ax2.barh(y_pos - h / 2, ordered["kfold_mae"], height=h, color=kf_colors, alpha=0.92)
    b4 = ax2.barh(y_pos + h / 2, ordered["kfold_medae"], height=h, color=[GREEN if e else SKY for e in ordered["is_ens"]], alpha=0.85)

    ax2.axhline(len(singles) - 0.5, color=SLATE, linestyle=":", linewidth=1.2)
    ax2.set_xlabel("MAE и MedAE на KFold(5) (ниже = лучше)")
    ax2.set_title("Типичная ошибка (MAE / MedAE): победа стекинга", pad=12)
    ax2.set_xlim(0.20, 0.55)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")
    ax2.grid(axis="y", visible=False)

    for bar in b3:
        w = bar.get_width()
        ax2.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color=NAVY)
    for bar in b4:
        w = bar.get_width()
        ax2.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.5, color="#0369A1")

    leg2 = [
        mpatches.Patch(color=NAVY, label="MAE (одиночная модель)"),
        mpatches.Patch(color=SKY, label="MedAE (одиночная модель)"),
        mpatches.Patch(color=AMBER, label="MAE (мета-ансамбль)"),
        mpatches.Patch(color=GREEN, label="MedAE (мета-ансамбль)"),
    ]
    ax2.legend(
        handles=leg2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.8,
        frameon=True,
        facecolor="white",
    )

    fig.suptitle(
        "Бенчмарк 6 независимых нейросетей и мета-ансамбля (399 городов РФ, 37 чистых признаков, H4)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, "09_llm_benchmark_comparison.png")


# ---------------------------------------------------------------------------
# 10. Корреляция ошибок 6 нейросетей и веса мета-ансамбля (H4)
# ---------------------------------------------------------------------------
def plot_10_error_corr_and_weights() -> None:
    corr = pd.read_csv(METRICS_DIR / "llm_error_corr_kfold.csv", index_col=0)
    weights = pd.read_csv(METRICS_DIR / "ensemble_weights.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # Левая панель: матрица корреляции остатков
    mat = corr.to_numpy(dtype=float)
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.84, vmax=1.0)
    ax1.set_xticks(np.arange(len(corr.columns)))
    ax1.set_yticks(np.arange(len(corr.index)))
    ax1.set_xticklabels(corr.columns, rotation=28, ha="right", fontsize=10)
    ax1.set_yticklabels(corr.index, fontsize=10)
    ax1.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val >= 0.945 else NAVY
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Корреляция Пирсона остатков (r)", fontsize=10)
    ax1.set_title("Корреляция ошибок 6 нейросетей (KFold-5)", pad=12)

    # Правая панель: OOF-веса регуляризованного Weighted Blend (KFold vs GroupKFold)
    x = np.arange(len(weights))
    w = 0.36
    b1 = ax2.bar(
        x - w / 2,
        weights["wblend_kfold_mean"] * 100.0,
        width=w,
        yerr=weights["wblend_kfold_std"] * 100.0,
        capsize=4,
        color=NAVY,
        alpha=0.9,
        label="KFold(5)",
    )
    b2 = ax2.bar(
        x + w / 2,
        weights["wblend_group_mean"] * 100.0,
        width=w,
        yerr=weights["wblend_group_std"] * 100.0,
        capsize=4,
        color=TEAL,
        alpha=0.88,
        label="GroupKFold(5 по регионам)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(weights["model"], fontsize=10)
    ax2.set_ylabel("Вес модели в мета-ансамбле, %")
    ax2.set_ylim(0, 46)
    ax2.set_title("Распределение OOF-весов (Weighted Blend + L2)", pad=12)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    kf_errs = (weights["wblend_kfold_std"] * 100.0).to_numpy()
    gkf_errs = (weights["wblend_group_std"] * 100.0).to_numpy()
    for bar, err in zip(b1, kf_errs):
        h_val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h_val + err + 0.9, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    for bar, err in zip(b2, gkf_errs):
        h_val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h_val + err + 0.9, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0F5257")

    fig.suptitle(
        "Анализ разнообразия ошибок и вклада 6 нейросетей в итоговый мета-ансамбль (H4)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "10_llm_error_correlation_and_weights.png")


# ---------------------------------------------------------------------------
# 11. Абляционный тест гипотезы H1
# ---------------------------------------------------------------------------
def plot_11_h1_ablation() -> None:
    df = pd.read_csv(METRICS_DIR / "h1_ablation_study.csv")
    short_map = {
        "Набор A: Только энергетика и климат": "Набор A:\nЭнергетика\nи климат\n(9)",
        "Набор B: Энергетика/климат + масштаб города": "Набор B:\n+ Масштаб\nгорода\n(18)",
        "Набор B + Экономика": "Набор B\n+ Экономика\nи TCO\n(29)",
        "Набор B + Право": "Набор B\n+ Правовые\nстимулы\n(26)",
        "Набор C: Полный (+ Экономика и Право)": "Набор C:\nПолный\nнабор\n(37)",
    }

    cb = df[df["algorithm"] == "CatBoostRegressor"].copy().reset_index(drop=True)
    et = df[df["algorithm"] == "ExtraTreesRegressor"].copy().reset_index(drop=True)
    labels = [short_map[s] for s in cb["feature_set"]]
    x = np.arange(len(labels))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0))
    fig.subplots_adjust(wspace=0.22)

    # Левая панель: KFold(5) R2 и RMSE (R2 сверху, RMSE белым внутри столбца — без наложений)
    b1 = ax1.bar(x - w / 2, cb["kfold_r2"], width=w, color=NAVY, alpha=0.92, label="CatBoostRegressor")
    b2 = ax1.bar(x + w / 2, et["kfold_r2"], width=w, color=TEAL, alpha=0.88, label="ExtraTreesRegressor")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Коэффициент детерминации R² (выше = лучше)")
    ax1.set_ylim(0.0, 0.88)
    ax1.set_title("KFold(5): прирост R² при добавлении блоков признаков", pad=12)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)

    for i, bar in enumerate(b1):
        val = bar.get_height()
        rmse = cb.loc[i, "kfold_rmse"]
        cx = bar.get_x() + bar.get_width() / 2
        ax1.text(cx, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=NAVY)
        ax1.text(cx, val * 0.55, f"{rmse:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", rotation=90)
    for i, bar in enumerate(b2):
        val = bar.get_height()
        rmse = et.loc[i, "kfold_rmse"]
        cx = bar.get_x() + bar.get_width() / 2
        ax1.text(cx, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.6, color="#0F5257")
        ax1.text(cx, val * 0.55, f"{rmse:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", rotation=90)

    # Правая панель: GroupKFold(5) R2 и RMSE
    b3 = ax2.bar(x - w / 2, cb["group_r2"], width=w, color=NAVY, alpha=0.92, label="CatBoostRegressor")
    b4 = ax2.bar(x + w / 2, et["group_r2"], width=w, color=TEAL, alpha=0.88, label="ExtraTreesRegressor")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("Коэффициент детерминации R² (выше = лучше)")
    ax2.set_ylim(0.0, 0.82)
    ax2.set_title("GroupKFold(5 по регионам): пространственная устойчивость", pad=12)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)

    for i, bar in enumerate(b3):
        val = bar.get_height()
        rmse = cb.loc[i, "group_rmse"]
        cx = bar.get_x() + bar.get_width() / 2
        ax2.text(cx, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=NAVY)
        ax2.text(cx, val * 0.55, f"{rmse:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", rotation=90)
    for i, bar in enumerate(b4):
        val = bar.get_height()
        rmse = et.loc[i, "group_rmse"]
        cx = bar.get_x() + bar.get_width() / 2
        ax2.text(cx, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.6, color="#0F5257")
        ax2.text(cx, val * 0.55, f"{rmse:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", rotation=90)

    fig.suptitle(
        "Абляционный тест (гипотеза H1): сверху указан R², внутри столбца — ошибка RMSE",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "11_h1_ablation_study.png")


# ---------------------------------------------------------------------------
# 12. OOF TreeSHAP: Топ-15 признаков и групповой вклад (H1)
# ---------------------------------------------------------------------------
def plot_12_shap_summary_and_groups() -> None:
    feat_df = pd.read_csv(METRICS_DIR / "shap_feature_importance.csv")
    grp_df = pd.read_csv(METRICS_DIR / "shap_group_importance.csv")

    grp_colors = {
        "city_scale_geo": NAVY,
        "economy": TEAL,
        "legal": AMBER,
        "energy_climate": SLATE,
    }

    top15 = feat_df.head(15).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.40)

    # Левая панель: Топ-15 признаков
    y_pos = np.arange(len(top15))
    colors = [grp_colors[g] for g in top15["group"]]
    bars = ax1.barh(y_pos, top15["mean_abs_shap"], color=colors, alpha=0.92, height=0.70)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top15["feature_ru"], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Средний абсолютный вклад mean(|SHAP|) в ln(1 + ЭЗС)")
    ax1.set_title("Топ-15 признаков по честному OOF TreeSHAP", pad=12)
    ax1.set_xlim(0, top15["mean_abs_shap"].max() * 1.24)
    ax1.grid(axis="y", visible=False)

    for i, bar in enumerate(bars):
        w_val = bar.get_width()
        rho = top15.loc[i, "direction_spearman"]
        sign = "+" if rho >= 0.15 else ("−" if rho <= -0.15 else "±")
        pct = top15.loc[i, "share_pct"]
        ax1.text(w_val + 0.008, bar.get_y() + bar.get_height() / 2, f"{w_val:.3f} ({pct:.1f}%, {sign})", va="center", ha="left", fontsize=8.5, fontweight="bold", color=NAVY)

    legend_handles = [
        mpatches.Patch(color=NAVY, label="Масштаб города и география"),
        mpatches.Patch(color=TEAL, label="Экономика и TCO"),
        mpatches.Patch(color=AMBER, label="Правовые стимулы"),
        mpatches.Patch(color=SLATE, label="Энергетика и климат"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=9, frameon=True, facecolor="white")

    # Правая панель: групповой вклад + прямое сравнение «Экономика + Право» vs «Энергетика и климат»
    order_keys = ["city_scale_geo", "economy", "energy_climate", "legal"]
    g_ord = grp_df.set_index("group").loc[order_keys].reset_index()

    econ_legal_share = float(
        grp_df.loc[grp_df["group"].isin(["economy", "legal"]), "share_pct"].sum()
    )
    energy_share = float(
        grp_df.loc[grp_df["group"] == "energy_climate", "share_pct"].sum()
    )

    y_g = np.arange(len(g_ord))
    g_bars = ax2.barh(
        y_g,
        g_ord["share_pct"],
        color=[grp_colors[g] for g in g_ord["group"]],
        alpha=0.92,
        height=0.58,
    )
    ax2.set_yticks(y_g)
    ax2.set_yticklabels(
        [f"{r.group_ru}\n({r.n_features} призн.)" for r in g_ord.itertuples()],
        fontsize=10,
    )
    ax2.invert_yaxis()
    ax2.set_xlabel("Доля в суммарном |SHAP|, %")
    ax2.set_xlim(0, 76)
    ax2.set_title("Суммарный вклад тематических групп (H1)", pad=12)
    ax2.grid(axis="y", visible=False)

    for bar, row in zip(g_bars, g_ord.itertuples()):
        w_val = bar.get_width()
        ax2.text(w_val + 1.2, bar.get_y() + bar.get_height() / 2, f"{w_val:.1f}%", va="center", ha="left", fontsize=10.5, fontweight="bold", color=NAVY)

    # Информационная выноска-доказательство H1
    ratio = econ_legal_share / energy_share
    box_text = (
        f"Проверка гипотезы H1:\n"
        f"• Экономика + Право = {econ_legal_share:.1f}%\n"
        f"• Энергетика и климат = {energy_share:.1f}%\n"
        f"→ Вклад экономики и права в {ratio:.2f}× выше!"
    )
    ax2.text(
        0.96,
        0.10,
        box_text,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#FEF3C7", edgecolor=AMBER, linewidth=1.3),
        color="#1E293B",
    )

    fig.suptitle(
        "Интерпретация факторов развития ЭЗС в 399 городах РФ (Out-of-Fold TreeSHAP, CatBoost)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, "12_shap_summary_and_groups.png")


# ---------------------------------------------------------------------------
# 13. Правовые рычаги: PDP и SHAP (гипотеза H2)
# ---------------------------------------------------------------------------
def plot_13_h2_legal_pdp_and_shap() -> None:
    pdp = pd.read_csv(METRICS_DIR / "h2_legal_pdp.csv")
    shap_df = pd.read_csv(METRICS_DIR / "shap_feature_importance.csv")
    legal_shap = shap_df[shap_df["group"] == "legal"].sort_values("mean_abs_shap", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 9.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.58)

    # (0, 0) PDP: Программа субсидий 3835-р
    ax = axes[0, 0]
    sub = pdp[pdp["feature"] == "pilot_3835r_wave"].sort_values("grid_value")
    x_lbl = ["0: Вне\nпрограммы", "1: Расширение\n(2023–2024)", "2: 1-я волна\n(с 2022 г.)"]
    x_idx = np.arange(len(sub))
    ax.plot(x_idx, sub["pdp_mean"], marker="o", linewidth=2.6, markersize=8, color=NAVY)
    ax.fill_between(x_idx, sub["pdp_mean"] - sub["pdp_std"], sub["pdp_mean"] + sub["pdp_std"], color=SKY, alpha=0.22, label="±1 std по 5 фолдам")
    for xi, r in zip(x_idx, sub.itertuples()):
        ax.text(xi, r.pdp_mean + r.pdp_std + 0.008, f"{r.pdp_mean:.3f}\n({r.pdp_ezs_equiv:.2f} ЭЗС)", ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbl, fontsize=9.5)
    ax.set_xlim(-0.32, 2.32)
    ax.set_ylim(0.70, 0.96)
    ax.set_ylabel("Средний прогноз ln(1 + ЭЗС)")
    ax.set_title("PDP: Федеральная субсидия 3835-р (эффект +0,121)", pad=10)
    ax.legend(loc="upper left", fontsize=8.5)

    # (0, 1) PDP: Налоговая льгота по транспортному налогу
    ax = axes[0, 1]
    sub = pdp[pdp["feature"] == "tax_exemption_level"].sort_values("grid_value")
    x_lbl = ["0: Нет льготы\n(общие основания)", "1: Частичная\n(лимит л.с. / 50%)", "2: Полная\n(0 ₽ без лимита)"]
    x_idx = np.arange(len(sub))
    ax.plot(x_idx, sub["pdp_mean"], marker="s", linewidth=2.6, markersize=8, color=TEAL)
    ax.fill_between(x_idx, sub["pdp_mean"] - sub["pdp_std"], sub["pdp_mean"] + sub["pdp_std"], color=TEAL, alpha=0.18, label="±1 std по 5 фолдам")
    for xi, r in zip(x_idx, sub.itertuples()):
        ax.text(xi, r.pdp_mean + r.pdp_std + 0.008, f"{r.pdp_mean:.3f}\n({r.pdp_ezs_equiv:.2f} ЭЗС)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F5257")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbl, fontsize=9.5)
    ax.set_xlim(-0.32, 2.32)
    ax.set_ylim(0.70, 0.96)
    ax.set_ylabel("Средний прогноз ln(1 + ЭЗС)")
    ax.set_title("PDP: Льгота по транспортному налогу (эффект +0,026)", pad=10)
    ax.legend(loc="upper left", fontsize=8.5)

    # (1, 0) PDP: Композитный индекс правовых стимулов (0..1)
    ax = axes[1, 0]
    sub = pdp[pdp["feature"] == "legal_incentive_index"].sort_values("grid_value")
    ax.plot(sub["grid_value"], sub["pdp_mean"], marker="D", linewidth=2.4, markersize=7, color=AMBER)
    ax.fill_between(sub["grid_value"], sub["pdp_mean"] - sub["pdp_std"], sub["pdp_mean"] + sub["pdp_std"], color=AMBER, alpha=0.18)
    for r in sub.itertuples():
        ax.text(r.grid_value, r.pdp_mean + r.pdp_std + 0.006, f"{r.pdp_mean:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#92400E")
    ax.set_xlabel("Индекс правовых стимулов региона (0–1)")
    ax.set_ylabel("Средний прогноз ln(1 + ЭЗС)")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(0.73, 0.92)
    ax.set_title("PDP: Совокупный индекс правовых мер (эффект +0,075)", pad=10)

    # (1, 1) SHAP-вклад всех 8 правовых признаков (H2)
    ax = axes[1, 1]
    short_legal = {
        "pilot_3835r_wave": "Субсидии 3835-р (0/1/2)",
        "legal_incentive_index": "Индекс правовых мер (0–1)",
        "tax_exemption_level": "Льгота по трансп. налогу",
        "tax_hp_limit": "Лимит мощности налога, л.с.",
        "on_m4_don": "В коридоре М-4 «Дон»",
        "free_municipal_parking": "Беспл. парковка в городе",
        "avtodor_toll_region": "Трассы «Автодор» в регионе",
        "region_free_parking_capital": "Беспл. парковка в столице",
    }
    y_l = np.arange(len(legal_shap))
    bar_cols = [AMBER if f == "pilot_3835r_wave" else NAVY for f in legal_shap["feature"]]
    bars = ax.barh(y_l, legal_shap["mean_abs_shap"], color=bar_cols, alpha=0.92, height=0.66)
    ax.set_yticks(y_l)
    ax.set_yticklabels([short_legal.get(f, f) for f in legal_shap["feature"]], fontsize=9.2)
    ax.set_xlabel("mean(|SHAP|) в модели CatBoost")
    ax.set_xlim(0, legal_shap["mean_abs_shap"].max() * 1.28)
    ax.set_title("Сравнение SHAP-вклада 8 правовых рычагов", pad=10)
    ax.grid(axis="y", visible=False)
    for bar in bars:
        w_val = bar.get_width()
        ax.text(w_val + 0.001, bar.get_y() + bar.get_height() / 2, f"{w_val:.4f}", va="center", ha="left", fontsize=8.8, fontweight="bold", color=NAVY)

    fig.suptitle(
        "Проверка гипотезы H2: прямые субсидии 3835-р в 4,6× эффективнее налоговой льготы (PDP и SHAP)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    save_fig(fig, "13_h2_legal_pdp_and_shap.png")


# ---------------------------------------------------------------------------
# 14. Инфраструктурный разрыв городов ЮФО (OOF-остатки, H3)
# ---------------------------------------------------------------------------
def plot_14_h3_ufo_residuals() -> None:
    df = pd.read_csv(METRICS_DIR / "ufo_oof_residuals.csv")

    # Берём топ-12 дефицитных (вкл. Майкоп, Адыгейск, Элисту, Севастополь, Астрахань, Ростов) + топ-10 лидеров профицита
    deficits = df.nsmallest(12, "residual_kfold").copy()
    surpluses = df.nlargest(10, "residual_kfold").copy()
    sub = pd.concat([deficits, surpluses], ignore_index=True).sort_values("residual_kfold", ascending=True).reset_index(drop=True)

    reg_short = {
        "Краснодарский край": "КК",
        "Ростовская область": "РО",
        "Волгоградская область": "ВО",
        "Астраханская область": "АО",
        "Республика Адыгея": "Адыгея",
        "Республика Калмыкия": "Калмыкия",
        "Республика Крым": "Крым",
        "Севастополь": "Севастополь",
    }
    sub["label"] = [
        f"{r.city_name} ({reg_short.get(r.region_name, r.region_name)})"
        for r in sub.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(13.5, 8.6))
    y_pos = np.arange(len(sub))
    colors = [
        CRIMSON if r.residual_kfold < 0 and r.region_name != "Республика Адыгея"
        else (AMBER if r.region_name == "Республика Адыгея" else TEAL)
        for r in sub.itertuples()
    ]

    bars = ax.barh(y_pos, sub["residual_kfold"], color=colors, alpha=0.90, height=0.72)
    ax.axvline(0.0, color=NAVY, linewidth=1.4)
    ax.axvline(-0.598, color=CRIMSON, linestyle="--", linewidth=1.0, alpha=0.65, label="Порог −1 RMSE ансамбля (−0,60)")
    ax.axvline(0.598, color=TEAL, linestyle="--", linewidth=1.0, alpha=0.65, label="Порог +1 RMSE ансамбля (+0,60)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["label"], fontsize=9.8)
    ax.set_xlabel("OOF-остаток мета-ансамбля: факт − прогноз, ln(1 + ЭЗС)")
    ax.set_xlim(-2.12, 2.48)
    ax.grid(axis="y", visible=False)

    for bar, r in zip(bars, sub.itertuples()):
        val = r.residual_kfold
        annot = f"{val:+.2f}  [факт {int(r.ezs_count_15km)} / прогн. {r.pred_ezs_kfold:.1f}]"
        if val < 0:
            ax.text(val - 0.03, bar.get_y() + bar.get_height() / 2, annot, va="center", ha="right", fontsize=8.3, fontweight="bold", color="#7F1D1D" if r.region_name != "Республика Адыгея" else "#92400E")
        else:
            ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2, annot, va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F5257")

    handles = [
        mpatches.Patch(color=CRIMSON, label="Инфраструктурный дефицит (факт < прогноз)"),
        mpatches.Patch(color=AMBER, label="Республика Адыгея (Майкоп, Адыгейск — дефицит в городах)"),
        mpatches.Patch(color=TEAL, label="Опережающее развитие / профицит (факт > прогноз)"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9.2, frameon=True, facecolor="white", framealpha=0.96)
    ax.set_title(
        "Инфраструктурный разрыв городов ЮФО по честным OOF-остаткам мета-ансамбля (гипотеза H3)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    save_fig(fig, "14_h3_ufo_oof_residuals.png")


# ---------------------------------------------------------------------------
# 15. Кластеризация 96 городов ЮФО (K=5, PCA + профили, H3)
# ---------------------------------------------------------------------------
def plot_15_h3_ufo_clusters() -> None:
    cl = pd.read_csv(METRICS_DIR / "ufo_clusters.csv")
    cl_met = pd.read_csv(METRICS_DIR / "ufo_clustering_metrics.csv")
    k5 = cl_met[cl_met["k_clusters"] == 5].iloc[0]

    palette = {
        "Крупные хабы и лидеры ЭЗС (профицит)": GREEN,
        "Коридор М-4 и крупные дефицитники": CRIMSON,
        "Кубанский кластер (макс. льготы, высокий тариф)": AMBER,
        "Крымско-приморский пояс": SKY,
        "Малые и периферийные города вне М-4": SLATE,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.30, bottom=0.22)

    # Левая панель: PCA-проекция 96 городов ЮФО
    for cname, grp in cl.groupby("cluster_name"):
        sizes = 35 + 120 * (np.log1p(grp["population"]) - np.log1p(cl["population"].min())) / (
            np.log1p(cl["population"].max()) - np.log1p(cl["population"].min())
        )
        ax1.scatter(
            grp["pca_1"],
            grp["pca_2"],
            s=sizes,
            color=palette.get(cname, NAVY),
            alpha=0.84,
            edgecolors="white",
            linewidth=0.8,
            label=f"{cname} ({len(grp)})",
        )

    # Подписи ключевых городов ЮФО со сдвигами против наложений
    key_offsets = {
        "Краснодар": (-0.10, 0.32),
        "Волгоград": (0.20, 0.14),
        "Сочи": (0.18, -0.25),
        "Анапа": (0.18, -0.20),
        "Ростов-на-Дону": (0.18, 0.18),
        "Астрахань": (0.22, -0.18),
        "Новороссийск": (0.20, 0.18),
        "Севастополь": (0.30, 0.30),
        "Симферополь": (0.35, -0.15),
        "Майкоп": (0.35, -0.02),
        "Элиста": (-0.90, 0.42),
        "Адыгейск": (-1.30, -0.18),
    }
    for r in cl.itertuples():
        if r.city_name in key_offsets:
            dx, dy = key_offsets[r.city_name]
            ax1.annotate(
                r.city_name,
                xy=(r.pca_1, r.pca_2),
                xytext=(r.pca_1 + dx, r.pca_2 + dy),
                fontsize=8.5,
                fontweight="bold",
                color=NAVY,
                arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.75, alpha=0.75),
            )

    var1 = float(cl["pca_var1_pct"].iloc[0])
    var2 = float(cl["pca_var2_pct"].iloc[0])
    ax1.set_xlim(-2.9, 5.85)
    ax1.set_xlabel(f"Главная компонента 1 ({var1:.1f}% дисперсии)")
    ax1.set_ylabel(f"Главная компонента 2 ({var2:.1f}% дисперсии)")
    ax1.set_title(
        f"Кластеры 96 городов ЮФО (K=5; Silhouette={k5['silhouette_score']:.3f}, DB={k5['davies_bouldin_index']:.2f})",
        pad=12,
    )
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=2,
        fontsize=8.3,
        frameon=True,
        facecolor="white",
    )

    # Правая панель: тепловая карта стандартизованных профилей 5 кластеров
    prof_cols = [
        ("population", "Население\n(тыс.)"),
        ("ezs_count_15km", "ЭЗС\n(ср. шт.)"),
        ("residual_kfold", "OOF-\nостаток"),
        ("legal_incentive_index", "Правовой\nиндекс"),
        ("electricity_tariff_rub", "Тариф ЭЭ\n(₽/кВт·ч)"),
        ("on_m4_don", "Доля\nна М-4"),
    ]
    order_names = [
        "Крупные хабы и лидеры ЭЗС (профицит)",
        "Коридор М-4 и крупные дефицитники",
        "Кубанский кластер (макс. льготы, высокий тариф)",
        "Крымско-приморский пояс",
        "Малые и периферийные города вне М-4",
    ]
    short_cl_base = [
        "Хабы-лидеры\n(профицит",
        "Коридор М-4\n(дефицит",
        "Кубанский\n(льготы",
        "Крымско-\nприморский",
        "Малые города\nвне М-4",
    ]
    short_cl_names = []
    for base, cname in zip(short_cl_base, order_names):
        cnt = int((cl["cluster_name"] == cname).sum())
        if "(" in base:
            short_cl_names.append(f"{base}, n={cnt})")
        else:
            short_cl_names.append(f"{base} (n={cnt})")

    raw_mat = np.zeros((len(order_names), len(prof_cols)))
    for i, cname in enumerate(order_names):
        g = cl[cl["cluster_name"] == cname]
        for j, (col, _) in enumerate(prof_cols):
            val = g[col].mean()
            raw_mat[i, j] = val / 1000.0 if col == "population" else val

    # Z-нормировка по колонкам для наглядной цветовой шкалы
    col_mean = raw_mat.mean(axis=0, keepdims=True)
    col_std = np.where(raw_mat.std(axis=0, keepdims=True) > 1e-9, raw_mat.std(axis=0, keepdims=True), 1.0)
    z_mat = (raw_mat - col_mean) / col_std

    im = ax2.imshow(z_mat, cmap="RdYlGn", vmin=-1.8, vmax=1.8, aspect="auto")
    ax2.set_xticks(np.arange(len(prof_cols)))
    ax2.set_xticklabels([lbl for _, lbl in prof_cols], fontsize=9)
    ax2.set_yticks(np.arange(len(short_cl_names)))
    ax2.set_yticklabels(short_cl_names, fontsize=9.5)
    ax2.grid(False)
    ax2.set_title("Средние профили 5 кластеров (цвет = откл. от среднего)", pad=12)

    for i in range(raw_mat.shape[0]):
        for j in range(raw_mat.shape[1]):
            v = raw_mat[i, j]
            if j == 0:
                txt = f"{v:.0f}"
            elif j in (1, 4):
                txt = f"{v:.1f}"
            elif j == 2:
                txt = f"{v:+.2f}"
            elif j == 5:
                txt = f"{v * 100:.0f}%"
            else:
                txt = f"{v:.2f}"
            txt_col = "white" if abs(z_mat[i, j]) > 1.25 else "#0F172A"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_col)

    fig.suptitle(
        "Типология 96 городов Южного федерального округа по условиям и зрелости зарядной сети (H3)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "15_h3_ufo_city_clusters.png")


def main() -> None:
    plot_09_llm_benchmark()
    plot_10_error_corr_and_weights()
    plot_11_h1_ablation()
    plot_12_shap_summary_and_groups()
    plot_13_h2_legal_pdp_and_shap()
    plot_14_h3_ufo_residuals()
    plot_15_h3_ufo_clusters()
    print(">>> Все 7 графиков Этапа 3 (09_ — 15_) успешно сгенерированы!")


if __name__ == "__main__":
    main()

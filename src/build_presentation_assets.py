"""
Подготовка статических медиаресурсов и выгрузка верифицированных данных
для интерактивного веб-сайта-презентации АГУ (Этап 6).

Запуск:
    .venv/Scripts/python.exe src/build_presentation_assets.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRES_DIR = ROOT / "report" / "presentation"
ASSETS_BRAND = PRES_DIR / "assets" / "brand"
ASSETS_FIGS = PRES_DIR / "assets" / "figures"

UPLOADED_DIR = Path(
    r"C:/Users/voshc/.gemini/antigravity/brain/27526346-d166-4fa7-8a26-69ee6296c717/.user_uploaded"
)


def prepare_brand_assets() -> None:
    ASSETS_BRAND.mkdir(parents=True, exist_ok=True)

    # 1. Логотип АГУ (оригинал с прозрачным/белым фоном -> делаем белый фон прозрачным для чистоты)
    agu_src = UPLOADED_DIR / "media_1797797303621_87e37f83.png"
    if agu_src.exists():
        shutil.copy2(agu_src, ASSETS_BRAND / "agu-logo.png")
        # Также делаем белую версию логотипа АГУ для тёмно-синего титульного слайда
        im = Image.open(agu_src).convert("RGBA")
        arr = np.array(im)
        # Если пиксель не почти белый и непрозрачный -> делаем белым, сохраняя альфу
        white_out = np.zeros_like(arr)
        is_bg = (arr[:, :, 3] < 20) | (
            (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
        )
        # Интенсивность темных пикселей превращаем в альфу белого
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        alpha_new = np.where(is_bg, 0, np.clip((255 - lum) * 1.45, 0, 255)).astype(
            np.uint8
        )
        alpha_new = np.minimum(alpha_new, arr[:, :, 3])
        white_out[:, :, 0] = 255
        white_out[:, :, 1] = 255
        white_out[:, :, 2] = 255
        white_out[:, :, 3] = alpha_new
        Image.fromarray(white_out).save(ASSETS_BRAND / "agu-logo-white.png")

    # 2. Логотип Цифровой студии гойда (белый на прозрачном)
    goyda_src = UPLOADED_DIR / "media_1797797472442_6071316a.png"
    if goyda_src.exists():
        shutil.copy2(goyda_src, ASSETS_BRAND / "goyda-logo-white.png")

    # 3. Красная декоративная полоса-схема
    border_src = UPLOADED_DIR / "media_1797797485797_f15abf9b.png"
    if border_src.exists():
        shutil.copy2(border_src, ASSETS_BRAND / "circuit-border.png")

    # 4. Маскот (2 состояния: открытый и закрытый рот) с прозрачным фоном
    cat_src = UPLOADED_DIR / "media_1797797479348_207f2559.jpg"
    if cat_src.exists():
        cat_im = Image.open(cat_src).convert("RGBA")
        w, h = cat_im.size
        mid = w // 2
        for fname, box in [
            ("goyda-cat-open.png", (0, 0, mid, h)),
            ("goyda-cat-closed.png", (mid, 0, w, h)),
        ]:
            crop = cat_im.crop(box)
            arr = np.array(crop)
            # Делаем внешний белый фон прозрачным (flood-fill от краев)
            from collections import deque

            ch, cw = arr.shape[:2]
            visited = np.zeros((ch, cw), dtype=bool)
            q: deque[tuple[int, int]] = deque()
            for x in range(cw):
                for y in (0, ch - 1):
                    if arr[y, x, 0] > 235 and arr[y, x, 1] > 235 and arr[y, x, 2] > 235:
                        visited[y, x] = True
                        q.append((y, x))
            for y in range(ch):
                for x in (0, cw - 1):
                    if not visited[y, x] and arr[y, x, 0] > 235 and arr[y, x, 1] > 235 and arr[y, x, 2] > 235:
                        visited[y, x] = True
                        q.append((y, x))
            while q:
                cy, cx = q.popleft()
                arr[cy, cx, 3] = 0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < ch and 0 <= nx < cw and not visited[ny, nx]:
                        if arr[ny, nx, 0] > 225 and arr[ny, nx, 1] > 225 and arr[ny, nx, 2] > 225:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            # Обрезаем по bbox
            out_im = Image.fromarray(arr)
            bbox = out_im.getbbox()
            if bbox:
                out_im = out_im.crop(bbox)
            out_im.save(ASSETS_BRAND / fname)


def prepare_figures(max_width: int = 2100) -> list[dict]:
    ASSETS_FIGS.mkdir(parents=True, exist_ok=True)
    src_dir = ROOT / "outputs" / "figures"
    captions = {
        "01_ezs_distribution_rf_vs_ufo.png": "Рис. 1. Распределение ЭЗС по городам РФ (n=399) и ЮФО (n=96)",
        "02_corr_heatmap_features.png": "Рис. 2. Матрица корреляций Спирмена ключевых факторов инфраструктуры",
        "03_h2_legal_mann_whitney.png": "Рис. 3. Этап 1 - непараметрические тесты Манна-Уитни для правовых мер",
        "04_ufo_tco_tariff_tiers_2026.png": "Рис. 4. Стоимость 100 км в ЮФО - ЭМ (диапазоны 1/2/3 и быстрая ЭЗС) vs АИ-95",
        "05_ufo_monthly_prices_2026.png": "Рис. 5. Помесячная динамика цен АИ-95 и тарифов ЭЭ в ЮФО (янв.-нояб. 2026)",
        "06_adygea_vs_krasnodar_case.png": "Рис. 6. Контрастный кейс - Республика Адыгея vs Краснодарский край",
        "07_ufo_geo_map_ezs_m4.png": "Рис. 7. Географическая карта сети ЭЗС ЮФО и коридора трассы М-4 «Дон»",
        "08_climate_solar_vs_ezs.png": "Рис. 8. Климат, солнечная инсоляция (NASA POWER) и плотность ЭЗС",
        "09_llm_benchmark_comparison.png": "Рис. 9. 6 самостоятельных моделей и 3 мета-ансамбля (KFold vs GroupKFold)",
        "10_llm_error_correlation_and_weights.png": "Рис. 10. Корреляция ошибок 6 моделей ИИ и адаптивные веса ансамбля",
        "11_h1_ablation_study.png": "Рис. 11. Главная гипотеза - абляционный эксперимент (Наборы A → B → C)",
        "12_shap_summary_and_groups.png": "Рис. 12. Групповой и пофакторный OOF TreeSHAP-анализ (37 признаков)",
        "13_h2_legal_pdp_and_shap.png": "Рис. 13. Этап 1 - PDP и SHAP для субсидий 3835-р vs налоговой льготы",
        "14_h3_ufo_oof_residuals.png": "Рис. 14. Этап 2 - рейтинг дефицита и профицита городов ЮФО (OOF-остатки)",
        "15_h3_ufo_city_clusters.png": "Рис. 15. Типология 96 городов ЮФО - кластеризация K-Means (K=5, PCA)",
    }
    manifest = []
    for src_path in sorted(src_dir.glob("*.png")):
        im = Image.open(src_path)
        w, h = im.size
        if w > max_width:
            nh = int(round(h * (max_width / w)))
            im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
        dst_path = ASSETS_FIGS / src_path.name
        im.save(dst_path, format="PNG", optimize=True)
        manifest.append(
            {
                "file": f"assets/figures/{src_path.name}",
                "name": src_path.name,
                "caption": captions.get(src_path.name, src_path.name),
            }
        )
    return manifest


def clean_val(v):
    if pd.isna(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    if isinstance(v, str):
        v = v.replace("—", "-").replace("–", "-")
        if "http://" not in v and "https://" not in v:
            v = v.replace(":", " -")
    return v


def build_data_js(figures_manifest: list[dict]) -> None:
    metrics_dir = ROOT / "outputs" / "metrics"
    proc_dir = ROOT / "data" / "processed"

    bench = pd.read_csv(metrics_dir / "benchmark_summary.csv")
    ablation = pd.read_csv(metrics_dir / "h1_ablation_study.csv")
    shap_groups = pd.read_csv(metrics_dir / "shap_group_importance.csv")
    shap_feats = pd.read_csv(metrics_dir / "shap_feature_importance.csv")
    weights = pd.read_csv(metrics_dir / "ensemble_weights.csv")
    pdp = pd.read_csv(metrics_dir / "h2_legal_pdp.csv")
    eda_tests = pd.read_csv(metrics_dir / "eda_hypothesis_tests.csv")
    ufo_res = pd.read_csv(metrics_dir / "ufo_oof_residuals.csv")
    ufo_clust = pd.read_csv(metrics_dir / "ufo_clusters.csv")
    ufo_prof = pd.read_csv(proc_dir / "ufo_profile.csv")
    h4_tests = pd.read_csv(metrics_dir / "h4_ensemble_tests.csv")
    ds_all = pd.read_csv(proc_dir / "dataset.csv")
    ezs_ufo = pd.read_csv(proc_dir / "ezs_points_ufo.csv")

    # Объединяем ufo_res, кластеры и точные геокоординаты (lat, lon) 96 городов ЮФО
    ufo_coords = ds_all.loc[
        ds_all["is_ufo"] == 1, ["city_name", "region_name", "lat", "lon"]
    ]
    ufo_merged = ufo_res.merge(
        ufo_clust[["city_name", "region_name", "cluster_id", "cluster_name"]],
        on=["city_name", "region_name"],
        how="left",
    ).merge(ufo_coords, on=["city_name", "region_name"], how="left")

    # Агрегация кластеров K=5
    cluster_summary = []
    for cid, grp in ufo_merged.groupby("cluster_id"):
        cname = grp["cluster_name"].iloc[0]
        top_cities = (
            grp.sort_values("population", ascending=False)["city_name"]
            .head(5)
            .tolist()
        )
        cluster_summary.append(
            {
                "cluster_id": int(cid),
                "cluster_name": str(cname),
                "n_cities": int(len(grp)),
                "mean_pop_k": round(float(grp["population"].mean() / 1000), 1),
                "mean_ezs": round(float(grp["ezs_count_15km"].mean()), 2),
                "mean_residual": round(float(grp["residual_kfold"].mean()), 3),
                "mean_legal_index": round(float(grp["legal_incentive_index"].mean()), 3),
                "mean_tariff": round(float(grp["electricity_tariff_rub"].mean()), 2),
                "sample_cities": top_cities,
            }
        )
    # Сортируем по среднему ЭЗС убыв.
    cluster_summary.sort(key=lambda x: x["mean_ezs"], reverse=True)

    payload = {
        "benchmark": [
            {k: clean_val(v) for k, v in row.items()}
            for row in bench.to_dict(orient="records")
        ],
        "weights": [
            {k: clean_val(v) for k, v in row.items()}
            for row in weights.to_dict(orient="records")
        ],
        "h4_tests": [
            {k: clean_val(v) for k, v in row.items()}
            for row in h4_tests.to_dict(orient="records")
        ],
        "ablation": [
            {k: clean_val(v) for k, v in row.items()}
            for row in ablation.to_dict(orient="records")
        ],
        "shap_groups": [
            {k: clean_val(v) for k, v in row.items()}
            for row in shap_groups.to_dict(orient="records")
        ],
        "shap_top_features": [
            {k: clean_val(v) for k, v in row.items()}
            for row in shap_feats.head(12).to_dict(orient="records")
        ],
        "pdp": [
            {k: clean_val(v) for k, v in row.items()}
            for row in pdp.to_dict(orient="records")
        ],
        "eda_tests": [
            {k: clean_val(v) for k, v in row.items()}
            for row in eda_tests.to_dict(orient="records")
        ],
        "ufo_profile": [
            {k: clean_val(v) for k, v in row.items()}
            for row in ufo_prof.to_dict(orient="records")
        ],
        "ufo_cities": [
            {
                "city": row["city_name"],
                "region": row["region_name"],
                "lat": round(float(row["lat"]), 4),
                "lon": round(float(row["lon"]), 4),
                "pop": int(row["population"]),
                "capital": int(row["is_regional_capital"]),
                "resort": int(row["is_resort_coastal"]),
                "m4": int(row["on_m4_don"]),
                "fuel15": int(row["fuel_stations_15km"]),
                "tariff": round(float(row["electricity_tariff_rub"]), 2),
                "ezs": int(row["ezs_count_15km"]),
                "pred_kf": round(float(row["pred_ezs_kfold"]), 2),
                "gap_kf": round(float(row["gap_ezs_kfold"]), 2),
                "z_kf": round(float(row["z_residual_kfold"]), 2),
                "pred_gkf": round(float(row["pred_ezs_group"]), 2),
                "gap_gkf": round(float(row["gap_ezs_group"]), 2),
                "z_gkf": round(float(row["z_residual_group"]), 2),
                "status": str(row["gap_status"]),
                "cluster_id": int(row["cluster_id"]),
                "cluster_name": str(row["cluster_name"]),
            }
            for _, row in ufo_merged.iterrows()
        ],
        "ufo_ezs": [
            {
                "lat": round(float(r["lat"]), 5),
                "lon": round(float(r["lon"]), 5),
                "name": None if pd.isna(r["name"]) else str(r["name"]),
                "operator": None if pd.isna(r["operator"]) else str(r["operator"]),
                "power_kw": clean_val(r["max_power_kw"]),
                "dc": int(r["is_dc_fast"]),
                "capacity": clean_val(r["capacity"]),
                "ccs": int(r["has_ccs"]),
                "chademo": int(r["has_chademo"]),
                "gbt": int(r["has_gbt"]),
                "type2": int(r["has_type2"]),
                "city": str(r["nearest_city"]),
                "region": str(r["nearest_region"]),
                "dist_city_km": round(float(r["dist_to_nearest_city_km"]), 1),
                "dist_m4_km": round(float(r["dist_to_m4_don_km"]), 1),
            }
            for _, r in ezs_ufo.iterrows()
        ],
        "m4_waypoints": [
            [49.935, 40.558],
            [48.922, 40.398],
            [48.316, 40.267],
            [47.709, 40.214],
            [47.414, 40.110],
            [47.222, 39.720],
            [46.564, 39.635],
            [46.135, 39.786],
            [45.464, 39.448],
            [45.035, 38.975],
            [44.884, 39.190],
            [44.633, 39.136],
            [44.316, 38.704],
            [44.561, 38.077],
            [44.723, 37.768],
        ],
        "clusters": cluster_summary,
        "figures": figures_manifest,
    }

    out_path = PRES_DIR / "data.js"
    out_path.write_text(
        "// Автоматически сгенерировано из верифицированных CSV (src/build_presentation_assets.py)\n"
        "window.PRESENTATION_DATA = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def generate_qr_svg(url: str, out_path: Path) -> None:
    """ISO/IEC 18004 QR Code Version 4-M (33x33) для URL длиной до 62 байт."""
    data_bytes = url.encode("utf-8")
    assert len(data_bytes) <= 62, f"URL too long for v4-M: {len(data_bytes)}"

    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]

    def gf_mul(a: int, b: int) -> int:
        return 0 if a == 0 or b == 0 else exp[log[a] + log[b]]

    def rs_encode(data: list[int], ec_len: int) -> list[int]:
        gen = [1]
        for i in range(ec_len):
            ng = [0] * (len(gen) + 1)
            for j, c in enumerate(gen):
                ng[j] ^= c
                ng[j + 1] ^= gf_mul(c, exp[i])
            gen = ng
        rem = list(data) + [0] * ec_len
        for i in range(len(data)):
            coef = rem[i]
            if coef != 0:
                for j in range(1, len(gen)):
                    rem[i + j] ^= gf_mul(gen[j], coef)
        return rem[len(data) :]

    bits: list[int] = []

    def add_bits(val: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            bits.append((val >> i) & 1)

    add_bits(0b0100, 4)
    add_bits(len(data_bytes), 8)
    for b in data_bytes:
        add_bits(b, 8)
    add_bits(0, min(4, 64 * 8 - len(bits)))
    while len(bits) % 8 != 0:
        bits.append(0)
    codewords = []
    for i in range(0, len(bits), 8):
        v = 0
        for b in bits[i : i + 8]:
            v = (v << 1) | b
        codewords.append(v)
    pads = [0xEC, 0x11]
    pi = 0
    while len(codewords) < 64:
        codewords.append(pads[pi % 2])
        pi += 1

    b1, b2 = codewords[:32], codewords[32:]
    e1, e2 = rs_encode(b1, 18), rs_encode(b2, 18)
    final_cw = []
    for i in range(32):
        final_cw.extend([b1[i], b2[i]])
    for i in range(18):
        final_cw.extend([e1[i], e2[i]])

    stream: list[int] = []
    for cw in final_cw:
        for i in range(7, -1, -1):
            stream.append((cw >> i) & 1)
    stream.extend([0] * 7)

    n = 33
    mat: list[list[int | None]] = [[None] * n for _ in range(n)]
    is_func = [[False] * n for _ in range(n)]

    def set_func(r: int, c: int, v: int) -> None:
        if 0 <= r < n and 0 <= c < n:
            mat[r][c] = v
            is_func[r][c] = True

    for fr, fc in ((0, 0), (0, n - 7), (n - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < n and 0 <= c < n:
                    if 0 <= dr <= 6 and 0 <= dc <= 6:
                        v = (
                            1
                            if (
                                dr in (0, 6)
                                or dc in (0, 6)
                                or (2 <= dr <= 4 and 2 <= dc <= 4)
                            )
                            else 0
                        )
                    else:
                        v = 0
                    set_func(r, c, v)

    for dr in range(-2, 3):
        for dc in range(-2, 3):
            v = 1 if (abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)) else 0
            set_func(26 + dr, 26 + dc, v)

    for i in range(8, n - 8):
        set_func(6, i, 1 - (i % 2))
        set_func(i, 6, 1 - (i % 2))

    set_func(n - 8, 8, 1)
    for i in range(9):
        if not is_func[8][i]:
            set_func(8, i, 0)
        if not is_func[i][8]:
            set_func(i, 8, 0)
    for i in range(8):
        if not is_func[8][n - 1 - i]:
            set_func(8, n - 1 - i, 0)
        if not is_func[n - 1 - i][8]:
            set_func(n - 1 - i, 8, 0)

    idx = 0
    up = True
    col = n - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r][c]:
                    mat[r][c] = stream[idx] if idx < len(stream) else 0
                    idx += 1
        up = not up
        col -= 2

    def format_bits(mask: int) -> int:
        data = (0b00 << 3) | mask
        rem = data << 10
        for i in range(4, -1, -1):
            if rem & (1 << (i + 10)):
                rem ^= 0b10100110111 << i
        return ((data << 10) | rem) ^ 0b101010000010010

    masks = [
        lambda r, c: (r + c) % 2 == 0,
        lambda r, c: r % 2 == 0,
        lambda r, c: c % 3 == 0,
        lambda r, c: (r + c) % 3 == 0,
        lambda r, c: (r // 2 + c // 3) % 2 == 0,
        lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
        lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
        lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
    ]

    def apply_mask(m: int) -> list[list[int]]:
        g = [[int(v or 0) for v in row] for row in mat]
        fn = masks[m]
        for r in range(n):
            for c in range(n):
                if not is_func[r][c] and fn(r, c):
                    g[r][c] ^= 1
        fb = format_bits(m)
        b = [(fb >> i) & 1 for i in range(15)]
        coords1 = [
            (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
            (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
        ]
        coords2 = [
            (n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
            (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1),
        ]
        for i in range(15):
            g[coords1[i][0]][coords1[i][1]] = b[14 - i]
            g[coords2[i][0]][coords2[i][1]] = b[14 - i]
        return g

    def penalty(g: list[list[int]]) -> int:
        score = 0
        for r in range(n):
            run = 1
            for c in range(1, n):
                if g[r][c] == g[r][c - 1]:
                    run += 1
                else:
                    if run >= 5:
                        score += 3 + (run - 5)
                    run = 1
            if run >= 5:
                score += 3 + (run - 5)
        for c in range(n):
            run = 1
            for r in range(1, n):
                if g[r][c] == g[r - 1][c]:
                    run += 1
                else:
                    if run >= 5:
                        score += 3 + (run - 5)
                    run = 1
            if run >= 5:
                score += 3 + (run - 5)
        for r in range(n - 1):
            for c in range(n - 1):
                if g[r][c] == g[r][c + 1] == g[r + 1][c] == g[r + 1][c + 1]:
                    score += 3
        return score

    best_g = min((apply_mask(m) for m in range(8)), key=penalty)
    quiet = 3
    size = n + 2 * quiet
    rects = [
        f'<rect x="{c + quiet}" y="{r + quiet}" width="1" height="1"/>'
        for r in range(n)
        for c in range(n)
        if best_g[r][c]
    ]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" shape-rendering="crispEdges">\n'
        f'<rect width="{size}" height="{size}" fill="#ffffff" rx="2"/>\n'
        f'<g fill="#0d3354">{"".join(rects)}</g>\n'
        f"</svg>\n"
    )
    out_path.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    prepare_brand_assets()
    generate_qr_svg(
        "https://github.com/Cossacken/agu_env_infrastructure_sfd_2026",
        ASSETS_BRAND / "qr-github.svg",
    )
    figs = prepare_figures()
    build_data_js(figs)
    print(f"Prepared {len(figs)} figures, QR SVG, and brand assets in {PRES_DIR / 'assets'}")

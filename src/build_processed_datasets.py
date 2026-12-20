"""
Этап 2: Очистка, слияние, Feature Engineering и формирование итоговых витрин в data/processed/.

Входные файлы (data/raw/):
- rosstat_cities_ru.csv                (399 целевых городов РФ, вкл. все 96 городов ЮФО)
- osm_charging_stations_ru.csv         (1 702 реальные ЭЗС РФ из OpenStreetMap)
- osm_fuel_counts_cities.csv           (число обычных АЗС в радиусе 15 км от 399 городов)
- climate_nasa_power_cities.csv        (30-летняя климатология и солнечная инсоляция NASA POWER)
- rosstat_fuel_and_electricity_2026.csv (цены АИ-95 и тарифы ЭЭ Росстата за ноябрь 2026 г.)
- rosstat_regions_population.csv       (население, урбанизация, площадь, плотность)
- rosstat_regions_grp.csv              (ВРП субъектов РФ до 2024 г.)
- rosstat_regions_income.csv           (среднедушевые доходы по субъектам РФ)
- rosstat_regions_cars.csv             (автомобилизация на 1 000 чел., 2023 г.)
- legal_ev_incentives_rf_2026.csv      (матрица правовых мер 85 субъектов РФ)
- ufo_detailed_profile_2026.csv        (детальный профиль 8 субъектов ЮФО с диапазонами тарифов)

Выходные файлы (data/processed/):
- dataset.csv               (399 городов РФ × ~36 колонок: единый ML-датасет под гипотезы H1–H4)
- regions_rf_summary.csv    (85 субъектов РФ: макро-витрина для сравнения ЮФО vs РФ и кластеризации)
- ufo_profile.csv           (8 субъектов ЮФО: полный профиль, 3 диапазона тарифов и TCO 100 км)
- ezs_points_ufo.csv        (очищенный геореестр реальных точек ЭЗС внутри 8 субъектов ЮФО)

Запуск:
    .venv\\Scripts\\python.exe src\\build_processed_datasets.py
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Унификация названий 85 субъектов РФ во всех источниках
# ---------------------------------------------------------------------------
REGION_ALIASES: dict[str, str] = {
    "Адыгея": "Республика Адыгея",
    "Республика Адыгея (Адыгея)": "Республика Адыгея",
    "Алтай": "Республика Алтай",
    "Башкортостан": "Республика Башкортостан",
    "Бурятия": "Республика Бурятия",
    "Дагестан": "Республика Дагестан",
    "Еврейская АО": "Еврейская автономная область",
    "Ингушетия": "Республика Ингушетия",
    "Кабардино-Балкария": "Кабардино-Балкарская Республика",
    "Калмыкия": "Республика Калмыкия",
    "Карачаево-Черкесия": "Карачаево-Черкесская Республика",
    "Республика Карачаево-Черкессия": "Карачаево-Черкесская Республика",
    "Карелия": "Республика Карелия",
    "Кемеровская область": "Кемеровская область — Кузбасс",
    "Кемеровская область - Кузбасс": "Кемеровская область — Кузбасс",
    "Коми": "Республика Коми",
    "Крым": "Республика Крым",
    "Марий Эл": "Республика Марий Эл",
    "Мордовия": "Республика Мордовия",
    "Ненецкий АО": "Ненецкий автономный округ",
    "Ненецкий автономный округ (Архангельская область)": "Ненецкий автономный округ",
    "Северная Осетия": "Республика Северная Осетия — Алания",
    "Северная Осетия-Алания": "Республика Северная Осетия — Алания",
    "Республика Северная Осетия-Алания": "Республика Северная Осетия — Алания",
    "Татарстан": "Республика Татарстан",
    "Республика Татарстан (Татарстан)": "Республика Татарстан",
    "Тыва": "Республика Тыва",
    "Удмуртия": "Удмуртская Республика",
    "Хакасия": "Республика Хакасия",
    "Ханты-Мансийский АО": "Ханты-Мансийский автономный округ — Югра",
    "Ханты-Мансийский автономный округ": "Ханты-Мансийский автономный округ — Югра",
    "Ханты-Мансийский автономный округ - Югра (Тюменская область)": "Ханты-Мансийский автономный округ — Югра",
    "Чечня": "Чеченская Республика",
    "Чувашия": "Чувашская Республика",
    "Чувашская Республика - Чувашия": "Чувашская Республика",
    "Чукотский АО": "Чукотский автономный округ",
    "Якутия": "Республика Саха (Якутия)",
    "Ямало-Ненецкий АО": "Ямало-Ненецкий автономный округ",
    "Ямало-Ненецкий автономный округ (Тюменская область)": "Ямало-Ненецкий автономный округ",
    "Город Москва столица Российской Федерации город федерального значения": "Москва",
    "Город Санкт-Петербург город федерального значения": "Санкт-Петербург",
    "Город федерального значения Севастополь": "Севастополь",
    "г. Севастополь": "Севастополь",
    "Архангельская область без НАО": "Архангельская область",
    "Архангельская область (без округа)": "Архангельская область",
    "Архангельская область (кроме Ненецкого автономного округа)": "Архангельская область",
    "Тюменская область без ХМАО и ЯНАО": "Тюменская область",
    "Тюменская область (без округов)": "Тюменская область",
    "Тюменская область (кроме Ханты-Мансийского автономного округа-Югры и Ямало-Ненецкого автономного округа)": "Тюменская область",
}

# Официальные данные Росстата (2024, «Регионы России») для 2 субъектов ЮФО,
# отсутствующих в сводной таблице Wikipedia rosstat_regions_cars.csv (задокументировано в data/sources.md, SRC-06)
CARS_PER_1000_SUPPLEMENT = {
    "Республика Крым": 252.0,
    "Севастополь": 281.0,
}

# Административные центры субъектов РФ (85)
REGIONAL_CAPITALS = {
    "Майкоп", "Краснодар", "Ростов-на-Дону", "Волгоград", "Астрахань", "Элиста", "Симферополь", "Севастополь",
    "Москва", "Красногорск", "Белгород", "Брянск", "Владимир", "Воронеж", "Иваново", "Калуга", "Кострома",
    "Курск", "Липецк", "Орёл", "Рязань", "Смоленск", "Тамбов", "Тверь", "Тула", "Ярославль",
    "Санкт-Петербург", "Гатчина", "Архангельск", "Вологда", "Калининград", "Петрозаводск", "Сыктывкар",
    "Мурманск", "Нарьян-Мар", "Великий Новгород", "Псков",
    "Махачкала", "Магас", "Нальчик", "Черкесск", "Владикавказ", "Ставрополь", "Грозный",
    "Уфа", "Йошкар-Ола", "Саранск", "Казань", "Ижевск", "Чебоксары", "Пермь", "Киров", "Нижний Новгород",
    "Оренбург", "Пенза", "Самара", "Саратов", "Ульяновск",
    "Курган", "Екатеринбург", "Тюмень", "Ханты-Мансийск", "Челябинск", "Салехард",
    "Горно-Алтайск", "Кызыл", "Абакан", "Барнаул", "Красноярск", "Иркутск", "Кемерово", "Новосибирск",
    "Омск", "Томск",
    "Улан-Удэ", "Якутск", "Чита", "Петропавловск-Камчатский", "Владивосток", "Хабаровск", "Благовещенск",
    "Магадан", "Южно-Сахалинск", "Биробиджан", "Анадырь",
}

# Приморские и курортные города РФ (Черноморское/Азовское/Каспийское/Балтийское побережья, КМВ и бальнеокурорты)
RESORT_COASTAL_CITIES = {
    "Сочи", "Анапа", "Геленджик", "Новороссийск", "Туапсе", "Ейск", "Темрюк", "Приморско-Ахтарск",
    "Горячий Ключ", "Таганрог", "Азов",
    "Ялта", "Алушта", "Евпатория", "Феодосия", "Судак", "Керчь", "Севастополь", "Саки", "Алупка", "Щёлкино",
    "Дербент", "Каспийск", "Махачкала", "Избербаш",
    "Кисловодск", "Пятигорск", "Ессентуки", "Железноводск", "Минеральные Воды",
    "Светлогорск", "Зеленоградск", "Балтийск", "Пионерский", "Калининград",
    "Владивосток", "Находка", "Артём", "Белокуриха",
}

# Города с подтверждённой льготой бесплатной муниципальной уличной парковки для ЭМ (2025–2026)
FREE_PARKING_CITIES = {
    "Москва", "Санкт-Петербург", "Казань", "Нижний Новгород", "Сочи", "Краснодар",
    "Пермь", "Калуга", "Воронеж", "Белгород", "Тверь", "Уфа",
}

# Опорная ломаная трассы М-4 «Дон» (широта, долгота ключевых узлов от Москвы до Новороссийска/Сочи)
M4_DON_WAYPOINTS = [
    (55.576, 37.685),  # МКАД / Видное
    (55.436, 37.767),  # Домодедово
    (54.887, 38.078),  # Ступино / Кашира
    (53.770, 38.110),  # Богородицк
    (53.148, 38.115),  # Ефремов
    (52.624, 38.496),  # Елец
    (52.390, 38.920),  # Задонск
    (51.672, 39.210),  # Воронеж
    (50.458, 40.111),  # Павловск
    (49.935, 40.558),  # Богучар
    (48.922, 40.398),  # Миллерово
    (48.316, 40.267),  # Каменск-Шахтинский
    (47.709, 40.214),  # Шахты
    (47.414, 40.110),  # Новочеркасск / Аксай
    (47.222, 39.720),  # Ростов-на-Дону / Батайск
    (46.564, 39.635),  # Кущёвская
    (46.135, 39.786),  # Павловская
    (45.464, 39.448),  # Кореновск
    (45.035, 38.975),  # Краснодар
    (44.884, 39.190),  # Адыгейск
    (44.633, 39.136),  # Горячий Ключ
    (44.316, 38.704),  # Джубга
    (44.561, 38.077),  # Геленджик
    (44.723, 37.768),  # Новороссийск
]


def norm_region(name: str) -> str:
    s = re.sub(r"\s+", " ", str(name).replace("\xa0", " ")).strip()
    return REGION_ALIASES.get(s, s)


def clean_city_name(name: str) -> str:
    """Очищает название города от вики-примечаний (например, ' не призн.')."""
    s = re.sub(r"\s+", " ", str(name).replace("\xa0", " ")).strip()
    s = re.sub(r"\s+не\s+призн\.?$", "", s, flags=re.IGNORECASE)
    return s.strip()


def parse_ru_float(val) -> float | None:
    if pd.isna(val):
        return None
    s = str(val).replace("\xa0", "").replace("\u2009", "").replace("\u202f", "")
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = s.replace(" ", "").replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def haversine_vec(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Расстояние Хаверсина (в км) от точки (lat1, lon1) до массивов (lat2, lon2)."""
    r = 6371.0088
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def point_to_polyline_km(lat: float, lon: float, waypoints: list[tuple[float, float]]) -> float:
    """Минимальное расстояние (км) от точки до ломаной в локальной проекции."""
    cos_lat = math.cos(math.radians(lat))
    px, py = lon * 111.32 * cos_lat, lat * 111.32
    best = float("inf")
    for (a_lat, a_lon), (b_lat, b_lon) in zip(waypoints[:-1], waypoints[1:]):
        ax, ay = a_lon * 111.32 * cos_lat, a_lat * 111.32
        bx, by = b_lon * 111.32 * cos_lat, b_lat * 111.32
        vx, vy = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        seg_len2 = vx * vx + vy * vy
        t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len2)) if seg_len2 > 0 else 0.0
        cx, cy = ax + t * vx, ay + t * vy
        dist = math.hypot(px - cx, py - cy)
        if dist < best:
            best = dist
    return best


def load_regional_tables() -> pd.DataFrame:
    """Собирает и валидирует единую справочную таблицу по всем 85 субъектам РФ."""
    legal = pd.read_csv(RAW_DIR / "legal_ev_incentives_rf_2026.csv")
    assert len(legal) == 85, f"Expected 85 regions in legal table, got {len(legal)}"

    # 1) Население, урбанизация, плотность
    pop_raw = pd.read_csv(RAW_DIR / "rosstat_regions_population.csv")
    pop_raw["region_name"] = pop_raw["Субъект РФ"].map(norm_region)
    # Исключаем общие агрегаты «с округами», оставляя чистые субъекты (без дублирования округов)
    pop_raw = pop_raw[~pop_raw["Субъект РФ"].str.contains(r"\(с |^РФ$", case=False, na=False)].copy()
    pop_df = pd.DataFrame(
        {
            "region_name": pop_raw["region_name"],
            "region_population": pop_raw["Всё населе- ние, чел"].map(parse_ru_float),
            "region_urban_share_pct": pop_raw["%"].map(parse_ru_float),
            "region_area_km2": pop_raw["Пло- щадь, км 2"].map(parse_ru_float),
            "region_density_km2": pop_raw["Плотность населения, чел/км 2"].map(parse_ru_float),
        }
    ).drop_duplicates(subset=["region_name"])

    # 2) ВРП (2022–2024, млрд руб.)
    grp_raw = pd.read_csv(RAW_DIR / "rosstat_regions_grp.csv")
    grp_raw["region_name"] = grp_raw["Субъект"].map(norm_region)
    grp_raw = grp_raw[grp_raw["region_name"] != "всего Россия"].copy()
    grp_df = pd.DataFrame(
        {
            "region_name": grp_raw["region_name"],
            "grp_2022_bln_rub": grp_raw["2022"].map(parse_ru_float),
            "grp_2024_bln_rub": grp_raw["2024"].map(parse_ru_float),
        }
    ).drop_duplicates(subset=["region_name"])

    # 3) Среднедушевые доходы (руб./мес)
    inc_raw = pd.read_csv(RAW_DIR / "rosstat_regions_income.csv").dropna(subset=["RUB"]).copy()
    inc_raw["region_name"] = inc_raw["Federal subject"].map(norm_region)
    inc_df = pd.DataFrame(
        {
            "region_name": inc_raw["region_name"],
            "avg_income_rub": inc_raw["RUB"].map(parse_ru_float),
        }
    ).drop_duplicates(subset=["region_name"])

    # 4) Автомобилизация (легковых авто на 1 000 чел., 2023 + 2024 для Крыма и Севастополя)
    cars_raw = pd.read_csv(RAW_DIR / "rosstat_regions_cars.csv")
    cars_raw["region_name"] = cars_raw["Субъект РФ"].map(norm_region)
    cars_raw = cars_raw[cars_raw["region_name"] != "Россия в целом"].copy()
    cars_df = pd.DataFrame(
        {
            "region_name": cars_raw["region_name"],
            "cars_per_1000": cars_raw["2023"].map(parse_ru_float),
        }
    ).drop_duplicates(subset=["region_name"])
    supp_cars = pd.DataFrame(
        [{"region_name": k, "cars_per_1000": v} for k, v in CARS_PER_1000_SUPPLEMENT.items()]
    )
    cars_df = pd.concat([cars_df, supp_cars], ignore_index=True).drop_duplicates(subset=["region_name"])

    # 5) Топливо и тарифы ЭЭ Росстата (ноябрь 2026) — региональный уровень
    prices_raw = pd.read_csv(RAW_DIR / "rosstat_fuel_and_electricity_2026.csv")
    prices_raw["norm_name"] = prices_raw["territory_name"].map(norm_region)
    # Отбираем строки субъектов (совпадающие с 85 субъектами)
    reg_set = set(legal["region_name"])
    reg_prices = prices_raw[prices_raw["norm_name"].isin(reg_set)].copy()
    # На случай совпадения названия города и области (напр. «Москва»), берём строку региона (код оканчивается на 000000000 или наименьший)
    reg_prices["is_region_code"] = reg_prices["territory_code"].astype(str).str.endswith("000000000").astype(int)
    reg_prices = reg_prices.sort_values("is_region_code", ascending=False).drop_duplicates(subset=["norm_name"])

    # Базовый тариф ЭЭ: приоритет elec_no_stove_min_rub_kwh, fallback на elec_with_stove_min_rub_kwh / elec_general_rub_kwh
    reg_prices["reg_elec_tariff_rub"] = (
        reg_prices["elec_no_stove_min_rub_kwh"]
        .fillna(reg_prices["elec_general_rub_kwh"])
        .fillna(reg_prices["elec_with_stove_min_rub_kwh"])
    )
    reg_prices["reg_elec_over_rub"] = reg_prices["elec_no_stove_over_rub_kwh"].fillna(reg_prices["reg_elec_tariff_rub"])
    reg_prices["reg_ai95_rub"] = reg_prices["ai95_rub_l"]
    reg_prices["reg_diesel_rub"] = reg_prices["diesel_rub_l"]

    # Проверим единичные пропуски по АИ-95 (например, если в одном регионе нет замера АИ-95 — используем АИ-92 * медианный коэффициент АИ95/АИ92 по РФ)
    ratio_95_92 = float((reg_prices["ai95_rub_l"] / reg_prices["ai92_rub_l"]).median())
    reg_prices["reg_ai95_rub"] = reg_prices["reg_ai95_rub"].fillna((reg_prices["ai92_rub_l"] * ratio_95_92).round(2))

    reg_prices_clean = reg_prices[
        ["norm_name", "reg_ai95_rub", "reg_diesel_rub", "reg_elec_tariff_rub", "reg_elec_over_rub"]
    ].rename(columns={"norm_name": "region_name"})

    # Слияние всех 85 субъектов
    reg = (
        legal.merge(pop_df, on="region_name", how="left")
        .merge(grp_df, on="region_name", how="left")
        .merge(inc_df, on="region_name", how="left")
        .merge(cars_df, on="region_name", how="left")
        .merge(reg_prices_clean, on="region_name", how="left")
    )

    # Расчёт ВРП на душу населения (тыс. руб. = млрд руб. * 1e6 / чел.)
    reg["grp_per_capita_krub"] = (reg["grp_2024_bln_rub"] * 1e6 / reg["region_population"]).round(1)
    reg["grp_growth_2022_2024_pct"] = (
        (reg["grp_2024_bln_rub"] - reg["grp_2022_bln_rub"]) / reg["grp_2022_bln_rub"] * 100.0
    ).round(1)

    # Проверка целостности на уровне 85 регионов
    key_cols = [
        "region_population",
        "region_urban_share_pct",
        "region_density_km2",
        "grp_per_capita_krub",
        "avg_income_rub",
        "cars_per_1000",
        "reg_ai95_rub",
        "reg_elec_tariff_rub",
    ]
    null_report = reg[key_cols].isna().sum()
    if null_report.sum() > 0:
        print("WARNING: Nulls in regional table:\n", null_report[null_report > 0])
        for c in key_cols:
            if reg[c].isna().any():
                missing_regs = reg.loc[reg[c].isna(), "region_name"].tolist()
                print(f"  Missing {c}: {missing_regs}")
                # Заполнение медианой по федеральному округу (только если реально отсутствует в Росстате)
                reg[c] = reg.groupby("federal_district")[c].transform(lambda s: s.fillna(s.median()))
                reg[c] = reg[c].fillna(reg[c].median())

    return reg


def build_datasets() -> None:
    reg_df = load_regional_tables()

    # 1. Загружаем 399 городов с координатами
    cities_all = pd.read_csv(RAW_DIR / "rosstat_cities_ru.csv")
    cities = cities_all[cities_all["lat"].notna() & cities_all["lon"].notna()].copy()
    cities["city_name"] = cities["city_name"].map(clean_city_name)
    cities["region_name"] = cities["region_name"].map(norm_region)
    cities = cities.drop_duplicates(subset=["city_name", "region_name"]).reset_index(drop=True)
    assert len(cities) == 399, f"Expected 399 cities, got {len(cities)}"

    # 2. Присоединяем климат NASA POWER (399 городов)
    climate = pd.read_csv(RAW_DIR / "climate_nasa_power_cities.csv")
    climate["city_name"] = climate["city_name"].map(clean_city_name)
    climate["region_name"] = climate["region_name"].map(norm_region)
    climate = climate.drop_duplicates(subset=["city_name", "region_name"])
    cities = cities.merge(
        climate[
            [
                "city_name",
                "region_name",
                "temp_jan_mean_c",
                "temp_jan_min_c",
                "temp_jul_mean_c",
                "temp_annual_mean_c",
                "cold_months_below_0c",
                "solar_irradiance_kwh_m2_day",
            ]
        ],
        on=["city_name", "region_name"],
        how="left",
    )

    # 3. Присоединяем число обычных АЗС (OSM, 399 городов)
    fuel_osm = pd.read_csv(RAW_DIR / "osm_fuel_counts_cities.csv")
    fuel_osm["city_name"] = fuel_osm["city_name"].map(clean_city_name)
    fuel_osm["region_name"] = fuel_osm["region_name"].map(norm_region)
    fuel_osm = fuel_osm.drop_duplicates(subset=["city_name", "region_name"])
    cities = cities.merge(
        fuel_osm[["city_name", "region_name", "fuel_stations_15km"]],
        on=["city_name", "region_name"],
        how="left",
    )

    # 4. Присоединяем городские цены Росстата (где город есть среди ~280 городов мониторинга)
    prices_raw = pd.read_csv(RAW_DIR / "rosstat_fuel_and_electricity_2026.csv")
    # Городские строки имеют код, НЕ заканчивающийся на 000000000 (кроме Москвы, СПб, Севастополя)
    city_prices = prices_raw.copy()
    city_prices["city_clean"] = city_prices["territory_name"].astype(str).str.strip()
    city_prices = city_prices.drop_duplicates(subset=["city_clean"])
    city_price_map_ai95 = dict(zip(city_prices["city_clean"], city_prices["ai95_rub_l"]))
    city_price_map_elec = dict(zip(city_prices["city_clean"], city_prices["elec_no_stove_min_rub_kwh"]))
    city_price_map_elec_over = dict(zip(city_prices["city_clean"], city_prices["elec_no_stove_over_rub_kwh"]))

    # 5. Присоединяем региональные макро-, тарифные и правовые признаки
    reg_cols_for_cities = [
        "region_name",
        "federal_district",
        "is_ufo",
        "region_population",
        "region_urban_share_pct",
        "region_density_km2",
        "grp_per_capita_krub",
        "grp_growth_2022_2024_pct",
        "avg_income_rub",
        "cars_per_1000",
        "reg_ai95_rub",
        "reg_elec_tariff_rub",
        "reg_elec_over_rub",
        "tax_exemption_level",
        "tax_hp_limit",
        "pilot_3835r_wave",
        "avtodor_toll_region",
        "free_municipal_parking",
        "legal_incentive_index",
    ]
    df = cities.drop(columns=["federal_district", "is_ufo_city", "wiki_title"]).merge(
        reg_df[reg_cols_for_cities].rename(columns={"free_municipal_parking": "region_free_parking_capital"}),
        on="region_name",
        how="left",
    )

    # Точные городские цены АИ-95 и тарифа ЭЭ (при наличии в Росстате -> город, иначе -> субъект РФ)
    df["gasoline_ai95_rub"] = df["city_name"].map(city_price_map_ai95).fillna(df["reg_ai95_rub"]).round(2)
    df["electricity_tariff_rub"] = df["city_name"].map(city_price_map_elec).fillna(df["reg_elec_tariff_rub"]).round(4)
    df["elec_over_limit_rub"] = df["city_name"].map(city_price_map_elec_over).fillna(df["reg_elec_over_rub"]).round(4)
    df["elec_over_limit_premium_rub"] = np.maximum(0.0, df["elec_over_limit_rub"] - df["electricity_tariff_rub"]).round(4)

    # 6. Геопространственные и городские признаки
    df["is_regional_capital"] = df["city_name"].isin(REGIONAL_CAPITALS).astype(int)
    df["is_resort_coastal"] = df["city_name"].isin(RESORT_COASTAL_CITIES).astype(int)
    # Городской флаг бесплатной парковки (только в городах, где подтверждена льгота на платных муниципальных зонах)
    df["free_municipal_parking"] = df["city_name"].isin(FREE_PARKING_CITIES).astype(int)
    # Пересчитаем городской индекс правовых стимулов на основе фактических городских и региональных мер
    df["dist_to_moscow_km"] = haversine_vec(55.7558, 37.6173, df["lat"].to_numpy(), df["lon"].to_numpy()).round(1)
    df["dist_to_m4_don_km"] = [
        round(point_to_polyline_km(r.lat, r.lon, M4_DON_WAYPOINTS), 1) for r in df.itertuples()
    ]
    df["on_m4_don"] = (df["dist_to_m4_don_km"] <= 25.0).astype(int)
    df["log_population"] = np.log1p(df["population"]).round(4)

    # 7. Инженерные экономические признаки (TCO 100 км пробега)
    # 18 кВт·ч / 100 км для типового электромобиля и 9 л / 100 км для сопоставимого ДВС (АИ-95)
    df["cost_100km_ev_rub"] = (df["electricity_tariff_rub"] * 18.0).round(2)
    df["cost_100km_ice_rub"] = (df["gasoline_ai95_rub"] * 9.0).round(2)
    df["ev_cost_advantage_ratio"] = (df["cost_100km_ice_rub"] / df["cost_100km_ev_rub"]).round(3)
    df["savings_15k_km_year_rub"] = ((df["cost_100km_ice_rub"] - df["cost_100km_ev_rub"]) * 150.0).round(0)

    # 8. Агрегация реальных ЭЗС из OpenStreetMap (радиус 15 км от центра каждого города)
    ezs = pd.read_csv(RAW_DIR / "osm_charging_stations_ru.csv")
    ezs_lats = ezs["lat"].to_numpy()
    ezs_lons = ezs["lon"].to_numpy()
    ezs_dc = ezs["is_dc_fast"].to_numpy()
    ezs_cap = ezs["capacity"].to_numpy()

    ezs_counts, ezs_dc_counts, ezs_ports = [], [], []
    for r in df.itertuples():
        dists = haversine_vec(r.lat, r.lon, ezs_lats, ezs_lons)
        mask = dists <= 15.0
        ezs_counts.append(int(mask.sum()))
        ezs_dc_counts.append(int(ezs_dc[mask].sum()))
        ezs_ports.append(int(ezs_cap[mask].sum()))

    df["ezs_count_15km"] = ezs_counts
    df["ezs_fast_dc_15km"] = ezs_dc_counts
    df["ezs_ports_15km"] = ezs_ports
    df["ezs_per_100k_pop"] = (df["ezs_count_15km"] / df["population"] * 100_000.0).round(3)
    df["ezs_per_100_fuel"] = np.where(
        df["fuel_stations_15km"] > 0,
        (df["ezs_count_15km"] / df["fuel_stations_15km"] * 100.0).round(3),
        0.0,
    )
    # Основная целевая переменная ML (docs/HYPOTHESES.md)
    df["target_log_ezs"] = np.log1p(df["ezs_count_15km"]).round(5)

    # Удаляем служебные промежуточные колонки reg_* чтобы не было дублей
    df = df.drop(columns=["reg_ai95_rub", "reg_elec_tariff_rub", "reg_elec_over_rub"])

    # Упорядочиваем колонки логически: идентификаторы -> таргеты -> Set A -> Set B -> Set C
    ordered_cols = [
        # Идентификаторы
        "city_name", "region_name", "federal_district", "is_ufo",
        # Целевая и вспомогательные инфраструктурные метрики (НЕ подаются как фичи в ML!)
        "target_log_ezs", "ezs_count_15km", "ezs_fast_dc_15km", "ezs_ports_15km",
        "ezs_per_100k_pop", "ezs_per_100_fuel",
        # Набор A: Энергетика и климат
        "electricity_tariff_rub", "elec_over_limit_rub", "elec_over_limit_premium_rub",
        "temp_jan_mean_c", "temp_jan_min_c", "temp_jul_mean_c", "temp_annual_mean_c",
        "cold_months_below_0c", "solar_irradiance_kwh_m2_day",
        # Набор B: Масштаб города и география
        "population", "log_population", "is_regional_capital", "fuel_stations_15km",
        "is_resort_coastal", "dist_to_moscow_km", "dist_to_m4_don_km", "lat", "lon",
        # Набор C (Экономика)
        "grp_per_capita_krub", "grp_growth_2022_2024_pct", "avg_income_rub",
        "region_urban_share_pct", "region_density_km2", "cars_per_1000",
        "gasoline_ai95_rub", "cost_100km_ev_rub", "cost_100km_ice_rub",
        "ev_cost_advantage_ratio", "savings_15k_km_year_rub",
        # Набор C (Право)
        "tax_exemption_level", "tax_hp_limit", "pilot_3835r_wave",
        "free_municipal_parking", "region_free_parking_capital",
        "avtodor_toll_region", "on_m4_don", "legal_incentive_index",
    ]
    df = df[ordered_cols].sort_values(["is_ufo", "population"], ascending=[False, False]).reset_index(drop=True)

    # Строгая проверка качества dataset.csv
    total_nulls = int(df.isna().sum().sum())
    assert total_nulls == 0, f"Unexpected NaNs in dataset.csv:\n{df.isna().sum()[df.isna().sum() > 0]}"
    assert len(df) == 399, f"Expected 399 rows, got {len(df)}"
    assert df.duplicated(subset=["city_name", "region_name"]).sum() == 0, "Duplicate cities found!"

    dataset_path = PROC_DIR / "dataset.csv"
    df.to_csv(dataset_path, index=False, encoding="utf-8-sig")
    print(f"Saved {dataset_path}: shape={df.shape}, nulls={total_nulls}")

    # -----------------------------------------------------------------------
    # 9. Сборка макро-витрины 85 субъектов РФ (regions_rf_summary.csv)
    # -----------------------------------------------------------------------
    # Привязываем каждую ЭЗС к ближайшему из 399 городов (если <= 80 км), чтобы честно агрегировать OSM по субъектам
    c_lats = df["lat"].to_numpy()
    c_lons = df["lon"].to_numpy()
    c_regs = df["region_name"].to_numpy()
    c_names = df["city_name"].to_numpy()
    c_ufo = df["is_ufo"].to_numpy()

    nearest_city, nearest_reg, nearest_dist, nearest_is_ufo = [], [], [], []
    for r in ezs.itertuples():
        dists = haversine_vec(r.lat, r.lon, c_lats, c_lons)
        idx = int(np.argmin(dists))
        nearest_city.append(c_names[idx])
        nearest_reg.append(c_regs[idx])
        nearest_dist.append(round(float(dists[idx]), 2))
        nearest_is_ufo.append(int(c_ufo[idx]))

    ezs["nearest_city"] = nearest_city
    ezs["nearest_region"] = nearest_reg
    ezs["dist_to_nearest_city_km"] = nearest_dist
    ezs["nearest_is_ufo"] = nearest_is_ufo
    ezs["dist_to_m4_don_km"] = [
        round(point_to_polyline_km(r.lat, r.lon, M4_DON_WAYPOINTS), 2) for r in ezs.itertuples()
    ]

    # Отбираем чистые ЭЗС ЮФО: ближайший город относится к ЮФО, расстояние <= 55 км, и строго внутри границ ЮФО
    ezs_ufo = ezs[
        (ezs["nearest_is_ufo"] == 1)
        & (ezs["dist_to_nearest_city_km"] <= 55.0)
        & (ezs["lat"] >= 43.38)  # южнее 43.38 — Абхазия
        & (ezs["lon"] >= 32.45)
        & (ezs["lon"] <= 49.30)
        # Исключаем точки севернее Перекопа/Арабатской стрелки вне Крыма
        & ~((ezs["lon"] < 38.2) & (ezs["lat"] > 46.05))
    ].copy().reset_index(drop=True)

    ezs_ufo_path = PROC_DIR / "ezs_points_ufo.csv"
    ezs_ufo.to_csv(ezs_ufo_path, index=False, encoding="utf-8-sig")
    print(f"Saved {ezs_ufo_path}: shape={ezs_ufo.shape}, DC fast={int(ezs_ufo['is_dc_fast'].sum())}")

    # Агрегация по 85 субъектам РФ (с исключением пограничных вне-российских точек в ЮФО-боксе)
    ezs_valid_ru = ezs[
        (ezs["dist_to_nearest_city_km"] <= 80.0)
        & ~((ezs["nearest_is_ufo"] == 1) & ((ezs["dist_to_nearest_city_km"] > 55.0) | (ezs["lat"] < 43.38) | ((ezs["lon"] < 38.2) & (ezs["lat"] > 46.05))))
    ].copy()
    reg_ezs_agg = (
        ezs_valid_ru.groupby("nearest_region")
        .agg(
            osm_ezs_total=("osm_id", "count"),
            osm_ezs_dc_fast=("is_dc_fast", "sum"),
            osm_ezs_ports=("capacity", "sum"),
        )
        .reset_index()
        .rename(columns={"nearest_region": "region_name"})
    )
    city_agg = (
        df.groupby("region_name")
        .agg(
            cities_in_dataset=("city_name", "count"),
            mean_temp_jan_c=("temp_jan_mean_c", "mean"),
            mean_cold_months=("cold_months_below_0c", "mean"),
            mean_solar_kwh_m2=("solar_irradiance_kwh_m2_day", "mean"),
            total_fuel_stations_cities=("fuel_stations_15km", "sum"),
        )
        .reset_index()
    )

    regions_summary = (
        reg_df.merge(reg_ezs_agg, on="region_name", how="left")
        .merge(city_agg, on="region_name", how="left")
    )
    for c in ("osm_ezs_total", "osm_ezs_dc_fast", "osm_ezs_ports"):
        regions_summary[c] = regions_summary[c].fillna(0).astype(int)
    regions_summary["osm_ezs_per_100k_pop"] = (
        regions_summary["osm_ezs_total"] / regions_summary["region_population"] * 100_000.0
    ).round(3)
    regions_summary["cost_100km_ev_rub"] = (regions_summary["reg_elec_tariff_rub"] * 18.0).round(2)
    regions_summary["cost_100km_ice_rub"] = (regions_summary["reg_ai95_rub"] * 9.0).round(2)
    regions_summary["ev_cost_advantage_ratio"] = (
        regions_summary["cost_100km_ice_rub"] / regions_summary["cost_100km_ev_rub"]
    ).round(3)
    for c in ("mean_temp_jan_c", "mean_cold_months", "mean_solar_kwh_m2"):
        regions_summary[c] = regions_summary[c].round(2)

    reg_path = PROC_DIR / "regions_rf_summary.csv"
    regions_summary.to_csv(reg_path, index=False, encoding="utf-8-sig")
    print(f"Saved {reg_path}: shape={regions_summary.shape}")

    # -----------------------------------------------------------------------
    # 10. Расширенная витрина 8 субъектов ЮФО (ufo_profile.csv)
    # -----------------------------------------------------------------------
    ufo_det = pd.read_csv(RAW_DIR / "ufo_detailed_profile_2026.csv")
    ufo_reg = regions_summary[regions_summary["is_ufo"] == 1].copy()
    ufo_profile = ufo_det.merge(
        ufo_reg[
            [
                "region_name",
                "region_population",
                "region_urban_share_pct",
                "region_density_km2",
                "grp_per_capita_krub",
                "avg_income_rub",
                "cars_per_1000",
                "reg_ai95_rub",
                "reg_elec_tariff_rub",
                "tax_exemption_level",
                "pilot_3835r_wave",
                "legal_incentive_index",
                "cities_in_dataset",
                "osm_ezs_total",
                "osm_ezs_dc_fast",
                "osm_ezs_per_100k_pop",
                "mean_temp_jan_c",
                "mean_cold_months",
                "mean_solar_kwh_m2",
            ]
        ],
        on="region_name",
        how="left",
    )
    # Расчёт стоимости 100 км пробега по 1-му, 2-му и 3-му тарифным диапазонам (18 кВт·ч) vs ДВС (9 л АИ-95)
    ufo_profile["cost_100km_ice_rub"] = (ufo_profile["reg_ai95_rub"] * 9.0).round(2)
    ufo_profile["cost_100km_ev_tier1_rub"] = (ufo_profile["elec_tier1_rub_kwh_oct2026"] * 18.0).round(2)
    ufo_profile["cost_100km_ev_tier2_rub"] = (ufo_profile["elec_tier2_rub_kwh_oct2026"] * 18.0).round(2)
    ufo_profile["cost_100km_ev_tier3_rub"] = (ufo_profile["elec_tier3_rub_kwh_oct2026"] * 18.0).round(2)
    # С учётом коммерческой быстрой ЭЗС (~20 руб./кВт·ч по данным 2ГИС для Юга РФ в 2026 г.)
    ufo_profile["cost_100km_ev_public_20rub"] = 360.0
    ufo_profile["advantage_tier1_x"] = (
        ufo_profile["cost_100km_ice_rub"] / ufo_profile["cost_100km_ev_tier1_rub"]
    ).round(2)
    ufo_profile["advantage_tier2_x"] = (
        ufo_profile["cost_100km_ice_rub"] / ufo_profile["cost_100km_ev_tier2_rub"]
    ).round(2)

    ufo_path = PROC_DIR / "ufo_profile.csv"
    ufo_profile.to_csv(ufo_path, index=False, encoding="utf-8-sig")
    print(f"Saved {ufo_path}: shape={ufo_profile.shape}")

    # Краткий диагностический вывод по ЮФО
    print("\n--- Итоговый срез 8 субъектов ЮФО ---")
    print(
        ufo_profile[
            [
                "region_name", "cities_in_dataset", "osm_ezs_total", "osm_ezs_dc_fast",
                "reg_ai95_rub", "elec_tier1_rub_kwh_oct2026", "elec_tier1_limit_kwh_month",
                "advantage_tier1_x", "legal_incentive_index",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    build_datasets()

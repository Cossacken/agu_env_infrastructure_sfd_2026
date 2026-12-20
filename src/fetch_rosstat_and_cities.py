"""
Скрипт выгрузки открытых таблиц Росстата (через MediaWiki API русской Википедии,
зеркалирующей официальные таблицы Росстата) и точных координат городов РФ и ЮФО.

Сохраняет в data/raw/:
- rosstat_cities_ru.csv          (все города РФ: название, регион, ФО, население, координаты)
- rosstat_regions_population.csv (население, городское %, плотность по субъектам РФ)
- rosstat_regions_grp.csv        (ВРП и ВРП на душу населения по субъектам РФ)
- rosstat_regions_cars.csv       (обеспеченность автомобилями на 1000 чел. по субъектам РФ)
- rosstat_regions_wages.csv      (средние зарплаты/доходы по субъектам РФ, если доступно)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

WIKI_API = "https://ru.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "AGU-Practice-EV-Research/1.0 (https://github.com/Cossacken/agu_env_infrastructure_sfd_2026)",
}

UFO_REGIONS = {
    "Республика Адыгея",
    "Адыгея",
    "Краснодарский край",
    "Ростовская область",
    "Волгоградская область",
    "Астраханская область",
    "Республика Калмыкия",
    "Калмыкия",
    "Республика Крым",
    "Крым",
    "Севастополь",
}


def fetch_wiki_html(page_title: str) -> str:
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
        "redirects": 1,
    }
    resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if "error" in payload:
        raise RuntimeError(f"Wiki API error for {page_title}: {payload['error']}")
    return payload["parse"]["text"]["*"]


def clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = text.replace("\xa0", " ").replace("\u2009", " ").replace("\u202f", " ")
    return re.sub(r"\s+", " ", text).strip()


def parse_number(text: str) -> float | None:
    s = clean_text(text)
    s = s.replace(" ", "").replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s or s in ("-", "."):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_html_table(table) -> pd.DataFrame:
    rows = []
    headers = []
    for tr in table.find_all("tr"):
        ths = tr.find_all("th")
        tds = tr.find_all("td")
        if ths and not tds and not headers:
            headers = [clean_text(th.get_text(" ", strip=True)) for th in ths]
        elif tds:
            vals = [clean_text(td.get_text(" ", strip=True)) for td in tds]
            rows.append(vals)
    if not rows:
        return pd.DataFrame()
    max_cols = max(len(r) for r in rows)
    if len(headers) < max_cols:
        headers = headers + [f"col_{i}" for i in range(len(headers), max_cols)]
    elif len(headers) > max_cols:
        headers = headers[:max_cols]
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    return pd.DataFrame(norm_rows, columns=headers)


def fetch_cities_with_wiki_titles() -> pd.DataFrame:
    print("Fetching Список_городов_России ...")
    html = fetch_wiki_html("Список_городов_России")
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")
    # Основная таблица городов имеет > 1000 строк
    main_table = max(tables, key=lambda t: len(t.find_all("tr")))

    records = []
    for tr in main_table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 6:
            continue
        # В таблице: №, Герб, Город, Регион, Федеральный округ, Население, Основание, Статус...
        # Находим ячейку с названием города и ссылкой
        city_td = tds[2]
        a_tag = city_td.find("a", href=True)
        city_name = clean_text(city_td.get_text(" ", strip=True))
        wiki_title = a_tag.get("title", city_name) if a_tag else city_name

        region_name = clean_text(tds[3].get_text(" ", strip=True))
        fed_district = clean_text(tds[4].get_text(" ", strip=True))
        pop_val = parse_number(tds[5].get_text(" ", strip=True))
        if not city_name or pop_val is None:
            continue
        records.append(
            {
                "city_name": city_name,
                "wiki_title": wiki_title,
                "region_name": region_name,
                "federal_district": fed_district,
                "population": int(round(pop_val)),
            }
        )

    df = pd.DataFrame(records)
    print(f"  Parsed {len(df)} cities total.")
    return df


def fetch_coordinates_for_titles(titles: list[str]) -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    batch_size = 45
    unique_titles = list(dict.fromkeys(titles))
    for i in range(0, len(unique_titles), batch_size):
        batch = unique_titles[i : i + batch_size]
        params = {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "coordinates",
            "colimit": "max",
            "format": "json",
            "redirects": 1,
        }
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        query = data.get("query", {})
        # Отслеживаем нормализацию и редиректы
        norm_map = {n["from"]: n["to"] for n in query.get("normalized", [])}
        redir_map = {r["from"]: r["to"] for r in query.get("redirects", [])}

        page_coords: dict[str, tuple[float, float]] = {}
        for page in query.get("pages", {}).values():
            c_list = page.get("coordinates")
            if c_list:
                page_coords[page["title"]] = (float(c_list[0]["lat"]), float(c_list[0]["lon"]))

        for t in batch:
            resolved = norm_map.get(t, t)
            resolved = redir_map.get(resolved, resolved)
            if resolved in page_coords:
                coords[t] = page_coords[resolved]
        time.sleep(0.25)
    return coords


def save_largest_wikitable(page_title: str, out_name: str) -> None:
    print(f"Fetching {page_title} ...")
    try:
        html = fetch_wiki_html(page_title)
        soup = BeautifulSoup(html, "html.parser")
        tables = soup.find_all("table")
        if not tables:
            print(f"  No table found on {page_title}")
            return
        best = max(tables, key=lambda t: len(t.find_all("tr")))
        df = parse_html_table(best)
        out_path = RAW_DIR / out_name
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  Saved {out_name}: {df.shape}")
    except Exception as exc:
        print(f"  Failed {page_title}: {exc}")


def main() -> None:
    cities_df = fetch_cities_with_wiki_titles()

    # Отбираем города для выгрузки координат:
    # 1) ВСЕ города ЮФО (любого размера!)
    # 2) Все города РФ с населением >= 45 000 чел.
    # 3) Гарантированно все административные центры (на всякий случай >= 10 000 или список столиц)
    is_ufo = cities_df["federal_district"].str.contains("Южн", case=False, na=False) | cities_df["region_name"].isin(
        UFO_REGIONS
    )
    small_capitals = {"Анадырь", "Нарьян-Мар", "Магас", "Салехард", "Горно-Алтайск", "Биробиджан"}
    selected_mask = is_ufo | (cities_df["population"] >= 45000) | cities_df["city_name"].isin(small_capitals)
    selected_titles = cities_df.loc[selected_mask, "wiki_title"].tolist()
    print(f"Fetching exact coordinates for {len(selected_titles)} selected cities (incl. all YuFO)...")
    coords_map = fetch_coordinates_for_titles(selected_titles)

    cities_df["lat"] = cities_df["wiki_title"].map(lambda t: coords_map.get(t, (None, None))[0])
    cities_df["lon"] = cities_df["wiki_title"].map(lambda t: coords_map.get(t, (None, None))[1])
    cities_df["is_ufo_city"] = is_ufo.astype(int)

    out_cities = RAW_DIR / "rosstat_cities_ru.csv"
    cities_df.to_csv(out_cities, index=False, encoding="utf-8-sig")
    print(
        f"Saved {out_cities}: total={len(cities_df)}, with_coords={cities_df['lat'].notna().sum()}, "
        f"ufo_cities={cities_df['is_ufo_city'].sum()}"
    )

    # Выгружаем региональные таблицы Росстата
    save_largest_wikitable("Население_субъектов_Российской_Федерации", "rosstat_regions_population.csv")
    save_largest_wikitable("Список_субъектов_Российской_Федерации_по_валовому_продукту", "rosstat_regions_grp.csv")
    save_largest_wikitable("Автомобилизация_субъектов_Российской_Федерации", "rosstat_regions_cars.csv")
    save_largest_wikitable("Доходы_населения_России", "rosstat_regions_income.csv")


if __name__ == "__main__":
    main()

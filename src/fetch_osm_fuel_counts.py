"""
Выгрузка числа обычных автозаправочных станций (amenity=fuel) в радиусе 15 км
для каждого из 399 отобранных городов РФ (включая все города ЮФО) из OpenStreetMap
(overpass.openstreetmap.fr).

Назначение признака:
- Объективный городской прокси интенсивности автотрафика и развитости дорожной сети;
- Позволяет рассчитать метрику «ЭЗС на 100 обычных АЗС» (степень электрификации заправочной сети).

Сохраняет: data/raw/osm_fuel_counts_cities.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CITIES_PATH = RAW_DIR / "rosstat_cities_ru.csv"
CACHE_PATH = RAW_DIR / "osm_fuel_counts_cache.json"
OUT_PATH = RAW_DIR / "osm_fuel_counts_cities.csv"

OVERPASS_URL = "https://overpass.openstreetmap.fr/api/interpreter"
HEADERS = {
    "User-Agent": "AGU-Practice-EV-Research/1.0 (https://github.com/Cossacken/agu_env_infrastructure_sfd_2026)",
}


def fetch_fuel_count_batch(rows: list[dict]) -> dict[str, int]:
    """Один быстрый Overpass-запрос возвращает `out count;` для батча городов."""
    lines = ["[out:json][timeout:60];"]
    for r in rows:
        lat, lon = float(r["lat"]), float(r["lon"])
        lines.append(f'nwr["amenity"="fuel"](around:15000,{lat:.4f},{lon:.4f});')
        lines.append("out count;")
    query = "\n".join(lines)

    for attempt in range(1, 5):
        try:
            resp = requests.post(OVERPASS_URL, data={"data": query}, headers=HEADERS, timeout=75)
            if resp.status_code == 200 and resp.text.lstrip().startswith("{"):
                elems = resp.json().get("elements", [])
                counts = [int(el.get("tags", {}).get("total", 0)) for el in elems if el.get("type") == "count"]
                if len(counts) == len(rows):
                    return {r["city_key"]: c for r, c in zip(rows, counts)}
            if resp.status_code == 403:
                raise PermissionError(f"HTTP 403 blocked: {resp.text[:100]}")
            print(f"  HTTP {resp.status_code} (attempt {attempt})", flush=True)
        except PermissionError:
            raise
        except Exception as exc:
            print(f"  Error (attempt {attempt}): {exc}", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError("Overpass FR fuel count batch failed.")


def main() -> None:
    cities = pd.read_csv(CITIES_PATH)
    target = cities[cities["lat"].notna() & cities["lon"].notna()].copy()
    target["city_key"] = target["city_name"] + " | " + target["region_name"]
    target = target.drop_duplicates(subset=["city_key"]).reset_index(drop=True)

    cache: dict[str, int] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    missing = target[~target["city_key"].isin(cache.keys())].to_dict(orient="records")
    print(f"OSM fuel counts: total={len(target)}, cached={len(cache)}, remaining={len(missing)}", flush=True)

    batch_size = 20
    for i in range(0, len(missing), batch_size):
        chunk = missing[i : i + batch_size]
        res = fetch_fuel_count_batch(chunk)
        cache.update(res)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"  Progress: {len(cache)}/{len(target)}", flush=True)
        time.sleep(0.8)

    out = target[["city_name", "region_name", "lat", "lon"]].copy()
    out["fuel_stations_15km"] = target["city_key"].map(cache)
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved {OUT_PATH}: {out.shape}", flush=True)


if __name__ == "__main__":
    main()

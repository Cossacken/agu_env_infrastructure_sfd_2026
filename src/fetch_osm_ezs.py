"""
Скрипт быстрой и точной выгрузки реальных электрозарядных станций (ЭЗС)
по всем 399 отобранным городам России и всему Южному федеральному округу (ЮФО)
из OpenStreetMap (Overpass API).

Стратегия (без захвата соседних стран и без таймаутов):
1) Полный bounding box ЮФО + Крым/Севастополь (уже закэширован в osm_chunks/ufo_south.json — 351 объект).
2) Батч-запросы Overpass `around:20000,lat,lon` по 25 городам РФ из data/raw/rosstat_cities_ru.csv.
   Каждый запрос возвращает только реальные ЭЗС в радиусе 20 км от городов РФ за 1–3 секунды.

Сохраняет в data/raw/:
- osm_charging_stations_ru.csv
- osm_charging_stations_meta.json
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CHUNKS_DIR = RAW_DIR / "osm_chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
CITIES_PATH = RAW_DIR / "rosstat_cities_ru.csv"

OVERPASS_ENDPOINTS = [
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]

HEADERS = {
    "User-Agent": "AGU-Practice-EV-Research/1.0 (https://github.com/Cossacken/agu_env_infrastructure_sfd_2026)",
}


def build_around_query(coords: list[tuple[float, float]], radius_m: int = 20000) -> str:
    lines = ["[out:json][timeout:60];", "("]
    for lat, lon in coords:
        lines.append(f'  nwr["amenity"="charging_station"](around:{radius_m},{lat:.4f},{lon:.4f});')
    lines.append(");")
    lines.append("out center;")
    return "\n".join(lines)


def fetch_overpass(query: str, label: str) -> list[dict]:
    cache_file = CHUNKS_DIR / f"{label}.json"
    if cache_file.exists():
        elems = json.loads(cache_file.read_text(encoding="utf-8"))
        print(f"  [{label}] Cached: {len(elems)} elements", flush=True)
        return elems

    last_err = None
    for attempt in range(1, 5):
        for url in OVERPASS_ENDPOINTS:
            try:
                resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=65)
                if resp.status_code == 200 and resp.text.lstrip().startswith("{"):
                    data = resp.json()
                    elems = data.get("elements", [])
                    cache_file.write_text(json.dumps(elems, ensure_ascii=False), encoding="utf-8")
                    print(f"  [{label}] OK via {url.split('/')[2]}: {len(elems)} elements", flush=True)
                    return elems
                print(f"  [{label}] HTTP {resp.status_code} via {url.split('/')[2]} (attempt {attempt})", flush=True)
            except Exception as exc:
                last_err = exc
                print(f"  [{label}] Error via {url.split('/')[2]} (attempt {attempt}): {exc}", flush=True)
            time.sleep(3)
        wait_s = 8 * attempt
        print(f"  [{label}] Sleeping {wait_s}s...", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"[{label}] All Overpass endpoints failed: {last_err}")


def parse_power_kw(tags: dict) -> float | None:
    candidates: list[float] = []
    for k, v in tags.items():
        if not isinstance(v, str):
            continue
        if k.endswith(":output") or k in ("output", "maxpower", "power", "charging_station:output"):
            for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(kW|kw|кВт|W|Вт)?", v):
                val = float(m.group(1).replace(",", "."))
                unit = (m.group(2) or "").lower()
                if unit in ("w", "вт") and val > 500:
                    val = val / 1000.0
                if 1.0 <= val <= 1000.0:
                    candidates.append(val)
    return max(candidates) if candidates else None


def detect_dc_fast(tags: dict, max_kw: float | None) -> int:
    if max_kw is not None and max_kw >= 40.0:
        return 1
    dc_keys = (
        "socket:chademo",
        "socket:type2_combo",
        "socket:ccs",
        "socket:gb_t_dc",
        "socket:tesla_supercharger",
    )
    for key in dc_keys:
        val = str(tags.get(key, "")).strip().lower()
        if val and val not in ("0", "no", "false"):
            return 1
    desc = " ".join(str(tags.get(k, "")).lower() for k in ("name", "description", "operator", "brand"))
    if any(tok in desc for tok in ("dc", "быстр", "ccs", "chademo", "150 квт", "120 квт", "60 квт", "50 квт")):
        return 1
    return 0


def parse_capacity(tags: dict) -> int:
    cap = tags.get("capacity")
    if cap is not None:
        m = re.search(r"\d+", str(cap))
        if m:
            val = int(m.group(0))
            if 1 <= val <= 100:
                return val
    total = 0
    for k, v in tags.items():
        if k.startswith("socket:") and k.count(":") == 1 and str(v).isdigit():
            total += int(v)
    return total if total > 0 else 1


def main() -> None:
    cities = pd.read_csv(CITIES_PATH)
    target = cities[cities["lat"].notna() & cities["lon"].notna()].copy()
    print(f"Loaded {len(target)} target Russian cities with coordinates.", flush=True)

    all_elements: list[dict] = []
    # 1) Включаем полный кэш ЮФО (включая трассовые ЭЗС вне 20 км от городов, например на М-4 Дон)
    ufo_cache = CHUNKS_DIR / "ufo_south.json"
    if ufo_cache.exists():
        ufo_elems = json.loads(ufo_cache.read_text(encoding="utf-8"))
        print(f"  [ufo_south] Loaded full YuFO bbox cache: {len(ufo_elems)} elements", flush=True)
        all_elements.extend(ufo_elems)

    # 2) Выгружаем ЭЗС вокруг всех не-ЮФО городов батчами по 15 городов (плюс контрольно ЮФО уже покрыт)
    non_ufo = target[target["is_ufo_city"] == 0].reset_index(drop=True)
    coords_list = list(zip(non_ufo["lat"].astype(float), non_ufo["lon"].astype(float)))
    batch_size = 15
    for idx in range(0, len(coords_list), batch_size):
        batch = coords_list[idx : idx + batch_size]
        label = f"cities_fr_batch_{idx // batch_size:02d}"
        elems = fetch_overpass(build_around_query(batch, radius_m=20000), label)
        all_elements.extend(elems)
        time.sleep(1.0)

    seen: set[tuple[str, int]] = set()
    rows: list[dict] = []
    for el in all_elements:
        key = (el.get("type", ""), int(el.get("id", 0)))
        if key in seen:
            continue
        seen.add(key)

        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue

        tags = el.get("tags", {}) or {}
        if tags.get("motorcar") == "no" or (
            tags.get("bicycle") == "yes"
            and tags.get("motorcar") != "yes"
            and not any(k.startswith("socket:") for k in tags)
        ):
            continue

        max_kw = parse_power_kw(tags)
        is_dc_fast = detect_dc_fast(tags, max_kw)
        capacity = parse_capacity(tags)

        rows.append(
            {
                "osm_type": el.get("type"),
                "osm_id": el.get("id"),
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "name": tags.get("name", ""),
                "operator": tags.get("operator", "") or tags.get("brand", "") or tags.get("network", ""),
                "addr_city": tags.get("addr:city", ""),
                "addr_region": tags.get("addr:region", ""),
                "max_power_kw": max_kw,
                "is_dc_fast": is_dc_fast,
                "capacity": capacity,
                "fee": tags.get("fee", ""),
                "access": tags.get("access", ""),
                "has_ccs": int(bool(tags.get("socket:type2_combo") or tags.get("socket:ccs"))),
                "has_chademo": int(bool(tags.get("socket:chademo"))),
                "has_gbt": int(bool(tags.get("socket:gb_t_dc") or tags.get("socket:gb_t_ac") or tags.get("socket:gb_t"))),
                "has_type2": int(bool(tags.get("socket:type2") or tags.get("socket:type2_cable"))),
                "opening_hours": tags.get("opening_hours", ""),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = RAW_DIR / "osm_charging_stations_ru.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    meta = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_stations": int(len(df)),
        "dc_fast_stations": int(df["is_dc_fast"].sum()),
        "with_power_tag": int(df["max_power_kw"].notna().sum()),
        "ufo_bbox_count": int(
            ((df["lat"] >= 43.3) & (df["lat"] <= 51.3) & (df["lon"] >= 32.4) & (df["lon"] <= 49.5)).sum()
        ),
    }
    (RAW_DIR / "osm_charging_stations_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved:", csv_path, flush=True)
    print("Summary:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

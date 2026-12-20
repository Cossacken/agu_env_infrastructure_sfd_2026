"""
Скрипт выгрузки 30-летней официальной климатологии NASA POWER (1991–2020)
для всех 399 отобранных городов России (включая все 96 городов ЮФО).

Источник: NASA Prediction Of Worldwide Energy Resources (POWER) API
URL: https://power.larc.nasa.gov/api/temporal/climatology/point

Извлекает для каждого города:
- temp_jan_mean_c              (средняя температура января, °C)
- temp_jan_min_c               (средний минимум января, °C — фактор зимней потери хода батареи)
- temp_jul_mean_c              (средняя температура июля, °C — нагрузка на кондиционирование в ЮФО)
- temp_annual_mean_c           (среднегодовая температура, °C)
- cold_months_below_0c         (число месяцев в году со средней T < 0 °C)
- solar_irradiance_kwh_m2_day  (среднегодовая солнечная инсоляция, кВт·ч/м²/день — потенциал ВИЭ/СЭС для ЭЗС)

Сохраняет в data/raw/climate_nasa_power_cities.csv.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CITIES_PATH = RAW_DIR / "rosstat_cities_ru.csv"
CACHE_PATH = RAW_DIR / "climate_nasa_power_cache.json"
OUT_PATH = RAW_DIR / "climate_nasa_power_cities.csv"

NASA_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
HEADERS = {
    "User-Agent": "AGU-Practice-EV-Research/1.0 (https://github.com/Cossacken/agu_env_infrastructure_sfd_2026)",
}


def fetch_one_city(row_dict: dict) -> tuple[str, dict]:
    key = row_dict["city_key"]
    params = {
        "parameters": "T2M,T2M_MIN,T2M_MAX,ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "longitude": round(float(row_dict["lon"]), 4),
        "latitude": round(float(row_dict["lat"]), 4),
        "format": "JSON",
    }
    for attempt in range(1, 5):
        try:
            resp = requests.get(NASA_URL, params=params, headers=HEADERS, timeout=30)
            if resp.status_code == 200:
                p = resp.json()["properties"]["parameter"]
                t2m = p["T2M"]
                t2m_min = p["T2M_MIN"]
                solar = p["ALLSKY_SFC_SW_DWN"]
                cold_months = sum(1 for m in MONTHS if t2m.get(m, 0) < 0.0)
                return key, {
                    "city_name": row_dict["city_name"],
                    "region_name": row_dict["region_name"],
                    "lat": row_dict["lat"],
                    "lon": row_dict["lon"],
                    "temp_jan_mean_c": round(float(t2m["JAN"]), 2),
                    "temp_jan_min_c": round(float(t2m_min["JAN"]), 2),
                    "temp_jul_mean_c": round(float(t2m["JUL"]), 2),
                    "temp_annual_mean_c": round(float(t2m["ANN"]), 2),
                    "cold_months_below_0c": int(cold_months),
                    "solar_irradiance_kwh_m2_day": round(float(solar["ANN"]), 2),
                }
            if resp.status_code == 403:
                raise PermissionError(f"HTTP 403 blocked: {resp.text[:100]}")
        except PermissionError:
            raise
        except Exception:
            pass
        time.sleep(2 * attempt)
    raise RuntimeError(f"NASA POWER failed for {key}")


def main() -> None:
    cities = pd.read_csv(CITIES_PATH)
    target = cities[cities["lat"].notna() & cities["lon"].notna()].copy()
    target["city_key"] = target["city_name"] + " | " + target["region_name"]
    target = target.drop_duplicates(subset=["city_key"]).reset_index(drop=True)

    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    missing = target[~target["city_key"].isin(cache.keys())].to_dict(orient="records")
    print(f"NASA POWER climate: total={len(target)}, cached={len(cache)}, to_fetch={len(missing)}", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_one_city, r) for r in missing]
        for fut in as_completed(futs):
            key, val = fut.result()
            cache[key] = val
            done += 1
            if done % 50 == 0 or done == len(missing):
                CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                print(f"  Progress: {len(cache)}/{len(target)}", flush=True)

    out_df = pd.DataFrame([cache[k] for k in target["city_key"] if k in cache])
    out_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved {OUT_PATH}: {out_df.shape}", flush=True)


if __name__ == "__main__":
    main()

"""
Скрипт скачивания и первичного парсинга официального файла Росстата:
«Средние потребительские цены на отдельные виды товаров и услуг по Российской Федерации,
федеральным округам, субъектам Российской Федерации (ноябрь 2026 г.)»
URL: https://rosstat.gov.ru/storage/mediabank/sred_potreb_cen_11-2026.xlsx

Извлекает по всем субъектам РФ:
- Средняя потребительская цена бензина АИ-92, АИ-95, АИ-98, дизельного топлива (руб./л)
- Средний тариф на электроэнергию (квартиры без электроплит и с электроплитами, руб./кВт·ч)

Сохраняет:
- data/raw/rosstat_sred_potreb_cen_11-2026.xlsx (оригинал Росстата)
- data/raw/rosstat_fuel_and_electricity_2026.csv (извлечённая таблица по субъектам РФ)
"""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

ROSSTAT_XLSX_URL = "https://rosstat.gov.ru/storage/mediabank/sred_potreb_cen_11-2026.xlsx"
XLSX_PATH = RAW_DIR / "rosstat_sred_potreb_cen_11-2026.xlsx"
OUT_CSV = RAW_DIR / "rosstat_fuel_and_electricity_2026.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
}


def download_file() -> None:
    if XLSX_PATH.exists() and XLSX_PATH.stat().st_size > 100_000:
        print(f"Using cached {XLSX_PATH.name} ({XLSX_PATH.stat().st_size:,} bytes)", flush=True)
        return
    print(f"Downloading {ROSSTAT_XLSX_URL} ...", flush=True)
    resp = requests.get(ROSSTAT_XLSX_URL, headers=HEADERS, verify=False, timeout=90)
    resp.raise_for_status()
    XLSX_PATH.write_bytes(resp.content)
    print(f"Saved {XLSX_PATH.name} ({len(resp.content):,} bytes)", flush=True)


def inspect_and_extract() -> None:
    wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)
    print("Sheets:", wb.sheetnames, flush=True)

    # Ищем строки товаров/услуг (бензин и электроэнергия) на всех листах
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        print(f"Sheet '{sheet_name}': {len(rows)} rows x {len(rows[0]) if rows else 0} cols", flush=True)
        # Показываем первые 6 строк и ищем ключевые товары
        for idx, row in enumerate(rows[:6]):
            non_empty = [str(c)[:40] for c in row[:8] if c is not None]
            if non_empty:
                print(f"  row[{idx}]: {non_empty}", flush=True)

        matches = []
        for idx, row in enumerate(rows):
            first = str(row[0] or "").strip()
            low = first.lower()
            if any(k in low for k in ("бензин", "дизельное топливо", "электроэнерг", "газ сетевой")):
                matches.append((idx, first))
        if matches:
            print(f"  Matches in '{sheet_name}':", flush=True)
            for idx, name in matches[:20]:
                print(f"    row[{idx}]: {name}", flush=True)

    wb.close()


if __name__ == "__main__":
    download_file()
    inspect_and_extract()

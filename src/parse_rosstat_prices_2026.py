"""
Парсер официального файла Росстата (ноябрь 2026 г.):
data/raw/rosstat_sred_potreb_cen_11-2026.xlsx
URL: https://rosstat.gov.ru/storage/mediabank/sred_potreb_cen_11-2026.xlsx

Извлекает:
1. data/raw/rosstat_fuel_and_electricity_2026.csv — срез за ноябрь 2026 г. (после индексации
   тарифов 01.10.2026!) по РФ, ФО, всем субъектам РФ и ~280 городам мониторинга Росстата:
   бензин АИ-92/95/98, ДТ, газовое моторное топливо, тарифы на электроэнергию (руб./кВт·ч).
2. data/raw/rosstat_ufo_monthly_prices_2026.csv — помесячная динамика (01.2026–11.2026)
   цен на АИ-95 и электроэнергию по РФ и 8 субъектам ЮФО.
"""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
XLSX_PATH = RAW_DIR / "rosstat_sred_potreb_cen_11-2026.xlsx"
OUT_NOV_CSV = RAW_DIR / "rosstat_fuel_and_electricity_2026.csv"
OUT_UFO_MONTHLY = RAW_DIR / "rosstat_ufo_monthly_prices_2026.csv"

UFO_NAMES = {
    "Российская Федерация",
    "Южный федеральный округ",
    "Республика Адыгея (Адыгея)",
    "Республика Калмыкия",
    "Республика Крым",
    "Краснодарский край",
    "Астраханская область",
    "Волгоградская область",
    "Ростовская область",
    "Город федерального значения Севастополь",
    "г. Севастополь",
}


def find_target_columns(header_row: tuple) -> dict[str, int]:
    """Находит индексы колонок топлива и электроэнергии в строке заголовков (row[4])."""
    col_map: dict[str, int] = {}
    for idx, val in enumerate(header_row):
        if val is None:
            continue
        s = str(val).strip()
        low = s.lower()
        if "аи-92" in low:
            col_map["ai92_rub_l"] = idx
        elif "аи-95" in low:
            col_map["ai95_rub_l"] = idx
        elif "аи-98" in low:
            col_map["ai98_rub_l"] = idx
        elif "дизельное топливо" in low:
            col_map["diesel_rub_l"] = idx
        elif "газовое моторное" in low:
            col_map["gas_motor_rub_l"] = idx
        elif "услуги по снабжению электроэнергией" in low:
            col_map["elec_general_100kwh"] = idx
        elif "без электроплит за минимальный объем" in low:
            col_map["elec_no_stove_min_100kwh"] = idx
        elif "без электроплит сверх минимального" in low:
            col_map["elec_no_stove_over_100kwh"] = idx
        elif "с электроплитами за минимальный объем" in low:
            col_map["elec_with_stove_min_100kwh"] = idx
        elif "с электроплитами сверх минимального" in low:
            col_map["elec_with_stove_over_100kwh"] = idx
    return col_map


def to_float(v) -> float | None:
    if v is None:
        return None
    try:
        s = str(v).replace(" ", "").replace(",", ".").strip()
        if not s or s in ("-", "...", "…"):
            return None
        return float(s)
    except ValueError:
        return None


def main() -> None:
    wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)
    ws_nov = wb["11(2026)"]
    rows_nov = list(ws_nov.iter_rows(values_only=True))

    # row[3] имеет 'Код территории', 'Наименование территории', затем коды товаров;
    # row[4] имеет названия товаров (может быть сдвинуто на 2 столбца или начинаться с col 2!)
    row3 = rows_nov[3]
    row4 = rows_nov[4]
    # Проверим выравнивание row4 относительно row3
    print("row3[:5]:", row3[:5])
    print("row4[:5]:", row4[:5])
    offset = 2 if (row4[0] is not None and "территор" not in str(row4[0]).lower() and row3[0] is not None and "код" in str(row3[0]).lower() and len([c for c in row4 if c is not None]) == len(row3) - 2) else 0
    # Точнее проверим: где стоит первый непустой заголовок в row4
    if row4[0] is not None and "говядина" in str(row4[0]).lower():
        # Значит в openpyxl merged cells сдвинуты или col0=None? Проверим длину row4
        offset = 0
        for i in range(len(row4)):
            if row4[i] is not None:
                print(f"First non-null in row4 at col {i}: {row4[i]}")
                break
        # Посмотрим соответствие row5[2] ('697.4') -> Говядина, значит если Говядина в row4[2] то offset=0, если в row4[0] то offset=2
        if row4[2] is not None and "говядина" in str(row4[2]).lower():
            offset = 0
        elif row4[0] is not None and "говядина" in str(row4[0]).lower():
            offset = 2
    print("Detected header-to-data column offset:", offset)

    col_map = find_target_columns(row4)
    # Применяем offset к индексам данных
    data_col_map = {k: v + offset for k, v in col_map.items()}
    print("Data column indices:", data_col_map)

    records = []
    for row in rows_nov[5:]:
        code = row[0]
        terr = row[1]
        if terr is None or not str(terr).strip():
            continue
        rec = {
            "territory_code": str(code).strip() if code is not None else "",
            "territory_name": str(terr).strip(),
        }
        for name, cidx in data_col_map.items():
            val = to_float(row[cidx]) if cidx < len(row) else None
            if name.endswith("_100kwh"):
                out_name = name.replace("_100kwh", "_rub_kwh")
                rec[out_name] = round(val / 100.0, 4) if val is not None else None
            else:
                rec[name] = val
        records.append(rec)

    df_nov = pd.DataFrame(records)
    df_nov.to_csv(OUT_NOV_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {OUT_NOV_CSV}: {df_nov.shape}")
    print("\nPreview for Russia & YuFO (Nov 2026):")
    mask_ufo = df_nov["territory_name"].isin(UFO_NAMES) | df_nov["territory_name"].str.contains(
        "Адыгея|Краснодар|Ростов|Волгоград|Астрахан|Калмык|Крым|Севастопол|Майкоп|Сочи", case=False, na=False
    )
    print(df_nov[mask_ufo].head(20).to_string(index=False))

    # Помесячная динамика 01(2026)..11(2026) для РФ и 8 субъектов ЮФО
    monthly_rows = []
    for month_num in range(1, 12):
        sname = f"{month_num:02d}(2026)"
        if sname not in wb.sheetnames:
            continue
        ws = wb[sname]
        for row in ws.iter_rows(min_row=6, values_only=True):
            terr = str(row[1] or "").strip()
            if terr in UFO_NAMES:
                item = {"month": f"2026-{month_num:02d}", "territory_name": terr}
                for name, cidx in data_col_map.items():
                    val = to_float(row[cidx]) if cidx < len(row) else None
                    if name.endswith("_100kwh"):
                        out_name = name.replace("_100kwh", "_rub_kwh")
                        item[out_name] = round(val / 100.0, 4) if val is not None else None
                    else:
                        item[name] = val
                monthly_rows.append(item)

    df_monthly = pd.DataFrame(monthly_rows)
    df_monthly.to_csv(OUT_UFO_MONTHLY, index=False, encoding="utf-8-sig")
    print(f"\nSaved {OUT_UFO_MONTHLY}: {df_monthly.shape}")
    wb.close()


if __name__ == "__main__":
    main()

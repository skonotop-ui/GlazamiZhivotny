#!/usr/bin/env python3
"""
Валидатор отчёта Stage 1 (Stage1_Report.txt), v1.20.

Принцип: диагностика только собирает факты, валидатор проверяет их,
решение о разблокировке Stage 2 принимается отдельно.
Валидатор FAIL-CLOSED: отсутствующие данные = BLOCKED, а не PASS.

Проверяет:
  - Margin Mode (Hedging/Netting) -> какие EA разрешены;
  - Stop Out Mode + Level, Leverage -> пригодность для разгона;
  - Currency: риск сравнивается в единицах валюты счёта (без
    предположения «cents»);
  - По КАЖДОМУ символу: Volume Min/Step/Max, Stops Level, Filling,
    Execution Mode, маржа и убыток мин. лота (OrderCalcProfit);
  - Полноту: ноль блоков символов или пустые поля -> BLOCKED.

Использование:
  python3 tools/validate_stage1.py Stage1_Report.txt
  python3 tools/validate_stage1.py Stage1_Report.txt --risk 5 --sl-points 200

--risk: лимит риска в ЕДИНИЦАХ ВАЛЮТЫ СЧЁТА из отчёта.
"""

import argparse
import re
import sys

MIN_LEVERAGE = 1000
MAX_STOP_OUT = 20.0  # %
REQUIRED_SYMBOLS = {"EURUSD", "GBPJPY", "AUDCAD", "AUDNZD",
                    "NZDCAD", "EURCHF", "USDCAD", "XAUUSD"}


def section(text: str, start: str, end: str | None) -> str:
    """Вырезает секцию между маркерами (парсинг только внутри неё)."""
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i) if end else len(text)
    return text[i:j if j >= 0 else len(text)]


def parse_report(text: str) -> dict:
    d: dict = {"symbols": {}}
    acc = section(text, "[1. ACCOUNT PARAMETERS]", "[2.")
    d["margin_mode"] = (m.group(1).upper() if (m := re.search(
        r"Margin Mode:\s*(HEDGING|NETTING|EXCHANGE)", acc, re.I)) else None)
    d["leverage"] = (int(m.group(1)) if (m := re.search(
        r"Leverage:\s*1:(\d+)", acc)) else None)
    d["stop_out"] = (float(m.group(1)) if (m := re.search(
        r"Stop Out Level:\s*([\d.]+)\s*%", acc)) else None)
    d["so_mode"] = (m.group(1).upper() if (m := re.search(
        r"Stop Out Mode:\s*(PERCENT|MONEY)", acc, re.I)) else None)
    d["currency"] = (m.group(1) if (m := re.search(
        r"Currency:\s*(\S+)", acc)) else None)
    d["trade_mode"] = (m.group(1) if (m := re.search(
        r"Trade Mode:\s*(\S+)", acc)) else None)

    # Блоки символов: риск и маржа — строго внутри своего блока
    parts = re.split(r"---\s*(\S+)\s*---", text)
    for i in range(1, len(parts), 2):
        sym, body = parts[i], parts[i + 1]
        e: dict = {}
        if "NOT COLLECTED" in body and "Volume Min" not in body:
            e["status"] = "NOT COLLECTED"
            d["symbols"][sym] = e
            continue
        m = re.search(r"Volume Min / Step / Max:\s*([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)", body)
        if m:
            e["vol_min"], e["vol_step"], e["vol_max"] = map(float, m.groups())
        m = re.search(r"Stops Level / Freeze Level \(pts\):\s*(\d+)\s*/\s*(\d+)", body)
        if m:
            e["stops_level"], e["freeze_level"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"Filling Modes Bitmask:\s*(\d+)", body)
        if m:
            e["filling"] = int(m.group(1))
        m = re.search(r"Execution Mode:\s*(\S+)", body)
        if m:
            e["exmode"] = m.group(1)
        m = re.search(r"Current Spread \(pts\):\s*(\d+)", body)
        if m:
            e["spread"] = int(m.group(1))
        m = re.search(r"Margin for MinLot[^:]*:\s*([\d.]+)\s*(\S+)", body)
        if m:
            e["margin_minlot"], e["margin_cur"] = float(m.group(1)), m.group(2)
        m = re.search(r"Loss on MinLot at\s*(\d+)\s*pts SL:\s*([\d.]+)\s*(\S+)", body)
        if m:
            e["test_sl_points"] = int(m.group(1))
            e["test_loss"] = float(m.group(2))
            e["loss_cur"] = m.group(3)
        d["symbols"][sym] = e
    return d


def main() -> int:
    p = argparse.ArgumentParser(description="Валидатор отчёта Stage 1 v1.20 (fail-closed)")
    p.add_argument("report", help="Путь к Stage1_Report.txt")
    p.add_argument("--risk", type=float, default=5.0,
                   help="Лимит риска в единицах валюты счёта (по умолчанию 5)")
    p.add_argument("--sl-points", type=int, default=200,
                   help="Тестовый SL в пунктах (для пересчёта)")
    args = p.parse_args()

    try:
        text = open(args.report, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print(f"Не могу прочитать {args.report}: {e}", file=sys.stderr)
        return 1

    d = parse_report(text)
    problems: list[str] = []
    notes: list[str] = []

    print("=== STAGE 1 VALIDATION v1.20 (fail-closed) ===")
    print(f"Currency:    {d['currency'] or 'NOT COLLECTED'}")
    print(f"Trade Mode:  {d['trade_mode'] or 'NOT COLLECTED'}")
    print(f"Margin Mode: {d['margin_mode'] or 'NOT COLLECTED'}")
    print(f"Leverage:    {d['leverage'] if d['leverage'] is not None else 'NOT COLLECTED'}")
    print(f"Stop Out:    {d['so_mode'] or 'NOT COLLECTED'} "
          f"{d['stop_out'] if d['stop_out'] is not None else 'NOT COLLECTED'}%")

    # 1. Margin Mode (обязательно)
    if d["margin_mode"] == "HEDGING":
        notes.append("HEDGING: EA-01..EA-04 разрешены.")
    elif d["margin_mode"] == "NETTING":
        notes.append("NETTING: EA-01/EA-02 ЗАБЛОКИРОВАНЫ (нужен Hedging). "
                     "EA-03/EA-04 разрешены.")
        problems.append("Margin Mode = NETTING")
    else:
        problems.append("Margin Mode отсутствует (fail-closed)")

    # 2. Leverage / Stop Out (обязательно, fail-closed)
    if d["leverage"] is None:
        problems.append("Leverage отсутствует (fail-closed)")
    elif d["leverage"] < MIN_LEVERAGE:
        problems.append(f"Плечо 1:{d['leverage']} < 1:{MIN_LEVERAGE}")
    if d["stop_out"] is None:
        problems.append("Stop Out Level отсутствует (fail-closed)")
    elif d["stop_out"] > MAX_STOP_OUT:
        problems.append(f"Stop Out {d['stop_out']}% > {MAX_STOP_OUT}% — запас хода мал")
    if d["so_mode"] is None:
        problems.append("Stop Out Mode отсутствует (fail-closed)")

    # 3. Полнота символов (обязательно)
    if not d["symbols"]:
        problems.append("Блоки символов отсутствуют (fail-closed)")
    missing_syms = REQUIRED_SYMBOLS - {s.split(".")[0] for s in d["symbols"]}
    if missing_syms:
        notes.append(f"Не покрыты символы портфеля: {', '.join(sorted(missing_syms))} "
                     f"(для полного аудита нужен отчёт по всем {len(REQUIRED_SYMBOLS)})")

    # 4. По каждому символу: лимиты, filling, exmode, риск
    for sym, e in sorted(d["symbols"].items()):
        if e.get("status") == "NOT COLLECTED":
            problems.append(f"{sym}: символ не найден в Market Watch")
            continue
        if "vol_min" not in e:
            problems.append(f"{sym}: Volume Min/Step/Max отсутствуют")
        if "filling" not in e:
            problems.append(f"{sym}: Filling Mode отсутствует")
        if "exmode" not in e:
            problems.append(f"{sym}: Execution Mode отсутствует")
        if "test_loss" not in e:
            problems.append(f"{sym}: убыток мин. лота отсутствует (OrderCalcProfit)")
        else:
            loss, sl = e["test_loss"], e["test_sl_points"]
            per_point = loss / sl if sl else 0
            max_sl = args.risk / per_point if per_point > 0 else 0
            print(f"\n{sym}: убыток мин. лота {loss:.4f} {e.get('loss_cur', '?')} "
                  f"при SL {sl} п. ({per_point:.4f}/пункт)")
            print(f"  Лимит {args.risk:g} -> макс. SL = {max_sl:.0f} пунктов")
            if loss > args.risk:
                notes.append(f"{sym}: SL {sl} п. превышает лимит {args.risk:g} "
                             f"-> SL <= {max_sl:.0f} п. или UseRiskLot=true.")
        if "margin_minlot" in e:
            print(f"  Маржа мин. лота: {e['margin_minlot']:.4f} {e.get('margin_cur', '?')}")
        if "vol_min" in e:
            print(f"  vol {e['vol_min']}/{e['vol_step']}/{e['vol_max']}, "
                  f"stops_level={e.get('stops_level')}, filling={e.get('filling')}, "
                  f"exmode={e.get('exmode')}, spread={e.get('spread')} п.")

    print("\n--- ВЕРДИКТ (выносит валидатор, не диагностика) ---")
    for n in notes:
        print(f"  [NOTE] {n}")
    if problems:
        for pr in problems:
            print(f"  [BLOCKED] {pr}")
        print("Stage 1: CONDITIONAL PASS / Stage 2: BLOCKED до устранения.")
        return 2
    print("Stage 1: PASS / Stage 2: РАЗРЕШЁН (калибровка пресетов по отчёту).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

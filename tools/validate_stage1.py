#!/usr/bin/env python3
"""
Валидатор отчёта Stage 1 (Stage1_Report.txt).

Проверяет фактические параметры RoboForex ProCent MT5 из отчёта
диагностического скрипта и выносит вердикт:
  - Margin Mode (Hedging/Netting) -> какие EA разрешены;
  - Leverage / Stop Out -> пригодность для разгона;
  - XAUUSD: риск минимального лота через OrderCalcProfit,
    пересчёт максимального SL под лимит риска;
  - Volume Min/Step/Max, Stops Level, Filling -> совместимость пресетов.

Использование:
  python3 tools/validate_stage1.py Stage1_Report.txt
  python3 tools/validate_stage1.py Stage1_Report.txt --risk-cents 5 --sl-points 200

Отчёт без фактических значений (NOT COLLECTED) -> вердикт BLOCKED.
"""

import argparse
import re
import sys

# Минимальные требования Stage 1
MIN_LEVERAGE = 1000
MAX_STOP_OUT = 20.0  # %


def parse_report(text: str) -> dict:
    """Вытягивает ключевые значения из отчёта (устойчиво к формату скрипта)."""
    data = {}
    # Margin Mode: HEDGING / NETTING
    m = re.search(r"Margin Mode:\s*(HEDGING|NETTING|EXCHANGE)", text, re.I)
    data["margin_mode"] = m.group(1).upper() if m else None
    # Leverage: 1:1000
    m = re.search(r"Leverage:\s*1:(\d+)", text)
    data["leverage"] = int(m.group(1)) if m else None
    # Stop Out Level: 20.00%
    m = re.search(r"Stop Out Level:\s*([\d.]+)\s*%", text)
    data["stop_out"] = float(m.group(1)) if m else None
    # Filling bitmask (первое вхождение — EURUSD, затем по символам)
    data["filling"] = [int(x) for x in re.findall(r"Filling Modes Bitmask:\s*(\d+)", text)]
    # Убыток на мин. лоте: "Loss on MinLot at 200 pts SL: 200.0000 cents"
    m = re.search(r"Loss on MinLot at\s*(\d+)\s*pts SL:\s*([\d.]+)\s*cents", text)
    data["test_sl_points"] = int(m.group(1)) if m else None
    data["test_loss_cents"] = float(m.group(2)) if m else None
    # Маржа на мин. лоте
    m = re.search(r"Margin for MinLot[^:]*:\s*([\d.]+)\s*cents", text)
    data["margin_minlot"] = float(m.group(1)) if m else None
    # Volume Min/Step/Max по блокам символов
    data["symbols"] = {}
    for block in re.split(r"---\s*(\S+)\s*---", text)[1:]:
        pass  # блоки обрабатываются ниже парой
    parts = re.split(r"---\s*(\S+)\s*---", text)
    for i in range(1, len(parts), 2):
        sym, body = parts[i], parts[i + 1]
        entry = {}
        m = re.search(r"Volume Min / Step / Max:\s*([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)", body)
        if m:
            entry["vol_min"] = float(m.group(1))
            entry["vol_step"] = float(m.group(2))
            entry["vol_max"] = float(m.group(3))
        m = re.search(r"Stops Level / Freeze Level \(pts\):\s*(\d+)\s*/\s*(\d+)", body)
        if m:
            entry["stops_level"] = int(m.group(1))
            entry["freeze_level"] = int(m.group(2))
        m = re.search(r"Filling Modes Bitmask:\s*(\d+)", body)
        if m:
            entry["filling"] = int(m.group(1))
        m = re.search(r"Current Spread \(pts\):\s*(\d+)", body)
        if m:
            entry["spread"] = int(m.group(1))
        data["symbols"][sym] = entry
    return data


def main() -> int:
    p = argparse.ArgumentParser(description="Валидатор отчёта Stage 1")
    p.add_argument("report", help="Путь к Stage1_Report.txt")
    p.add_argument("--risk-cents", type=float, default=5.0,
                   help="Лимит риска на сделку в центах (по умолчанию 5)")
    p.add_argument("--sl-points", type=int, default=200,
                   help="Тестовый SL в пунктах (для пересчёта)")
    args = p.parse_args()

    try:
        text = open(args.report, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print(f"Не могу прочитать {args.report}: {e}", file=sys.stderr)
        return 1

    d = parse_report(text)
    problems = []
    notes = []

    print("=== STAGE 1 VALIDATION ===")
    print(f"Margin Mode: {d['margin_mode'] or 'NOT COLLECTED'}")
    print(f"Leverage:    {d['leverage'] or 'NOT COLLECTED'}")
    print(f"Stop Out:    {d['stop_out'] if d['stop_out'] is not None else 'NOT COLLECTED'}%")

    # 1. Margin Mode
    if d["margin_mode"] == "HEDGING":
        notes.append("HEDGING: EA-01..EA-04 разрешены.")
    elif d["margin_mode"] == "NETTING":
        notes.append("NETTING: EA-01/EA-02 ЗАБЛОКИРОВАНЫ (нужен Hedging). "
                     "EA-03/EA-04 разрешены.")
        problems.append("Margin Mode = NETTING")
    else:
        problems.append("Margin Mode не определён (отчёт не заполнен)")

    # 2. Leverage / Stop Out
    if d["leverage"] is not None and d["leverage"] < MIN_LEVERAGE:
        problems.append(f"Плечо 1:{d['leverage']} < 1:{MIN_LEVERAGE}")
    if d["stop_out"] is not None and d["stop_out"] > MAX_STOP_OUT:
        problems.append(f"Stop Out {d['stop_out']}% > {MAX_STOP_OUT}% — запас хода мал")

    # 3. XAUUSD риск минимального лота
    if d["test_loss_cents"] is not None and d["test_sl_points"]:
        loss = d["test_loss_cents"]
        sl = d["test_sl_points"]
        per_point = loss / sl
        max_sl = args.risk_cents / per_point if per_point > 0 else 0
        print(f"\nXAUUSD min-lot risk: {loss:.2f} центов при SL {sl} п. "
              f"({per_point:.4f} ц/пункт)")
        print(f"  Лимит {args.risk_cents:.0f} центов -> макс. SL = {max_sl:.0f} пунктов")
        if loss > args.risk_cents:
            notes.append(f"XAUUSD: SL {sl} п. превышает лимит {args.risk_cents:.0f} ц. "
                         f"-> используйте SL <= {max_sl:.0f} п. или UseRiskLot=true "
                         f"с RiskPercent под ваш депозит.")
        else:
            notes.append("XAUUSD: риск в пределах лимита.")
        if d["margin_minlot"] is not None:
            print(f"  Маржа на мин. лоте: {d['margin_minlot']:.4f} центов")
    else:
        problems.append("XAUUSD: нет данных OrderCalcProfit (запустите диагностику)")

    # 4. Символы: лимиты и stops level
    for sym, e in d["symbols"].items():
        if "vol_min" in e:
            print(f"\n{sym}: vol {e['vol_min']}/{e['vol_step']}/{e['vol_max']}, "
                  f"stops_level={e.get('stops_level')}, filling={e.get('filling')}, "
                  f"spread={e.get('spread')} п.")
            if e.get("stops_level", 0) > 0:
                notes.append(f"{sym}: Stops Level {e['stops_level']} п. — SL/трейлинг "
                             f"в пресетах должны быть заметно больше (с учётом спреда).")

    print("\n--- ВЕРДИКТ ---")
    for n in notes:
        print(f"  [OK] {n}")
    if problems:
        for pr in problems:
            print(f"  [BLOCKED] {pr}")
        print("Stage 1: CONDITIONAL PASS / Stage 2: BLOCKED до устранения.")
        return 2
    print("Stage 1: PASS / Stage 2: РАЗРЕШЁН (калибровка пресетов по отчёту).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

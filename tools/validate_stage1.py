#!/usr/bin/env python3
"""
Валидатор отчёта Stage 1 (Stage1_Report.txt), v1.25.

Принцип: диагностика только собирает факты, валидатор проверяет их,
решение о разблокировке Stage 2 принимается отдельно.
Валидатор СТРОГО FAIL-CLOSED (VAL-01..VAL-06):
  - отсутствие любого обязательного символа или валюты счёта -> BLOCKED;
  - Stop Out: PERCENT проверяется порогом 20%; MONEY -> BLOCKED
    (процентное правило непроверяемо, требуется ручная проверка);
  - целостность файла: обязателен маркер END OF REPORT,
    File write errors == 0, секция полноты присутствует;
  - риск и маржа парсятся строго внутри блока своего символа.

Использование:
  python3 tools/validate_stage1.py Stage1_Report.txt
  python3 tools/validate_stage1.py Stage1_Report.txt --risk 5 --sl-points 200

--risk: лимит риска в ЕДИНИЦАХ ВАЛЮТЫ СЧЁТА из отчёта.
"""

import argparse
import math
import re
import sys

MIN_LEVERAGE = 1000
MAX_STOP_OUT_PERCENT = 20.0
REQUIRED_SYMBOLS = {"EURUSD", "GBPJPY", "AUDCAD", "AUDNZD",
                    "NZDCAD", "EURCHF", "USDCAD", "XAUUSD"}


def section(text: str, start: str, end: str | None) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i) if end else len(text)
    return text[i:j if j >= 0 else len(text)]


def parse_report(text: str) -> dict:
    d: dict = {"symbols": {}, "integrity": {}}
    # Целостность файла (VAL: контроль выходного файла)
    d["integrity"]["end_marker"] = "END OF REPORT" in text
    m = re.search(r"File write errors:\s*(\d+)", text)
    d["integrity"]["write_errors"] = int(m.group(1)) if m else None
    d["integrity"]["completeness"] = "[3. DATA COMPLETENESS]" in text
    # DEF-23: числовые счётчики полноты
    m = re.search(r"Collected fields:\s*(\d+)", text)
    d["integrity"]["collected"] = int(m.group(1)) if m else None
    m = re.search(r"Missing fields:\s*(\d+)", text)
    d["integrity"]["missing"] = int(m.group(1)) if m else None

    acc = section(text, "[1. ACCOUNT PARAMETERS]", "[2.")
    d["margin_mode"] = (m.group(1).upper() if (m := re.search(
        r"Margin Mode:\s*(HEDGING|NETTING|EXCHANGE)", acc, re.I)) else None)
    d["leverage"] = (int(m.group(1)) if (m := re.search(
        r"Leverage:\s*1:(\d+)", acc)) else None)
    d["so_mode"] = (m.group(1).upper() if (m := re.search(
        r"Stop Out Mode:\s*(PERCENT|MONEY)", acc, re.I)) else None)
    # Stop Out Level: "20.00%" (PERCENT) или "100.00 USD" (MONEY)
    m = re.search(r"Stop Out Level:\s*([\d.]+)\s*(\S+)?", acc)
    d["stop_out"] = float(m.group(1)) if m else None
    d["stop_out_suffix"] = m.group(2) if m else None
    d["currency"] = (m.group(1) if (m := re.search(
        r"Currency:\s*(\S+)", acc)) else None)
    d["trade_mode"] = (m.group(1) if (m := re.search(
        r"Trade Mode:\s*(\S+)", acc)) else None)
    # DEF-23: обязательные поля идентификации среды
    d["acc_fields"] = {}
    for label in ("Broker", "Server", "Account Login", "Trade Mode",
                  "Terminal Build", "Balance", "Equity"):
        m = re.search(rf"^{re.escape(label)}:\s*(.+?)\s*$", acc, re.M)
        d["acc_fields"][label] = m.group(1) if m else None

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
        # DEF-16: обязательные поля Point / Contract / Tick
        m = re.search(r"Digits / Point:\s*\d+\s*/\s*([\d.]+)", body)
        if m:
            e["point"] = float(m.group(1))
        m = re.search(r"Contract Size:\s*([\d.]+)", body)
        if m:
            e["contract"] = float(m.group(1))
        m = re.search(r"Tick Size / Tick Value:\s*([\d.]+)\s*/\s*([\d.]+)", body)
        if m:
            e["tick_size"], e["tick_value"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"Filling Modes Bitmask:\s*(\d+)", body)
        if m:
            e["filling"] = int(m.group(1))
        m = re.search(r"Order Modes Bitmask:\s*(\d+)", body)
        if m:
            e["order_mode"] = int(m.group(1))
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
    p = argparse.ArgumentParser(description="Валидатор отчёта Stage 1 v1.25 (strict fail-closed)")
    p.add_argument("report", help="Путь к Stage1_Report.txt")
    p.add_argument("--risk", type=float, default=5.0,
                   help="Лимит риска в единицах валюты счёта (по умолчанию 5)")
    p.add_argument("--sl-points", type=int, default=200,
                   help="Тестовый SL в пунктах (для пересчёта)")
    args = p.parse_args()

    # DEF-17: математическая валидация входных параметров
    if not math.isfinite(args.risk) or args.risk <= 0:
        print("Ошибка: --risk должен быть конечным числом > 0", file=sys.stderr)
        return 1
    if not math.isfinite(args.sl_points) or args.sl_points <= 0:
        print("Ошибка: --sl-points должен быть конечным числом > 0", file=sys.stderr)
        return 1

    try:
        text = open(args.report, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print(f"Не могу прочитать {args.report}: {e}", file=sys.stderr)
        return 1

    d = parse_report(text)
    problems: list[str] = []
    notes: list[str] = []

    print("=== STAGE 1 VALIDATION v1.25 (strict fail-closed) ===")
    print(f"Currency:    {d['currency'] or 'NOT COLLECTED'}")
    print(f"Trade Mode:  {d['trade_mode'] or 'NOT COLLECTED'}")
    print(f"Margin Mode: {d['margin_mode'] or 'NOT COLLECTED'}")
    print(f"Leverage:    {d['leverage'] if d['leverage'] is not None else 'NOT COLLECTED'}")
    print(f"Stop Out:    {d['so_mode'] or 'NOT COLLECTED'} "
          f"{d['stop_out'] if d['stop_out'] is not None else 'NOT COLLECTED'} "
          f"{d['stop_out_suffix'] or ''}")

    # Целостность файла
    if not d["integrity"]["end_marker"]:
        problems.append("Маркер END OF REPORT отсутствует (файл обрезан)")
    if d["integrity"]["write_errors"] is None:
        problems.append("Счётчик File write errors отсутствует")
    elif d["integrity"]["write_errors"] != 0:
        problems.append(f"Ошибки записи в отчёт: {d['integrity']['write_errors']}")
    if not d["integrity"]["completeness"]:
        problems.append("Секция [3. DATA COMPLETENESS] отсутствует")
    # DEF-23: числовые счётчики полноты, а не только маркеры
    if d["integrity"]["collected"] is None:
        problems.append("Счётчик Collected fields отсутствует (DEF-23)")
    elif d["integrity"]["collected"] <= 0:
        problems.append("Collected fields <= 0 (DEF-23)")
    if d["integrity"]["missing"] is None:
        problems.append("Счётчик Missing fields отсутствует (DEF-23)")
    elif d["integrity"]["missing"] != 0:
        problems.append(f"Missing fields = {d['integrity']['missing']} != 0 (DEF-23)")
    # DEF-23: обязательные поля идентификации среды
    for label, val in d["acc_fields"].items():
        if not val or val.strip().upper().startswith("NOT COLLECTED"):
            problems.append(f"Поле счёта {label} отсутствует или NOT COLLECTED (DEF-23)")
    # P2: Trade Mode должен быть одним из известных значений
    if d["trade_mode"] and d["trade_mode"].upper() not in ("DEMO", "REAL", "CONTEST"):
        problems.append(f"Trade Mode '{d['trade_mode']}' недопустим (ожидается DEMO/REAL/CONTEST)")

    # Валюта (обязательно)
    if not d["currency"] or d["currency"] == "NOT":
        problems.append("Валюта счёта отсутствует (fail-closed)")

    # DEF-22: Stop Out Level должен быть конечным числом
    if d["stop_out"] is not None and not math.isfinite(d["stop_out"]):
        problems.append("Stop Out Level не является конечным числом (DEF-22)")

    # 1. Margin Mode (обязательно)
    if d["margin_mode"] == "HEDGING":
        notes.append("HEDGING: EA-01..EA-04 разрешены.")
    elif d["margin_mode"] == "NETTING":
        notes.append("NETTING: EA-01/EA-02 ЗАБЛОКИРОВАНЫ (нужен Hedging). "
                     "EA-03/EA-04 разрешены.")
        problems.append("Margin Mode = NETTING")
    else:
        problems.append("Margin Mode отсутствует (fail-closed)")

    # 2. Leverage (обязательно)
    if d["leverage"] is None:
        problems.append("Leverage отсутствует (fail-closed)")
    elif d["leverage"] < MIN_LEVERAGE:
        problems.append(f"Плечо 1:{d['leverage']} < 1:{MIN_LEVERAGE}")

    # 3. Stop Out: PERCENT vs MONEY + сверка суффикса (VAL-11)
    if d["so_mode"] is None or d["stop_out"] is None:
        problems.append("Stop Out Mode/Level отсутствуют (fail-closed)")
    elif d["so_mode"] == "PERCENT":
        if d["stop_out_suffix"] != "%":
            problems.append("Stop Out PERCENT: суффикс не '%' (VAL-11)")
        if d["stop_out"] > MAX_STOP_OUT_PERCENT:
            problems.append(f"Stop Out {d['stop_out']}% > {MAX_STOP_OUT_PERCENT}%")
        else:
            notes.append(f"Stop Out {d['stop_out']}% в пределах порога.")
    elif d["so_mode"] == "MONEY":
        if d["stop_out_suffix"] != d["currency"]:
            problems.append("Stop Out MONEY: суффикс не совпадает с валютой (VAL-11)")
        problems.append("Stop Out MONEY: процентное правило непроверяемо, "
                        "требуется ручная проверка (fail-closed)")

    # 4. Все обязательные символы (строго)
    present = {s.split(".")[0] for s in d["symbols"]}
    for sym in sorted(REQUIRED_SYMBOLS - present):
        problems.append(f"Обязательный символ {sym} отсутствует в отчёте")

    # 5. По каждому символу: лимиты, filling, exmode, риск
    for sym, e in sorted(d["symbols"].items()):
        if e.get("status") == "NOT COLLECTED":
            problems.append(f"{sym}: символ не найден в базе сервера")
            continue
        if "vol_min" not in e:
            problems.append(f"{sym}: Volume Min/Step/Max отсутствуют")
        if "filling" not in e:
            problems.append(f"{sym}: Filling Mode отсутствует")
        if "order_mode" not in e:
            problems.append(f"{sym}: Order Modes Bitmask отсутствует")
        if "exmode" not in e:
            problems.append(f"{sym}: Execution Mode отсутствует")
        # DEF-16: полнота данных по каждому символу
        if "spread" not in e:
            problems.append(f"{sym}: Spread отсутствует (DEF-16)")
        if "stops_level" not in e:
            problems.append(f"{sym}: Stops Level отсутствует (DEF-16)")
        if "margin_minlot" not in e:
            problems.append(f"{sym}: маржа мин. лота отсутствует (DEF-16)")
        # VAL-08 + DEF-16: математическая валидация параметров символа
        if "vol_min" in e:
            if e["vol_min"] <= 0 or e["vol_step"] <= 0 or e["vol_max"] < e["vol_min"]:
                problems.append(f"{sym}: некорректные Volume Min/Step/Max (VAL-08)")
        for fld, label in (("point", "Point"), ("contract", "Contract Size"),
                           ("tick_size", "Tick Size"), ("tick_value", "Tick Value")):
            if fld not in e:
                problems.append(f"{sym}: {label} отсутствует (DEF-16)")
            elif e[fld] <= 0:
                problems.append(f"{sym}: {label} <= 0 (DEF-16)")
        if "freeze_level" not in e:
            problems.append(f"{sym}: Freeze Level отсутствует (DEF-16)")
        elif e["freeze_level"] < 0:
            problems.append(f"{sym}: Freeze Level < 0 (DEF-16)")
        if "test_loss" not in e:
            problems.append(f"{sym}: убыток мин. лота отсутствует (OrderCalcProfit)")
        else:
            loss, sl = e["test_loss"], e["test_sl_points"]
            # VAL-07: строгая сверка валют
            if e.get("loss_cur") != d["currency"]:
                problems.append(f"{sym}: валюта убытка {e.get('loss_cur')} != валюте счёта "
                                f"{d['currency']} (VAL-07)")
            # VAL-09: сверка тестового SL с аргументом --sl-points
            if sl != args.sl_points:
                problems.append(f"{sym}: тестовый SL {sl} п. != --sl-points {args.sl_points} (VAL-09)")
            # DEF-22: денежный убыток обязан быть конечным и > 0
            if not math.isfinite(loss) or loss <= 0:
                problems.append(f"{sym}: убыток мин. лота не положителен/не конечен "
                                f"({loss}) — расчёт OrderCalcProfit недостоверен (DEF-22)")
            per_point = (loss / sl) if (sl and math.isfinite(loss) and loss > 0) else 0
            max_sl = args.risk / per_point if per_point > 0 else 0
            print(f"\n{sym}: убыток мин. лота {loss:.4f} {e.get('loss_cur', '?')} "
                  f"при SL {sl} п. ({per_point:.4f}/пункт)")
            print(f"  Лимит {args.risk:g} -> макс. SL = {max_sl:.0f} пунктов")
            # DEF-13: превышение лимита риска блокирует Stage 2
            if loss > args.risk:
                problems.append(f"{sym}: убыток {loss:.4f} превышает лимит {args.risk:g} "
                                f"-> SL <= {max_sl:.0f} п. или UseRiskLot=true (DEF-13)")
        if "margin_minlot" in e and e.get("margin_cur") != d["currency"]:
            problems.append(f"{sym}: валюта маржи {e.get('margin_cur')} != валюте счёта "
                            f"{d['currency']} (VAL-07)")
        if "margin_minlot" in e:
            if not math.isfinite(e["margin_minlot"]) or e["margin_minlot"] <= 0:
                problems.append(f"{sym}: маржа мин. лота не положительна/не конечна "
                                f"({e['margin_minlot']}) (DEF-22)")
            print(f"  Маржа мин. лота: {e['margin_minlot']:.4f} {e.get('margin_cur', '?')}")
        if "vol_min" in e:
            print(f"  vol {e['vol_min']}/{e['vol_step']}/{e['vol_max']}, "
                  f"stops_level={e.get('stops_level')}, filling={e.get('filling')}, "
                  f"order_mode={e.get('order_mode')}, exmode={e.get('exmode')}, "
                  f"spread={e.get('spread')} п.")

    # VAL-10 + DEF-16: раздельные статусы — риск только по риск-маркерам,
    # всё остальное относится к структурной целостности
    RISK_MARKERS = ("превышает лимит", "DEF-13")
    risk_problems = [pr for pr in problems if any(k in pr for k in RISK_MARKERS)]
    struct_problems = [pr for pr in problems if pr not in risk_problems]
    structural_fail = len(struct_problems) > 0
    risk_fail = len(risk_problems) > 0

    print("\n--- ВЕРДИКТ (выносит валидатор, не диагностика) ---")
    print(f"Structural integrity: {'FAIL' if structural_fail else 'PASS'}")
    print(f"Risk checks:          {'FAIL' if risk_fail else 'PASS'}")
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

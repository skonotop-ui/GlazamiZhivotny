#!/usr/bin/env python3
"""Валидатор отчёта Stage 1 по контракту SCHEMA 2 (v1.26).

Отличия от v1.25 (`tools/validate_stage1.py`, он не изменяется):

  * обязательный идентификатор версии `STAGE1_SCHEMA: 2` (S2-V01..V04);
  * полный набор обязательных полей с типами и допустимыми значениями
    (S2-F01..F06), включая `Margin Used` и `Free Margin`;
  * проверка маржи по определению уровня маржи (S2-M01..M06, S2-L01..L02);
  * никакого универсального порога плеча: плечо — факт, а не критерий (S2-L03);
  * разделение результатов: `VALIDATION`, `RISK`, `ADMISSION`.
    Допуск к Stage 2 валидатор не выносит никогда (S2-R01, S2-R02).

Каждая блокировка печатается с идентификатором правила: без него тест не может
отличить нужный отказ от постороннего.

Использование:
    python3 tools/validate_stage1_v126.py Stage1_Report.txt
    python3 tools/validate_stage1_v126.py Stage1_Report.txt --risk 5 --sl-points 200

Коды возврата: 0 — validation и risk пройдены; 2 — есть блокировки; 1 — ошибка
использования или ввода-вывода.
"""
import argparse
import math
import re
import sys

SCHEMA_VERSION = "2"

REQUIRED_SYMBOLS = ["EURUSD", "GBPJPY", "AUDCAD", "AUDNZD",
                    "NZDCAD", "EURCHF", "USDCAD", "XAUUSD"]

# Политика запаса: уровень маржи обязан быть не ниже k * Stop Out.
# Значение консервативное и может быть изменено владельцем; оно только ужесточает.
DEFAULT_RESERVE_K = 1.5

TRADE_MODES = {"DEMO", "REAL", "CONTEST"}
MARGIN_MODES = {"HEDGING", "NETTING"}
SO_MODES = {"PERCENT", "MONEY"}
YES_NO = {"YES", "NO"}
EXEC_MODES = {"MARKET", "INSTANT", "REQUEST", "EXCHANGE"}

ACCOUNT_FIELDS = ["Broker", "Server", "Account Login", "Trade Mode", "Currency",
                  "Margin Mode", "Leverage", "Balance", "Equity", "Margin Used",
                  "Free Margin", "Stop Out Mode", "Stop Out Level",
                  "Margin Call Level", "Trade Allowed", "EA Allowed",
                  "Terminal Build"]

SYMBOL_FIELDS = ["Digits / Point", "Current Spread (pts)",
                 "Volume Min / Step / Max", "Contract Size",
                 "Tick Size / Tick Value", "Stops Level / Freeze Level (pts)",
                 "Swaps (Long / Short)", "Filling Modes Bitmask",
                 "Execution Mode", "Order Modes Bitmask", "Margin for MinLot",
                 "Loss on MinLot"]

MISSING = "NOT COLLECTED"


def field(text, label, scope=None, allow_suffix=False):
    """Значение поля `Label: value` внутри scope (или всего текста).

    allow_suffix=True разрешает хвост между меткой и двоеточием — так устроены
    `Margin for MinLot (0.01):` и `Loss on MinLot at 200 pts SL:`. Для остальных
    полей хвост запрещён, иначе `Stop Out Level` совпал бы со `Stop Out Mode`.
    """
    pattern = (r"^%s[^:\n]*:[ \t]*(.*?)[ \t]*$" if allow_suffix
               else r"^%s:[ \t]*(.*?)[ \t]*$") % re.escape(label)
    m = re.search(pattern, scope if scope is not None else text, re.M)
    return m.group(1).strip() if m else None


def num(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def money(text):
    """Возвращает (значение, валюта) или (None, None)."""
    m = re.match(r"^([-\d.]+)\s*([A-Za-z0-9.]+)$", (text or "").strip())
    if not m:
        return None, None
    return num(m.group(1)), m.group(2)


class Report:
    def __init__(self, text):
        self.text = text
        self.account = text
        self.symbols = {}
        self.raw_symbols = {}

    def load(self):
        cut = self.text.find("[2. SYMBOLS SPECIFICATIONS]")
        if cut > 0:
            self.account = self.text[:cut]
        parts = re.split(r"^---\s*(\S+)\s*---\s*$", self.text, flags=re.M)
        for i in range(1, len(parts), 2):
            self.raw_symbols[parts[i].upper()] = parts[i + 1]


def check_version(text, problems):
    markers = re.findall(r"^STAGE1_SCHEMA:[ \t]*(.*?)[ \t]*$", text, re.M)
    if not markers:
        problems.append(("[S2-V01]", "идентификатор STAGE1_SCHEMA отсутствует"))
        return False
    if len(markers) > 1:
        problems.append(("[S2-V01]", "идентификатор STAGE1_SCHEMA встречается %d раза"
                         % len(markers)))
        return False
    broker_pos = text.find("\nBroker:")
    marker_pos = text.find("STAGE1_SCHEMA:")
    if broker_pos > 0 and marker_pos > broker_pos:
        problems.append(("[S2-V02]", "STAGE1_SCHEMA расположен после блока Broker"))
        return False
    raw = markers[0].strip()
    if not re.fullmatch(r"\d+", raw):
        problems.append(("[S2-V03]", "STAGE1_SCHEMA не целое число: %r" % raw))
        return False
    if int(raw) != int(SCHEMA_VERSION):
        if int(raw) < int(SCHEMA_VERSION):
            problems.append(("[S2-V04]", "устаревшая версия схемы %s, ожидается %s"
                             % (raw, SCHEMA_VERSION)))
        else:
            problems.append(("[S2-V04]", "неизвестная версия схемы %s, ожидается %s"
                             % (raw, SCHEMA_VERSION)))
        return False
    return True


def check_integrity(text, problems):
    if "END OF REPORT" not in text:
        problems.append(("[S2-S01]", "маркер END OF REPORT отсутствует (файл обрезан)"))
    if "[3. DATA COMPLETENESS]" not in text:
        problems.append(("[S2-S01]", "секция [3. DATA COMPLETENESS] отсутствует"))
    for label, need in (("Collected fields", None), ("Missing fields", 0),
                        ("File write errors", 0)):
        raw = field(text, label)
        value = num(raw)
        if value is None:
            problems.append(("[S2-S01]", "счётчик %s отсутствует" % label))
        elif need is not None and int(value) != need:
            problems.append(("[S2-S01]", "%s = %d, ожидалось %d"
                             % (label, int(value), need)))


def check_account(rep, problems):
    """Возвращает разобранные поля счёта."""
    acc = {}
    for label in ACCOUNT_FIELDS:
        raw = field(rep.account, label)
        if raw is None:
            if label in ("Margin Used", "Free Margin"):
                problems.append(("[S2-M01]" if label == "Margin Used"
                                 else "[S2-M02]",
                                 "%s отсутствует в отчёте" % label))
            else:
                problems.append(("[S2-F01]", "обязательное поле %s отсутствует" % label))
            continue
        if raw.upper().startswith(MISSING) or raw == "":
            if label in ("Margin Used", "Free Margin"):
                problems.append(("[S2-M01]" if label == "Margin Used"
                                 else "[S2-M02]",
                                 "%s не собрано (NOT COLLECTED)" % label))
            else:
                problems.append(("[S2-F01]", "обязательное поле %s не собрано" % label))
            continue
        acc[label] = raw

    currency = acc.get("Currency")

    for label, allowed in (("Trade Mode", TRADE_MODES),
                           ("Margin Mode", MARGIN_MODES),
                           ("Stop Out Mode", SO_MODES),
                           ("Trade Allowed", YES_NO),
                           ("EA Allowed", YES_NO)):
        if label in acc and acc[label].upper() not in allowed:
            problems.append(("[S2-F02]", "%s = %r, допустимо %s"
                             % (label, acc[label],
                                "/".join(sorted(allowed)))))

    lev = re.fullmatch(r"1:(\d+)", acc.get("Leverage", ""))
    if "Leverage" in acc:
        if not lev:
            problems.append(("[S2-F03]", "Leverage = %r, ожидался вид 1:N" % acc["Leverage"]))
        elif int(lev.group(1)) < 1:
            problems.append(("[S2-F03]", "Leverage 1:%s < 1:1" % lev.group(1)))

    for label in ("Balance", "Equity"):
        if label in acc and num(acc[label]) is None:
            problems.append(("[S2-F03]", "%s = %r не число" % (label, acc[label])))

    for label in ("Account Login", "Terminal Build"):
        if label in acc:
            raw = acc[label]
            if not re.fullmatch(r"\d+", raw.strip()):
                problems.append(("[S2-F03]", "%s = %r, ожидалось целое > 0"
                                 % (label, raw)))
            elif int(raw) <= 0:
                problems.append(("[S2-F03]", "%s = %r, ожидалось целое > 0"
                                 % (label, raw)))

    # (6) явная политика: запрет торговли и советников не проходит молча
    if acc.get("Trade Allowed", "").upper() == "NO":
        problems.append(("[S2-P01]", "Trade Allowed = NO: торговля на счёте запрещена"))
    if acc.get("EA Allowed", "").upper() == "NO":
        problems.append(("[S2-P02]", "EA Allowed = NO: советники на счёте запрещены"))

    # Margin Call Level: число с суффиксом, согласованным с режимом Stop Out
    mc_raw = acc.get("Margin Call Level", "")
    if mc_raw:
        mode = acc.get("Stop Out Mode", "").upper()
        m = re.fullmatch(r"([\d.]+)\s*(\S+)", mc_raw)
        if not m:
            problems.append(("[S2-F06]", "Margin Call Level = %r не разобран"
                             % mc_raw))
        else:
            value, suffix = num(m.group(1)), m.group(2)
            if value is None or value < 0:
                problems.append(("[S2-F06]", "Margin Call Level = %r вне >= 0"
                                 % mc_raw))
            elif mode == "PERCENT" and suffix != "%":
                problems.append(("[S2-F06]", "Margin Call Level: при PERCENT "
                                 "ожидался суффикс %%, получено %r" % suffix))
            elif mode == "MONEY" and currency and suffix != currency:
                problems.append(("[S2-F06]", "Margin Call Level: при MONEY "
                                 "ожидалась валюта %s, получено %r"
                                 % (currency, suffix)))

    # Margin Used / Free Margin: значение + валюта счёта, согласованность
    mu, mu_cur = money(acc.get("Margin Used"))
    fm, fm_cur = money(acc.get("Free Margin"))
    eq = num(acc.get("Equity"))
    if acc.get("Margin Used") is not None and mu is None:
        problems.append(("[S2-M01]", "Margin Used = %r не разобран" % acc["Margin Used"]))
    if acc.get("Free Margin") is not None and fm is None:
        problems.append(("[S2-M02]", "Free Margin = %r не разобран" % acc["Free Margin"]))
    for value, cur, label in ((mu, mu_cur, "Margin Used"), (fm, fm_cur, "Free Margin")):
        if value is not None and cur and currency and cur != currency:
            problems.append(("[S2-F05]", "%s в %s, а валюта счёта %s"
                             % (label, cur, currency)))
    if mu is not None and fm is not None and eq is not None:
        if abs((eq - mu) - fm) > 0.01:
            problems.append(("[S2-M02]", "Free Margin %.2f не согласуется с "
                             "Equity - Margin Used = %.2f" % (fm, eq - mu)))

    # Stop Out
    so_mode = acc.get("Stop Out Mode", "").upper()
    so_raw = acc.get("Stop Out Level", "")
    if so_mode == "PERCENT":
        m = re.fullmatch(r"([\d.]+)\s*%", so_raw)
        so = num(m.group(1)) if m else None
        if so is None:
            problems.append(("[S2-F05]" if not so_raw.endswith("%") else "[S2-F03]",
                             "Stop Out Level = %r: при PERCENT ожидался вид "
                             "'N%%'" % so_raw))
        else:
            if so <= 0 or so >= 100:
                problems.append(("[S2-M04]", "Stop Out %.2f%% вне (0, 100): "
                                 "порог не защищает счёт" % so))
            acc["_stop_out"] = so
    elif so_mode == "MONEY":
        problems.append(("[S2-M03]", "Stop Out MONEY: автоматический допуск "
                         "невозможен, требуется ручная проверка (MONEY)"))
    return acc


def check_symbols(rep, acc, problems, risk, sl_points):
    currency = acc.get("Currency")
    eq = num(acc.get("Equity"))
    margin_sum = 0.0
    found = set(rep.raw_symbols)
    for sym in REQUIRED_SYMBOLS:
        if sym not in found:
            problems.append(("[S2-F01]", "обязательный символ %s отсутствует" % sym))
            continue
        block = rep.raw_symbols[sym]
        missing = set()
        for label in SYMBOL_FIELDS:
            raw = field(block, label,
                        allow_suffix=label in ("Margin for MinLot", "Loss on MinLot"))
            if raw is None or raw.upper().startswith(MISSING):
                problems.append(("[S2-F01]", "%s: поле %s не собрано" % (sym, label)))
                missing.add(label)
                continue

        vol = field(block, "Volume Min / Step / Max")
        if vol:
            m = re.fullmatch(r"([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)", vol)
            vmin, vstep, vmax = (map(float, m.groups()) if m
                                 else (None, None, None))
            if vmin is None or vmin <= 0 or vstep <= 0 or vmax < vmin:
                problems.append(("[S2-F04]", "%s: некорректные Volume Min/Step/Max"
                                 % sym))

        for label in ("Contract Size", "Tick Size / Tick Value", "Digits / Point"):
            raw = field(block, label) or ""
            values = re.findall(r"\d+\.?\d*", raw)
            if not values or any(float(v) <= 0 for v in values[:-1]) or \
                    float(values[-1]) <= 0:
                problems.append(("[S2-F04]", "%s: %s должно быть > 0" % (sym, label)))

        for label in ("Stops Level / Freeze Level (pts)", "Current Spread (pts)"):
            raw = field(block, label) or ""
            if not re.fullmatch(r"\d+(\s*/\s*\d+)?", raw.strip()):
                problems.append(("[S2-F04]", "%s: %s = %r некорректно"
                                 % (sym, label, raw)))

        filling = field(block, "Filling Modes Bitmask") or ""
        m = re.match(r"^(\d+)", filling)
        if not m or not 1 <= int(m.group(1)) <= 7:
            problems.append(("[S2-F04]", "%s: Filling Modes Bitmask %r вне 1..7"
                             % (sym, filling)))

        order_mode = field(block, "Order Modes Bitmask") or ""
        if not re.match(r"^\d+", order_mode):
            problems.append(("[S2-F04]", "%s: Order Modes Bitmask %r некорректен"
                             % (sym, order_mode)))

        swaps = field(block, "Swaps (Long / Short)") or ""
        m_swap = re.fullmatch(r"(-?[\d.]+)\s*/\s*(-?[\d.]+)", swaps.strip())
        if not m_swap:
            problems.append(("[S2-F06]", "%s: Swaps (Long / Short) = %r не разобраны"
                             % (sym, swaps)))
        else:
            for raw in m_swap.groups():
                if num(raw) is None:
                    problems.append(("[S2-F06]", "%s: своп %r не число" % (sym, raw)))

        exmode = field(block, "Execution Mode") or ""
        if exmode.strip().upper() not in EXEC_MODES:
            problems.append(("[S2-F02]", "%s: Execution Mode %r вне %s"
                             % (sym, exmode, "/".join(sorted(EXEC_MODES)))))

        margin_raw = field(block, "Margin for MinLot", allow_suffix=True) or ""
        mval, mcur = money(margin_raw)
        if "Margin for MinLot" in missing:
            mval, mcur = None, None      # «не собрано» уже сказано выше
        elif mval is None:
            problems.append(("[S2-F01]", "%s: Margin for MinLot %r не разобран"
                             % (sym, margin_raw)))
        else:
            if mval <= 0:
                problems.append(("[S2-F04]", "%s: Margin for MinLot <= 0" % sym))
            if mcur and currency and mcur != currency:
                problems.append(("[S2-F05]", "%s: валюта маржи %s != валюте счёта %s"
                                 % (sym, mcur, currency)))
            margin_sum += mval

        loss_raw = field(block, "Loss on MinLot", allow_suffix=True) or ""
        lval, lcur = money(loss_raw)
        if "Loss on MinLot" in missing:
            lval, lcur = None, None      # «не собрано» уже сказано выше
        else:
            if lval is None:
                problems.append(("[S2-F01]", "%s: Loss on MinLot %r не разобран"
                                 % (sym, loss_raw)))
            elif lval <= 0:
                problems.append(("[S2-F04]", "%s: Loss on MinLot <= 0" % sym))
            if lcur and currency and lcur != currency:
                problems.append(("[S2-F05]", "%s: валюта убытка %s != валюте счёта %s"
                                 % (sym, lcur, currency)))
        # N из заголовка строки: без сверки --sl-points ни на что не влияет
        m_sl = re.search(r"^Loss on MinLot at\s*(\d+)\s*pts SL:", block, re.M)
        if m_sl is None:
            problems.append(("[S2-R04]", "%s: в строке убытка нет 'at N pts SL'" % sym))
        elif int(m_sl.group(1)) != sl_points:
            problems.append(("[S2-R04]", "%s: убыток посчитан при SL %s п., "
                             "а задано --sl-points %d"
                             % (sym, m_sl.group(1), sl_points)))
        if lval is not None and lval > risk and m_sl is not None:
            per_point = lval / int(m_sl.group(1))
            max_sl = risk / per_point if per_point > 0 else 0.0
            problems.append(("[S2-R03]", "%s: убыток мин. лота %.4f превышает лимит %g "
                             "(%.4f/пункт, допустимый SL <= %.0f п.)"
                             % (sym, lval, risk, per_point, max_sl)))

        if eq is not None and mval is not None and mval > eq:
            problems.append(("[S2-L01]", "%s: маржа мин. лота %.2f больше Equity %.2f"
                             % (sym, mval, eq)))
    return margin_sum


RISK_RULES = ("[S2-L01", "[S2-L02", "[S2-M05", "[S2-R03")


def is_risk_rule(rule):
    return rule.startswith(RISK_RULES)


def check_margin(acc, margin_sum, k, problems):
    eq = num(acc.get("Equity"))
    so = acc.get("_stop_out")
    mu, _ = money(acc.get("Margin Used"))
    if eq is None or so is None or mu is None:
        return
    if so <= 0:
        return                      # порог вне (0, 100) уже заблокирован как S2-M04
    reserve = k * so
    if reserve >= 100:
        problems.append(("[S2-M05]", "k*StopOut = %.2f%% >= 100%%: запас недостижим "
                         "по политике (Stop Out %.2f%%, k = %g)" % (reserve, so, k)))
        return
    ceiling = 100.0 * eq / reserve
    used = mu + margin_sum
    if used >= ceiling:
        problems.append(("[S2-L02]", "маржа %.2f %s не оставляет запаса до Stop Out: "
                         "потолок %.2f при k = %g"
                         % (used, acc.get("Currency") or "?", ceiling, k)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Валидатор отчёта Stage 1 по контракту SCHEMA 2 (v1.26)")
    p.add_argument("report")
    p.add_argument("--risk", type=float, default=5.0,
                   help="лимит риска в валюте счёта (по умолчанию 5)")
    p.add_argument("--sl-points", type=int, default=200,
                   help="тестовый SL в пунктах для сверки отчёта")
    p.add_argument("--reserve-k", type=float, default=DEFAULT_RESERVE_K,
                   help="коэффициент запаса до Stop Out (по умолчанию %g)"
                        % DEFAULT_RESERVE_K)
    args = p.parse_args(argv)

    if not math.isfinite(args.risk) or args.risk <= 0:
        print("Ошибка: --risk должен быть конечным числом > 0", file=sys.stderr)
        return 1
    if not math.isfinite(args.reserve_k) or args.reserve_k < 1:
        print("Ошибка: --reserve-k должен быть конечным числом >= 1", file=sys.stderr)
        return 1

    try:
        with open(args.report, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as e:
        print("Не могу прочитать %s: %s" % (args.report, e), file=sys.stderr)
        return 1

    problems = []
    version_ok = check_version(text, problems)
    if version_ok:
        rep = Report(text)
        rep.load()
        check_integrity(text, problems)
        acc = check_account(rep, problems)
        margin_sum = check_symbols(rep, acc, problems, args.risk, args.sl_points)
        check_margin(acc, margin_sum, args.reserve_k, problems)
    else:
        acc = {}

    print("=== STAGE 1 VALIDATION v1.26 (SCHEMA 2, strict fail-closed) ===")
    print("SCHEMA:      %s" % SCHEMA_VERSION)
    print("Currency:    %s" % acc.get("Currency", "NOT COLLECTED"))
    print("Leverage:    %s" % acc.get("Leverage", "NOT COLLECTED"))
    print("Stop Out:    %s %s" % (acc.get("Stop Out Mode", "-"),
                                  acc.get("Stop Out Level", "-")))
    print("Reserve k:   %g" % args.reserve_k)
    print("Risk limit:  %g" % args.risk)

    validation_problems = [pr for pr in problems if not is_risk_rule(pr[0])]
    risk_problems = [pr for pr in problems if is_risk_rule(pr[0])]
    for rule, msg in problems:
        print("  [BLOCKED] %s %s" % (rule, msg))

    print("")
    print("VALIDATION: %s" % ("PASS" if not validation_problems else
                              "BLOCKED (%d)" % len(validation_problems)))
    print("RISK:       %s" % ("PASS" if not risk_problems else
                              "BLOCKED (%d)" % len(risk_problems)))
    print("ADMISSION:  NOT EVALUATED HERE")
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())

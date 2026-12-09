#!/usr/bin/env python3
"""Валидатор отчёта Stage 1 по контракту SCHEMA 2 (v1.26).

Отличия от v1.25 (`tools/validate_stage1.py`, он не изменяется):

  * обязательный идентификатор версии `STAGE1_SCHEMA: 2` (S2-V01..V04);
  * полный набор обязательных полей с типами и допустимыми значениями
    (S2-F01..F06), включая `Margin Used` и `Free Margin`;
  * строгая грамматика чисел и тройной результат разбора денежных значений:
    число с валютой, число без валюты (`S2-C01`), ошибка разбора (`S2-F01`);
  * целостность отчёта (S2-S01): маркер, три заголовка ровно по одному разу,
    счётчики, измеренные по телу отчёта;
  * запрет дублей (S2-S02): повтор поля или блока символа блокирует отчёт;
  * проверка маржи по определению уровня маржи (S2-M01..M05, S2-L01..L02);
  * никакого универсального порога плеча: плечо — факт, а не критерий (S2-L03);
  * запрет торговли и советников не проходит молча (S2-P01, S2-P02);
  * разделение результатов: `VALIDATION`, `RISK`, `ADMISSION`.
    Допуск к Stage 2 валидатор не выносит никогда (S2-R01, S2-R02).

Реестр правил — `docs/STAGE1_SCHEMA_V126.md`, §12; структурную трассировку
проверяет `tests/test_rule_registry.py`.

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


# Грамматика чисел закреплена в контракте: экспонента, ведущая точка,
# хвостовая точка, знак "+" и разделители тысяч — не число, а ошибка разбора.
NUMBER_RE = re.compile(r"-?\d+(\.\d{1,5})?")


def num(text):
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not NUMBER_RE.fullmatch(raw):
        return None
    return float(raw)


MONEY_OK = "OK"                # число с кодом валюты
MONEY_NO_CODE = "NO CURRENCY"  # корректное число без кода валюты
MONEY_BAD = "BAD"              # не число

MONEY_RE = re.compile(r"(-?\d+(?:\.\d{1,5})?)(?: ([A-Z]{3}))?")


def money(text):
    """Тройной результат: (состояние, значение, код валюты).

    Разделение состояния и значения не даёт «нет валюты» превратиться в
    выдуманный токен, а числовая часть никогда не усекается: строка либо
    разобрана целиком, либо признана некорректной.
    """
    raw = (text or "").strip()
    m = MONEY_RE.fullmatch(raw)
    if not m:
        return MONEY_BAD, None, None
    if m.group(2) is None:
        return MONEY_NO_CODE, float(m.group(1)), None
    return MONEY_OK, float(m.group(1)), m.group(2)


def count_field(text, label, allow_suffix=False):
    """Сколько раз метка встречается как поле: для обнаружения дублей."""
    pattern = (r"^%s[^:\n]*:" if allow_suffix else r"^%s:") % re.escape(label)
    return len(re.findall(pattern, text, re.M))


class Report:
    def __init__(self, text):
        self.text = text
        self.account = text
        self.symbols = {}
        self.raw_symbols = {}
        self.duplicate_symbols = []

    def load(self):
        cut = self.text.find("[2. SYMBOLS SPECIFICATIONS]")
        if cut > 0:
            self.account = self.text[:cut]
        parts = re.split(r"^---\s*(\S+)\s*---\s*$", self.text, flags=re.M)
        for i in range(1, len(parts), 2):
            key = parts[i].upper()
            if key in self.raw_symbols:
                # второй блок не перезаписывает первый и не выбирается вместо него
                if key not in self.duplicate_symbols:
                    self.duplicate_symbols.append(key)
                continue
            self.raw_symbols[key] = parts[i + 1]


def check_version(text, problems):
    markers = re.findall(r"^STAGE1_SCHEMA:[ \t]*(.*?)[ \t]*$", text, re.M)
    if not markers:
        problems.append(("[S2-V01]", "идентификатор STAGE1_SCHEMA отсутствует"))
        return False
    if len(markers) > 1:
        problems.append(("[S2-V01]", "идентификатор STAGE1_SCHEMA встречается %d раза"
                         % len(markers)))
        return False
    broker = re.search(r"^Broker:", text, re.M)
    marker_pos = text.find("STAGE1_SCHEMA:")
    if broker is not None and marker_pos > broker.start():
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


HEADINGS = ("[1. ACCOUNT PARAMETERS]", "[2. SYMBOLS SPECIFICATIONS]",
            "[3. DATA COMPLETENESS]")


def count_fields(rep):
    """Сколько обязательных полей реально собрано и сколько не собрано.

    Считаются только обязательные метки контракта: счётчик не выдумывает
    формулу, а измеряется по телу отчёта.
    """
    collected = missing = 0
    blocks = [rep.account] + [rep.raw_symbols[sym] for sym in REQUIRED_SYMBOLS
                              if sym in rep.raw_symbols]
    for index, block in enumerate(blocks):
        labels = ACCOUNT_FIELDS if index == 0 else SYMBOL_FIELDS
        for label in labels:
            raw = field(block, label,
                        allow_suffix=label in ("Margin for MinLot", "Loss on MinLot"))
            if raw is None:
                continue
            if raw.upper().startswith(MISSING):
                missing += 1
            else:
                collected += 1
    return collected, missing


def check_integrity(text, rep, problems):
    end_markers = re.findall(r"^END OF REPORT[ \t]*$", text, re.M)
    if not end_markers:
        problems.append(("[S2-S01]", "маркер END OF REPORT отсутствует (файл обрезан)"))
    elif len(end_markers) > 1:
        problems.append(("[S2-S01]", "маркер END OF REPORT встречается %d раза, "
                                    "ожидался ровно один" % len(end_markers)))
    for heading in HEADINGS:
        seen = text.count(heading)
        if seen != 1:
            problems.append(("[S2-S01]", "заголовок %s встречается %d раза, ожидался "
                                        "ровно один" % (heading, seen)))

    collected, missing = count_fields(rep)
    for label, measured in (("Collected fields", collected),
                            ("Missing fields", missing),
                            ("File write errors", 0)):
        # ровно одно вхождение: 0 и >1 — разные дефекты с разными id
        seen = count_field(text, label)
        if seen == 0:
            problems.append(("[S2-S01]", "счётчик %s отсутствует" % label))
            continue
        if seen > 1:
            problems.append(("[S2-S02]", "счётчик %s встречается %d раза, "
                                        "ожидался ровно один" % (label, seen)))
            continue
        value = num(field(text, label))
        if value is None:
            problems.append(("[S2-S01]", "счётчик %s отсутствует" % label))
        elif value != int(value):
            problems.append(("[S2-S01]", "счётчик %s = %r не целое" % (label, value)))
        elif int(value) != measured:
            problems.append(("[S2-S01]", "%s = %d, по телу отчёта %d"
                             % (label, int(value), measured)))


def check_account(rep, problems):
    """Возвращает разобранные поля счёта."""
    acc = {}
    for label in ACCOUNT_FIELDS:
        seen = count_field(rep.account, label)
        if seen > 1:
            problems.append(("[S2-S02]", "поле %s встречается %d раза: значение не "
                                        "выбирается ни первое, ни последнее"
                             % (label, seen)))
            continue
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
        # процент — вплотную, валюта — через обязательный пробел
        m = re.fullmatch(r"(-?\d+(?:\.\d{1,5})?)(%| [A-Z]{3})", mc_raw)
        if not m:
            problems.append(("[S2-F06]", "Margin Call Level = %r не разобран: "
                                        "ожидался вид 'N%%' или 'N XXX'" % mc_raw))
        else:
            value, suffix = float(m.group(1)), m.group(2).strip()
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
    mu_st, mu, mu_cur = money(acc.get("Margin Used"))
    fm_st, fm, fm_cur = money(acc.get("Free Margin"))
    eq = num(acc.get("Equity"))
    for state, value, cur, label, rule in (
            (mu_st, mu, mu_cur, "Margin Used", "[S2-M01]"),
            (fm_st, fm, fm_cur, "Free Margin", "[S2-M02]")):
        if acc.get(label) is None:
            continue                      # отсутствие уже сообщено выше
        if state == MONEY_BAD:
            problems.append((rule, "%s = %r не разобран" % (label, acc[label])))
        elif state == MONEY_NO_CODE:
            problems.append(("[S2-C01]", "%s = %r без кода валюты (ожидался вида "
                                        "'1000.00 USD')" % (label, acc[label])))
        elif cur and currency and cur != currency:
            problems.append(("[S2-F05]", "%s в %s, а валюта счёта %s"
                             % (label, cur, currency)))
        # Free Margin отрицательным быть может (Equity < Margin Used);
        # занятая маржа — нет.
        if label == "Margin Used" and state != MONEY_BAD and value is not None and value < 0:
            problems.append((rule, "Margin Used = %.2f < 0: занятая маржа не может "
                                   "быть отрицательной" % value))
    if mu is not None and fm is not None and eq is not None:
        if abs((eq - mu) - fm) > 0.01:
            problems.append(("[S2-M02]", "Free Margin %.2f не согласуется с "
                             "Equity - Margin Used = %.2f" % (fm, eq - mu)))

    # Stop Out
    so_mode = acc.get("Stop Out Mode", "").upper()
    so_raw = acc.get("Stop Out Level", "")
    if so_mode == "PERCENT":
        m = re.fullmatch(r"(-?\d+(?:\.\d{1,5})?)%", so_raw)
        so = float(m.group(1)) if m else None
        if so is None:
            # ошибка разбора числа — один идентификатор независимо от суффикса
            problems.append(("[S2-F03]", "Stop Out Level = %r: при PERCENT ожидался "
                                        "вид 'N%%'" % so_raw))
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
            seen = count_field(block, label,
                               allow_suffix=label in ("Margin for MinLot",
                                                      "Loss on MinLot"))
            if seen > 1:
                problems.append(("[S2-S02]", "%s: поле %s встречается %d раза: "
                                            "значение не выбирается" % (sym, label, seen)))
                missing.add(label)
                continue
            raw = field(block, label,
                        allow_suffix=label in ("Margin for MinLot", "Loss on MinLot"))
            if raw is None or raw.upper().startswith(MISSING):
                problems.append(("[S2-F01]", "%s: поле %s не собрано" % (sym, label)))
                missing.add(label)
                continue

        # vmin инициализируется всегда: отсутствие поля не должно ронять разбор
        vmin = vstep = vmax = None
        vol = field(block, "Volume Min / Step / Max")
        if vol:
            m = re.fullmatch(r"(-?\d+(?:\.\d{1,5})?)\s*/\s*(-?\d+(?:\.\d{1,5})?)"
                             r"\s*/\s*(-?\d+(?:\.\d{1,5})?)", vol)
            if m is None:
                problems.append(("[S2-F04]", "%s: Volume Min / Step / Max = %r "
                                            "не разобраны" % (sym, vol)))
            else:
                vmin, vstep, vmax = (float(g) for g in m.groups())
                if vmin <= 0 or vstep <= 0 or vmax < vmin:
                    problems.append(("[S2-F04]", "%s: некорректные Volume Min/Step/Max"
                                     % sym))

        for label in ("Contract Size", "Tick Size / Tick Value", "Digits / Point"):
            raw = field(block, label) or ""
            parts = [part.strip() for part in raw.split("/")]
            values = [num(part) for part in parts]
            if (not parts or any(v is None for v in values)
                    or any(v <= 0 for v in values)):
                problems.append(("[S2-F04]", "%s: %s = %r некорректно или не > 0"
                                 % (sym, label, raw)))

        for label in ("Stops Level / Freeze Level (pts)", "Current Spread (pts)"):
            raw = field(block, label) or ""
            if not re.fullmatch(r"\d+(\s*/\s*\d+)?", raw.strip()):
                problems.append(("[S2-F04]", "%s: %s = %r некорректно"
                                 % (sym, label, raw)))

        filling = field(block, "Filling Modes Bitmask") or ""
        m = re.fullmatch(r"(\d+)\s*(?:\[[^\[\]]*\])?", filling.strip())
        if not m or not 1 <= int(m.group(1)) <= 7:
            problems.append(("[S2-F04]", "%s: Filling Modes Bitmask %r вне 1..7"
                             % (sym, filling)))

        order_mode = field(block, "Order Modes Bitmask") or ""
        if not re.fullmatch(r"\d+\s*(?:\[[^\[\]]*\])?", order_mode.strip()):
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
        m_st, mval, mcur = money(margin_raw)
        if "Margin for MinLot" in missing:
            mval, mcur = None, None      # «не собрано» уже сказано выше
        elif m_st == MONEY_BAD:
            problems.append(("[S2-F01]", "%s: Margin for MinLot %r не разобран"
                             % (sym, margin_raw)))
            mval = None
        else:
            if m_st == MONEY_NO_CODE:
                problems.append(("[S2-C01]", "%s: Margin for MinLot %r без кода "
                                            "валюты" % (sym, margin_raw)))
            elif mcur and currency and mcur != currency:
                problems.append(("[S2-F05]", "%s: валюта маржи %s != валюте счёта %s"
                                 % (sym, mcur, currency)))
            if mval <= 0:
                problems.append(("[S2-F04]", "%s: Margin for MinLot <= 0" % sym))
            else:
                margin_sum += mval

        # N в заголовке строки — это объём лота; он обязан совпасть с Volume Min
        m_n = re.search(r"^Margin for MinLot \((\d+(?:\.\d{1,5})?)\):", block, re.M)
        if m_n is None:
            problems.append(("[S2-F01]", "%s: в строке Margin for MinLot нет '(N)'"
                             % sym))
        elif vmin is not None and abs(float(m_n.group(1)) - vmin) > 1e-9:
            problems.append(("[S2-F04]", "%s: Margin for MinLot (%.2f) не совпадает "
                                        "с Volume Min %.2f" % (sym, float(m_n.group(1)), vmin)))

        loss_raw = field(block, "Loss on MinLot", allow_suffix=True) or ""
        l_st, lval, lcur = money(loss_raw)
        if "Loss on MinLot" in missing:
            lval, lcur = None, None      # «не собрано» уже сказано выше
        elif l_st == MONEY_BAD:
            problems.append(("[S2-F01]", "%s: Loss on MinLot %r не разобран"
                             % (sym, loss_raw)))
            lval = None
        else:
            if l_st == MONEY_NO_CODE:
                problems.append(("[S2-C01]", "%s: Loss on MinLot %r без кода валюты"
                                 % (sym, loss_raw)))
            elif lcur and currency and lcur != currency:
                problems.append(("[S2-F05]", "%s: валюта убытка %s != валюте счёта %s"
                                 % (sym, lcur, currency)))
            if lval <= 0:
                problems.append(("[S2-F04]", "%s: Loss on MinLot <= 0" % sym))
        # N из заголовка строки: без сверки --sl-points ни на что не влияет
        m_sl = re.search(r"^Loss on MinLot at\s*(\d+)\s*pts SL:", block, re.M)
        if m_sl is None:
            problems.append(("[S2-R04]", "%s: в строке убытка нет 'at N pts SL'" % sym))
        elif int(m_sl.group(1)) != sl_points:
            problems.append(("[S2-R04]", "%s: убыток посчитан при SL %s п., "
                             "а задано --sl-points %d"
                             % (sym, m_sl.group(1), sl_points)))
        n_pts = int(m_sl.group(1)) if m_sl is not None else 0
        if lval is not None and lval > risk and n_pts > 0:
            per_point = lval / n_pts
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
    _mu_state, mu, _mu_cur = money(acc.get("Margin Used"))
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
    if args.sl_points <= 0:
        print("Ошибка: --sl-points должен быть целым > 0", file=sys.stderr)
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
        for sym in rep.duplicate_symbols:
            problems.append(("[S2-S02]", "блок символа %s встречается больше одного "
                                        "раза: блоки не сливаются и не перезаписываются"
                             % sym))
        check_integrity(text, rep, problems)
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

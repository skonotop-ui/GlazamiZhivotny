#!/usr/bin/env python3
"""Структурная проверка .mq5 перед отправкой в MetaEditor (F7).

Назначение: до сборки убедиться, что файл в терминальном каталоге — это
ТОТ САМЫЙ файл, а не фрагмент, не обрезанная копия и не сборка из кусков.
Проверка НЕ является компиляцией и не заменяет F7. Она отвечает только на
вопрос "цел ли артефакт и та ли это версия".

Проверки:
  1. файл читается как UTF-8, известен размер и число строк;
  2. шапка на месте: #property version, #include <Trade...>, CTrade trade;
  3. присутствуют обязательные функции: OnInit, OnTick, OnDeinit;
  4. присутствуют все 13 входных параметров;
  5. баланс фигурных и круглых скобок;
  6. файл заканчивается определением функции (нет обрыва);
  7. печатает SHA-256 и число строк для сверки с логом F7.

Использование:
    python3 tools/check_mq5_integrity.py MQL5/Experts/CentAccelerator_Pyramid.mq5
"""

import hashlib
import re
import sys

REQUIRED_MARKERS = [
    "#property version",
    "#include <Trade",
    "CTrade trade;",
    "int OnInit(",
    "void OnTick(",
    "void OnDeinit(",
]

REQUIRED_INPUTS = [
    "StartLot",
    "LotMultiplier",
    "StepPoints",
    "TrailingStop",
    "TrailingStepPoints",   # M-17 (43b9080): гистерезис трейлинга
    "InitialStopLossPoints",
    "BreakoutPeriod",
    "TargetMultiplier",
    "MaxDrawdownPercent",
    "MaxOrders",
    "MaxSpreadPoints",
    "SlippagePoints",
    "UseEquityTarget",
    "MagicNumber",
]


def check(path: str) -> int:
    failures = []
    with open(path, "rb") as fh:
        raw = fh.read()

    if raw[:3] == b"\xef\xbb\xbf":
        failures.append("BOM UTF-8: файл с BOM (MetaEditor обычно принимает, но хэш меняется)")
    if b"\r\n" in raw:
        failures.append("перевод строк CRLF: копия делалась через Windows-редактор")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        print(f"FAIL  декодирование UTF-8: {exc}")
        return 1

    lines = text.split("\n")
    declared = len(lines) - (1 if text.endswith("\n") else 0)

    print(f"путь      : {path}")
    print(f"размер    : {len(raw)} байт")
    print(f"строк     : {declared}")
    print(f"sha256    : {hashlib.sha256(raw).hexdigest()}")
    print()

    for marker in REQUIRED_MARKERS:
        hits = text.count(marker)
        status = "ok  " if hits else "FAIL"
        print(f"{status}  {marker!r}: {hits}")
        if not hits:
            failures.append(f"нет обязательного маркера: {marker}")

    print()
    for name in REQUIRED_INPUTS:
        pattern = re.compile(rf"^\s*input\s+\w+\s+{name}\b", re.MULTILINE)
        if not pattern.search(text):
            failures.append(f"нет объявления input: {name}")
    missing_inputs = [n for n in REQUIRED_INPUTS
                      if not re.search(rf"^\s*input\s+\w+\s+{n}\b", text, re.MULTILINE)]
    print(f"входы     : {len(REQUIRED_INPUTS) - len(missing_inputs)}/{len(REQUIRED_INPUTS)}"
          f"{'' if not missing_inputs else '  отсутствуют: ' + ', '.join(missing_inputs)}")

    braces = text.count("{") - text.count("}")
    parens = text.count("(") - text.count(")")
    print(f"скобки    : {{}} разница {braces}, () разница {parens}")
    if braces != 0:
        failures.append(f"дисбаланс фигурных скобок: {braces}")
    if parens != 0:
        failures.append(f"дисбаланс круглых скобок: {parens}")

    tail = [line for line in lines if line.strip()][-1]
    if tail.strip() not in ("}", "//+------------------------------------------------------------------+"):
        failures.append(f"файл не заканчивается телом функции; последняя строка: {tail[:60]!r}")

    print(f"последняя строка: {tail[:70]!r}")
    print()

    if failures:
        print("ИТОГ: FAIL")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("ИТОГ: PASS (структурно цел; сборка всё равно не выполнена)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(check(sys.argv[1]))

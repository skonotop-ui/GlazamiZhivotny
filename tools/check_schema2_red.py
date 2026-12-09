#!/usr/bin/env python3
"""Проверка «ожидаемого красного прогона» контракта SCHEMA 2.

Зачем: тесты `tests/test_stage1_schema_v2.py` помечены `expectedFailure`, потому
что SCHEMA 2 не реализована. Обычный прогон из-за этого зелёный, и по нему
нельзя убедиться, что тесты действительно падают. Этот скрипт запускает их в
строгом режиме и требует ровно ожидаемое число падений.

Успех означает: контракт зафиксирован тестами и не выполнен — ровно то
состояние, в котором проект сейчас находится.

Провал означает одно из трёх:
  * контракт частично реализован (появились неожиданные успехи);
  * контракт реализован полностью (падений нет);
  * набор тестов изменился и ожидание надо обновить.

Использование:
    python3 tools/check_schema2_red.py
"""
import os
import re
import subprocess
import sys

EXPECTED_FAILURES = 23
MODULE = "tests.test_stage1_schema_v2"


def main() -> int:
    env = dict(os.environ, SCHEMA2_STRICT="1")
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", MODULE],
        capture_output=True, text=True, env=env)
    out = proc.stdout + proc.stderr
    print(out)

    fails = len(re.findall(r"^FAIL: ", out, re.M))
    unexpected = len(re.findall(r"^UNEXPECTED SUCCESS: ", out, re.M))
    print("=== строгий прогон: падений %d, неожиданных успехов %d, ожидалось %d ==="
          % (fails, unexpected, EXPECTED_FAILURES))

    if proc.returncode == 0:
        print("ОШИБКА: строгий прогон прошёл — контракт, вероятно, реализован. "
              "Уберите expectedFailure и обновите ожидание.", file=sys.stderr)
        return 1
    if unexpected:
        print("ОШИБКА: есть неожиданные успехи — поведение частично совпало с "
              "контрактом.", file=sys.stderr)
        return 1
    if fails != EXPECTED_FAILURES:
        print("ОШИБКА: падений %d, ожидалось %d. Набор тестов изменился — "
              "обновите EXPECTED_FAILURES." % (fails, EXPECTED_FAILURES),
              file=sys.stderr)
        return 1

    print("ожидаемый красный прогон подтверждён: %d падений" % fails)
    return 0


if __name__ == "__main__":
    sys.exit(main())
